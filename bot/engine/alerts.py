from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from bot.db import AlertRecord, Database, UserSettings, WatchlistItem
from bot.i18n import t
from bot.market_hours import is_market_open
from bot.providers.models import AssetQuote, TechnicalSnapshot
from bot.providers.price_service import PriceService

logger = logging.getLogger(__name__)
TZ_IST = ZoneInfo("Europe/Istanbul")

# Fresh-bar ATR sensitivity multipliers & minimum 1-bar thresholds
SENSITIVITY_PROFILES: dict[str, dict[str, float]] = {
    "scalper": {"atr_mult": 1.4, "min_crypto_bar_pct": 1.8, "min_trad_bar_pct": 1.5, "vol_spike": 1.8, "cooldown_min": 45},
    "trader": {"atr_mult": 1.9, "min_crypto_bar_pct": 3.0, "min_trad_bar_pct": 2.5, "vol_spike": 2.2, "cooldown_min": 90},
    "investor": {"atr_mult": 2.5, "min_crypto_bar_pct": 5.5, "min_trad_bar_pct": 4.5, "vol_spike": 2.5, "cooldown_min": 240},
}

HYSTERESIS_PCT = 0.004


@dataclass
class TriggeredAlertEvent:
    alert: AlertRecord
    quote: AssetQuote
    reason: str
    is_one_shot: bool
    reason_key: str = ""
    reason_params: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnomalyEvent:
    item: WatchlistItem
    quote: AssetQuote
    tech: TechnicalSnapshot
    direction: str  # "up" or "down"
    bar_move_pct: float
    threshold_pct: float


@dataclass
class DeadSymbolEvent:
    chat_id: int
    symbol: str
    kind: str
    item_id: int


@dataclass
class ScanResult:
    triggered_alerts: list[TriggeredAlertEvent]
    anomalies: list[AnomalyEvent]
    dead_symbols: list[DeadSymbolEvent]


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts)
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def is_quiet_hours(
    quiet_hours: str, now: datetime | None = None, tz_name: str = "Europe/Istanbul"
) -> bool:
    """Return True if current time in tz_name falls inside quiet_hours like '00:00-08:00'."""
    if not quiet_hours or "-" not in quiet_hours:
        return False
    try:
        start_s, end_s = quiet_hours.split("-", 1)
        sh, sm = (int(x) for x in start_s.strip().split(":"))
        eh, em = (int(x) for x in end_s.strip().split(":"))
        start_t, end_t = time(sh, sm), time(eh, em)
        try:
            tz = ZoneInfo(tz_name)
        except Exception:
            tz = TZ_IST
        now_t = (now or datetime.now(tz)).astimezone(tz).time()
        if start_t <= end_t:
            return start_t <= now_t < end_t
        return now_t >= start_t or now_t < end_t
    except Exception:
        return False


def _alert_reason_spec(
    alert: AlertRecord, price: float
) -> tuple[bool, str, dict[str, str]]:
    """Return (should_fire, i18n_key, i18n_params) for alert evaluation."""
    cond = alert.condition
    target = alert.target_value

    if cond == "above":
        if price >= target:
            if alert.last_triggered_price is not None and alert.last_triggered_price >= target * (1 - HYSTERESIS_PCT):
                return False, "", {}
            return True, "alert_reason_above", {"price": f"{price:g}", "target": f"{target:g}"}
        return False, "", {}

    if cond == "below":
        if price <= target:
            if alert.last_triggered_price is not None and alert.last_triggered_price <= target * (1 + HYSTERESIS_PCT):
                return False, "", {}
            return True, "alert_reason_below", {"price": f"{price:g}", "target": f"{target:g}"}
        return False, "", {}

    if alert.base_price > 0:
        pct_from_base = ((price - alert.base_price) / alert.base_price) * 100.0
        if cond == "pct_up" and pct_from_base >= target:
            return True, "alert_reason_pct_up", {"pct": f"{pct_from_base:.2f}", "target": f"{target:g}"}
        if cond == "pct_down" and pct_from_base <= -target:
            return True, "alert_reason_pct_down", {"pct": f"{pct_from_base:.2f}", "target": f"{target:g}"}
        if cond == "pct_any" and abs(pct_from_base) >= target:
            sign = "+" if pct_from_base >= 0 else ""
            return True, "alert_reason_pct_any", {"sign": sign, "pct": f"{pct_from_base:.2f}", "target": f"{target:g}"}

    return False, "", {}


def evaluate_alert(
    alert: AlertRecord, quote: AssetQuote, now: datetime | None = None, lang: str = "en"
) -> tuple[bool, str]:
    """Check if an alert should trigger, applying mute, cooldown, and hysteresis."""
    now_dt = now or datetime.now(timezone.utc)

    muted_dt = _parse_iso(alert.muted_until)
    if muted_dt and now_dt < muted_dt:
        return False, ""

    last_dt = _parse_iso(alert.last_triggered_at)
    if last_dt and now_dt < last_dt + timedelta(minutes=alert.cooldown_minutes):
        return False, ""

    fired, key, params = _alert_reason_spec(alert, quote.price)
    if not fired:
        return False, ""
    return True, t(lang, key, **params)


def evaluate_anomaly(
    item: WatchlistItem,
    quote: AssetQuote,
    tech: TechnicalSnapshot,
    settings: UserSettings,
    now: datetime | None = None,
    tz_name: str = "Europe/Istanbul",
) -> AnomalyEvent | None:
    """Detect fresh-bar (not stale 24h) ATR + Volume anomalies on watchlist items."""
    if not settings.anomaly_alerts_enabled:
        return None
    if is_quiet_hours(settings.quiet_hours, now, tz_name=tz_name):
        return None

    profile = SENSITIVITY_PROFILES.get(settings.sensitivity, SENSITIVITY_PROFILES["trader"])
    now_dt = now or datetime.now(timezone.utc)

    last_dt = _parse_iso(item.last_anomaly_at)
    if last_dt and now_dt < last_dt + timedelta(minutes=int(profile["cooldown_min"])):
        return None

    # Use FRESH candle change (last_bar_change_pct) so stale 24h moves NEVER re-trigger!
    bar_move = tech.last_bar_change_pct
    if bar_move is None:
        return None

    min_pct = profile["min_crypto_bar_pct"] if item.market == "crypto" else profile["min_trad_bar_pct"]
    atr_threshold = (tech.atr_14_pct * profile["atr_mult"]) if tech.atr_14_pct else min_pct
    threshold = max(min_pct, round(atr_threshold, 2))

    abs_move = abs(bar_move)
    has_vol_spike = tech.volume_ratio is not None and tech.volume_ratio >= profile["vol_spike"]

    if abs_move >= threshold or (abs_move >= threshold * 0.8 and has_vol_spike):
        direction = "up" if bar_move >= 0 else "down"
        return AnomalyEvent(
            item=item,
            quote=quote,
            tech=tech,
            direction=direction,
            bar_move_pct=bar_move,
            threshold_pct=threshold,
        )
    return None


class AlertEngine:
    def __init__(
        self,
        db: Database,
        prices: PriceService,
        dead_threshold: int = 5,
        tz_name: str = "Europe/Istanbul",
    ) -> None:
        self.db = db
        self.prices = prices
        self.dead_threshold = dead_threshold
        self.tz_name = tz_name

    async def scan_markets(self, markets: set[str]) -> ScanResult:
        now = datetime.now(timezone.utc)
        open_markets = {m for m in markets if is_market_open(m, now)}
        if not open_markets:
            return ScanResult([], [], [])

        triggered: list[TriggeredAlertEvent] = []
        anomalies: list[AnomalyEvent] = []
        dead_symbols: list[DeadSymbolEvent] = []
        settings_cache: dict[int, UserSettings] = {}

        async def _get_user_settings(cid: int) -> UserSettings:
            if cid not in settings_cache:
                settings_cache[cid] = await self.db.get_settings(cid)
            return settings_cache[cid]

        # 1. Evaluate explicit alerts (always active, even during quiet hours)
        alerts = await self.db.get_active_alerts(open_markets)
        for alert in alerts:
            quote = await self.prices.get_quote(alert.symbol)
            if quote is None:
                fails = alert.fail_count + 1
                await self.db.update_alert_fail_count(alert.id, fails)
                if fails >= self.dead_threshold:
                    await self.db.deactivate_alert(alert.id)
                    dead_symbols.append(DeadSymbolEvent(alert.chat_id, alert.symbol, "alert", alert.id))
                continue

            if alert.fail_count > 0:
                await self.db.update_alert_fail_count(alert.id, 0)

            s = await _get_user_settings(alert.chat_id)
            muted_dt = _parse_iso(alert.muted_until)
            if muted_dt and now < muted_dt:
                continue
            last_dt = _parse_iso(alert.last_triggered_at)
            if last_dt and now < last_dt + timedelta(minutes=alert.cooldown_minutes):
                continue

            should_fire, reason_key, reason_params = _alert_reason_spec(alert, quote.price)
            if should_fire:
                reason = t(s.language, reason_key, **reason_params)
                is_one_shot = alert.condition in ("above", "below")
                # Roll base_price on pct alerts so they never spam on flat prices!
                await self.db.mark_alert_triggered(
                    alert.id, quote.price, deactivate=is_one_shot, roll_base=(not is_one_shot)
                )
                triggered.append(
                    TriggeredAlertEvent(
                        alert=alert,
                        quote=quote,
                        reason=reason,
                        is_one_shot=is_one_shot,
                        reason_key=reason_key,
                        reason_params=reason_params,
                    )
                )

        # 2. Evaluate fresh-bar watchlist anomalies
        watchlist = [w for w in await self.db.get_all_watchlist() if w.market in open_markets]
        for item in watchlist:
            settings = await _get_user_settings(item.chat_id)
            if not settings.anomaly_alerts_enabled or is_quiet_hours(settings.quiet_hours, now, tz_name=self.tz_name):
                continue

            quote = await self.prices.get_quote(item.symbol)
            if quote is None:
                fails = item.fail_count + 1
                await self.db.update_watchlist_fail_count(item.id, fails)
                if fails >= self.dead_threshold:
                    await self.db.deactivate_watchlist(item.id)
                    dead_symbols.append(DeadSymbolEvent(item.chat_id, item.symbol, "watchlist", item.id))
                continue

            if item.fail_count > 0:
                await self.db.update_watchlist_fail_count(item.id, 0)

            tech = await self.prices.get_technicals(item.symbol, settings.sensitivity)
            if tech is None:
                continue

            event = evaluate_anomaly(item, quote, tech, settings, now, tz_name=self.tz_name)
            if event is not None:
                await self.db.mark_watchlist_anomaly(item.id)
                anomalies.append(event)

        return ScanResult(triggered_alerts=triggered, anomalies=anomalies, dead_symbols=dead_symbols)
