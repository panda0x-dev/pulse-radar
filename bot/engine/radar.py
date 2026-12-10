from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from bot.db import Database
from bot.market_hours import is_market_open
from bot.providers.indicators import build_technical_snapshot
from bot.providers.models import AssetQuote, TechnicalSnapshot
from bot.providers.price_service import PriceService
from bot.symbols import ResolvedSymbol, resolve_symbol

BIST_LEADERS = (
    "THYAO", "ASELS", "GARAN", "AKBNK", "ISCTR", "KCHOL", "TUPRS",
    "BIMAS", "EREGL", "SISE", "FROTO", "PGSUS", "TCELL", "SASA", "ASTOR",
)

COMMODITY_FX_LEADERS = ("GRAM", "ONS", "GUMUS", "BRENT", "WTI", "DOGALGAZ", "BAKIR", "USDTRY")

SENSITIVITY_PUSH_FLOOR = {
    "scalper": 58.0,
    "trader": 70.0,
    "investor": 82.0,
}

NEWS_QUERY_MAP = {
    "GRAM": "gold price",
    "XAUUSD": "gold price",
    "XAGUSD": "silver price",
    "BRENT": "brent crude oil",
    "WTI": "crude oil price",
    "NATGAS": "natural gas price",
    "COPPER": "copper price",
    "USDTRY": "turkish lira dollar",
    "^VIX": "VIX stock market volatility",
}


def compute_intensity_score(
    abs_move_pct: float,
    p98_pct: float | None,
    vol_percentile: float | None,
    body_ratio: float | None,
    structural_break: bool = False,
    move_4h_pct: float | None = None,
    decoupled: bool = False,
) -> float:
    """Compute a normalized 0-100 self-calibrating impact score from the asset's own 7-day distribution."""
    base_p98 = p98_pct if (p98_pct and p98_pct >= 0.4) else 1.5
    score = 0.0

    # 1. Own 7-day P98 multiple (up to 40 pts)
    p98_mult = abs_move_pct / base_p98
    score += min(40.0, max(0.0, (p98_mult - 0.7) * 28.0))

    # 2. 4h cumulative shock multiple (up to 25 pts)
    if move_4h_pct is not None:
        m4_mult = abs(move_4h_pct) / base_p98
        score += min(25.0, max(0.0, (m4_mult - 1.4) * 18.0))

    # 3. 7-day volume percentile (up to 20 pts)
    if vol_percentile is not None and vol_percentile >= 80.0:
        score += min(20.0, (vol_percentile - 80.0) * 1.0)

    # 4. Candle body conviction (up to 10 pts)
    if body_ratio is not None and body_ratio >= 0.50:
        score += min(10.0, (body_ratio - 0.40) * 16.0)

    # 5. Structural breakout & decoupling bonuses
    if structural_break:
        score += 12.0
    if decoupled:
        score += 10.0

    return round(min(100.0, score), 1)


def evaluate_self_calibrating_impact(
    snap: TechnicalSnapshot,
    for_alert: bool = True,
    btc_calm: bool = False,
    is_btc: bool = False,
) -> tuple[str, str, dict[str, Any], float] | None:
    """
    Pure data-driven anomaly evaluation using ONLY the asset's own 7-day (168-bar) distribution.
    Zero hardcoded coin/stock lists! Rejects fakeout wicks, mid-range noise, and low-volume bounces.
    Returns (kind, label_key, label_params, intensity) or None.
    """
    bar_chg = snap.last_bar_change_pct
    p98 = snap.p98_return_pct
    if bar_chg is None or p98 is None or p98 <= 0:
        return None

    abs_bar = abs(bar_chg)
    body = snap.body_ratio if snap.body_ratio is not None else 0.0
    vol_p = snap.vol_percentile  # None for synthetic/FX without volume
    m4h = snap.move_4h_pct
    pos_7d = snap.range_pos_7d if snap.range_pos_7d is not None else 50.0

    structural_break = pos_7d >= 88.0 or pos_7d <= 12.0
    same_dir_4h = m4h is not None and (bar_chg * m4h) > 0 and abs(m4h) >= abs_bar * 0.7

    # 1. Genuine 1h Self-Calibrated Breakout Shock (exceeds own 7d P98, solid body, real volume, structural impact)
    min_1h_mult = 1.15 if for_alert else 0.90
    min_body = 0.50 if for_alert else 0.42
    min_vol_p = 93.0 if for_alert else 85.0

    vol_ok = (vol_p is None) or (vol_p >= min_vol_p)
    impact_ok = structural_break or (same_dir_4h and abs_bar >= p98 * 1.45)

    if abs_bar >= max(p98 * min_1h_mult, 1.0) and body >= min_body and vol_ok and impact_ok:
        decoupled = btc_calm and not is_btc
        intensity = compute_intensity_score(abs_bar, p98, vol_p, body, structural_break, m4h, decoupled)
        if decoupled:
            key = "radar_lbl_decouple_up" if bar_chg > 0 else "radar_lbl_decouple_down"
            return "decouple", key, {"chg": f"{bar_chg:+.1f}%"}, intensity
        key = "radar_lbl_shock_up" if bar_chg > 0 else "radar_lbl_shock_down"
        return "shock", key, {"chg": f"{bar_chg:+.1f}%"}, intensity

    # 2. Sustained 4h Cumulative Shock (catches steady 4h rallies/dumps like SNDK +16.5%!)
    cum_mult = 2.25 if for_alert else 1.80
    if m4h is not None and abs(m4h) >= max(p98 * cum_mult, 2.8) and body >= 0.45:
        if not for_alert or structural_break or abs(m4h) >= p98 * 2.6:
            intensity = compute_intensity_score(abs_bar, p98, vol_p, body, structural_break, m4h, False)
            key = "radar_lbl_cum4h_up" if m4h > 0 else "radar_lbl_cum4h_down"
            return "shock", key, {"chg": f"{m4h:+.1f}%"}, intensity

    # 3. Manual radar discovery only: extreme RSI at structural extreme (never wakes up phone!)
    if not for_alert and snap.rsi_14 is not None and (snap.rsi_14 <= 24 or snap.rsi_14 >= 78) and structural_break:
        key = "radar_lbl_rsi_low" if snap.rsi_14 <= 24 else "radar_lbl_rsi_high"
        intensity = compute_intensity_score(abs_bar, p98, vol_p, body, structural_break, m4h, False)
        return "rsi_extreme", key, {"chg": f"{bar_chg:+.1f}%"}, max(intensity, 48.0)

    return None


@dataclass
class MarketAnomalyItem:
    quote: AssetQuote
    tech: TechnicalSnapshot
    kind: str
    label_key: str
    label_params: dict[str, Any] = field(default_factory=dict)
    intensity: float = 50.0
    headline: str | None = None


@dataclass
class MarketRadarReport:
    btc_1h_pct: float | None
    breadth_up: int
    breadth_down: int
    total_scanned: int
    regime_shock_key: str | None = None
    regime_shock_params: dict[str, Any] = field(default_factory=dict)
    items: list[MarketAnomalyItem] = field(default_factory=list)


class MarketRadar:
    """Autonomous multi-asset self-calibrating statistical anomaly radar."""

    def __init__(self, prices: PriceService, db: Database | None = None, cooldown_seconds: int = 21600) -> None:
        self.prices = prices
        self.db = db
        self._cooldown = cooldown_seconds
        self._last_sent: dict[tuple[int, str], float] = {}
        self._last_reports: dict[bool, tuple[float, MarketRadarReport]] = {}

    def get_cached_report(
        self, max_age_seconds: int = 120, include_bist: bool = True
    ) -> MarketRadarReport | None:
        entry = self._last_reports.get(include_bist)
        if entry and (time.monotonic() - entry[0]) <= max_age_seconds:
            return entry[1]
        return None

    async def should_alert_item(
        self,
        symbol: str,
        price: float,
        candle_ts: int,
        cooldown_override: int | None = None,
        chat_id: int = 0,
    ) -> bool:
        cd = cooldown_override or self._cooldown
        if self.db is not None:
            return await self.db.should_send_radar(symbol, price, candle_ts, cooldown_seconds=cd, chat_id=chat_id)
        last = self._last_sent.get((chat_id, symbol))
        return last is None or (time.monotonic() - last) >= cd

    async def mark_sent(
        self,
        symbol: str,
        kind: str = "anomaly",
        price: float = 0.0,
        candle_ts: int = 0,
        chat_id: int = 0,
    ) -> None:
        self._last_sent[(chat_id, symbol)] = time.monotonic()
        if self.db is not None:
            await self.db.record_radar_sent(symbol, kind, price, candle_ts, chat_id=chat_id)

    async def scan(
        self, include_bist: bool = True, for_alert: bool = False, check_dedup: bool = True
    ) -> MarketRadarReport:
        top_crypto = await self.prices.binance.get_top_usdt_tickers(min_quote_volume_usd=10_000_000.0, limit=35)

        async def _analyze_crypto(q: AssetQuote) -> tuple[AssetQuote, TechnicalSnapshot | None]:
            res = ResolvedSymbol(q.symbol, q.display, "crypto", q.symbol, "USD")
            # Fetch 168 hourly bars (7 full days) so every coin self-calibrates its own P98 & volume!
            candles = await self.prices.binance.get_candles(res, interval="1h", limit=168)
            snap = build_technical_snapshot(candles, "1h") if len(candles) >= 30 else None
            return q, snap

        crypto_results = await asyncio.gather(*(_analyze_crypto(q) for q in top_crypto))

        btc_1h: float | None = None
        breadth_up = 0
        breadth_down = 0
        items: list[MarketAnomalyItem] = []

        for q, snap in crypto_results:
            if not snap or snap.last_bar_change_pct is None:
                continue
            bar_chg = snap.last_bar_change_pct
            if q.symbol == "BTCUSDT":
                btc_1h = bar_chg
            if bar_chg >= 1.8:
                breadth_up += 1
            elif bar_chg <= -1.8:
                breadth_down += 1

        total = len(crypto_results)
        shock_key: str | None = None
        shock_params: dict[str, Any] = {}
        if total >= 10:
            btc_s = f"{btc_1h:+.1f}%" if btc_1h is not None else "-"
            if (btc_1h is not None and btc_1h <= -2.8) or breadth_down >= int(total * 0.55):
                shock_key = "radar_shock_down"
                shock_params = {"btc": btc_s, "total": total, "count": breadth_down}
            elif (btc_1h is not None and btc_1h >= 2.8) or breadth_up >= int(total * 0.55):
                shock_key = "radar_shock_up"
                shock_params = {"btc": btc_s, "total": total, "count": breadth_up}

        # 1. Crypto (self-calibrating 7-day impact model)
        btc_calm = btc_1h is not None and abs(btc_1h) < 1.0
        for q, snap in crypto_results:
            if not snap:
                continue
            if for_alert and check_dedup and not await self.should_alert_item(q.symbol, q.price, snap.last_candle_ts):
                continue
            verdict = evaluate_self_calibrating_impact(
                snap, for_alert=for_alert, btc_calm=btc_calm, is_btc=(q.symbol == "BTCUSDT")
            )
            if verdict:
                kind, key, params, intensity = verdict
                items.append(MarketAnomalyItem(q, snap, kind, key, params, intensity))

        # 2. BIST leaders (self-calibrating 1mo hourly history)
        if include_bist and (not for_alert or is_market_open("bist")):
            async def _analyze_bist(ticker: str) -> tuple[AssetQuote | None, TechnicalSnapshot | None]:
                q = await self.prices.get_quote(ticker)
                if not q:
                    return None, None
                res = resolve_symbol(ticker)
                if not res:
                    return q, None
                candles = await self.prices.yahoo.get_candles(res, interval="1h", range_="1mo")
                snap = build_technical_snapshot(candles[-168:], "1h") if len(candles) >= 30 else None
                return q, snap

            bist_results = await asyncio.gather(*(_analyze_bist(t) for t in BIST_LEADERS))
            for q, snap in bist_results:
                if not q or not snap:
                    continue
                if for_alert and check_dedup and not await self.should_alert_item(q.symbol, q.price, snap.last_candle_ts):
                    continue
                verdict = evaluate_self_calibrating_impact(snap, for_alert=for_alert)
                if verdict:
                    kind, key, params, intensity = verdict
                    items.append(MarketAnomalyItem(q, snap, kind, key, params, intensity))

        # 3. Dynamic US Most Actives (volume-driven + self-calibrating 1mo hourly history)
        if not for_alert or is_market_open("us"):
            us_actives = await self.prices.yahoo.get_us_most_actives(count=20, min_volume=5_000_000, min_price=2.0)

            async def _analyze_us(q: AssetQuote) -> tuple[AssetQuote, TechnicalSnapshot | None]:
                res = ResolvedSymbol(q.symbol, q.display, "us", q.symbol, q.currency)
                candles = await self.prices.yahoo.get_candles(res, interval="1h", range_="1mo")
                snap = build_technical_snapshot(candles[-168:], "1h") if len(candles) >= 30 else None
                return q, snap

            us_results = await asyncio.gather(*(_analyze_us(q) for q in us_actives))
            for q, snap in us_results:
                ts = snap.last_candle_ts if snap else 0
                if for_alert and check_dedup and not await self.should_alert_item(q.symbol, q.price, ts):
                    continue
                verdict = evaluate_self_calibrating_impact(snap, for_alert=for_alert) if snap else None
                if verdict:
                    kind, key, params, intensity = verdict
                    items.append(MarketAnomalyItem(q, snap, kind, key, params, intensity))
                elif not for_alert and abs(q.change_pct) >= 8.0:
                    key = "radar_lbl_us_up" if q.change_pct >= 0 else "radar_lbl_us_down"
                    items.append(
                        MarketAnomalyItem(
                            q, snap or build_technical_snapshot([], "1h"), "shock", key,
                            {"detail": f"{q.change_pct:+.1f}%"}, min(85.0, abs(q.change_pct) * 4.5),
                        )
                    )

        # 4. Commodities & FX (self-calibrating 1mo hourly history)
        if not for_alert or is_market_open("fx_gold"):
            async def _analyze_fx(ticker: str) -> tuple[AssetQuote | None, TechnicalSnapshot | None]:
                q = await self.prices.get_quote(ticker)
                if not q:
                    return None, None
                res = resolve_symbol("ONS" if ticker == "GRAM" else ticker)
                if not res:
                    return q, None
                candles = await self.prices.yahoo.get_candles(res, interval="1h", range_="1mo")
                snap = build_technical_snapshot(candles[-168:], "1h") if len(candles) >= 30 else None
                return q, snap

            fx_results = await asyncio.gather(*(_analyze_fx(t) for t in COMMODITY_FX_LEADERS))
            for q, snap in fx_results:
                if not q:
                    continue
                ts = snap.last_candle_ts if snap else 0
                if for_alert and check_dedup and not await self.should_alert_item(q.symbol, q.price, ts):
                    continue
                verdict = evaluate_self_calibrating_impact(snap, for_alert=for_alert) if snap else None
                if verdict:
                    kind, key, params, intensity = verdict
                    items.append(MarketAnomalyItem(q, snap, kind, key, params, intensity))
                elif not for_alert and abs(q.change_pct) >= 3.0:
                    key = "radar_lbl_comm_up" if q.change_pct >= 0 else "radar_lbl_comm_down"
                    items.append(
                        MarketAnomalyItem(
                            q, snap or build_technical_snapshot([], "1h"), "shock", key,
                            {"detail": f"{q.change_pct:+.1f}%"}, min(80.0, abs(q.change_pct) * 8.0),
                        )
                    )

        # 5. VIX panic spike (only when US market is open during autonomous alerts)
        if not for_alert or is_market_open("us"):
            vix_q = await self.prices.get_quote("VIX")
            if vix_q and vix_q.change_pct >= 10.0 and (not for_alert or not check_dedup or await self.should_alert_item("^VIX", vix_q.price, 0)):
                items.append(
                    MarketAnomalyItem(
                        vix_q, build_technical_snapshot([], "1h"), "macro",
                        "radar_lbl_vix", {"chg": f"+{vix_q.change_pct:.1f}%"}, min(100.0, 65.0 + vix_q.change_pct * 2.0),
                    )
                )

        items.sort(key=lambda x: x.intensity, reverse=True)
        top_items = items[:20]

        async def _attach_news(item: MarketAnomalyItem) -> None:
            sym = item.quote.symbol
            if sym in NEWS_QUERY_MAP:
                item.headline = await self.prices.yahoo.get_latest_headline(NEWS_QUERY_MAP[sym], ticker_hint="")
            else:
                hint = sym if item.quote.market == "us" else ""
                item.headline = await self.prices.yahoo.get_latest_headline(sym, ticker_hint=hint)

        await asyncio.gather(*(_attach_news(it) for it in top_items[:6]))

        report = MarketRadarReport(
            btc_1h_pct=btc_1h,
            breadth_up=breadth_up,
            breadth_down=breadth_down,
            total_scanned=total,
            regime_shock_key=shock_key,
            regime_shock_params=shock_params,
            items=top_items,
        )
        if not for_alert:
            self._last_reports[include_bist] = (time.monotonic(), report)
        return report
