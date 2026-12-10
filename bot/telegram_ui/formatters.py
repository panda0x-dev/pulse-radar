from __future__ import annotations

import html
from datetime import datetime
from zoneinfo import ZoneInfo

from bot.db import AlertRecord, UserSettings
from bot.engine.alerts import AnomalyEvent, TriggeredAlertEvent
from bot.engine.radar import MarketAnomalyItem, MarketRadarReport
from bot.i18n import t
from bot.providers.models import AssetQuote, TechnicalSnapshot

DISPLAY_EN_MAP = {
    "GRAM": "Gram Gold",
    "CEYREK": "Quarter Gold",
    "XAUUSD": "Gold",
    "XAGUSD": "Silver",
    "BRENT": "Brent Oil",
    "WTI": "Crude Oil",
    "NATGAS": "Natural Gas",
    "COPPER": "Copper",
    "^VIX": "VIX",
    "DX-Y.NYB": "DXY",
    "^TNX": "US 10Y",
}


def localize_display(quote: AssetQuote, lang: str = "en") -> str:
    if lang == "en" and quote.symbol in DISPLAY_EN_MAP:
        return DISPLAY_EN_MAP[quote.symbol]
    return quote.display.replace("/USDT", "")


def _format_num(price: float) -> str:
    if price >= 1000:
        return f"{price:,.2f}"
    if price >= 1:
        int_part, dec_part = f"{price:,.3f}".rstrip("0").split(".")
        return f"{int_part}.{dec_part.ljust(2, '0')}"
    if price >= 0.01:
        return f"{price:.4f}"
    return f"{price:.6f}"


def fmt_price(price: float, currency: str = "USD") -> str:
    num = _format_num(price)
    if currency == "TRY":
        num = num.replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{num} ₺"
    sym = "$" if currency == "USD" else f"{currency} "
    return f"{sym}{num}"


def fmt_pct(pct: float) -> str:
    arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "·")
    sign = "+" if pct > 0 else ""
    return f"{arrow} {sign}{pct:.2f}%"


def fmt_pct_short(pct: float) -> str:
    arrow = "▲" if pct > 0 else ("▼" if pct < 0 else "·")
    sign = "+" if pct > 0 else ""
    return f"{arrow} {sign}{pct:.1f}%"


def fmt_volume(vol: float | None, currency: str) -> str:
    if vol is None or vol <= 0:
        return "-"
    prefix = "$" if currency == "USD" else ""
    if vol >= 1_000_000_000:
        return f"{prefix}{vol / 1_000_000_000:.2f}B"
    if vol >= 1_000_000:
        return f"{prefix}{vol / 1_000_000:.2f}M"
    if vol >= 1_000:
        return f"{prefix}{vol / 1_000:.1f}K"
    return f"{prefix}{vol:.0f}"


def format_quote(quote: AssetQuote, tech: TechnicalSnapshot | None = None, lang: str = "en") -> str:
    disp = localize_display(quote, lang)
    lines = [
        f"<b>{disp}</b>  {fmt_price(quote.price, quote.currency)}  {fmt_pct(quote.change_pct)}",
    ]
    meta: list[str] = []
    if quote.low_24h and quote.high_24h and quote.high_24h > quote.low_24h:
        meta.append(
            f"{t(lang, 'range_label')} {fmt_price(quote.low_24h, quote.currency)} – {fmt_price(quote.high_24h, quote.currency)}"
        )
    if quote.volume_24h:
        meta.append(f"{t(lang, 'volume_label')} {fmt_volume(quote.volume_24h, quote.currency)}")
    if meta:
        lines.append(f"<i>{' · '.join(meta)}</i>")

    if tech:
        bits: list[str] = [t(lang, f"trend_{tech.trend_code}")]
        if tech.rsi_14 is not None:
            if tech.rsi_14 >= 72:
                bits.append(t(lang, "zone_overbought"))
            elif tech.rsi_14 <= 28:
                bits.append(t(lang, "zone_oversold"))
        if tech.support and tech.resistance:
            bits.append(
                f"{t(lang, 'sr_label')} {fmt_price(tech.support, quote.currency)} – {fmt_price(tech.resistance, quote.currency)}"
            )
        lines.append(" · ".join(bits))

    return "\n".join(lines)


def format_multi_quotes(quotes: list[AssetQuote], missing: list[str], lang: str = "en") -> str:
    lines: list[str] = []
    for q in quotes:
        disp = localize_display(q, lang)
        lines.append(f"<b>{disp}</b>  {fmt_price(q.price, q.currency)}  {fmt_pct(q.change_pct)}")
    if missing:
        safe_missing = [html.escape(m) for m in missing]
        lines.append("\n<i>" + t(lang, "not_found_list", items=", ".join(safe_missing)) + "</i>")
    return "\n".join(lines)


def format_alert_condition(alert: AlertRecord, currency: str = "USD") -> str:
    if alert.condition == "above":
        return f"≥ {fmt_price(alert.target_value, currency)}"
    if alert.condition == "below":
        return f"≤ {fmt_price(alert.target_value, currency)}"
    if alert.condition == "pct_up":
        return f"+{alert.target_value:g}% ({fmt_price(alert.base_price, currency)})"
    if alert.condition == "pct_down":
        return f"-{alert.target_value:g}% ({fmt_price(alert.base_price, currency)})"
    return f"±{alert.target_value:g}% ({fmt_price(alert.base_price, currency)})"


def format_triggered_alert(event: TriggeredAlertEvent, lang: str = "en") -> str:
    q = event.quote
    a = event.alert
    note = t(lang, "alert_note_line", note=html.escape(a.note)) if a.note else ""
    reason = t(lang, event.reason_key, **event.reason_params) if event.reason_key else event.reason
    return t(
        lang,
        "alert_triggered",
        id=a.id,
        display=localize_display(q, lang),
        price=fmt_price(q.price, q.currency),
        pct=fmt_pct_short(q.change_pct),
        cond=format_alert_condition(a, q.currency),
        reason=reason,
        note=note,
    )


def format_anomaly_single(event: AnomalyEvent, lang: str = "en") -> str:
    q = event.quote
    return (
        f"<b>{localize_display(q, lang)}</b>  {fmt_price(q.price, q.currency)}  {fmt_pct_short(q.change_pct)}\n"
        f"<i>{event.bar_move_pct:+.1f}%</i>"
    )


def format_anomaly_wave(events: list[AnomalyEvent], direction: str, lang: str = "en") -> str:
    title = (
        ("<b>Piyasa Geneli Yükseliş</b>" if direction == "up" else "<b>Piyasa Geneli Satış</b>")
        if lang == "tr"
        else ("<b>Broad Market Rally</b>" if direction == "up" else "<b>Broad Market Sell-Off</b>")
    )
    lines = [title, ""]
    for ev in sorted(events, key=lambda e: abs(e.bar_move_pct), reverse=True):
        q = ev.quote
        lines.append(f"<b>{localize_display(q, lang)}</b>  {fmt_price(q.price, q.currency)}  {ev.bar_move_pct:+.1f}%")
    return "\n".join(lines)


def filter_radar_items(
    report: MarketRadarReport, market_filter: str = "all", include_bist: bool = True
) -> list[MarketAnomalyItem]:
    pool = [it for it in report.items if include_bist or it.quote.market != "bist"]
    if market_filter == "all":
        selected: list[MarketAnomalyItem] = []
        counts: dict[str, int] = {}
        for it in pool:
            m = it.quote.market
            if counts.get(m, 0) < 3:
                selected.append(it)
                counts[m] = counts.get(m, 0) + 1
            if len(selected) >= 6:
                break
        return selected
    return [it for it in pool if it.quote.market == market_filter][:6]


def format_radar_report(
    report: MarketRadarReport,
    market_filter: str = "all",
    lang: str = "en",
    tz_name: str = "UTC",
    include_bist: bool = True,
    is_push: bool = False,
) -> str:
    """Zen minimal typography: zero emoji soup, zero clutter, instant readability."""
    now_str = datetime.now(ZoneInfo(tz_name)).strftime("%H:%M")
    blocks: list[str] = []

    if report.regime_shock_key and market_filter in ("all", "crypto"):
        blocks.append(t(lang, report.regime_shock_key, **report.regime_shock_params))

    visible = filter_radar_items(report, market_filter, include_bist=include_bist)
    if not visible and not blocks:
        return f"<b>{t(lang, 'radar_title')}</b>  <i>{now_str}</i>\n\n{t(lang, 'radar_calm')}"

    # For manual view or multi-item digest, include a quiet 1-line header; for single-item push, go straight to the signal!
    if not is_push or len(visible) > 1:
        blocks.insert(0, f"<b>{t(lang, 'radar_title')}</b>  <i>{now_str}</i>")

    for it in visible:
        q = it.quote
        name = localize_display(q, lang)
        lbl = t(lang, it.label_key, **it.label_params)
        item_lines = [
            f"<b>{name}</b>  {fmt_price(q.price, q.currency)}  {fmt_pct_short(q.change_pct)}",
            lbl,
        ]
        if it.headline:
            item_lines.append(f"<i>{html.escape(it.headline)}</i>")
        blocks.append("\n".join(item_lines))

    return "\n\n".join(blocks)


def format_settings(s: UserSettings) -> str:
    lang = s.language
    sens = t(lang, f"sens_{s.sensitivity}")
    radar = t(lang, "on") if s.market_radar_enabled else t(lang, "off")
    brief = f"{t(lang, 'on')} ({s.briefing_hours})" if s.briefing_enabled else t(lang, "off")
    quiet = s.quiet_hours if s.quiet_hours else t(lang, "off")
    return "\n".join([
        t(lang, "settings_title"),
        "",
        t(lang, "set_sens_lbl", val=sens),
        t(lang, "set_radar_lbl", val=radar),
        t(lang, "set_quiet_lbl", val=quiet),
        t(lang, "set_brief_lbl", val=brief),
        t(lang, "set_lang_lbl"),
    ])
