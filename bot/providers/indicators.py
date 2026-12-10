from __future__ import annotations

import math

from bot.providers.models import Candle, TechnicalSnapshot


def compute_rsi(closes: list[float], period: int = 14) -> float | None:
    if len(closes) < period + 1:
        return None
    deltas = [closes[i] - closes[i - 1] for i in range(1, len(closes))]
    gains = [max(d, 0.0) for d in deltas]
    losses = [max(-d, 0.0) for d in deltas]

    avg_gain = sum(gains[:period]) / period
    avg_loss = sum(losses[:period]) / period

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def compute_atr_pct(candles: list[Candle], period: int = 14) -> float | None:
    if len(candles) < period + 1:
        return None
    trs: list[float] = []
    for i in range(1, len(candles)):
        c = candles[i]
        prev_close = candles[i - 1].close
        tr = max(
            c.high - c.low,
            abs(c.high - prev_close),
            abs(c.low - prev_close),
        )
        trs.append(tr)

    atr = sum(trs[:period]) / period
    for tr in trs[period:]:
        atr = (atr * (period - 1) + tr) / period

    last_close = candles[-1].close
    if last_close <= 0:
        return None
    return round((atr / last_close) * 100.0, 3)


def compute_volume_ratio(candles: list[Candle], lookback: int = 20) -> float | None:
    if len(candles) < 5:
        return None
    # Compare the stronger of current vs last completed bar against prior lookback average
    recent = candles[-1]
    prev_slice = candles[-(lookback + 1) : -1]
    vols = [c.volume for c in prev_slice if c.volume > 0]
    if not vols:
        return None
    avg_vol = sum(vols) / len(vols)
    if avg_vol <= 0:
        return None
    # Pick the higher of last completed vs current bar so we catch active spikes
    candidate_vol = max(recent.volume, candles[-2].volume if len(candles) >= 2 else 0.0)
    return round(candidate_vol / avg_vol, 2)


def compute_return_zscore(candles: list[Candle], lookback: int = 20) -> float | None:
    """Compute statistical Z-Score of the latest bar return vs prior lookback bars."""
    if len(candles) < lookback + 2:
        return None
    rets: list[float] = []
    for c in candles[-(lookback + 1) :]:
        if c.open > 0:
            rets.append(((c.close - c.open) / c.open) * 100.0)
    if len(rets) < 10:
        return None
    hist = rets[:-1]
    latest = rets[-1]
    mean = sum(hist) / len(hist)
    variance = sum((r - mean) ** 2 for r in hist) / len(hist)
    std = math.sqrt(variance)
    if std < 0.05:
        return None
    return round((latest - mean) / std, 2)


def compute_percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return s[idx]


def build_technical_snapshot(candles: list[Candle], interval: str) -> TechnicalSnapshot:
    closes = [c.close for c in candles if c.close > 0]
    rsi = compute_rsi(closes, 14)
    atr_pct = compute_atr_pct(candles, 14)
    vol_ratio = compute_volume_ratio(candles, 20)
    zscore = compute_return_zscore(candles, 20)

    recent_window = candles[-20:] if len(candles) >= 20 else candles
    support = min((c.low for c in recent_window if c.low > 0), default=None)
    resistance = max((c.high for c in recent_window if c.high > 0), default=None)

    trend_code = "flat"
    if len(closes) >= 20:
        sma20 = sum(closes[-20:]) / 20
        last = closes[-1]
        diff_pct = ((last - sma20) / sma20) * 100.0 if sma20 > 0 else 0.0
        if diff_pct >= 3.0 and (rsi is None or rsi >= 60):
            trend_code = "strong_up"
        elif diff_pct >= 0.8:
            trend_code = "up"
        elif diff_pct <= -3.0 and (rsi is None or rsi <= 40):
            trend_code = "strong_down"
        elif diff_pct <= -0.8:
            trend_code = "down"

    last_bar_change_pct: float | None = None
    body_ratio: float | None = None
    vol_percentile: float | None = None
    p98_return_pct: float | None = None
    move_4h_pct: float | None = None
    range_pos_7d: float | None = None

    if len(candles) >= 2 and candles[-1].open > 0:
        cur = candles[-1]
        prev = candles[-2]
        cur_chg = ((cur.close - cur.open) / cur.open) * 100.0
        prev_chg = ((prev.close - prev.open) / prev.open) * 100.0 if prev.open > 0 else 0.0
        active_bar = cur if abs(cur_chg) >= abs(prev_chg) else prev
        last_bar_change_pct = round(cur_chg if active_bar is cur else prev_chg, 2)

        bar_rng = active_bar.high - active_bar.low
        body_ratio = round(abs(active_bar.close - active_bar.open) / bar_rng, 2) if bar_rng > 0 else 0.0

        # 4-bar cumulative move
        c4_open = candles[-5].open if len(candles) >= 5 else candles[0].open
        if c4_open > 0:
            move_4h_pct = round(((cur.close - c4_open) / c4_open) * 100.0, 2)

        # Self-calibrating 7-day (up to 168 bars) return P98, volume percentile, and structural range position
        hist = candles[:-1]
        hist_abs_rets = [abs((c.close - c.open) / c.open) * 100.0 for c in hist if c.open > 0]
        if len(hist_abs_rets) >= 20:
            p98 = compute_percentile(hist_abs_rets, 98.0)
            p98_return_pct = round(p98, 2) if p98 is not None else None

        hist_vols = [c.volume for c in hist if c.volume > 0]
        if len(hist_vols) >= 20 and active_bar.volume > 0:
            vol_percentile = round((sum(1 for v in hist_vols if v <= active_bar.volume) / len(hist_vols)) * 100.0, 1)

        hi_all = max((c.high for c in candles if c.high > 0), default=0.0)
        lo_all = min((c.low for c in candles if c.low > 0), default=0.0)
        if hi_all > lo_all:
            range_pos_7d = round(((cur.close - lo_all) / (hi_all - lo_all)) * 100.0, 1)

    last_candle_ts = candles[-1].timestamp if candles else 0
    return TechnicalSnapshot(
        rsi_14=rsi,
        atr_14_pct=atr_pct,
        volume_ratio=vol_ratio,
        last_bar_change_pct=last_bar_change_pct,
        return_zscore=zscore,
        support=support,
        resistance=resistance,
        trend_code=trend_code,
        interval=interval,
        last_candle_ts=last_candle_ts,
        p98_return_pct=p98_return_pct,
        move_4h_pct=move_4h_pct,
        body_ratio=body_ratio,
        vol_percentile=vol_percentile,
        range_pos_7d=range_pos_7d,
    )
