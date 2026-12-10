from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from curl_cffi.requests import AsyncSession

from bot.providers.models import AssetQuote, Candle
from bot.symbols import ResolvedSymbol

logger = logging.getLogger(__name__)

YAHOO_BASES = (
    "https://query1.finance.yahoo.com",
    "https://query2.finance.yahoo.com",
)


class YahooProvider:
    def __init__(self) -> None:
        self._session: AsyncSession | None = None
        self._news_cache: dict[str, tuple[float, str | None]] = {}

    def _get_session(self) -> AsyncSession:
        if self._session is None:
            self._session = AsyncSession(impersonate="chrome")
        return self._session

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def _fetch_chart(
        self, symbol: str, interval: str = "1d", range_: str = "1mo"
    ) -> dict | None:
        session = self._get_session()
        for base in YAHOO_BASES:
            url = f"{base}/v8/finance/chart/{symbol}"
            try:
                resp = await session.get(
                    url,
                    params={"interval": interval, "range": range_},
                    timeout=10,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    results = (payload.get("chart") or {}).get("result")
                    if results:
                        return results[0]
                    return None
                if resp.status_code == 404:
                    return None
                logger.warning("Yahoo %s returned HTTP %s for %s", base, resp.status_code, symbol)
            except Exception as exc:
                logger.debug("Yahoo %s failed for %s: %s", base, symbol, exc)
        return None

    async def get_quote(self, resolved: ResolvedSymbol) -> AssetQuote | None:
        chart = await self._fetch_chart(resolved.provider_symbol, interval="1d", range_="5d")
        if not chart:
            return None
        meta = chart.get("meta") or {}
        price = meta.get("regularMarketPrice")
        if price is None or float(price) <= 0:
            return None
        price_f = float(price)

        prev_close = self._resolve_prev_close(meta, chart)

        change_pct = 0.0
        if prev_close and float(prev_close) > 0:
            change_pct = ((price_f - float(prev_close)) / float(prev_close)) * 100.0

        day_high = meta.get("regularMarketDayHigh")
        day_low = meta.get("regularMarketDayLow")
        volume = meta.get("regularMarketVolume")
        currency = meta.get("currency") or resolved.currency

        return AssetQuote(
            symbol=resolved.canonical,
            display=resolved.display,
            market=resolved.market,
            price=price_f,
            change_pct=round(change_pct, 2),
            high_24h=float(day_high) if day_high else None,
            low_24h=float(day_low) if day_low else None,
            volume_24h=float(volume) if volume else None,
            currency=str(currency),
            source="yahoo",
            fetched_at=datetime.now(timezone.utc),
        )

    @staticmethod
    def _resolve_prev_close(meta: dict, chart: dict) -> float | None:
        prev = meta.get("previousClose")
        if prev and float(prev) > 0:
            return float(prev)
        timestamps = chart.get("timestamp") or []
        quote_series = ((chart.get("indicators") or {}).get("quote") or [{}])[0]
        raw_closes = quote_series.get("close") or []
        valid = [(int(ts), float(c)) for ts, c in zip(timestamps, raw_closes) if ts is not None and c is not None]
        reg_time = meta.get("regularMarketTime")
        if valid:
            if reg_time and (int(reg_time) - valid[-1][0]) > 20 * 3600:
                return valid[-1][1]
            if len(valid) >= 2:
                return valid[-2][1]
            return valid[-1][1]
        chart_prev = meta.get("chartPreviousClose")
        return float(chart_prev) if chart_prev else None

    async def get_candles(
        self, resolved: ResolvedSymbol, interval: str = "1h", range_: str = "1mo"
    ) -> list[Candle]:
        chart = await self._fetch_chart(resolved.provider_symbol, interval=interval, range_=range_)
        if not chart:
            return []
        timestamps = chart.get("timestamp") or []
        quote_series = ((chart.get("indicators") or {}).get("quote") or [{}])[0]
        opens = quote_series.get("open") or []
        highs = quote_series.get("high") or []
        lows = quote_series.get("low") or []
        closes = quote_series.get("close") or []
        volumes = quote_series.get("volume") or []

        candles: list[Candle] = []
        for i, ts in enumerate(timestamps):
            try:
                o, h, l_, c = opens[i], highs[i], lows[i], closes[i]
                v = volumes[i] if i < len(volumes) and volumes[i] is not None else 0.0
                if None in (o, h, l_, c):
                    continue
                candles.append(
                    Candle(
                        timestamp=int(ts),
                        open=float(o),
                        high=float(h),
                        low=float(l_),
                        close=float(c),
                        volume=float(v),
                    )
                )
            except (IndexError, ValueError, TypeError):
                continue
        return candles

    async def get_us_most_actives(
        self, count: int = 20, min_volume: int = 5_000_000, min_price: float = 2.0
    ) -> list[AssetQuote]:
        """Dynamically fetch highest-volume US stocks (catches hot IPOs & earnings movers)."""
        session = self._get_session()
        now = datetime.now(timezone.utc)
        for base in YAHOO_BASES:
            try:
                resp = await session.get(
                    f"{base}/v1/finance/screener/predefined/saved",
                    params={"scrIds": "most_actives", "count": count},
                    timeout=10,
                )
                if resp.status_code != 200:
                    continue
                results = (resp.json().get("finance") or {}).get("result") or []
                if not results:
                    return []
                quotes_raw = results[0].get("quotes") or []
                out: list[AssetQuote] = []
                for q in quotes_raw:
                    try:
                        sym = str(q.get("symbol") or "").strip()
                        price = float(q.get("regularMarketPrice") or 0.0)
                        vol = float(q.get("regularMarketVolume") or 0.0)
                        chg = float(q.get("regularMarketChangePercent") or 0.0)
                        if not sym or price < min_price or vol < min_volume:
                            continue
                        out.append(
                            AssetQuote(
                                symbol=sym,
                                display=sym,
                                market="us",
                                price=price,
                                change_pct=round(chg, 2),
                                high_24h=float(q["regularMarketDayHigh"]) if q.get("regularMarketDayHigh") else None,
                                low_24h=float(q["regularMarketDayLow"]) if q.get("regularMarketDayLow") else None,
                                volume_24h=vol,
                                currency=str(q.get("currency") or "USD"),
                                source="yahoo",
                                fetched_at=now,
                            )
                        )
                    except (ValueError, TypeError):
                        continue
                return out
            except Exception as exc:
                logger.debug("Yahoo most_actives failed on %s: %s", base, exc)
        return []

    async def get_latest_headline(self, query: str, ticker_hint: str = "") -> str | None:
        """Fetch 1 relevant latest news headline for an anomaly (filtered to avoid peer mismatches)."""
        key = f"{query.upper().strip()}:{ticker_hint.upper().strip()}"
        cached = self._news_cache.get(key)
        if cached and (time.monotonic() - cached[0]) < 600:
            return cached[1]
        session = self._get_session()
        search_q = query.strip().replace("USDT", "-USD").replace(".IS", "")
        headline: str | None = None
        for base in YAHOO_BASES:
            try:
                resp = await session.get(
                    f"{base}/v1/finance/search",
                    params={"q": search_q, "newsCount": 5, "quotesCount": 0},
                    timeout=6,
                )
                if resp.status_code == 200:
                    news = resp.json().get("news") or []
                    hint = ticker_hint.upper().strip()
                    for item in news:
                        title = str(item.get("title") or "").strip()
                        if not title:
                            continue
                        related = [str(r).upper() for r in (item.get("relatedTickers") or [])]
                        # For stocks, ensure the ticker is actually primary/mentioned to avoid unrelated peer articles
                        if hint and related and hint not in related[:2] and hint not in title.upper():
                            continue
                        headline = title[:107] + "..." if len(title) > 110 else title
                        break
                    break
            except Exception:
                continue
        self._news_cache[key] = (time.monotonic(), headline)
        return headline
