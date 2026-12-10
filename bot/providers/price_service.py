from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import httpx

from bot.providers.binance import BinanceProvider
from bot.providers.indicators import build_technical_snapshot
from bot.providers.models import AssetQuote, TechnicalSnapshot
from bot.providers.yahoo import YahooProvider
from bot.symbols import ResolvedSymbol, resolve_symbol

TROY_OUNCE_GRAMS = 31.1034768
CEYREK_PURE_GOLD_GRAMS = 1.6065  # 1.754g 22K gold ≈ 1.6065g 24K pure gold


class PriceService:
    def __init__(self, cache_ttl_seconds: int = 25) -> None:
        self._client = httpx.AsyncClient(follow_redirects=True)
        self.binance = BinanceProvider(self._client)
        self.yahoo = YahooProvider()
        self._cache_ttl = cache_ttl_seconds
        self._quote_cache: dict[str, tuple[float, AssetQuote]] = {}

    async def close(self) -> None:
        await self._client.aclose()
        await self.yahoo.close()

    def _get_cached(self, key: str) -> AssetQuote | None:
        entry = self._quote_cache.get(key)
        if not entry:
            return None
        ts, quote = entry
        if time.monotonic() - ts <= self._cache_ttl:
            return quote
        return None

    def _set_cached(self, key: str, quote: AssetQuote) -> None:
        self._quote_cache[key] = (time.monotonic(), quote)

    async def get_quote(self, raw_or_canonical: str, bypass_cache: bool = False) -> AssetQuote | None:
        resolved = resolve_symbol(raw_or_canonical)
        if not resolved:
            return None

        if not bypass_cache:
            cached = self._get_cached(resolved.canonical)
            if cached is not None:
                return cached

        quote = await self._fetch_resolved(resolved)

        # Smart fallback: if defaulted to US and failed, try BIST (.IS) then Binance (USDT)
        if quote is None and resolved.market == "us" and not raw_or_canonical.upper().endswith(".IS"):
            bist_try = ResolvedSymbol(
                canonical=f"{resolved.canonical}.IS",
                display=resolved.canonical,
                market="bist",
                provider_symbol=f"{resolved.canonical}.IS",
                currency="TRY",
            )
            quote = await self.yahoo.get_quote(bist_try)
            if quote is None and len(resolved.canonical) <= 8:
                crypto_try = ResolvedSymbol(
                    canonical=f"{resolved.canonical}USDT",
                    display=f"{resolved.canonical}/USDT",
                    market="crypto",
                    provider_symbol=f"{resolved.canonical}USDT",
                    currency="USD",
                )
                quote = await self.binance.get_quote(crypto_try)

        if quote is not None:
            self._set_cached(quote.symbol, quote)
            if quote.symbol != resolved.canonical:
                self._set_cached(resolved.canonical, quote)
        return quote

    async def _fetch_resolved(self, resolved: ResolvedSymbol) -> AssetQuote | None:
        if resolved.provider_symbol in ("GRAM", "CEYREK"):
            return await self._fetch_turkish_gold(resolved)
        if resolved.market == "crypto":
            return await self.binance.get_quote(resolved)
        return await self.yahoo.get_quote(resolved)

    async def _fetch_turkish_gold(self, resolved: ResolvedSymbol) -> AssetQuote | None:
        ons_res = resolve_symbol("ONS")
        usd_res = resolve_symbol("USDTRY")
        if not ons_res or not usd_res:
            return None
        ons_q, usd_q = await asyncio.gather(
            self.get_quote(ons_res.canonical),
            self.get_quote(usd_res.canonical),
        )
        if not ons_q or not usd_q:
            return None
        gram_price = (ons_q.price * usd_q.price) / TROY_OUNCE_GRAMS
        # Approximate daily % change combining ons & usd/try
        prev_ons = ons_q.price / (1.0 + ons_q.change_pct / 100.0) if ons_q.change_pct != -100 else ons_q.price
        prev_usd = usd_q.price / (1.0 + usd_q.change_pct / 100.0) if usd_q.change_pct != -100 else usd_q.price
        prev_gram = (prev_ons * prev_usd) / TROY_OUNCE_GRAMS
        change_pct = ((gram_price - prev_gram) / prev_gram) * 100.0 if prev_gram > 0 else 0.0

        price = gram_price if resolved.provider_symbol == "GRAM" else gram_price * CEYREK_PURE_GOLD_GRAMS
        high_24h = None
        low_24h = None
        if ons_q.high_24h and usd_q.high_24h:
            base_h = (ons_q.high_24h * usd_q.high_24h) / TROY_OUNCE_GRAMS
            high_24h = base_h if resolved.provider_symbol == "GRAM" else base_h * CEYREK_PURE_GOLD_GRAMS
        if ons_q.low_24h and usd_q.low_24h:
            base_l = (ons_q.low_24h * usd_q.low_24h) / TROY_OUNCE_GRAMS
            low_24h = base_l if resolved.provider_symbol == "GRAM" else base_l * CEYREK_PURE_GOLD_GRAMS

        return AssetQuote(
            symbol=resolved.canonical,
            display=resolved.display,
            market="fx_gold",
            price=round(price, 2),
            change_pct=round(change_pct, 2),
            high_24h=round(high_24h, 2) if high_24h else None,
            low_24h=round(low_24h, 2) if low_24h else None,
            volume_24h=None,
            currency="TRY",
            source="synthetic",
            fetched_at=datetime.now(timezone.utc),
        )

    async def get_technicals(self, symbol: str, sensitivity: str = "trader") -> TechnicalSnapshot | None:
        resolved = resolve_symbol(symbol)
        if not resolved:
            return None

        # Synthetic gold uses Ons Gold candles for technicals
        if resolved.provider_symbol in ("GRAM", "CEYREK"):
            resolved = resolve_symbol("ONS")  # type: ignore[assignment]

        interval_map = {
            "scalper": ("1h", "7d"),
            "trader": ("1h", "1mo"),
            "investor": ("1d", "3mo"),
        }
        interval, y_range = interval_map.get(sensitivity, ("1h", "1mo"))

        if resolved.market == "crypto":
            b_interval = "1h" if sensitivity == "scalper" else ("4h" if sensitivity == "trader" else "1d")
            candles = await self.binance.get_candles(resolved, interval=b_interval, limit=50)
            return build_technical_snapshot(candles, b_interval) if len(candles) >= 15 else None

        candles = await self.yahoo.get_candles(resolved, interval=interval, range_=y_range)
        return build_technical_snapshot(candles, interval) if len(candles) >= 15 else None
