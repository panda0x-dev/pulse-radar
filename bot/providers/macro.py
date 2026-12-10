from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from bot.i18n import t
from bot.providers.models import AssetQuote
from bot.providers.price_service import PriceService


@dataclass(frozen=True)
class MacroSnapshot:
    vix: AssetQuote | None
    dxy: AssetQuote | None
    us10y: AssetQuote | None
    crypto_fng_value: int | None
    crypto_fng_raw: str | None


class MacroService:
    def __init__(self, prices: PriceService) -> None:
        self.prices = prices
        self._fng_cache: tuple[float, tuple[int | None, str | None]] | None = None

    async def _get_crypto_fng(self) -> tuple[int | None, str | None]:
        if self._fng_cache and (time.monotonic() - self._fng_cache[0]) < 900:
            return self._fng_cache[1]
        try:
            r = await self.prices._client.get("https://api.alternative.me/fng/?limit=1", timeout=6.0)
            if r.status_code == 200:
                d = (r.json().get("data") or [{}])[0]
                val = int(d["value"])
                raw_cls = str(d.get("value_classification") or "")
                self._fng_cache = (time.monotonic(), (val, raw_cls))
                return val, raw_cls
        except Exception:
            pass
        return None, None

    async def get_snapshot(self) -> MacroSnapshot:
        vix, dxy, us10y, fng = await asyncio.gather(
            self.prices.get_quote("VIX"),
            self.prices.get_quote("DXY"),
            self.prices.get_quote("US10Y"),
            self._get_crypto_fng(),
        )
        return MacroSnapshot(
            vix=vix,
            dxy=dxy,
            us10y=us10y,
            crypto_fng_value=fng[0],
            crypto_fng_raw=fng[1],
        )


def describe_vix(vix_val: float, lang: str = "en") -> str:
    if vix_val >= 30:
        return t(lang, "vix_panic")
    if vix_val >= 20:
        return t(lang, "vix_nervous")
    return t(lang, "vix_calm")
