from __future__ import annotations

import re
from dataclasses import dataclass

_AMOUNT_SUFFIX_RE = re.compile(r"^\d+(?:[.,]\d+)?(?:K|M|B|T|TL|USD|EUR|TRY|GBP)?$")


@dataclass(frozen=True)
class ResolvedSymbol:
    canonical: str      # e.g. "BTCUSDT", "THYAO.IS", "AAPL", "GRAM", "USDTRY"
    display: str        # e.g. "BTC/USDT", "THYAO", "AAPL", "Gram Altın", "USD/TRY"
    market: str         # "crypto", "bist", "us", "fx_gold"
    provider_symbol: str  # symbol sent to Binance or Yahoo ("BTCUSDT", "THYAO.IS", "BRK-B", "USDTRY=X", "GRAM")
    currency: str       # "USD", "TRY"


# Popular crypto tickers (without USDT suffix)
CRYPTO_TICKERS: set[str] = {
    "BTC", "ETH", "SOL", "BNB", "XRP", "ADA", "DOGE", "AVAX", "LINK", "DOT",
    "LTC", "MATIC", "POL", "NEAR", "SUI", "TON", "TRX", "UNI", "ATOM", "APT",
    "ARB", "OP", "PEPE", "SHIB", "WIF", "BONK", "FET", "RNDR", "RENDER", "TAO",
    "INJ", "TIA", "SEI", "ENA", "WLD", "ZEC", "XLM", "HBAR", "FIL", "AAVE",
    "MKR", "CRV", "LDO", "PENDLE", "JUP", "PYTH", "PUMP", "BCH", "ETC", "ALGO",
    "PAXG", "USDT", "CAKE", "KAS", "RUNE", "GRT", "IMX", "STX", "VET", "SAND",
    "MANA", "AXS", "GALA", "CHZ", "FLOKI", "ICP", "QNT", "EGLD", "FLOW", "THETA",
    "XTZ", "EOS", "NEO", "IOTA", "XMR", "DASH", "COMP", "SNX", "DYDX", "GMX",
    "ENS", "1INCH", "SUSHI", "KAVA", "ROSE", "MINA", "CFX", "ONDO", "PENGU",
    "TRUMP", "ZRO", "STRK", "EIGEN", "BERA", "OM", "VIRTUAL", "WLFI",
}

# Popular BIST tickers (BIST30 + BIST100 frequently tracked)
BIST_TICKERS: set[str] = {
    "THYAO", "ASELS", "GARAN", "AKBNK", "ISCTR", "YKBNK", "KCHOL", "SAHOL",
    "TUPRS", "BIMAS", "EREGL", "SISE", "FROTO", "TOASO", "TCELL", "TTKOM",
    "PGSUS", "SASA", "HEKTS", "ENKAI", "EKGYO", "PETKM", "ARCLK", "VESTL",
    "MGROS", "SOKM", "AEFES", "CCOLA", "ULKER", "DOAS", "OTKAR", "ALARK",
    "ASTOR", "KONTR", "EUPWR", "GESAN", "SMRTG", "MIATK", "REEDR", "AHGAZ",
    "ODAS", "ZOREN", "ENJSA", "AKSEN", "OYAKC", "CIMSA", "BRSAN", "KRDMD",
    "KOZAA", "IPEKE", "TRALT", "GUBRF", "TAVHL", "HALKB", "VAKBN", "TSKB",
    "DOHOL", "MAVI", "TKFEN", "LOGO", "ISMEN", "ANHYT", "TURSG", "AGHOL",
    "BIST", "BIST100", "XU100", "XU030",
}

# Turkish & English natural aliases
ALIASES: dict[str, ResolvedSymbol] = {
    # Gold & Precious Metals
    "GRAM": ResolvedSymbol("GRAM", "Gram Altın", "fx_gold", "GRAM", "TRY"),
    "ALTIN": ResolvedSymbol("GRAM", "Gram Altın", "fx_gold", "GRAM", "TRY"),
    "GAU": ResolvedSymbol("GRAM", "Gram Altın", "fx_gold", "GRAM", "TRY"),
    "GRAMALTIN": ResolvedSymbol("GRAM", "Gram Altın", "fx_gold", "GRAM", "TRY"),
    "CEYREK": ResolvedSymbol("CEYREK", "Çeyrek Altın", "fx_gold", "CEYREK", "TRY"),
    "ÇEYREK": ResolvedSymbol("CEYREK", "Çeyrek Altın", "fx_gold", "CEYREK", "TRY"),
    "ONS": ResolvedSymbol("XAUUSD", "Ons Altın", "fx_gold", "GC=F", "USD"),
    "XAU": ResolvedSymbol("XAUUSD", "Ons Altın", "fx_gold", "GC=F", "USD"),
    "XAUUSD": ResolvedSymbol("XAUUSD", "Ons Altın", "fx_gold", "GC=F", "USD"),
    "GOLD": ResolvedSymbol("XAUUSD", "Ons Altın", "fx_gold", "GC=F", "USD"),
    "GUMUS": ResolvedSymbol("XAGUSD", "Ons Gümüş", "fx_gold", "SI=F", "USD"),
    "GÜMÜŞ": ResolvedSymbol("XAGUSD", "Ons Gümüş", "fx_gold", "SI=F", "USD"),
    "SILVER": ResolvedSymbol("XAGUSD", "Ons Gümüş", "fx_gold", "SI=F", "USD"),
    "XAG": ResolvedSymbol("XAGUSD", "Ons Gümüş", "fx_gold", "SI=F", "USD"),
    # Commodities (Oil, Natural Gas, Copper)
    "BRENT": ResolvedSymbol("BRENT", "Brent Petrol", "fx_gold", "BZ=F", "USD"),
    "PETROL": ResolvedSymbol("BRENT", "Brent Petrol", "fx_gold", "BZ=F", "USD"),
    "OIL": ResolvedSymbol("WTI", "Ham Petrol (WTI)", "fx_gold", "CL=F", "USD"),
    "WTI": ResolvedSymbol("WTI", "Ham Petrol (WTI)", "fx_gold", "CL=F", "USD"),
    "DOGALGAZ": ResolvedSymbol("NATGAS", "Doğalgaz", "fx_gold", "NG=F", "USD"),
    "DOĞALGAZ": ResolvedSymbol("NATGAS", "Doğalgaz", "fx_gold", "NG=F", "USD"),
    "NATGAS": ResolvedSymbol("NATGAS", "Doğalgaz", "fx_gold", "NG=F", "USD"),
    "BAKIR": ResolvedSymbol("COPPER", "Bakır", "fx_gold", "HG=F", "USD"),
    "COPPER": ResolvedSymbol("COPPER", "Bakır", "fx_gold", "HG=F", "USD"),
    # FX
    "USD": ResolvedSymbol("USDTRY", "USD/TRY", "fx_gold", "USDTRY=X", "TRY"),
    "DOLAR": ResolvedSymbol("USDTRY", "USD/TRY", "fx_gold", "USDTRY=X", "TRY"),
    "USDTRY": ResolvedSymbol("USDTRY", "USD/TRY", "fx_gold", "USDTRY=X", "TRY"),
    "EUR": ResolvedSymbol("EURTRY", "EUR/TRY", "fx_gold", "EURTRY=X", "TRY"),
    "EURO": ResolvedSymbol("EURTRY", "EUR/TRY", "fx_gold", "EURTRY=X", "TRY"),
    "EURTRY": ResolvedSymbol("EURTRY", "EUR/TRY", "fx_gold", "EURTRY=X", "TRY"),
    "GBP": ResolvedSymbol("GBPTRY", "GBP/TRY", "fx_gold", "GBPTRY=X", "TRY"),
    "STERLIN": ResolvedSymbol("GBPTRY", "GBP/TRY", "fx_gold", "GBPTRY=X", "TRY"),
    "GBPTRY": ResolvedSymbol("GBPTRY", "GBP/TRY", "fx_gold", "GBPTRY=X", "TRY"),
    "EURUSD": ResolvedSymbol("EURUSD", "EUR/USD", "fx_gold", "EURUSD=X", "USD"),
    # Indices
    "BIST": ResolvedSymbol("XU100.IS", "BIST 100", "bist", "XU100.IS", "TRY"),
    "BIST100": ResolvedSymbol("XU100.IS", "BIST 100", "bist", "XU100.IS", "TRY"),
    "XU100": ResolvedSymbol("XU100.IS", "BIST 100", "bist", "XU100.IS", "TRY"),
    "XU030": ResolvedSymbol("XU030.IS", "BIST 30", "bist", "XU030.IS", "TRY"),
    "SP500": ResolvedSymbol("^GSPC", "S&P 500", "us", "^GSPC", "USD"),
    "SPX": ResolvedSymbol("^GSPC", "S&P 500", "us", "^GSPC", "USD"),
    "NASDAQ": ResolvedSymbol("^IXIC", "NASDAQ", "us", "^IXIC", "USD"),
    "NDX": ResolvedSymbol("^NDX", "NASDAQ 100", "us", "^NDX", "USD"),
    # Macro barometers
    "VIX": ResolvedSymbol("^VIX", "Korku Endeksi (VIX)", "us", "^VIX", "USD"),
    "DXY": ResolvedSymbol("DX-Y.NYB", "Dolar Endeksi (DXY)", "fx_gold", "DX-Y.NYB", "USD"),
    "US10Y": ResolvedSymbol("^TNX", "ABD 10Y Faiz", "us", "^TNX", "USD"),
    "FAIZ": ResolvedSymbol("^TNX", "ABD 10Y Faiz", "us", "^TNX", "USD"),
    # Friendly crypto aliases
    "BITCOIN": ResolvedSymbol("BTCUSDT", "BTC/USDT", "crypto", "BTCUSDT", "USD"),
    "ETHEREUM": ResolvedSymbol("ETHUSDT", "ETH/USDT", "crypto", "ETHUSDT", "USD"),
    "SOLANA": ResolvedSymbol("SOLUSDT", "SOL/USDT", "crypto", "SOLUSDT", "USD"),
}

# Popular unambiguous US stock / ETF tickers for group free-text recognition
POPULAR_US_TICKERS: set[str] = {
    "NVDA", "AAPL", "MSFT", "AMZN", "GOOG", "GOOGL", "META", "TSLA",
    "AMD", "INTC", "NFLX", "PLTR", "MSTR", "AVGO", "TSM", "SMCI",
    "ORCL", "UBER", "PYPL", "CRWD", "PANW", "NIO", "RIVN", "LCID",
    "GME", "AMC", "SPY", "QQQ", "IWM", "TLT", "GLD", "SLV", "SOXL",
    "TQQQ", "JPM", "WMT", "JNJ", "LLY", "UNH", "XOM", "CVX", "LMT",
    "RTX", "NKE", "MCD", "ADBE", "QCOM", "ASML", "HOOD", "SOFI",
    "RKLB", "ASTS", "IONQ", "OKLO",
}

# Known symbols that collide with everyday Turkish/English chat words.
# They still work in DMs, /price, @mentions, $cashtags, and "<sym> fiyat/kaç",
# but will not trigger on bare unaddressed group messages.
GROUP_AMBIGUOUS_SYMBOLS: set[str] = {
    "ADA", "APT", "ATOM", "COMP", "DASH", "DOT", "ETC", "FIL", "FLOW", "LINK",
    "LOGO", "MANA", "MAVI", "MINA", "NEAR", "NEO", "OM", "OP", "POL", "PUMP",
    "RENDER", "ROSE", "SAND", "SUSHI", "TON", "TRUMP", "UNI", "VIRTUAL",
}

# Known Yahoo symbol dot-to-dash fixes (e.g. BRK.B -> BRK-B)
YAHOO_SYMBOL_FIXES: dict[str, str] = {
    "BRK.B": "BRK-B",
    "BRK.A": "BRK-A",
    "BF.B": "BF-B",
    "BF.A": "BF-A",
}


def _normalize_alias_key(raw: str) -> str:
    return raw.strip().replace("İ", "I").replace("ı", "I").upper().replace("$", "").replace("/", "")


def resolve_symbol(raw: str) -> ResolvedSymbol | None:
    """Resolve user input into a canonical symbol + market + provider symbol."""
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped:
        return None

    # 1. Exact alias match (supports Turkish aliases like ALTIN, ÇEYREK, GÜMÜŞ, DOĞALGAZ, FAİZ)
    alias_key = _normalize_alias_key(stripped)
    if alias_key in ALIASES:
        return ALIASES[alias_key]

    # All real exchange/provider tickers beyond explicit Turkish aliases are pure ASCII.
    # Check before .upper() because Python uppercases Turkish dotless 'ı' into ASCII 'I'.
    if not stripped.isascii():
        return None

    cleaned = stripped.upper().replace("$", "").replace("/", "")
    if not cleaned:
        return None

    # 2. Explicit Yahoo FX or Index
    if cleaned.endswith("=X") or cleaned.endswith("=F"):
        currency = "TRY" if "TRY" in cleaned else "USD"
        return ResolvedSymbol(cleaned, cleaned.replace("=X", ""), "fx_gold", cleaned, currency)
    if cleaned.startswith("^"):
        return ResolvedSymbol(cleaned, cleaned, "us", cleaned, "USD")

    # 3. Explicit BIST suffix (.IS)
    if cleaned.endswith(".IS") and len(cleaned) > 3:
        base = cleaned[:-3]
        return ResolvedSymbol(cleaned, base, "bist", cleaned, "TRY")

    # 4. Explicit Crypto USDT pair
    if cleaned.endswith("USDT") and len(cleaned) > 4:
        base = cleaned[:-4]
        return ResolvedSymbol(cleaned, f"{base}/USDT", "crypto", cleaned, "USD")

    # 5. Known Crypto ticker
    if cleaned in CRYPTO_TICKERS:
        pair = f"{cleaned}USDT"
        return ResolvedSymbol(pair, f"{cleaned}/USDT", "crypto", pair, "USD")

    # 6. Known BIST ticker
    if cleaned in BIST_TICKERS:
        sym = f"{cleaned}.IS"
        return ResolvedSymbol(sym, cleaned, "bist", sym, "TRY")

    # 7. Yahoo dot-to-dash US ticker fix (e.g., BRK.B -> BRK-B)
    if cleaned in YAHOO_SYMBOL_FIXES:
        fixed = YAHOO_SYMBOL_FIXES[cleaned]
        return ResolvedSymbol(fixed, fixed, "us", fixed, "USD")

    # 8. Default: treat 1-10 ASCII alphanumeric (containing at least one letter,
    # excluding money/magnitude strings like "$50k", "$1.5m", "500tl") as US stock ticker
    if (
        1 <= len(cleaned) <= 10
        and any(ch.isalpha() for ch in cleaned)
        and all(ch.isalnum() or ch in "-." for ch in cleaned)
        and not _AMOUNT_SUFFIX_RE.match(cleaned)
    ):
        return ResolvedSymbol(cleaned, cleaned, "us", cleaned, "USD")

    return None


def has_explicit_symbol_syntax(raw: str) -> bool:
    """True for unambiguous ticker syntax like $NVDA, THYAO.IS, BTCUSDT, USDTRY=X, GC=F, ^GSPC."""
    stripped = raw.strip()
    if not stripped or resolve_symbol(stripped) is None:
        return False
    if stripped.startswith("$"):
        body = stripped[1:]
        return bool(body) and body[0].isalpha()
    if stripped.startswith("^"):
        return True
    if not stripped.isascii():
        return False
    up = stripped.upper()
    if up.endswith((".IS", "=X", "=F")):
        return True
    if up.endswith("USDT") and len(up) > 4:
        return True
    return False


def is_known_symbol(raw: str, *, allow_ambiguous: bool = True) -> bool:
    """True if raw matches an explicit ticker format or a curated symbol/alias."""
    stripped = raw.strip()
    if not stripped:
        return False
    if has_explicit_symbol_syntax(stripped):
        return True

    alias_key = _normalize_alias_key(stripped)
    if alias_key in ALIASES:
        return allow_ambiguous or (alias_key not in GROUP_AMBIGUOUS_SYMBOLS)

    if not stripped.isascii():
        return False

    cleaned = stripped.upper().replace("$", "").replace("/", "")
    known = (
        cleaned in CRYPTO_TICKERS
        or cleaned in BIST_TICKERS
        or cleaned in YAHOO_SYMBOL_FIXES
        or cleaned in POPULAR_US_TICKERS
    )
    if not known:
        return False
    if not allow_ambiguous and cleaned in GROUP_AMBIGUOUS_SYMBOLS:
        return False
    return True
