from __future__ import annotations

import re
from dataclasses import dataclass

from bot.symbols import is_known_symbol, resolve_symbol


@dataclass(frozen=True)
class QuoteIntent:
    raw_symbols: list[str]


@dataclass(frozen=True)
class AlertIntent:
    raw_symbol: str
    condition: str  # "above", "below", "pct_up", "pct_down", "pct_any", "auto"
    target_value: float
    note: str = ""


@dataclass(frozen=True)
class GreetingIntent:
    pass


ParsedIntent = QuoteIntent | AlertIntent | GreetingIntent | None

GREETING_WORDS = {
    "selam", "slm", "merhaba", "mrb", "sa", "hi", "hello", "hey", "naber",
    "günaydın", "gunaydin", "yardım", "yardim", "help", "komutlar", "menü", "menu",
}

CHAT_STOP_WORDS = {
    "tamam", "ok", "okay", "eyvallah", "eyw", "teşekkür", "tesekkur", "teşekkürler",
    "tesekkurler", "sağol", "sagol", "evet", "hayır", "hayir", "yok", "olur",
    "süper", "super", "harika", "güzel", "guzel", "anladım", "anladim", "peki",
    "hmm", "hmmm", "iyi", "kötü", "kotu", "thanks", "thx", "lol", "haha",
}

QUERY_TRIGGER_WORDS = {
    "fiyat", "fiyatı", "fiyati", "kaç", "kac", "nedir", "kadar",
    "price", "analiz", "teknik",
}

QUERY_NOISE_WORDS = QUERY_TRIGGER_WORDS | {
    "tl", "usd", "ne", "durum", "durumu", "bugün", "bugun",
    "şu", "su", "an", "şuan", "suan", "şimdi", "simdi", "acaba", "mi", "mı",
}

ALERT_TRIGGER_WORDS = {
    "alarm", "uyar", "haber", "olursa", "olunca", "oynarsa", "hedef",
}

ALERT_STOP_WORDS = {
    "üstü", "ustu", "üstüne", "ustune", "yukarı", "yukari", "yüksel", "yuksel",
    "yükselirse", "yukselirse", "artar", "artarsa", "çık", "cik", "çıkarsa", "cikarsa",
    "geç", "gec", "geçerse", "gecerse", "above", "over", "up",
    "altı", "alti", "altına", "altina", "aşağı", "asagi", "düş", "dus", "düşerse", "duserse",
    "iner", "inerse", "azalı", "azali", "below", "under", "down",
    "haber", "ver", "uyar", "alarm", "kur", "olursa", "olunca", "yüzde", "yuzde", "oynarsa",
    "hedef",
}

UP_EXACT = {"üstü", "ustu", "üstüne", "ustune", "yukarı", "yukari", "above", "over", "up", ">", "+"}
UP_PREFIXES = ("yüksel", "yuksel", "artar", "çık", "cik", "geç", "gec")

DOWN_EXACT = {"altı", "alti", "altına", "altina", "aşağı", "asagi", "below", "under", "down", "<", "-"}
DOWN_PREFIXES = ("düş", "dus", "iner", "azalı", "azali")

PRE_NUM_WORDS = (
    UP_EXACT
    | DOWN_EXACT
    | {"%", "yüzde", "yuzde", "alarm", "fiyat", "fiyatı", "fiyati", "hedef"}
)

_STANDALONE_NUM_RE = re.compile(
    r"^(?P<op>[<>])?(?P<sign>[+-])?(?P<pre>[$₺%])?(?P<num>\d+(?:[.,]\d+)*)(?P<post>[%$₺])?$"
)


def _parse_number(token: str) -> tuple[float | None, bool, str | None]:
    s = token.strip()
    is_pct = "%" in s
    sign: str | None = None
    if s.startswith("+"):
        sign = "+"
    elif s.startswith("-"):
        sign = "-"
    cleaned = s.replace("%", "").replace("+", "").replace("-", "").replace("$", "").replace("₺", "").strip()
    if "." in cleaned and "," in cleaned:
        if cleaned.rfind(",") > cleaned.rfind("."):
            cleaned = cleaned.replace(".", "").replace(",", ".")
        else:
            cleaned = cleaned.replace(",", "")
    elif cleaned.count(".") > 1:
        cleaned = cleaned.replace(".", "")
    elif cleaned.count(",") > 1:
        cleaned = cleaned.replace(",", "")
    elif "," in cleaned:
        cleaned = cleaned.replace(",", ".")
    elif cleaned.count(".") == 1:
        left, right = cleaned.split(".")
        if len(right) == 3 and len(left) >= 1 and left != "0":
            cleaned = left + right
    try:
        val = float(cleaned)
        return (val if val > 0 else None), is_pct, sign
    except ValueError:
        return None, is_pct, sign


def _looks_like_symbol(tok: str) -> bool:
    low = tok.lower()
    if low in GREETING_WORDS or low in CHAT_STOP_WORDS or low in QUERY_NOISE_WORDS:
        return False
    if is_known_symbol(tok, allow_ambiguous=True):
        return True
    if not tok.isascii():
        return False
    cleaned = tok.replace("$", "").replace("/", "")
    return (
        2 <= len(cleaned) <= 10
        and any(ch.isalpha() for ch in cleaned)
        and all(ch.isalnum() or ch in ".-^=$/" for ch in tok)
        and resolve_symbol(tok) is not None
    )


def _is_up_token(tok: str) -> bool:
    low = tok.lower().strip(".,!?")
    return low in UP_EXACT or low.startswith(UP_PREFIXES)


def _is_down_token(tok: str) -> bool:
    low = tok.lower().strip(".,!?")
    return low in DOWN_EXACT or low.startswith(DOWN_PREFIXES)


def _parse_alert_tokens(
    symbol_tok: str, rest_tokens: list[str], *, explicit_alert: bool = False
) -> AlertIntent | None:
    """Parse an alert only when the number is a standalone token with clear alert structure."""
    num_idx: int | None = None
    num_match: re.Match[str] | None = None

    for idx, tok in enumerate(rest_tokens):
        candidate = tok.rstrip("?!")
        m = _STANDALONE_NUM_RE.match(candidate)
        if m:
            num_idx = idx
            num_match = m
            break
        # Tokens before the target number must be alert/direction/pct modifiers, not prose
        low = tok.lower().strip(".,!?")
        if low not in PRE_NUM_WORDS and not _is_up_token(low) and not _is_down_token(low):
            return None

    if num_idx is None or num_match is None:
        return None

    op = num_match.group("op")
    sign = num_match.group("sign")
    is_pct = (num_match.group("pre") == "%") or (num_match.group("post") == "%")
    val, _, _ = _parse_number(num_match.group("num"))
    if val is None:
        return None

    # Handle separated sign/operator/pct immediately before the number (e.g. "+ 4%", "% 5", "> 95000")
    if num_idx > 0:
        prev = rest_tokens[num_idx - 1]
        if prev in ("+", "-") and sign is None:
            sign = prev
        elif prev in (">", "<") and op is None:
            op = prev
        elif prev == "%":
            is_pct = True

    other_tokens = rest_tokens[:num_idx] + rest_tokens[num_idx + 1 :]
    other_clean = [w.lower().strip(".,!?") for w in other_tokens]

    has_up = (op == ">") or (sign == "+") or any(_is_up_token(w) for w in other_tokens)
    has_down = (op == "<") or (sign == "-") or any(_is_down_token(w) for w in other_tokens)
    has_alert_kw = any(w.strip("<>+-") in ALERT_TRIGGER_WORDS for w in other_clean)
    if any(w in ("yüzde", "yuzde", "%") for w in other_clean):
        is_pct = True

    if is_pct:
        cond = "pct_up" if (has_up and not has_down) else ("pct_down" if (has_down and not has_up) else "pct_any")
    else:
        cond = "above" if (has_up and not has_down) else ("below" if (has_down and not has_up) else "auto")

    note_words = [
        w for w in other_tokens
        if w.lower().strip(".,!?<>+-%") not in ALERT_STOP_WORDS and w not in (">", "<", "+", "-", "%")
    ]

    # Guard against casual sentences containing a number (e.g. "dolar 36 olmuş ya", "ben 500 lira verdim"):
    # extra non-keyword words are only treated as a strategy note when an explicit direction or alert keyword is present.
    if note_words and not (has_up or has_down or has_alert_kw or explicit_alert):
        return None

    note = " ".join(note_words).strip()
    return AlertIntent(raw_symbol=symbol_tok, condition=cond, target_value=val, note=note)


def parse_user_text(
    text: str,
    *,
    strict_group: bool = False,
    explicit_alert: bool = False,
) -> ParsedIntent:
    """Parse free-text Turkish/English single/multi quotes and alert commands with optional notes.

    When strict_group=True (unaddressed messages in Telegram groups):
    - Never triggers greetings or creates alerts from casual conversation.
    - Only matches unambiguous known symbols, explicit cashtags/suffixes, or explicit price questions.
    """
    raw = text.strip()
    if not raw or raw.startswith("/") or "\n" in raw or len(raw) > 120:
        return None
    low_raw = raw.lower()
    if "http://" in low_raw or "https://" in low_raw:
        return None

    # Normalize multi-word Turkish aliases at start (on word boundary)
    for phrase, replacement in (
        ("gram altın", "GRAM"),
        ("gram altin", "GRAM"),
        ("çeyrek altın", "CEYREK"),
        ("ceyrek altin", "CEYREK"),
        ("ons altın", "ONS"),
        ("ons altin", "ONS"),
        ("bist 100", "BIST100"),
        ("bist 30", "XU030"),
    ):
        if low_raw.startswith(phrase) and (
            len(raw) == len(phrase) or raw[len(phrase)].isspace() or raw[len(phrase)] in "?,!,"
        ):
            raw = replacement + raw[len(phrase) :]
            break

    tokens = raw.split()
    if not tokens:
        return None

    # Single token
    if len(tokens) == 1:
        tok = tokens[0]
        clean_tok = tok[:-1] if tok.endswith("?") and len(tok) > 1 else tok
        low = clean_tok.lower()
        if low in GREETING_WORDS:
            return None if strict_group else GreetingIntent()
        if low in CHAT_STOP_WORDS:
            return None
        if strict_group:
            return QuoteIntent(raw_symbols=[clean_tok]) if is_known_symbol(clean_tok, allow_ambiguous=False) else None
        if _looks_like_symbol(clean_tok):
            return QuoteIntent(raw_symbols=[clean_tok])
        return None

    symbol_tok = tokens[0]
    sym_low = symbol_tok.lower()
    if sym_low in CHAT_STOP_WORDS:
        return None
    if sym_low in GREETING_WORDS:
        return None if strict_group else GreetingIntent()

    # Natural question (e.g. "dolar kaç tl", "gram ne kadar", "btc fiyat")
    rest_words = [w.lower().strip("?.,!") for w in tokens[1:]]
    non_empty_rest = [w for w in rest_words if w]
    if (
        non_empty_rest
        and len(tokens) <= 4
        and any(w in QUERY_TRIGGER_WORDS for w in non_empty_rest)
        and all(w in QUERY_NOISE_WORDS for w in non_empty_rest)
    ):
        sym_ok = is_known_symbol(symbol_tok, allow_ambiguous=True) if strict_group else _looks_like_symbol(symbol_tok)
        if sym_ok:
            return QuoteIntent(raw_symbols=[symbol_tok])

    # AlertIntent (only in DM, explicit @mention, or /alarm — never on unaddressed group chat)
    if not strict_group and _looks_like_symbol(symbol_tok):
        alert_intent = _parse_alert_tokens(symbol_tok, tokens[1:], explicit_alert=explicit_alert)
        if alert_intent is not None:
            return alert_intent

    # Multi-symbol query (e.g. "btc eth sol" or "thyao, asels, garan", up to 8 symbols)
    if not any(ch in raw for ch in ";:!"):
        cleaned_raw = raw[:-1].strip() if raw.endswith("?") else raw
        comma_tokens = [t.strip() for t in re.split(r"[\s,]+", cleaned_raw) if t.strip()]
        if 2 <= len(comma_tokens) <= 8:
            if strict_group:
                known_any = sum(1 for t in comma_tokens if is_known_symbol(t, allow_ambiguous=True))
                known_unambig = sum(1 for t in comma_tokens if is_known_symbol(t, allow_ambiguous=False))
                if all(_looks_like_symbol(t) for t in comma_tokens) and known_unambig >= 1:
                    if (
                        known_any == len(comma_tokens)
                        or "," in cleaned_raw
                        or (known_unambig >= 3 and (known_any / len(comma_tokens)) >= 0.6)
                    ):
                        return QuoteIntent(raw_symbols=comma_tokens)
            else:
                if (
                    all(_looks_like_symbol(t) for t in comma_tokens)
                    and ("," in cleaned_raw or any(is_known_symbol(t, allow_ambiguous=True) for t in comma_tokens))
                ):
                    return QuoteIntent(raw_symbols=comma_tokens)

    return None
