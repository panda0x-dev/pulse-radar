from __future__ import annotations

import asyncio
import html
import re
from typing import Any, Awaitable, Callable

from aiogram import BaseMiddleware, F, Router
from aiogram.filters import Command
from aiogram.types import CallbackQuery, Message, TelegramObject

from bot.db import Database
from bot.engine.briefing import build_briefing_text
from bot.engine.nlp import AlertIntent, GreetingIntent, QuoteIntent, parse_user_text
from bot.engine.radar import MarketRadar
from bot.i18n import t
from bot.providers.price_service import PriceService
from bot.symbols import resolve_symbol
from bot.telegram_ui.formatters import (
    fmt_pct_short,
    fmt_price,
    format_alert_condition,
    format_multi_quotes,
    format_quote,
    format_radar_report,
    format_settings,
    localize_display,
)
from bot.telegram_ui.keyboards import (
    ALL_ALERTS_BTNS,
    ALL_BRIEF_BTNS,
    ALL_RADAR_BTNS,
    ALL_SETTINGS_BTNS,
    main_reply_keyboard,
    settings_keyboard,
)


class OwnerOnlyMiddleware(BaseMiddleware):
    def __init__(
        self,
        allowed_chat_ids: set[int],
        db: Database | None = None,
        authorized_group_ids: set[int] | None = None,
    ) -> None:
        self.allowed_chat_ids = allowed_chat_ids
        self.db = db
        self.authorized_group_ids: set[int] = set(authorized_group_ids or set())

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        if not self.allowed_chat_ids:
            return await handler(event, data)
        chat_id: int | None = None
        user_id: int | None = None
        if isinstance(event, Message):
            chat_id = event.chat.id if event.chat else None
            user_id = event.from_user.id if event.from_user else None
        elif isinstance(event, CallbackQuery):
            chat_id = event.message.chat.id if (event.message and event.message.chat) else None
            user_id = event.from_user.id if event.from_user else None

        is_owner = user_id in self.allowed_chat_ids
        is_allowed_chat = (chat_id in self.allowed_chat_ids) or (chat_id in self.authorized_group_ids)

        if is_owner and chat_id is not None and chat_id < 0 and chat_id not in self.authorized_group_ids:
            self.authorized_group_ids.add(chat_id)
            if self.db is not None:
                await self.db.get_settings(chat_id)

        if not is_allowed_chat and not is_owner:
            return None
        return await handler(event, data)


def extract_group_mention(text: str, bot_username: str) -> tuple[str, bool]:
    """Strip an explicit @bot_username mention from a group message if present."""
    if not bot_username:
        return text.strip(), False
    pattern = re.compile(rf"(?i)(?:^|\s)@{re.escape(bot_username)}(?:[\s,:;]+|$)")
    if not pattern.search(text):
        return text.strip(), False
    cleaned = pattern.sub(" ", text).strip()
    return cleaned, True


def build_router(
    db: Database,
    prices: PriceService,
    radar: MarketRadar,
    allowed_chat_ids: set[int],
    tz_name: str = "UTC",
    enable_bist: bool = True,
    bot_username: str = "",
    authorized_group_ids: set[int] | None = None,
) -> Router:
    router = Router()
    mw = OwnerOnlyMiddleware(allowed_chat_ids, db=db, authorized_group_ids=authorized_group_ids)
    router.message.middleware(mw)
    router.callback_query.middleware(mw)

    async def _send_single_quote(
        message: Message,
        raw_symbol: str,
        with_tech: bool = False,
        silent_not_found: bool = False,
    ) -> None:
        s = await db.get_settings(message.chat.id)
        lang = s.language
        quote = await prices.get_quote(raw_symbol)
        if not quote:
            if not silent_not_found:
                await message.answer(t(lang, "not_found_single", sym=html.escape(raw_symbol)))
            return
        tech = await prices.get_technicals(quote.symbol, s.sensitivity) if with_tech else None
        await message.answer(format_quote(quote, tech, lang=lang))

    async def _send_multi_quotes(
        message: Message,
        raw_symbols: list[str],
        silent_not_found: bool = False,
    ) -> None:
        s = await db.get_settings(message.chat.id)
        lang = s.language
        results = await asyncio.gather(*(prices.get_quote(sym) for sym in raw_symbols))
        found = [q for q in results if q is not None]
        missing = [sym for sym, q in zip(raw_symbols, results) if q is None]
        if not found:
            if not silent_not_found:
                await message.answer(t(lang, "not_found_any"))
            return
        if len(found) == 1 and not missing:
            await _send_single_quote(message, found[0].symbol, with_tech=False)
            return
        await message.answer(format_multi_quotes(found, missing, lang=lang))

    async def _create_alert_from_intent(
        message: Message,
        intent: AlertIntent,
        silent_not_found: bool = False,
    ) -> None:
        s = await db.get_settings(message.chat.id)
        lang = s.language
        quote = await prices.get_quote(intent.raw_symbol)
        if not quote:
            if not silent_not_found:
                await message.answer(t(lang, "not_found_single", sym=html.escape(intent.raw_symbol)))
            return
        cond = intent.condition
        if cond == "auto":
            cond = "above" if intent.target_value >= quote.price else "below"
        alert = await db.create_alert(
            chat_id=message.chat.id,
            symbol=quote.symbol,
            market=quote.market,
            condition=cond,
            target_value=intent.target_value,
            base_price=quote.price,
            note=intent.note,
            cooldown_minutes=s.cooldown_minutes,
        )
        note_str = t(lang, "alert_note_line", note=html.escape(alert.note)) if alert.note else ""
        await message.answer(
            t(
                lang,
                "alert_created",
                id=alert.id,
                display=localize_display(quote, lang),
                price=fmt_price(quote.price, quote.currency),
                cond=format_alert_condition(alert, quote.currency),
                note=note_str,
            )
        )

    @router.message(Command("start", "help"))
    async def cmd_start(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        kb = main_reply_keyboard(s.language) if message.chat.type == "private" else None
        await message.answer(t(s.language, "help_text"), reply_markup=kb)

    @router.message(Command("lang", "dil"))
    async def cmd_lang(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        new_lang = "en" if s.language == "tr" else "tr"
        await db.update_settings(message.chat.id, language=new_lang)
        kb = main_reply_keyboard(new_lang) if message.chat.type == "private" else None
        await message.answer(t(new_lang, "lang_switched"), reply_markup=kb)

    @router.message(Command("fiyat", "p", "price"))
    async def cmd_price(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await message.answer("Example: <code>/price btc eth sol</code>")
            return
        syms = [s.strip() for s in re.split(r"[\s,]+", parts[1].strip()) if s.strip()]
        if len(syms) == 1:
            await _send_single_quote(message, syms[0], with_tech=True)
        else:
            await _send_multi_quotes(message, syms[:8])

    @router.message(Command("anomali", "radar"))
    async def cmd_anomaly_radar(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        lang = s.language
        inc_bist = enable_bist and (lang == "tr")
        cached = radar.get_cached_report(max_age_seconds=90, include_bist=inc_bist)
        if cached is not None:
            await message.answer(
                format_radar_report(cached, "all", lang=lang, tz_name=tz_name, include_bist=inc_bist, is_push=False)
            )
            return
        wait_msg = await message.answer(t(lang, "radar_scanning"))
        report = await radar.scan(include_bist=inc_bist, for_alert=False)
        await wait_msg.edit_text(
            format_radar_report(report, "all", lang=lang, tz_name=tz_name, include_bist=inc_bist, is_push=False)
        )

    @router.message(Command("alarm", "a"))
    async def cmd_alarm(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await message.answer("Example: <code>btc above 95000 take profit</code>")
            return
        intent = parse_user_text(parts[1], explicit_alert=True)
        if not isinstance(intent, AlertIntent):
            await message.answer("Example: <code>btc above 95000</code>")
            return
        await _create_alert_from_intent(message, intent)

    @router.message(Command("alarmlar", "alerts"))
    async def cmd_alerts(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        lang = s.language
        alerts = await db.list_alerts(message.chat.id, active_only=True)
        if not alerts:
            await message.answer(t(lang, "alerts_empty"))
            return
        lines = [t(lang, "alerts_title", count=len(alerts)), ""]
        for a in alerts:
            curr = "TRY" if a.market == "bist" or a.symbol in ("GRAM", "CEYREK", "USDTRY", "EURTRY", "GBPTRY") else "USD"
            clean_sym = a.symbol.replace("USDT", "").replace(".IS", "")
            note = f" · <i>{html.escape(a.note)}</i>" if a.note else ""
            lines.append(f"<b>#{a.id} {clean_sym}</b>  {format_alert_condition(a, curr)}{note}")
        lines.append("\n<i>" + t(lang, "alerts_del_hint") + "</i>")
        await message.answer("\n".join(lines))

    @router.message(Command("sil", "del"))
    async def cmd_delete_alert(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        parts = (message.text or "").split()
        if len(parts) < 2 or not parts[1].isdigit():
            await message.answer("Usage: <code>/del 3</code>")
            return
        ok = await db.delete_alert(message.chat.id, int(parts[1]))
        await message.answer(t(s.language, "alert_deleted") if ok else "Not found.")

    @router.message(Command("izle", "watch"))
    async def cmd_watch(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2:
            await message.answer("Usage: <code>/watch btc eth nvda</code>")
            return
        s = await db.get_settings(message.chat.id)
        syms = [x.strip() for x in re.split(r"[\s,]+", parts[1].strip()) if x.strip()][:8]
        added: list[str] = []
        for sym in syms:
            q = await prices.get_quote(sym)
            if q and await db.add_watchlist(message.chat.id, q.symbol, q.market):
                added.append(localize_display(q, s.language))
        await message.answer(", ".join(added) if added else "Already watching / not found.")

    @router.message(Command("cikar", "unwatch"))
    async def cmd_unwatch(message: Message) -> None:
        parts = (message.text or "").split(maxsplit=1)
        if len(parts) < 2:
            return
        raw = parts[1].strip()
        q = await prices.get_quote(raw)
        if q:
            sym = q.symbol
        else:
            res = resolve_symbol(raw)
            sym = res.canonical if res else raw.upper()
        ok = await db.remove_watchlist(message.chat.id, sym)
        await message.answer(f"Removed {html.escape(sym)}." if ok else "Not found.")

    @router.message(Command("liste", "watchlist"))
    async def cmd_watchlist(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        items = await db.get_watchlist(message.chat.id)
        if not items:
            await message.answer("Watchlist is empty.")
            return
        quotes = await asyncio.gather(*(prices.get_quote(w.symbol) for w in items))
        lines = [t(s.language, "cockpit_watchlist"), ""]
        for w, q in zip(items, quotes):
            if q:
                lines.append(f"<b>{localize_display(q, s.language)}</b>  {fmt_price(q.price, q.currency)}  {fmt_pct_short(q.change_pct)}")
        await message.answer("\n".join(lines))

    @router.message(Command("ozet", "brief", "pulse"))
    async def cmd_briefing(message: Message) -> None:
        text = await build_briefing_text(db, prices, message.chat.id, tz_name=tz_name, radar=radar)
        if text:
            await message.answer(text)

    @router.message(Command("ayarlar", "settings"))
    async def cmd_settings(message: Message) -> None:
        s = await db.get_settings(message.chat.id)
        await message.answer(format_settings(s), reply_markup=settings_keyboard(s))

    @router.callback_query(F.data.startswith("set:"))
    async def cb_settings(cb: CallbackQuery) -> None:
        if not cb.message:
            return
        parts = (cb.data or "").split(":")
        if len(parts) < 3:
            await cb.answer()
            return
        chat_id = cb.message.chat.id
        s = await db.get_settings(chat_id)
        switched_lang = False
        if parts[1] == "sens" and parts[2] in ("scalper", "trader", "investor"):
            s = await db.update_settings(chat_id, sensitivity=parts[2])
        elif parts[1] == "toggle":
            if parts[2] == "radar":
                s = await db.update_settings(chat_id, market_radar_enabled=not s.market_radar_enabled)
            elif parts[2] == "briefing":
                s = await db.update_settings(chat_id, briefing_enabled=not s.briefing_enabled)
            elif parts[2] == "quiet":
                new_q = "" if s.quiet_hours else "00:00-08:00"
                s = await db.update_settings(chat_id, quiet_hours=new_q)
            elif parts[2] == "lang":
                new_lang = "en" if s.language == "tr" else "tr"
                s = await db.update_settings(chat_id, language=new_lang)
                switched_lang = True
        else:
            await cb.answer()
            return
        await cb.message.edit_text(format_settings(s), reply_markup=settings_keyboard(s))
        if switched_lang:
            await cb.answer(t(s.language, "lang_switched"))
            kb = main_reply_keyboard(s.language) if cb.message.chat.type == "private" else None
            await cb.message.answer(t(s.language, "lang_switched"), reply_markup=kb)
        else:
            await cb.answer(t(s.language, "saved"))

    # --- Minimal Bottom Menu Handlers (private chats only) ---
    @router.message(F.chat.type == "private", F.text.in_(ALL_RADAR_BTNS))
    async def btn_radar(message: Message) -> None:
        await cmd_anomaly_radar(message)

    @router.message(F.chat.type == "private", F.text.in_(ALL_BRIEF_BTNS))
    async def btn_brief(message: Message) -> None:
        await cmd_briefing(message)

    @router.message(F.chat.type == "private", F.text.in_(ALL_ALERTS_BTNS))
    async def btn_alerts(message: Message) -> None:
        await cmd_alerts(message)

    @router.message(F.chat.type == "private", F.text.in_(ALL_SETTINGS_BTNS))
    async def btn_settings(message: Message) -> None:
        await cmd_settings(message)

    # --- Free-text Smart Handler ---
    @router.message(F.text)
    async def on_free_text(message: Message) -> None:
        text = (message.text or "").strip()
        if not text:
            return

        is_group = message.chat.type != "private"
        mentioned = False
        if is_group:
            text, mentioned = extract_group_mention(text, bot_username)
            if mentioned and not text:
                s = await db.get_settings(message.chat.id)
                await message.answer(t(s.language, "help_text"))
                return

        strict_group = is_group and not mentioned
        silent_not_found = is_group and not mentioned

        intent = parse_user_text(text, strict_group=strict_group)
        if isinstance(intent, GreetingIntent):
            s = await db.get_settings(message.chat.id)
            kb = main_reply_keyboard(s.language) if not is_group else None
            await message.answer(t(s.language, "help_text"), reply_markup=kb)
        elif isinstance(intent, QuoteIntent):
            if len(intent.raw_symbols) == 1:
                await _send_single_quote(
                    message,
                    intent.raw_symbols[0],
                    with_tech=False,
                    silent_not_found=silent_not_found,
                )
            else:
                await _send_multi_quotes(
                    message,
                    intent.raw_symbols,
                    silent_not_found=silent_not_found,
                )
        elif isinstance(intent, AlertIntent):
            await _create_alert_from_intent(message, intent, silent_not_found=silent_not_found)

    return router
