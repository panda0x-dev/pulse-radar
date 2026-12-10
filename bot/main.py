from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from aiohttp import web
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.types import BotCommand

from bot.config import Settings
from bot.db import Database
from bot.engine.alerts import AlertEngine, ScanResult, is_quiet_hours
from bot.engine.briefing import build_briefing_text
from bot.engine.radar import MarketRadar, SENSITIVITY_PUSH_FLOOR
from bot.providers.price_service import PriceService
from bot.telegram_ui.formatters import (
    filter_radar_items,
    format_anomaly_single,
    format_anomaly_wave,
    format_radar_report,
    format_triggered_alert,
)
from bot.telegram_ui.handlers import build_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
logger = logging.getLogger("pulse-radar")

BOT_COMMANDS = [
    BotCommand(command="radar", description="Market Movers / Piyasa Hareketleri"),
    BotCommand(command="pulse", description="Market Pulse / Piyasa Özeti"),
    BotCommand(command="price", description="Single or Multi-Ticker Quote"),
    BotCommand(command="alerts", description="Active Alerts"),
    BotCommand(command="settings", description="Settings / Ayarlar"),
    BotCommand(command="lang", description="Switch EN / TR"),
]

# Calm pacing: never ping user with autonomous radar more than once every 30 minutes (unless market-wide shock)
GLOBAL_PUSH_PACING_SECONDS = 1800


async def _start_health_server(port: int) -> web.AppRunner:
    app = web.Application()

    async def health(_request: web.Request) -> web.Response:
        return web.json_response({"status": "ok", "service": "pulse-radar"})

    app.router.add_get("/health", health)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    logger.info("Health server listening on :%d", port)
    return runner


async def _dispatch_scan_result(bot: Bot, db: Database, result: ScanResult) -> None:
    for ev in result.triggered_alerts:
        try:
            s = await db.get_settings(ev.alert.chat_id)
            await bot.send_message(ev.alert.chat_id, format_triggered_alert(ev, lang=s.language))
        except Exception as exc:
            logger.error("Failed sending alert #%d: %s", ev.alert.id, exc)

    grouped: dict[tuple[int, str], list] = defaultdict(list)
    for anom in result.anomalies:
        grouped[(anom.item.chat_id, anom.direction)].append(anom)

    for (chat_id, direction), events in grouped.items():
        try:
            s = await db.get_settings(chat_id)
            if len(events) >= 3:
                await bot.send_message(chat_id, format_anomaly_wave(events, direction, lang=s.language))
            else:
                for ev in events:
                    await bot.send_message(chat_id, format_anomaly_single(ev, lang=s.language))
        except Exception as exc:
            logger.error("Failed sending anomaly to %d: %s", chat_id, exc)

    for dead in result.dead_symbols:
        try:
            s = await db.get_settings(dead.chat_id)
            msg = (
                f"{dead.symbol} için veri alınamadı; otomatik duraklatıldı."
                if s.language == "tr"
                else f"Could not fetch data for {dead.symbol}; auto-paused."
            )
            await bot.send_message(dead.chat_id, msg)
        except Exception as exc:
            logger.error("Failed sending dead-symbol notice: %s", exc)


async def _scanner_loop(
    bot: Bot,
    db: Database,
    engine: AlertEngine,
    markets: set[str],
    interval_seconds: int,
    label: str,
) -> None:
    logger.info("Starting %s scanner (every %ds)", label, interval_seconds)
    await asyncio.sleep(5)
    while True:
        try:
            res = await engine.scan_markets(markets)
            await _dispatch_scan_result(bot, db, res)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Error in %s scanner: %s", label, exc)
        await asyncio.sleep(interval_seconds)


async def _process_radar_cycle(
    bot: Bot,
    db: Database,
    radar: MarketRadar,
    tz_name: str,
    enable_bist: bool,
    last_push_by_chat: dict[int, float],
) -> None:
    chat_ids = await db.list_all_chat_ids()
    eligible = []
    for cid in chat_ids:
        s = await db.get_settings(cid)
        if s.market_radar_enabled and not is_quiet_hours(s.quiet_hours, tz_name=tz_name):
            eligible.append(s)
    if not eligible:
        return

    any_tr = any(s.language == "tr" for s in eligible)
    report = await radar.scan(include_bist=enable_bist and any_tr, for_alert=True, check_dedup=False)
    if report.regime_shock_key is None and not report.items:
        return

    sent_any_symbols: set[str] = set()
    sent_shock = False
    now_mono = time.monotonic()
    for s in eligible:
        has_shock = (
            report.regime_shock_key is not None
            and await radar.should_alert_item(
                "REGIME_SHOCK", 0.0, 0, cooldown_override=14400, chat_id=s.chat_id
            )
        )
        # Respect calm pacing unless there is a true market-wide shock
        last_p = last_push_by_chat.get(s.chat_id, 0.0)
        if not has_shock and (now_mono - last_p) < GLOBAL_PUSH_PACING_SECONDS:
            continue
        min_intensity = SENSITIVITY_PUSH_FLOOR.get(s.sensitivity, 70.0)
        inc_bist = enable_bist and (s.language == "tr")
        strong_items = []
        for it in report.items:
            if it.intensity < min_intensity:
                continue
            if await radar.should_alert_item(
                it.quote.symbol, it.quote.price, it.tech.last_candle_ts, chat_id=s.chat_id
            ):
                strong_items.append(it)
        if not strong_items and not has_shock:
            continue
        filtered_report = type(report)(
            btc_1h_pct=report.btc_1h_pct,
            breadth_up=report.breadth_up,
            breadth_down=report.breadth_down,
            total_scanned=report.total_scanned,
            regime_shock_key=report.regime_shock_key if has_shock else None,
            regime_shock_params=report.regime_shock_params if has_shock else {},
            items=strong_items,
        )
        visible = filter_radar_items(filtered_report, "all", include_bist=inc_bist)
        if not visible and not has_shock:
            continue
        msg = format_radar_report(
            filtered_report, "all", lang=s.language, tz_name=tz_name, include_bist=inc_bist, is_push=True
        )
        try:
            await bot.send_message(s.chat_id, msg)
        except Exception as exc:
            logger.error("Failed sending radar report to %d: %s", s.chat_id, exc)
            continue

        last_push_by_chat[s.chat_id] = now_mono
        if has_shock:
            await radar.mark_sent("REGIME_SHOCK", "regime_shock", 0.0, 0, chat_id=s.chat_id)
            sent_shock = True
        for it in visible:
            sent_any_symbols.add(it.quote.symbol)
            await radar.mark_sent(
                it.quote.symbol, it.kind, it.quote.price, it.tech.last_candle_ts, chat_id=s.chat_id
            )
    if sent_any_symbols or sent_shock:
        logger.info("Radar push sent (shock=%s, items=%s)", sent_shock, sorted(sent_any_symbols))


async def _radar_loop(
    bot: Bot,
    db: Database,
    radar: MarketRadar,
    tz_name: str,
    enable_bist: bool,
    interval_seconds: int = 900,  # Calm 15-minute scan rhythm
) -> None:
    logger.info("Starting autonomous market radar (every %ds, pacing %ds)", interval_seconds, GLOBAL_PUSH_PACING_SECONDS)
    last_push_by_chat: dict[int, float] = {}
    await asyncio.sleep(30)
    while True:
        try:
            await _process_radar_cycle(bot, db, radar, tz_name, enable_bist, last_push_by_chat)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Error in market radar loop: %s", exc)
        await asyncio.sleep(interval_seconds)


def _matching_briefing_slot(now: datetime, hours_csv: str, window_seconds: int = 300) -> str | None:
    """Return 'YYYY-MM-DD_HH:MM' if now falls within window_seconds after any configured slot."""
    for raw_h in hours_csv.split(","):
        h_str = raw_h.strip()
        if ":" not in h_str:
            continue
        try:
            hh_s, mm_s = h_str.split(":", 1)
            hh, mm = int(hh_s), int(mm_s)
            slot_dt = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        except ValueError:
            continue
        if slot_dt > now:
            slot_dt -= timedelta(days=1)
        if 0 <= (now - slot_dt).total_seconds() < window_seconds:
            return f"{slot_dt.strftime('%Y-%m-%d')}_{hh:02d}:{mm:02d}"
    return None


async def _briefing_loop(
    bot: Bot, db: Database, prices: PriceService, radar: MarketRadar, tz_name: str
) -> None:
    tz = ZoneInfo(tz_name)
    logger.info("Starting briefing scheduler (tz=%s)", tz_name)
    while True:
        try:
            now = datetime.now(tz)
            for chat_id in await db.list_all_chat_ids():
                try:
                    s = await db.get_settings(chat_id)
                    if not s.briefing_enabled:
                        continue
                    slot_key = _matching_briefing_slot(now, s.briefing_hours)
                    if slot_key and not await db.was_briefing_sent(chat_id, slot_key):
                        text = await build_briefing_text(
                            db, prices, chat_id, tz_name=tz_name, radar=radar, only_if_noteworthy=True
                        )
                        if text:
                            await bot.send_message(chat_id, text)
                            logger.info("Scheduled pulse sent to %d (%s)", chat_id, slot_key)
                        else:
                            logger.info("Scheduled pulse skipped for %d (%s: markets calm)", chat_id, slot_key)
                        await db.mark_briefing_sent(chat_id, slot_key)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.error("Failed briefing for %d: %s", chat_id, exc)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Error in briefing loop: %s", exc)
        await asyncio.sleep(30)


async def run() -> None:
    settings = Settings()
    if not settings.telegram_bot_token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is required")

    db = Database(settings.db_path, default_language=settings.default_language)
    await db.init()

    for cid in settings.allowed_chat_id_set:
        await db.get_settings(cid)

    prices = PriceService(cache_ttl_seconds=settings.cache_ttl_seconds)
    engine = AlertEngine(
        db=db, prices=prices, dead_threshold=settings.dead_symbol_threshold, tz_name=settings.tz
    )
    radar = MarketRadar(prices=prices, db=db, cooldown_seconds=21600)

    bot = Bot(
        token=settings.telegram_bot_token,
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    me = await bot.get_me()
    bot_username = me.username or ""
    await bot.set_my_commands(BOT_COMMANDS)

    existing_group_ids = {cid for cid in await db.list_all_chat_ids() if cid < 0}

    dp = Dispatcher()
    dp.include_router(
        build_router(
            db,
            prices,
            radar,
            settings.allowed_chat_id_set,
            tz_name=settings.tz,
            enable_bist=settings.enable_bist,
            bot_username=bot_username,
            authorized_group_ids=existing_group_ids,
        )
    )

    health_runner = await _start_health_server(settings.health_port)

    tasks = [
        asyncio.create_task(_scanner_loop(bot, db, engine, {"crypto"}, settings.crypto_scan_seconds, "crypto")),
        asyncio.create_task(
            _scanner_loop(
                bot, db, engine, {"bist", "us", "fx_gold"}, settings.traditional_scan_seconds, "traditional"
            )
        ),
        asyncio.create_task(_radar_loop(bot, db, radar, settings.tz, settings.enable_bist, 900)),
        asyncio.create_task(_briefing_loop(bot, db, prices, radar, settings.tz)),
    ]

    try:
        logger.info(
            "Bot polling started (default_lang=%s, tz=%s, allowed=%s)",
            settings.default_language,
            settings.tz,
            settings.allowed_chat_id_set or "ALL",
        )
        await dp.start_polling(bot)
    finally:
        for t_item in tasks:
            t_item.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await health_runner.cleanup()
        await prices.close()
        await db.close()
        await bot.session.close()


if __name__ == "__main__":
    asyncio.run(run())
