from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from bot.db import AlertRecord, Database, UserSettings, WatchlistItem
from bot.engine.alerts import evaluate_alert, evaluate_anomaly, is_quiet_hours
from bot.engine.nlp import AlertIntent, GreetingIntent, QuoteIntent, parse_user_text
from bot.engine.radar import compute_intensity_score, evaluate_self_calibrating_impact
from bot.i18n import t
from bot.providers.indicators import build_technical_snapshot, compute_atr_pct, compute_return_zscore, compute_rsi
from bot.providers.models import AssetQuote, Candle
from bot.symbols import has_explicit_symbol_syntax, is_known_symbol, resolve_symbol
from dataclasses import replace
from types import SimpleNamespace
import aiosqlite
from aiogram.types import Message
from bot.engine.alerts import AlertEngine, TriggeredAlertEvent
from bot.engine.radar import MarketAnomalyItem, MarketRadar, MarketRadarReport
from bot.main import _matching_briefing_slot, _process_radar_cycle
from bot.providers.yahoo import YahooProvider
from bot.telegram_ui.formatters import fmt_price, format_multi_quotes, format_triggered_alert
from bot.telegram_ui.handlers import OwnerOnlyMiddleware, extract_group_mention


class TestSymbols(unittest.TestCase):
    def test_crypto_bist_us_fx_gold(self) -> None:
        self.assertEqual(resolve_symbol("btc").canonical, "BTCUSDT")
        self.assertEqual(resolve_symbol("btc").market, "crypto")
        self.assertEqual(resolve_symbol("thyao").canonical, "THYAO.IS")
        self.assertEqual(resolve_symbol("thyao").market, "bist")
        self.assertEqual(resolve_symbol("brk.b").provider_symbol, "BRK-B")
        self.assertEqual(resolve_symbol("gram").canonical, "GRAM")
        self.assertEqual(resolve_symbol("altın").canonical, "GRAM")
        self.assertEqual(resolve_symbol("dolar").provider_symbol, "USDTRY=X")
        self.assertEqual(resolve_symbol("ons").provider_symbol, "GC=F")
        self.assertEqual(resolve_symbol("aapl").market, "us")
        # Non-ASCII Turkish words, pure numbers, and money amounts must not resolve as US tickers
        self.assertIsNone(resolve_symbol("memurlarında"))
        self.assertIsNone(resolve_symbol("batık"))
        self.assertIsNone(resolve_symbol("çıkalım"))
        self.assertIsNone(resolve_symbol("12345"))
        self.assertIsNone(resolve_symbol("$50k"))
        self.assertIsNone(resolve_symbol("$1.5m"))
        self.assertIsNone(resolve_symbol("500tl"))
        # Explicit syntax & ambiguous group checks
        self.assertTrue(has_explicit_symbol_syntax("$cbrs"))
        self.assertFalse(has_explicit_symbol_syntax("$50k"))
        self.assertTrue(has_explicit_symbol_syntax("THYAO.IS"))
        self.assertTrue(is_known_symbol("nvda", allow_ambiguous=False))
        self.assertFalse(is_known_symbol("mavi", allow_ambiguous=False))
        self.assertTrue(is_known_symbol("mavi", allow_ambiguous=True))
        self.assertTrue(is_known_symbol("$mavi", allow_ambiguous=False))
        self.assertFalse(is_known_symbol("ben", allow_ambiguous=True))
        self.assertFalse(is_known_symbol("baba", allow_ambiguous=True))


class TestNLP(unittest.TestCase):
    def test_quotes_and_multi_ticker(self) -> None:
        self.assertEqual(parse_user_text("btc"), QuoteIntent(["btc"]))
        self.assertEqual(parse_user_text("btc?"), QuoteIntent(["btc"]))
        self.assertEqual(parse_user_text("gram altın"), QuoteIntent(["GRAM"]))
        self.assertEqual(parse_user_text("gram altın, dolar"), QuoteIntent(["GRAM", "dolar"]))
        self.assertEqual(parse_user_text("dolar kaç tl"), QuoteIntent(["dolar"]))
        self.assertEqual(parse_user_text("btc eth sol"), QuoteIntent(["btc", "eth", "sol"]))
        self.assertEqual(parse_user_text("btc sp500"), QuoteIntent(["btc", "sp500"]))
        self.assertEqual(parse_user_text("btc bist100"), QuoteIntent(["btc", "bist100"]))
        self.assertEqual(parse_user_text("thyao, asels, garan"), QuoteIntent(["thyao", "asels", "garan"]))

    def test_greetings_and_stop_words(self) -> None:
        self.assertEqual(parse_user_text("selam"), GreetingIntent())
        self.assertIsNone(parse_user_text("tamam"))
        self.assertIsNone(parse_user_text("eyvallah"))
        self.assertIsNone(parse_user_text("p"))

    def test_alerts_and_notes(self) -> None:
        self.assertEqual(
            parse_user_text("btc 95.000 üstü kar al"),
            AlertIntent("btc", "above", 95000.0, note="kar al"),
        )
        self.assertEqual(
            parse_user_text("thyao 280 altı alım yeri"),
            AlertIntent("thyao", "below", 280.0, note="alım yeri"),
        )
        self.assertEqual(
            parse_user_text("sol %5 düşerse uyar"),
            AlertIntent("sol", "pct_down", 5.0, note=""),
        )
        self.assertEqual(
            parse_user_text("eth +4%"),
            AlertIntent("eth", "pct_up", 4.0, note=""),
        )
        self.assertEqual(
            parse_user_text("btc 100000"),
            AlertIntent("btc", "auto", 100000.0, note=""),
        )
        self.assertEqual(
            parse_user_text("nvda above 150 take profit"),
            AlertIntent("nvda", "above", 150.0, note="take profit"),
        )
        self.assertEqual(
            parse_user_text("btc > 95000 kar al"),
            AlertIntent("btc", "above", 95000.0, note="kar al"),
        )
        self.assertEqual(
            parse_user_text("btc 100000 kar al", explicit_alert=True),
            AlertIntent("btc", "auto", 100000.0, note="kar al"),
        )

    def test_casual_chat_does_not_false_trigger(self) -> None:
        # Exact reported regressions + everyday Turkish/English sentences in DM & groups
        casual_messages = [
            "memurlarında %80 i batık",
            "ardanin ratinge bak a.q 2 asist 1 gol takımı ipten aldı",
            "arda 2 gol attı",
            "ben 500 lira verdim",
            "dolar 36 olmuş ya",
            "saat 8 de buluşalım",
            "son 10 dk kaldı",
            "gs 2 0 yendi",
            "yarın akşam dışarı çıkalım",
            "ben bugün evdeyim",
            "dolar bugün çok yükseldi ya",
            "altın ne olacak acaba",
            "how are you doing",
            "https://example.com/btc",
            "btc\neth",
            "$50k",
            "$1.5m",
            "500tl",
        ]
        for msg in casual_messages:
            self.assertIsNone(parse_user_text(msg, strict_group=False), f"DM misfired on: {msg!r}")
            self.assertIsNone(parse_user_text(msg, strict_group=True), f"Group misfired on: {msg!r}")

    def test_strict_group_mode_and_mentions(self) -> None:
        # Unaddressed group chat must ignore greetings, alerts, ambiguous words, and unknown tokens
        for ignored in [
            "selam",
            "günaydın gençler",
            "memurlarında %80 i batık",
            "faiz %40 düşerse ekonomi rahatlar",
            "dolar 45 üstü olursa enflasyon patlar",
            "btc 95000 üstü kar al",
            "sol -5%",
            "mavi",
            "link",
            "logo",
            "ada",
            "baba",
            "ben",
            "net",
            "geliyorum",
            "oha",
        ]:
            self.assertIsNone(parse_user_text(ignored, strict_group=True), f"Group should ignore: {ignored!r}")

        # Unaddressed group chat still allows clean known-symbol queries and $cashtags
        self.assertEqual(parse_user_text("btc", strict_group=True), QuoteIntent(["btc"]))
        self.assertEqual(parse_user_text("thyao", strict_group=True), QuoteIntent(["thyao"]))
        self.assertEqual(parse_user_text("nvda", strict_group=True), QuoteIntent(["nvda"]))
        self.assertEqual(parse_user_text("gram altın", strict_group=True), QuoteIntent(["GRAM"]))
        self.assertEqual(parse_user_text("dolar kaç tl", strict_group=True), QuoteIntent(["dolar"]))
        self.assertEqual(parse_user_text("mavi fiyat", strict_group=True), QuoteIntent(["mavi"]))
        self.assertEqual(parse_user_text("btc eth sol", strict_group=True), QuoteIntent(["btc", "eth", "sol"]))
        self.assertEqual(
            parse_user_text("btc eth sol xrp bnb cake", strict_group=True),
            QuoteIntent(["btc", "eth", "sol", "xrp", "bnb", "cake"]),
        )
        self.assertEqual(resolve_symbol("cake").canonical, "CAKEUSDT")
        self.assertEqual(resolve_symbol("cake").market, "crypto")
        self.assertEqual(
            parse_user_text("btc eth sol xrp bnb newcoin", strict_group=True),
            QuoteIntent(["btc", "eth", "sol", "xrp", "bnb", "newcoin"]),
        )
        self.assertEqual(
            parse_user_text("btc, eth, cbrs", strict_group=True),
            QuoteIntent(["btc", "eth", "cbrs"]),
        )
        self.assertIsNone(parse_user_text("btc eth aldim", strict_group=True))
        self.assertEqual(parse_user_text("$cbrs", strict_group=True), QuoteIntent(["$cbrs"]))
        self.assertEqual(parse_user_text("$mavi", strict_group=True), QuoteIntent(["$mavi"]))

        # @mention extraction unlocks full DM-level parsing in groups
        cleaned, mentioned = extract_group_mention("@pandabot btc 95000 üstü kar al", "pandabot")
        self.assertTrue(mentioned)
        self.assertEqual(cleaned, "btc 95000 üstü kar al")
        self.assertEqual(parse_user_text(cleaned, strict_group=False), AlertIntent("btc", "above", 95000.0, note="kar al"))

        cleaned2, mentioned2 = extract_group_mention("@PANDABOT, cbrs", "pandabot")
        self.assertTrue(mentioned2)
        self.assertEqual(cleaned2, "cbrs")
        self.assertEqual(parse_user_text(cleaned2, strict_group=False), QuoteIntent(["cbrs"]))

        _, mentioned3 = extract_group_mention("@pandabot_other btc", "pandabot")
        self.assertFalse(mentioned3)


class TestIndicatorsAndAlerts(unittest.TestCase):
    def test_indicators(self) -> None:
        candles = [
            Candle(i * 3600, 100 + i, 102 + i, 99 + i, 101 + i, 1000.0 if i < 29 else 3500.0)
            for i in range(30)
        ]
        rsi = compute_rsi([c.close for c in candles], 14)
        atr = compute_atr_pct(candles, 14)
        snap = build_technical_snapshot(candles, "1h")
        self.assertIsNotNone(rsi)
        self.assertGreater(rsi, 70)
        self.assertIsNotNone(atr)
        self.assertGreater(atr, 0)
        self.assertIsNotNone(snap.last_bar_change_pct)
        self.assertGreater(snap.volume_ratio, 2.5)

    def test_alert_evaluation_and_cooldown(self) -> None:
        now = datetime.now(timezone.utc)
        q = AssetQuote("BTCUSDT", "BTC/USDT", "crypto", 96000.0, 4.5, 97000.0, 91000.0, 1e9, "USD", "binance")
        alert = AlertRecord(
            id=1, chat_id=123, symbol="BTCUSDT", market="crypto",
            condition="above", target_value=95000.0, base_price=90000.0,
            note="kar al", active=True, muted_until=None, last_triggered_at=None,
            last_triggered_price=None, cooldown_minutes=30, fail_count=0,
            created_at=now.isoformat(),
        )
        fired, reason = evaluate_alert(alert, q, now)
        self.assertTrue(fired)
        self.assertIn("95000", reason)

        alert.last_triggered_at = (now - timedelta(minutes=5)).isoformat()
        fired2, _ = evaluate_alert(alert, q, now)
        self.assertFalse(fired2)

    def test_fresh_bar_anomaly_and_quiet_hours(self) -> None:
        day_ist = datetime(2026, 11, 28, 14, 0, tzinfo=ZoneInfo("Europe/Istanbul"))
        night_ist = datetime(2026, 11, 28, 3, 0, tzinfo=ZoneInfo("Europe/Istanbul"))
        self.assertFalse(is_quiet_hours("00:00-08:00", day_ist))
        self.assertTrue(is_quiet_hours("00:00-08:00", night_ist))

        # Fresh spike candle -> MUST trigger during day
        candles = [Candle(i * 3600, 100, 101, 99, 100, 1000.0) for i in range(25)]
        candles.append(Candle(25 * 3600, 100, 108, 100, 107, 3000.0))
        snap = build_technical_snapshot(candles, "1h")
        q = AssetQuote("SOLUSDT", "SOL/USDT", "crypto", 107.0, 6.2, 108.0, 100.0, 5e8, "USD", "binance")
        item = WatchlistItem(1, 123, "SOLUSDT", "crypto", None, 0, day_ist.isoformat())
        settings = UserSettings(123, "trader", True, "09:30,18:15", True, True, "00:00-08:00", 30)

        ev = evaluate_anomaly(item, q, snap, settings, day_ist)
        self.assertIsNotNone(ev)
        self.assertEqual(ev.direction, "up")
        # Same spike during quiet hours -> suppressed!
        self.assertIsNone(evaluate_anomaly(item, q, snap, settings, night_ist))

        # Stale 24h move (+8%) but latest candle is completely flat -> MUST NOT trigger!
        flat_candles = [Candle(i * 3600, 108, 108.3, 107.7, 108, 1000.0) for i in range(26)]
        flat_snap = build_technical_snapshot(flat_candles, "1h")
        self.assertIsNone(evaluate_anomaly(item, q, flat_snap, settings, day_ist))

    def test_zscore_intensity_and_i18n(self) -> None:
        # 20 quiet bars (~0.5% moves) followed by a sudden +6% spike bar
        candles = [Candle(i * 3600, 100, 101, 99, 100.5 if i % 2 == 0 else 99.5, 1000.0) for i in range(22)]
        candles.append(Candle(22 * 3600, 100, 107, 100, 106, 3500.0))
        z = compute_return_zscore(candles, 20)
        self.assertIsNotNone(z)
        self.assertGreater(z, 3.0)

        extreme_score = compute_intensity_score(6.0, 2.0, 98.0, 0.85, structural_break=True, move_4h_pct=8.0, decoupled=True)
        mild_score = compute_intensity_score(1.5, 2.0, 60.0, 0.30, structural_break=False, move_4h_pct=0.5, decoupled=False)
        self.assertGreater(extreme_score, 75.0)
        self.assertLess(mild_score, 30.0)

        self.assertEqual(t("en", "btn_radar"), "Movers")
        self.assertEqual(t("tr", "btn_radar"), "Hareketler")

    def test_self_calibrating_7d_impact_model(self) -> None:
        # 1. Volatile asset (7d P98 ~ 4%) making a 2.5% mid-range bounce -> MUST BE REJECTED!
        noisy_candles = [
            Candle(i * 3600, 100, 104 if i % 4 == 0 else 101, 96 if i % 4 == 2 else 99, 103.5 if i % 4 == 0 else 96.5 if i % 4 == 2 else 100, 1000.0 + (i % 10) * 100)
            for i in range(60)
        ]
        noisy_candles.append(Candle(60 * 3600, 98.0, 100.6, 97.9, 100.4, 1500.0))
        snap_noise = build_technical_snapshot(noisy_candles, "1h")
        self.assertIsNone(evaluate_self_calibrating_impact(snap_noise, for_alert=True))

        # 2. Same asset breaking 7d high with >1.15x P98, strong body, and P98+ volume -> MUST PASS!
        breakout_candles = list(noisy_candles[:-1])
        breakout_candles.append(Candle(60 * 3600, 102.0, 111.5, 101.8, 111.0, 5000.0))
        snap_break = build_technical_snapshot(breakout_candles, "1h")
        res = evaluate_self_calibrating_impact(snap_break, for_alert=True)
        self.assertIsNotNone(res)
        self.assertGreaterEqual(res[3], 70.0)

        # 3. Fakeout wick (huge spike up, closes back near open -> low body_ratio) -> MUST BE REJECTED!
        wick_candles = list(noisy_candles[:-1])
        wick_candles.append(Candle(60 * 3600, 102.0, 112.0, 101.8, 103.0, 5000.0))
        snap_wick = build_technical_snapshot(wick_candles, "1h")
        self.assertIsNone(evaluate_self_calibrating_impact(snap_wick, for_alert=True))


class TestRadarDedup(unittest.IsolatedAsyncioTestCase):
    async def test_persistent_radar_dedup_prevents_spam(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            db = Database(tmp.name)
            await db.init()
            # 1. First time -> allowed
            self.assertTrue(await db.should_send_radar("WLFIUSDT", 0.0170, 1000))
            await db.record_radar_sent("WLFIUSDT", "rsi_extreme", 0.0170, 1000)

            # 2. Same candle -> blocked even if price moves
            self.assertFalse(await db.should_send_radar("WLFIUSDT", 0.0150, 1000))

            # 3. New candle, but price barely changed (< 4%) inside 6h cooldown -> blocked!
            self.assertFalse(await db.should_send_radar("WLFIUSDT", 0.0168, 2000))

            # 4. New candle AND major new move (>= 4% from last alerted price) -> allowed!
            self.assertTrue(await db.should_send_radar("WLFIUSDT", 0.0159, 2000))
            await db.close()


class TestGroupAccessMiddleware(unittest.IsolatedAsyncioTestCase):
    async def test_group_members_allowed_once_group_authorized(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            db = Database(tmp.name)
            await db.init()
            mw = OwnerOnlyMiddleware({1001}, db=db)

            called: list[int] = []

            async def handler(event, _data):
                called.append(event.from_user.id)
                return "ok"

            def make_msg(chat_id: int, user_id: int) -> Message:
                return Message.model_construct(
                    chat=SimpleNamespace(id=chat_id),
                    from_user=SimpleNamespace(id=user_id),
                )

            # Stranger in DM is blocked
            self.assertIsNone(await mw(handler, make_msg(2002, 2002), {}))
            # Stranger in an unauthorized group is blocked
            self.assertIsNone(await mw(handler, make_msg(-100999, 2002), {}))
            # Owner interacts in group -> allowed and auto-authorizes the group
            self.assertEqual(await mw(handler, make_msg(-100555, 1001), {}), "ok")
            # Other member in the same group is now allowed
            self.assertEqual(await mw(handler, make_msg(-100555, 2002), {}), "ok")
            # Group ID is persisted so restarts keep it authorized
            self.assertIn(-100555, await db.list_all_chat_ids())
            # Other unauthorized group remains blocked
            self.assertIsNone(await mw(handler, make_msg(-100999, 2002), {}))
            self.assertEqual(called, [1001, 2002])
            await db.close()


class TestBugFixesAndHardening(unittest.IsolatedAsyncioTestCase):
    async def test_regime_shock_cooldown_and_per_chat_isolation(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            db = Database(tmp.name)
            await db.init()
            self.assertTrue(await db.should_send_radar("REGIME_SHOCK", 0.0, 0, cooldown_seconds=14400, chat_id=101))
            await db.record_radar_sent("REGIME_SHOCK", "regime_shock", 0.0, 0, chat_id=101)
            # Within 4h cooldown: must be blocked for chat 101 even with price=0.0
            self.assertFalse(await db.should_send_radar("REGIME_SHOCK", 0.0, 0, cooldown_seconds=14400, chat_id=101))
            # Different chat is not blocked
            self.assertTrue(await db.should_send_radar("REGIME_SHOCK", 0.0, 0, cooldown_seconds=14400, chat_id=202))
            await db.close()

    async def test_legacy_radar_history_migration(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            async with aiosqlite.connect(tmp.name) as conn:
                await conn.execute(
                    """
                    CREATE TABLE radar_history (
                        symbol TEXT PRIMARY KEY,
                        kind TEXT NOT NULL,
                        last_price REAL NOT NULL,
                        last_candle_ts INTEGER NOT NULL DEFAULT 0,
                        sent_at TEXT NOT NULL
                    )
                    """
                )
                await conn.execute(
                    "INSERT INTO radar_history VALUES ('BTCUSDT', 'shock', 95000.0, 1000, ?)",
                    (datetime.now(timezone.utc).isoformat(),),
                )
                await conn.commit()
            db = Database(tmp.name)
            await db.init()
            # Migrated row belongs to chat_id=0 and blocks duplicate same-candle send
            self.assertFalse(await db.should_send_radar("BTCUSDT", 95100.0, 1000, chat_id=0))
            await db.close()

    async def test_radar_cycle_marks_sent_only_after_successful_send(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            db = Database(tmp.name)
            await db.init()
            await db.update_settings(111, quiet_hours="", language="en", sensitivity="trader")

            q = AssetQuote("SOLUSDT", "SOL/USDT", "crypto", 180.0, 7.5, 185.0, 165.0, 5e8, "USD", "binance")
            snap = replace(build_technical_snapshot([], "1h"), last_candle_ts=5000)
            item = MarketAnomalyItem(q, snap, "shock", "radar_lbl_shock_up", {"chg": "+7.5%"}, intensity=85.0)
            report = MarketRadarReport(
                btc_1h_pct=-3.5,
                breadth_up=1,
                breadth_down=25,
                total_scanned=35,
                regime_shock_key="radar_shock_down",
                regime_shock_params={"btc": "-3.5%", "total": 35, "count": 25},
                items=[item],
            )

            class FakeRadar(MarketRadar):
                async def scan(self, include_bist: bool = True, for_alert: bool = False, check_dedup: bool = True):
                    return report

            radar = FakeRadar(prices=None, db=db)  # type: ignore[arg-type]

            class FailingBot:
                async def send_message(self, _cid, _text):
                    raise RuntimeError("telegram down")

            last_push: dict[int, float] = {}
            await _process_radar_cycle(FailingBot(), db, radar, "UTC", False, last_push)  # type: ignore[arg-type]
            # Send failed -> nothing marked sent!
            self.assertTrue(await db.should_send_radar("REGIME_SHOCK", 0.0, 0, cooldown_seconds=14400, chat_id=111))
            self.assertTrue(await db.should_send_radar("SOLUSDT", 180.0, 5000, chat_id=111))

            sent_msgs: list[tuple[int, str]] = []

            class OkBot:
                async def send_message(self, cid, text):
                    sent_msgs.append((cid, text))

            await _process_radar_cycle(OkBot(), db, radar, "UTC", False, last_push)  # type: ignore[arg-type]
            self.assertEqual(len(sent_msgs), 1)
            # Now marked sent -> subsequent cycle blocked by cooldown!
            self.assertFalse(await db.should_send_radar("REGIME_SHOCK", 0.0, 0, cooldown_seconds=14400, chat_id=111))
            self.assertFalse(await db.should_send_radar("SOLUSDT", 180.0, 5000, chat_id=111))
            await _process_radar_cycle(OkBot(), db, radar, "UTC", False, last_push)  # type: ignore[arg-type]
            self.assertEqual(len(sent_msgs), 1)
            await db.close()

    async def test_watchlist_dead_symbol_deactivates_and_reactivates(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
            db = Database(tmp.name)
            await db.init()
            await db.update_settings(101, quiet_hours="")
            self.assertTrue(await db.add_watchlist(101, "DEADUSDT", "crypto"))

            class NullPrices:
                async def get_quote(self, _sym):
                    return None

            engine = AlertEngine(db=db, prices=NullPrices(), dead_threshold=2)  # type: ignore[arg-type]
            res1 = await engine.scan_markets({"crypto"})
            self.assertEqual(res1.dead_symbols, [])
            res2 = await engine.scan_markets({"crypto"})
            self.assertEqual(len(res2.dead_symbols), 1)
            self.assertEqual(await db.get_watchlist(101), [])
            # Re-adding reactivates cleanly
            self.assertTrue(await db.add_watchlist(101, "DEADUSDT", "crypto"))
            self.assertEqual(len(await db.get_watchlist(101)), 1)
            await db.close()

    def test_alert_reason_i18n_and_quiet_hours_tz(self) -> None:
        now = datetime.now(timezone.utc)
        q = AssetQuote("BTCUSDT", "BTC/USDT", "crypto", 96000.0, 4.5, 97000.0, 91000.0, 1e9, "USD", "binance")
        alert = AlertRecord(
            id=1, chat_id=123, symbol="BTCUSDT", market="crypto",
            condition="above", target_value=95000.0, base_price=90000.0,
            note="", active=True, muted_until=None, last_triggered_at=None,
            last_triggered_price=None, cooldown_minutes=30, fail_count=0,
            created_at=now.isoformat(),
        )
        fired_en, reason_en = evaluate_alert(alert, q, now, lang="en")
        fired_tr, reason_tr = evaluate_alert(alert, q, now, lang="tr")
        self.assertTrue(fired_en and fired_tr)
        self.assertIn("Above target", reason_en)
        self.assertIn("Hedef üstü", reason_tr)

        ev = TriggeredAlertEvent(
            alert=alert, quote=q, reason=reason_tr, is_one_shot=True,
            reason_key="alert_reason_above", reason_params={"price": "96000", "target": "95000"},
        )
        self.assertIn("Above target", format_triggered_alert(ev, lang="en"))
        self.assertIn("Hedef üstü", format_triggered_alert(ev, lang="tr"))

        # 22:00 UTC is 01:00 Istanbul (+3) -> quiet in Istanbul, not quiet in UTC!
        ts_utc = datetime(2026, 11, 28, 22, 0, tzinfo=timezone.utc)
        self.assertFalse(is_quiet_hours("00:00-08:00", ts_utc, tz_name="UTC"))
        self.assertTrue(is_quiet_hours("00:00-08:00", ts_utc, tz_name="Europe/Istanbul"))

    def test_briefing_window_formatting_yahoo_and_nlp(self) -> None:
        tz = ZoneInfo("Europe/Istanbul")
        # Delayed 2 minutes past 09:30 -> still matches within 5-minute window
        self.assertEqual(
            _matching_briefing_slot(datetime(2026, 12, 11, 9, 32, tzinfo=tz), "09:30,18:15"),
            "2026-12-11_09:30",
        )
        # Midnight wrap-around: 23:58 checked at 00:01 next day
        self.assertEqual(
            _matching_briefing_slot(datetime(2026, 12, 12, 0, 1, tzinfo=tz), "23:58"),
            "2026-12-11_23:58",
        )
        self.assertIsNone(_matching_briefing_slot(datetime(2026, 12, 11, 10, 0, tzinfo=tz), "09:30,18:15"))

        # TRY formatting + HTML escaping on missing symbols
        self.assertEqual(fmt_price(1234.56, "TRY"), "1.234,56 ₺")
        self.assertEqual(fmt_price(35.4, "TRY"), "35,40 ₺")
        self.assertEqual(fmt_price(1234.56, "USD"), "$1,234.56")
        q = AssetQuote("BTCUSDT", "BTC/USDT", "crypto", 95000.0, 2.0, None, None, None, "USD", "binance")
        rendered = format_multi_quotes([q], ["<bad>"], lang="en")
        self.assertIn("&lt;bad&gt;", rendered)
        self.assertNotIn("<bad>", rendered)

        # Yahoo prev_close: pre-market before today's bar vs intraday with today's bar
        chart_premarket = {
            "timestamp": [100000, 186400],  # yesterday = 186400
            "indicators": {"quote": [{"close": [100.0, 105.0]}]},
        }
        self.assertEqual(
            YahooProvider._resolve_prev_close({"regularMarketTime": 186400 + 25 * 3600}, chart_premarket),
            105.0,
        )
        self.assertEqual(
            YahooProvider._resolve_prev_close({"regularMarketTime": 186400 + 3600}, chart_premarket),
            100.0,
        )

        # Radar cache separation by include_bist
        radar = MarketRadar(prices=None)  # type: ignore[arg-type]
        r_tr = MarketRadarReport(None, 0, 0, 0)
        r_en = MarketRadarReport(None, 0, 0, 0)
        radar._last_reports[True] = (1e12, r_tr)
        radar._last_reports[False] = (1e12, r_en)
        self.assertIs(radar.get_cached_report(include_bist=True), r_tr)
        self.assertIs(radar.get_cached_report(include_bist=False), r_en)

        # NLP multi-separator numbers
        self.assertEqual(parse_user_text("btc 1.200.000 üstü"), AlertIntent("btc", "above", 1200000.0))
        self.assertEqual(parse_user_text("btc above 1,200,000.50"), AlertIntent("btc", "above", 1200000.5))


if __name__ == "__main__":
    unittest.main()
