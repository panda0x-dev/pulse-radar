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
from types import SimpleNamespace
from aiogram.types import Message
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


if __name__ == "__main__":
    unittest.main()
