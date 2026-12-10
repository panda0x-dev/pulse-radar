from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import aiosqlite


@dataclass
class AlertRecord:
    id: int
    chat_id: int
    symbol: str
    market: str
    condition: str  # "above", "below", "pct_up", "pct_down", "pct_any"
    target_value: float
    base_price: float
    note: str
    active: bool
    muted_until: str | None
    last_triggered_at: str | None
    last_triggered_price: float | None
    cooldown_minutes: int
    fail_count: int
    created_at: str


@dataclass
class WatchlistItem:
    id: int
    chat_id: int
    symbol: str
    market: str
    last_anomaly_at: str | None
    fail_count: int
    created_at: str


@dataclass
class UserSettings:
    chat_id: int
    sensitivity: str  # "scalper", "trader", "investor"
    briefing_enabled: bool
    briefing_hours: str  # e.g. "09:30,18:15"
    anomaly_alerts_enabled: bool
    market_radar_enabled: bool
    quiet_hours: str  # e.g. "00:00-08:00" or ""
    cooldown_minutes: int
    language: str = "en"


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS user_settings (
    chat_id INTEGER PRIMARY KEY,
    sensitivity TEXT NOT NULL DEFAULT 'trader',
    briefing_enabled INTEGER NOT NULL DEFAULT 1,
    briefing_hours TEXT NOT NULL DEFAULT '09:30,18:15',
    anomaly_alerts_enabled INTEGER NOT NULL DEFAULT 1,
    market_radar_enabled INTEGER NOT NULL DEFAULT 1,
    quiet_hours TEXT NOT NULL DEFAULT '00:00-08:00',
    cooldown_minutes INTEGER NOT NULL DEFAULT 30,
    language TEXT NOT NULL DEFAULT 'en',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    market TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    last_anomaly_at TEXT,
    fail_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE(chat_id, symbol)
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    market TEXT NOT NULL,
    condition TEXT NOT NULL,
    target_value REAL NOT NULL,
    base_price REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    muted_until TEXT,
    last_triggered_at TEXT,
    last_triggered_price REAL,
    cooldown_minutes INTEGER NOT NULL DEFAULT 30,
    fail_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS briefing_log (
    chat_id INTEGER NOT NULL,
    slot_key TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, slot_key)
);

CREATE TABLE IF NOT EXISTS radar_history (
    chat_id INTEGER NOT NULL DEFAULT 0,
    symbol TEXT NOT NULL,
    kind TEXT NOT NULL,
    last_price REAL NOT NULL,
    last_candle_ts INTEGER NOT NULL DEFAULT 0,
    sent_at TEXT NOT NULL,
    PRIMARY KEY (chat_id, symbol)
);

CREATE INDEX IF NOT EXISTS idx_alerts_active ON alerts(active, market);
CREATE INDEX IF NOT EXISTS idx_watchlist_chat ON watchlist(chat_id);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, db_path: str, default_language: str = "en") -> None:
        self.db_path = db_path
        self.default_language = default_language if default_language in ("en", "tr") else "en"
        self._conn: aiosqlite.Connection | None = None

    async def init(self) -> None:
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._conn = await aiosqlite.connect(self.db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        # Safe lightweight migrations for existing DBs
        cur = await self._conn.execute("PRAGMA table_info(user_settings)")
        cols = {row["name"] for row in await cur.fetchall()}
        if "market_radar_enabled" not in cols:
            await self._conn.execute(
                "ALTER TABLE user_settings ADD COLUMN market_radar_enabled INTEGER NOT NULL DEFAULT 1"
            )
        if "quiet_hours" not in cols:
            await self._conn.execute(
                "ALTER TABLE user_settings ADD COLUMN quiet_hours TEXT NOT NULL DEFAULT '00:00-08:00'"
            )
        if "language" not in cols:
            await self._conn.execute(
                f"ALTER TABLE user_settings ADD COLUMN language TEXT NOT NULL DEFAULT '{self.default_language}'"
            )
        cur = await self._conn.execute("PRAGMA table_info(watchlist)")
        wl_cols = {row["name"] for row in await cur.fetchall()}
        if "active" not in wl_cols:
            await self._conn.execute(
                "ALTER TABLE watchlist ADD COLUMN active INTEGER NOT NULL DEFAULT 1"
            )
        cur = await self._conn.execute("PRAGMA table_info(radar_history)")
        rh_cols = {row["name"] for row in await cur.fetchall()}
        if "chat_id" not in rh_cols:
            await self._conn.executescript(
                """
                CREATE TABLE radar_history_new (
                    chat_id INTEGER NOT NULL DEFAULT 0,
                    symbol TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    last_price REAL NOT NULL,
                    last_candle_ts INTEGER NOT NULL DEFAULT 0,
                    sent_at TEXT NOT NULL,
                    PRIMARY KEY (chat_id, symbol)
                );
                INSERT INTO radar_history_new (chat_id, symbol, kind, last_price, last_candle_ts, sent_at)
                SELECT 0, symbol, kind, last_price, last_candle_ts, sent_at FROM radar_history;
                DROP TABLE radar_history;
                ALTER TABLE radar_history_new RENAME TO radar_history;
                """
            )
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        assert self._conn is not None, "Database not initialized"
        return self._conn

    # --- User Settings ---
    async def get_settings(self, chat_id: int) -> UserSettings:
        cur = await self.conn.execute("SELECT * FROM user_settings WHERE chat_id = ?", (chat_id,))
        row = await cur.fetchone()
        if row is None:
            now = _utcnow()
            is_group = chat_id < 0
            # Groups stay quiet by default (no unsolicited radar/briefing spam unless enabled via /settings)
            default_push = 0 if is_group else 1
            await self.conn.execute(
                """
                INSERT INTO user_settings (chat_id, briefing_enabled, anomaly_alerts_enabled, market_radar_enabled, language, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (chat_id, default_push, default_push, default_push, self.default_language, now),
            )
            await self.conn.commit()
            return UserSettings(
                chat_id=chat_id,
                sensitivity="trader",
                briefing_enabled=bool(default_push),
                briefing_hours="09:30,18:15",
                anomaly_alerts_enabled=bool(default_push),
                market_radar_enabled=bool(default_push),
                quiet_hours="00:00-08:00",
                cooldown_minutes=30,
                language=self.default_language,
            )
        return UserSettings(
            chat_id=row["chat_id"],
            sensitivity=row["sensitivity"],
            briefing_enabled=bool(row["briefing_enabled"]),
            briefing_hours=row["briefing_hours"],
            anomaly_alerts_enabled=bool(row["anomaly_alerts_enabled"]),
            market_radar_enabled=bool(row["market_radar_enabled"]),
            quiet_hours=row["quiet_hours"] or "",
            cooldown_minutes=row["cooldown_minutes"],
            language=row["language"] if row["language"] in ("en", "tr") else self.default_language,
        )

    async def update_settings(self, chat_id: int, **kwargs: Any) -> UserSettings:
        await self.get_settings(chat_id)
        allowed = {
            "sensitivity", "briefing_enabled", "briefing_hours",
            "anomaly_alerts_enabled", "market_radar_enabled", "quiet_hours", "cooldown_minutes", "language",
        }
        fields = {k: v for k, v in kwargs.items() if k in allowed}
        if not fields:
            return await self.get_settings(chat_id)
        fields["updated_at"] = _utcnow()
        sets = ", ".join(f"{k} = ?" for k in fields)
        vals = [int(v) if isinstance(v, bool) else v for v in fields.values()]
        vals.append(chat_id)
        await self.conn.execute(f"UPDATE user_settings SET {sets} WHERE chat_id = ?", vals)
        await self.conn.commit()
        return await self.get_settings(chat_id)

    async def list_all_chat_ids(self) -> list[int]:
        cur = await self.conn.execute("SELECT chat_id FROM user_settings")
        rows = await cur.fetchall()
        return [int(r["chat_id"]) for r in rows]

    # --- Watchlist ---
    async def add_watchlist(self, chat_id: int, symbol: str, market: str) -> bool:
        await self.get_settings(chat_id)
        try:
            await self.conn.execute(
                "INSERT INTO watchlist (chat_id, symbol, market, created_at) VALUES (?, ?, ?, ?)",
                (chat_id, symbol, market, _utcnow()),
            )
            await self.conn.commit()
            return True
        except aiosqlite.IntegrityError:
            cur = await self.conn.execute(
                "UPDATE watchlist SET active = 1, fail_count = 0 WHERE chat_id = ? AND symbol = ? AND active = 0",
                (chat_id, symbol),
            )
            await self.conn.commit()
            return cur.rowcount > 0

    async def remove_watchlist(self, chat_id: int, symbol: str) -> bool:
        cur = await self.conn.execute(
            "DELETE FROM watchlist WHERE chat_id = ? AND symbol = ?",
            (chat_id, symbol),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def get_watchlist(self, chat_id: int) -> list[WatchlistItem]:
        cur = await self.conn.execute(
            "SELECT * FROM watchlist WHERE chat_id = ? AND active = 1 ORDER BY market, symbol",
            (chat_id,),
        )
        rows = await cur.fetchall()
        return [
            WatchlistItem(
                id=r["id"],
                chat_id=r["chat_id"],
                symbol=r["symbol"],
                market=r["market"],
                last_anomaly_at=r["last_anomaly_at"],
                fail_count=r["fail_count"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def get_all_watchlist(self) -> list[WatchlistItem]:
        cur = await self.conn.execute("SELECT * FROM watchlist WHERE active = 1 ORDER BY chat_id, market, symbol")
        rows = await cur.fetchall()
        return [
            WatchlistItem(
                id=r["id"],
                chat_id=r["chat_id"],
                symbol=r["symbol"],
                market=r["market"],
                last_anomaly_at=r["last_anomaly_at"],
                fail_count=r["fail_count"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def is_in_watchlist(self, chat_id: int, symbol: str) -> bool:
        cur = await self.conn.execute(
            "SELECT 1 FROM watchlist WHERE chat_id = ? AND symbol = ? AND active = 1",
            (chat_id, symbol),
        )
        return (await cur.fetchone()) is not None

    async def deactivate_watchlist(self, item_id: int) -> None:
        await self.conn.execute("UPDATE watchlist SET active = 0 WHERE id = ?", (item_id,))
        await self.conn.commit()

    async def mark_watchlist_anomaly(self, item_id: int) -> None:
        await self.conn.execute(
            "UPDATE watchlist SET last_anomaly_at = ?, fail_count = 0 WHERE id = ?",
            (_utcnow(), item_id),
        )
        await self.conn.commit()

    async def update_watchlist_fail_count(self, item_id: int, fail_count: int) -> None:
        await self.conn.execute(
            "UPDATE watchlist SET fail_count = ? WHERE id = ?",
            (fail_count, item_id),
        )
        await self.conn.commit()

    # --- Alerts ---
    async def create_alert(
        self,
        chat_id: int,
        symbol: str,
        market: str,
        condition: str,
        target_value: float,
        base_price: float,
        note: str = "",
        cooldown_minutes: int = 30,
    ) -> AlertRecord:
        await self.get_settings(chat_id)
        now = _utcnow()
        cur = await self.conn.execute(
            """
            INSERT INTO alerts (chat_id, symbol, market, condition, target_value, base_price, note, cooldown_minutes, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (chat_id, symbol, market, condition, target_value, base_price, note.strip(), cooldown_minutes, now),
        )
        await self.conn.commit()
        return (await self.get_alert(int(cur.lastrowid)))  # type: ignore[return-value]

    async def get_alert(self, alert_id: int) -> AlertRecord | None:
        cur = await self.conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,))
        r = await cur.fetchone()
        return self._row_to_alert(r) if r else None

    async def list_alerts(self, chat_id: int, active_only: bool = True) -> list[AlertRecord]:
        sql = "SELECT * FROM alerts WHERE chat_id = ?"
        if active_only:
            sql += " AND active = 1"
        sql += " ORDER BY id DESC"
        cur = await self.conn.execute(sql, (chat_id,))
        return [self._row_to_alert(r) for r in await cur.fetchall()]

    async def get_active_alerts(self, markets: set[str] | None = None) -> list[AlertRecord]:
        if markets:
            placeholders = ",".join("?" for _ in markets)
            cur = await self.conn.execute(
                f"SELECT * FROM alerts WHERE active = 1 AND market IN ({placeholders})",
                list(markets),
            )
        else:
            cur = await self.conn.execute("SELECT * FROM alerts WHERE active = 1")
        return [self._row_to_alert(r) for r in await cur.fetchall()]

    async def delete_alert(self, chat_id: int, alert_id: int) -> bool:
        cur = await self.conn.execute(
            "DELETE FROM alerts WHERE id = ? AND chat_id = ?",
            (alert_id, chat_id),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def deactivate_alert(self, alert_id: int) -> None:
        await self.conn.execute("UPDATE alerts SET active = 0 WHERE id = ?", (alert_id,))
        await self.conn.commit()

    async def reactivate_alert(self, chat_id: int, alert_id: int) -> bool:
        cur = await self.conn.execute(
            "UPDATE alerts SET active = 1, last_triggered_at = NULL, last_triggered_price = NULL, muted_until = NULL WHERE id = ? AND chat_id = ?",
            (alert_id, chat_id),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def mute_alert(self, chat_id: int, alert_id: int, until_iso: str) -> bool:
        cur = await self.conn.execute(
            "UPDATE alerts SET muted_until = ? WHERE id = ? AND chat_id = ?",
            (until_iso, alert_id, chat_id),
        )
        await self.conn.commit()
        return cur.rowcount > 0

    async def mark_alert_triggered(
        self, alert_id: int, price: float, deactivate: bool = False, roll_base: bool = False
    ) -> None:
        if deactivate:
            await self.conn.execute(
                "UPDATE alerts SET last_triggered_at = ?, last_triggered_price = ?, fail_count = 0, active = 0 WHERE id = ?",
                (_utcnow(), price, alert_id),
            )
        elif roll_base:
            await self.conn.execute(
                "UPDATE alerts SET last_triggered_at = ?, last_triggered_price = ?, base_price = ?, fail_count = 0 WHERE id = ?",
                (_utcnow(), price, price, alert_id),
            )
        else:
            await self.conn.execute(
                "UPDATE alerts SET last_triggered_at = ?, last_triggered_price = ?, fail_count = 0 WHERE id = ?",
                (_utcnow(), price, alert_id),
            )
        await self.conn.commit()

    async def update_alert_fail_count(self, alert_id: int, fail_count: int) -> None:
        await self.conn.execute("UPDATE alerts SET fail_count = ? WHERE id = ?", (fail_count, alert_id))
        await self.conn.commit()

    # --- Briefing Log ---
    async def was_briefing_sent(self, chat_id: int, slot_key: str) -> bool:
        cur = await self.conn.execute(
            "SELECT 1 FROM briefing_log WHERE chat_id = ? AND slot_key = ?",
            (chat_id, slot_key),
        )
        return (await cur.fetchone()) is not None

    async def mark_briefing_sent(self, chat_id: int, slot_key: str) -> None:
        await self.conn.execute(
            "INSERT OR IGNORE INTO briefing_log (chat_id, slot_key, sent_at) VALUES (?, ?, ?)",
            (chat_id, slot_key, _utcnow()),
        )
        await self.conn.commit()

    # --- Persistent Radar Deduplication ---
    async def should_send_radar(
        self,
        symbol: str,
        price: float,
        candle_ts: int,
        cooldown_seconds: int = 21600,  # 6 hours default
        min_price_delta_pct: float = 4.0,
        chat_id: int = 0,
    ) -> bool:
        """Prevent duplicate radar spam across cycles and container restarts."""
        cur = await self.conn.execute(
            "SELECT last_price, last_candle_ts, sent_at FROM radar_history WHERE chat_id = ? AND symbol = ?",
            (chat_id, symbol),
        )
        row = await cur.fetchone()
        if row is None:
            return True

        last_price = float(row["last_price"])
        last_ts = int(row["last_candle_ts"])
        try:
            sent_dt = datetime.fromisoformat(row["sent_at"])
            if sent_dt.tzinfo is None:
                sent_dt = sent_dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return True

        elapsed = (datetime.now(timezone.utc) - sent_dt).total_seconds()
        # Same candle already alerted -> never re-alert
        if candle_ts > 0 and candle_ts == last_ts:
            return False

        has_valid_prices = last_price > 0 and price > 0
        delta_pct = abs((price - last_price) / last_price) * 100.0 if has_valid_prices else 0.0

        # Inside cooldown window: non-priced events (e.g. REGIME_SHOCK with price=0) strictly obey cooldown;
        # priced assets only bypass if there is a major NEW price move (>= 4%).
        if elapsed < cooldown_seconds:
            return has_valid_prices and delta_pct >= min_price_delta_pct

        # Even after cooldown expires, don't spam if price is still sitting at the exact same level (< 2%)
        if has_valid_prices and delta_pct < 2.0:
            return False
        return True

    async def record_radar_sent(
        self, symbol: str, kind: str, price: float, candle_ts: int, chat_id: int = 0
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO radar_history (chat_id, symbol, kind, last_price, last_candle_ts, sent_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(chat_id, symbol) DO UPDATE SET
                kind = excluded.kind,
                last_price = excluded.last_price,
                last_candle_ts = excluded.last_candle_ts,
                sent_at = excluded.sent_at
            """,
            (chat_id, symbol, kind, price, candle_ts, _utcnow()),
        )
        await self.conn.commit()

    @staticmethod
    def _row_to_alert(r: aiosqlite.Row) -> AlertRecord:
        return AlertRecord(
            id=r["id"],
            chat_id=r["chat_id"],
            symbol=r["symbol"],
            market=r["market"],
            condition=r["condition"],
            target_value=float(r["target_value"]),
            base_price=float(r["base_price"]),
            note=r["note"],
            active=bool(r["active"]),
            muted_until=r["muted_until"],
            last_triggered_at=r["last_triggered_at"],
            last_triggered_price=float(r["last_triggered_price"]) if r["last_triggered_price"] is not None else None,
            cooldown_minutes=int(r["cooldown_minutes"]),
            fail_count=int(r["fail_count"]),
            created_at=r["created_at"],
        )
