"""SQLite persistence layer supporting multi-account & multi-GPU worker pools."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import DEFAULT_GPU, DEFAULT_IDLE_MINUTES


@dataclass(frozen=True)
class AccountRecord:
    id: str
    label: str
    subject: str | None
    alias: str
    idle_minutes: int
    keep_alive: bool
    preferred_gpu: str
    proxy_url: str = ""

    @property
    def display_name(self) -> str:
        return self.alias.strip() or self.label


@dataclass(frozen=True)
class WorkerRecord:
    id: str
    account_id: str
    session_name: str
    requested_gpu: str
    actual_gpu: str | None
    high_mem: bool
    idle_minutes: int
    keep_alive: bool
    max_concurrency: int
    in_pool: bool
    created_at: int
    desired_state: str = "stopped"  # hunting | running | stopped
    last_phase: str = "stopped"
    hunt_interval_seconds: int = 30
    hunt_max_attempts: int = 0
    hunt_attempt: int = 0
    allocated_at: int | None = None
    ready_at: int | None = None
    last_kernel_exec_at: int | None = None
    engine: str = "llama_cpp"  # llama_cpp | laya
    model_alias: str = ""
    model_profile_json: str = ""


@dataclass(frozen=True)
class SampleRecord:
    at: int
    balance: float
    rate: float
    count: int


@dataclass(frozen=True)
class WorkerLeaseRecord:
    id: str
    worker_id: str
    lease_type: str  # "api" | "ssh"
    assignee_name: str
    api_key_hash: str
    api_key_prefix: str
    view_token_hash: str
    ssh_port: int
    ssh_user: str
    allow_stop: bool
    auto_stop_on_expire: bool
    expires_at: int | None
    revoked_at: int | None
    served_requests: int
    created_at: int
    exclusive: bool = True


class LeaseConflict(ValueError):
    """The requested GPU assignment conflicts with an existing lease."""


@dataclass(frozen=True)
class _PanelRows:
    accounts: dict[str, AccountRecord]
    workers: list[WorkerRecord]
    samples: dict[str, SampleRecord]
    settings: dict[str, str]
    active_leases: list[WorkerLeaseRecord]
    worker_details: dict[str, tuple[str, bool]]


class _ScopedConnection:
    """Transaction-scoped facade over a reused SQLite connection that rejects post-exit use."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._closed = False

    def _require_open(self) -> sqlite3.Connection:
        if self._closed:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        return self._conn

    def close(self) -> None:
        self._closed = True

    def execute(self, sql: str, parameters: Any = ()) -> sqlite3.Cursor:
        return self._require_open().execute(sql, parameters)

    def executemany(self, sql: str, seq_of_parameters: Any) -> sqlite3.Cursor:
        return self._require_open().executemany(sql, seq_of_parameters)

    def executescript(self, sql_script: str) -> sqlite3.Cursor:
        return self._require_open().executescript(sql_script)

    def cursor(self, *args: Any, **kwargs: Any) -> sqlite3.Cursor:
        return self._require_open().cursor(*args, **kwargs)

    @property
    def in_transaction(self) -> bool:
        return self._require_open().in_transaction

    @property
    def total_changes(self) -> int:
        return self._require_open().total_changes


class PanelDatabase:
    """Thread-safe SQLite repository for accounts, GPU workers, samples, running refs & settings."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._panel_rows = ContextVar[_PanelRows | None]("panel_rows", default=None)
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._active_conn: sqlite3.Connection | None = None
        self._tx_depth = 0
        self._dir_ready = False
        # Serialize external side effects (SSH RPCs, auto-stop) without holding a SQLite write lock.
        self._lease_locks = tuple(threading.Lock() for _ in range(64))
        self.init_db()

    def close(self) -> None:
        """Close the persistent SQLite connection cleanly (auto-reopens if used later)."""
        with self._lock:
            conn = self._conn
            self._conn = None
            self._dir_ready = False
            if conn is not None:
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except sqlite3.Error:
                    pass
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

    @contextmanager
    def panel_reads(self) -> Iterator[None]:
        """Share rows only across the read-only serializers of one panel request."""
        # Release the repository lock before consulting runtime, cluster or gateway locks.
        with self.transaction() as db:
            ts = int(time.time())
            settings = dict(db.execute("SELECT key, value FROM settings"))
            accounts = {a.id: a for a in self._query_accounts(db)}
            workers = [
                self._row_to_worker(row)
                for row in db.execute("SELECT * FROM workers ORDER BY created_at DESC").fetchall()
            ]
            samples = self._query_latest_samples(db)
            active_leases = [
                self._row_to_lease(r)
                for r in db.execute(
                    """
                    SELECT * FROM worker_leases
                    WHERE revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                    ORDER BY created_at DESC
                    """,
                    (ts,),
                ).fetchall()
            ]
            worker_details = {
                str(row["worker_id"]): (str(row["name"] or ""), bool(row["pinned"]))
                for row in db.execute("SELECT worker_id, name, pinned FROM worker_details").fetchall()
            }
            rows = _PanelRows(
                accounts=accounts,
                workers=workers,
                samples=samples,
                settings=settings,
                active_leases=active_leases,
                worker_details=worker_details,
            )
        token = self._panel_rows.set(rows)
        try:
            yield
        finally:
            self._panel_rows.reset(token)

    def lease_lock(self, worker_id: str) -> threading.Lock:
        return self._lease_locks[hash(worker_id) % len(self._lease_locks)]

    def _connect(self) -> sqlite3.Connection:
        if not self._dir_ready or not self.db_path.parent.exists():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._dir_ready = True
        conn = sqlite3.connect(self.db_path, timeout=15, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=15000")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA temp_store=MEMORY")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[Any]:
        """Commit or roll back before releasing the scoped handle and repository lock."""
        with self._lock:
            ephemeral = "_connect" in self.__dict__ and self._tx_depth == 0
            if ephemeral:
                conn = self._connect()
                self._active_conn = conn
            elif self._tx_depth > 0 and self._active_conn is not None:
                conn = self._active_conn
            else:
                if self._conn is None:
                    self._conn = self._connect()
                conn = self._conn
                self._active_conn = conn

            self._tx_depth += 1
            depth = self._tx_depth
            scoped = _ScopedConnection(conn)
            savepoint: str | None = None
            if depth > 1 and conn.in_transaction:
                savepoint = f"sp_{depth}"
                conn.execute(f"SAVEPOINT {savepoint}")
            try:
                yield scoped
            except BaseException:
                if savepoint is not None:
                    try:
                        conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                        conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                    except sqlite3.Error:
                        pass
                elif depth == 1 and conn.in_transaction:
                    conn.rollback()
                raise
            else:
                if savepoint is not None:
                    conn.execute(f"RELEASE SAVEPOINT {savepoint}")
                elif depth == 1 and conn.in_transaction:
                    conn.commit()
            finally:
                scoped.close()
                self._tx_depth -= 1
                if self._tx_depth == 0:
                    self._active_conn = None
                    if ephemeral:
                        conn.close()

    def init_db(self) -> None:
        with self.transaction() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS accounts(
                    id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    subject TEXT
                );
                CREATE TABLE IF NOT EXISTS samples(
                    account TEXT,
                    at INTEGER,
                    balance REAL,
                    rate REAL,
                    count INTEGER
                );
                CREATE INDEX IF NOT EXISTS sample_time ON samples(account, at);
                CREATE INDEX IF NOT EXISTS sample_at ON samples(at);
                CREATE TABLE IF NOT EXISTS running(
                    account TEXT,
                    ref TEXT,
                    since INTEGER,
                    PRIMARY KEY(account, ref)
                );
                CREATE TABLE IF NOT EXISTS account_prefs(
                    account TEXT PRIMARY KEY,
                    idle_minutes INTEGER NOT NULL DEFAULT {DEFAULT_IDLE_MINUTES},
                    keep_alive INTEGER NOT NULL DEFAULT 0,
                    preferred_gpu TEXT NOT NULL DEFAULT '{DEFAULT_GPU}'
                );
                CREATE TABLE IF NOT EXISTS workers(
                    id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    session_name TEXT NOT NULL,
                    requested_gpu TEXT NOT NULL,
                    actual_gpu TEXT,
                    high_mem INTEGER NOT NULL DEFAULT 0,
                    idle_minutes INTEGER NOT NULL DEFAULT {DEFAULT_IDLE_MINUTES},
                    keep_alive INTEGER NOT NULL DEFAULT 0,
                    max_concurrency INTEGER NOT NULL DEFAULT 1,
                    in_pool INTEGER NOT NULL DEFAULT 1,
                    created_at INTEGER NOT NULL,
                    UNIQUE(account_id, session_name)
                );
                CREATE INDEX IF NOT EXISTS workers_account ON workers(account_id);
                CREATE TABLE IF NOT EXISTS settings(
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                INSERT OR IGNORE INTO settings(key, value) VALUES ('routing_mode', 'pool');
                CREATE TABLE IF NOT EXISTS worker_leases(
                    id TEXT PRIMARY KEY,
                    worker_id TEXT NOT NULL,
                    lease_type TEXT NOT NULL DEFAULT 'api',
                    exclusive INTEGER NOT NULL DEFAULT 1,
                    assignee_name TEXT NOT NULL,
                    api_key_hash TEXT NOT NULL DEFAULT '',
                    api_key_prefix TEXT NOT NULL DEFAULT '',
                    view_token_hash TEXT NOT NULL DEFAULT '',
                    ssh_port INTEGER NOT NULL DEFAULT 0,
                    ssh_user TEXT NOT NULL DEFAULT 'dev',
                    allow_stop INTEGER NOT NULL DEFAULT 0,
                    auto_stop_on_expire INTEGER NOT NULL DEFAULT 1,
                    expires_at INTEGER,
                    revoked_at INTEGER,
                    served_requests INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS worker_leases_worker ON worker_leases(worker_id);
                CREATE INDEX IF NOT EXISTS worker_leases_keyhash ON worker_leases(api_key_hash);
                CREATE INDEX IF NOT EXISTS worker_leases_viewhash ON worker_leases(view_token_hash);
                CREATE INDEX IF NOT EXISTS worker_leases_active ON worker_leases(revoked_at, expires_at, worker_id);
                CREATE TABLE IF NOT EXISTS worker_details(
                    worker_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL DEFAULT '',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    hunt_history TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TRIGGER IF NOT EXISTS clear_worker_details AFTER DELETE ON workers
                BEGIN
                    DELETE FROM worker_details WHERE worker_id = OLD.id;
                END;
                CREATE TABLE IF NOT EXISTS deployment_claims(
                    id TEXT PRIMARY KEY,
                    created_at INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS deployment_claims_created ON deployment_claims(created_at);
                """
            )
            # Idempotent schema migrations for accounts.
            cols = {row["name"] for row in db.execute("PRAGMA table_info(accounts)").fetchall()}
            if "alias" not in cols:
                db.execute("ALTER TABLE accounts ADD COLUMN alias TEXT NOT NULL DEFAULT ''")
            if "proxy_url" not in cols:
                db.execute("ALTER TABLE accounts ADD COLUMN proxy_url TEXT NOT NULL DEFAULT ''")

            # Idempotent schema migrations for durable worker state (hot-reload / restart resume).
            wcols = {row["name"] for row in db.execute("PRAGMA table_info(workers)").fetchall()}
            worker_migrations = (
                ("desired_state", "TEXT NOT NULL DEFAULT 'stopped'"),
                ("last_phase", "TEXT NOT NULL DEFAULT 'stopped'"),
                ("hunt_interval_seconds", "INTEGER NOT NULL DEFAULT 30"),
                ("hunt_max_attempts", "INTEGER NOT NULL DEFAULT 0"),
                ("hunt_attempt", "INTEGER NOT NULL DEFAULT 0"),
                ("allocated_at", "INTEGER"),
                ("ready_at", "INTEGER"),
                ("last_kernel_exec_at", "INTEGER"),
                ("engine", "TEXT NOT NULL DEFAULT 'llama_cpp'"),
                ("model_alias", "TEXT NOT NULL DEFAULT ''"),
                ("model_profile_json", "TEXT NOT NULL DEFAULT ''"),
            )
            for col_name, col_def in worker_migrations:
                if col_name not in wcols:
                    db.execute(f"ALTER TABLE workers ADD COLUMN {col_name} {col_def}")

            lease_cols = {row["name"] for row in db.execute("PRAGMA table_info(worker_leases)")}
            if "exclusive" not in lease_cols:
                # Older versions did not record exclusivity. Keep existing assignees isolated.
                db.execute("BEGIN IMMEDIATE")
                db.execute("ALTER TABLE worker_leases ADD COLUMN exclusive INTEGER NOT NULL DEFAULT 1")
                db.execute(
                    """UPDATE workers SET in_pool = 0 WHERE id IN (
                        SELECT worker_id FROM worker_leases
                        WHERE revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                    )""",
                    (int(time.time()),),
                )

    @staticmethod
    def _row_to_worker(row: sqlite3.Row) -> WorkerRecord:
        keys = set(row.keys())
        return WorkerRecord(
            id=str(row["id"]),
            account_id=str(row["account_id"]),
            session_name=str(row["session_name"]),
            requested_gpu=str(row["requested_gpu"]),
            actual_gpu=str(row["actual_gpu"]) if row["actual_gpu"] else None,
            high_mem=bool(row["high_mem"]),
            idle_minutes=int(row["idle_minutes"]),
            keep_alive=bool(row["keep_alive"]),
            max_concurrency=int(row["max_concurrency"]),
            in_pool=bool(row["in_pool"]),
            created_at=int(row["created_at"]),
            desired_state=str(row["desired_state"] or "stopped") if "desired_state" in keys else "stopped",
            last_phase=str(row["last_phase"] or "stopped") if "last_phase" in keys else "stopped",
            hunt_interval_seconds=int(row["hunt_interval_seconds"] or 30) if "hunt_interval_seconds" in keys else 30,
            hunt_max_attempts=int(row["hunt_max_attempts"] or 0) if "hunt_max_attempts" in keys else 0,
            hunt_attempt=int(row["hunt_attempt"] or 0) if "hunt_attempt" in keys else 0,
            allocated_at=int(row["allocated_at"]) if ("allocated_at" in keys and row["allocated_at"] is not None) else None,
            ready_at=int(row["ready_at"]) if ("ready_at" in keys and row["ready_at"] is not None) else None,
            last_kernel_exec_at=(
                int(row["last_kernel_exec_at"])
                if ("last_kernel_exec_at" in keys and row["last_kernel_exec_at"] is not None)
                else None
            ),
            engine=str(row["engine"] or "llama_cpp") if "engine" in keys else "llama_cpp",
            model_alias=str(row["model_alias"] or "") if "model_alias" in keys else "",
            model_profile_json=str(row["model_profile_json"] or "") if "model_profile_json" in keys else "",
        )

    @staticmethod
    def _row_to_account(row: sqlite3.Row) -> AccountRecord:
        return AccountRecord(
            id=row["id"],
            label=row["label"],
            subject=row["subject"],
            alias=str(row["alias"] or ""),
            idle_minutes=int(row["idle_minutes"]),
            keep_alive=bool(row["keep_alive"]),
            preferred_gpu=str(row["preferred_gpu"]),
            proxy_url=str(row["proxy_url"] or ""),
        )

    @classmethod
    def _query_accounts(cls, db: Any) -> list[AccountRecord]:
        rows = db.execute(
            """
            SELECT a.id, a.label, a.subject, COALESCE(a.alias, '') AS alias,
                   COALESCE(a.proxy_url, '') AS proxy_url,
                   COALESCE(p.idle_minutes, ?) AS idle_minutes,
                   COALESCE(p.keep_alive, 0) AS keep_alive,
                   COALESCE(p.preferred_gpu, ?) AS preferred_gpu
            FROM accounts a
            LEFT JOIN account_prefs p ON p.account = a.id
            ORDER BY CASE WHEN COALESCE(a.alias, '') != '' THEN a.alias ELSE a.label END COLLATE NOCASE, a.id
            """,
            (DEFAULT_IDLE_MINUTES, DEFAULT_GPU),
        ).fetchall()
        return [cls._row_to_account(row) for row in rows]

    @staticmethod
    def _query_latest_samples(db: Any) -> dict[str, SampleRecord]:
        rows = db.execute(
            """
            SELECT s.account, s.at, s.balance, s.rate, s.count
            FROM accounts a
            JOIN samples s ON s.rowid = (
                SELECT rowid FROM samples WHERE account = a.id
                ORDER BY at DESC, rowid DESC LIMIT 1
            )
            """
        ).fetchall()
        return {
            str(row["account"]): SampleRecord(
                at=int(row["at"]),
                balance=float(row["balance"]),
                rate=float(row["rate"]),
                count=int(row["count"]),
            )
            for row in rows
        }

    # --- Accounts ---

    def list_accounts(self) -> list[AccountRecord]:
        if (snapshot := self._panel_rows.get()) is not None:
            return list(snapshot.accounts.values())
        with self.transaction() as db:
            return self._query_accounts(db)

    def get_account(self, account_id: str) -> AccountRecord | None:
        if (snapshot := self._panel_rows.get()) is not None:
            return snapshot.accounts.get(account_id)
        with self.transaction() as db:
            row = db.execute(
                """
                SELECT a.id, a.label, a.subject, COALESCE(a.alias, '') AS alias,
                       COALESCE(a.proxy_url, '') AS proxy_url,
                       COALESCE(p.idle_minutes, ?) AS idle_minutes,
                       COALESCE(p.keep_alive, 0) AS keep_alive,
                       COALESCE(p.preferred_gpu, ?) AS preferred_gpu
                FROM accounts a
                LEFT JOIN account_prefs p ON p.account = a.id
                WHERE a.id = ?
                """,
                (DEFAULT_IDLE_MINUTES, DEFAULT_GPU, account_id),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def find_account_by_subject(self, subject: str) -> AccountRecord | None:
        with self.transaction() as db:
            row = db.execute(
                """
                SELECT a.id, a.label, a.subject, COALESCE(a.alias, '') AS alias,
                       COALESCE(a.proxy_url, '') AS proxy_url,
                       COALESCE(p.idle_minutes, ?) AS idle_minutes,
                       COALESCE(p.keep_alive, 0) AS keep_alive,
                       COALESCE(p.preferred_gpu, ?) AS preferred_gpu
                FROM accounts a
                LEFT JOIN account_prefs p ON p.account = a.id
                WHERE a.subject = ?
                """,
                (DEFAULT_IDLE_MINUTES, DEFAULT_GPU, subject),
            ).fetchone()
            return self._row_to_account(row) if row is not None else None

    def upsert_account(self, account_id: str, label: str, subject: str | None) -> AccountRecord:
        with self.transaction() as db:
            existing_row = db.execute("SELECT alias, proxy_url FROM accounts WHERE id = ?", (account_id,)).fetchone()
            existing_alias = str(existing_row["alias"]) if existing_row and existing_row["alias"] else ""
            existing_proxy = str(existing_row["proxy_url"]) if existing_row and existing_row["proxy_url"] else ""
            db.execute(
                "INSERT OR REPLACE INTO accounts(id, label, subject, alias, proxy_url) VALUES (?, ?, ?, ?, ?)",
                (account_id, label, subject, existing_alias, existing_proxy),
            )
            db.execute(
                """
                INSERT OR IGNORE INTO account_prefs(account, idle_minutes, keep_alive, preferred_gpu)
                VALUES (?, ?, 0, ?)
                """,
                (account_id, DEFAULT_IDLE_MINUTES, DEFAULT_GPU),
            )
        record = self.get_account(account_id)
        assert record is not None
        return record

    def set_account_alias(self, account_id: str, alias: str) -> AccountRecord:
        if self.get_account(account_id) is None:
            raise KeyError(f"账号 {account_id} 不存在。")
        clean = alias.strip()[:40]
        with self.transaction() as db:
            db.execute("UPDATE accounts SET alias = ? WHERE id = ?", (clean, account_id))
        updated = self.get_account(account_id)
        assert updated is not None
        return updated

    def set_account_proxy(self, account_id: str, proxy_url: str) -> AccountRecord:
        if self.get_account(account_id) is None:
            raise KeyError(f"账号 {account_id} 不存在。")
        clean = proxy_url.strip()
        if clean and not clean.startswith(("http://", "https://", "socks5://", "socks5h://")):
            raise ValueError("代理地址须以 http://、https:// 或 socks5:// 开头。")
        with self.transaction() as db:
            db.execute("UPDATE accounts SET proxy_url = ? WHERE id = ?", (clean, account_id))
        updated = self.get_account(account_id)
        assert updated is not None
        return updated

    def update_account_identity_if_missing(self, account_id: str, label: str, subject: str) -> None:
        with self.transaction() as db:
            row = db.execute("SELECT subject FROM accounts WHERE id = ?", (account_id,)).fetchone()
            if row is not None and not row["subject"]:
                db.execute(
                    "UPDATE accounts SET label = ?, subject = ? WHERE id = ?",
                    (label, subject, account_id),
                )

    def update_account_prefs(
        self,
        account_id: str,
        *,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        preferred_gpu: str | None = None,
    ) -> AccountRecord:
        existing = self.get_account(account_id)
        if existing is None:
            raise KeyError(f"账号 {account_id} 不存在。")
        new_idle = existing.idle_minutes if idle_minutes is None else int(idle_minutes)
        new_keep_alive = existing.keep_alive if keep_alive is None else bool(keep_alive)
        new_gpu = existing.preferred_gpu if preferred_gpu is None else str(preferred_gpu)
        if not 1 <= new_idle <= 1440:
            raise ValueError("空闲释放时间须在 1 到 1440 分钟之间。")
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO account_prefs(account, idle_minutes, keep_alive, preferred_gpu)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(account) DO UPDATE SET
                    idle_minutes = excluded.idle_minutes,
                    keep_alive = excluded.keep_alive,
                    preferred_gpu = excluded.preferred_gpu
                """,
                (account_id, new_idle, int(new_keep_alive), new_gpu),
            )
        updated = self.get_account(account_id)
        assert updated is not None
        return updated

    def delete_account(self, account_id: str) -> None:
        with self.transaction() as db:
            db.execute(
                "DELETE FROM worker_leases WHERE worker_id IN (SELECT id FROM workers WHERE account_id = ?)",
                (account_id,),
            )
            for table in ("running", "samples", "account_prefs"):
                db.execute(f"DELETE FROM {table} WHERE account = ?", (account_id,))
            db.execute("DELETE FROM workers WHERE account_id = ?", (account_id,))
            db.execute("DELETE FROM accounts WHERE id = ?", (account_id,))
            row = db.execute("SELECT value FROM settings WHERE key = 'channel_account'").fetchone()
            current_channel = str(row["value"]) if row else ""
            if current_channel == account_id:
                nxt = db.execute("SELECT id FROM accounts ORDER BY label COLLATE NOCASE LIMIT 1").fetchone()
                next_id = str(nxt["id"]) if nxt else ""
                db.execute("INSERT OR REPLACE INTO settings(key, value) VALUES ('channel_account', ?)", (next_id,))

    # --- Multi-GPU Workers ---

    def create_worker(
        self,
        *,
        worker_id: str,
        account_id: str,
        session_name: str,
        requested_gpu: str,
        high_mem: bool = False,
        idle_minutes: int = DEFAULT_IDLE_MINUTES,
        keep_alive: bool = False,
        max_concurrency: int = 1,
        in_pool: bool = True,
        created_at: int | None = None,
        engine: str = "llama_cpp",
        model_alias: str = "",
        model_profile_json: str = "",
    ) -> WorkerRecord:
        if self.get_account(account_id) is None:
            raise KeyError(f"账号 {account_id} 不存在。")
        if not 1 <= int(idle_minutes) <= 1440:
            raise ValueError("空闲释放时间须在 1 到 1440 分钟之间。")
        if not 1 <= int(max_concurrency) <= 32:
            raise ValueError("单卡并发槽位须在 1 到 32 之间。")
        ts = int(time.time()) if created_at is None else int(created_at)
        with self.transaction() as db:
            db.execute(
                """
                INSERT INTO workers(
                    id, account_id, session_name, requested_gpu, actual_gpu,
                    high_mem, idle_minutes, keep_alive, max_concurrency, in_pool, created_at,
                    engine, model_alias, model_profile_json
                )
                VALUES (?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    worker_id,
                    account_id,
                    session_name,
                    requested_gpu,
                    int(high_mem),
                    int(idle_minutes),
                    int(keep_alive),
                    int(max_concurrency),
                    int(in_pool),
                    ts,
                    str(engine or "llama_cpp"),
                    str(model_alias or ""),
                    str(model_profile_json or ""),
                ),
            )
        worker = self.get_worker(worker_id)
        assert worker is not None
        return worker

    def get_worker(self, worker_id: str) -> WorkerRecord | None:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
            return self._row_to_worker(row) if row is not None else None

    def list_workers(self, account_id: str | None = None) -> list[WorkerRecord]:
        if (snapshot := self._panel_rows.get()) is not None:
            return [w for w in snapshot.workers if account_id is None or w.account_id == account_id]
        with self.transaction() as db:
            if account_id is not None:
                rows = db.execute(
                    "SELECT * FROM workers WHERE account_id = ? ORDER BY created_at DESC",
                    (account_id,),
                ).fetchall()
            else:
                rows = db.execute("SELECT * FROM workers ORDER BY created_at DESC").fetchall()
            return [self._row_to_worker(row) for row in rows]

    def update_worker(
        self,
        worker_id: str,
        *,
        actual_gpu: str | None = None,
        idle_minutes: int | None = None,
        keep_alive: bool | None = None,
        max_concurrency: int | None = None,
        in_pool: bool | None = None,
    ) -> WorkerRecord:
        if idle_minutes is not None and not 1 <= int(idle_minutes) <= 1440:
            raise ValueError("空闲释放时间须在 1 到 1440 分钟之间。")
        if max_concurrency is not None and not 1 <= int(max_concurrency) <= 32:
            raise ValueError("单卡并发槽位须在 1 到 32 之间。")
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if in_pool and self._lease_conflicts(db, worker_id, int(time.time()), exclusive=False):
                raise LeaseConflict("此 GPU 已独占分配，请先收回租约再加入公共池。")
            # Preserve unspecified fields in SQL so concurrent edits cannot undo a lease's pool change.
            db.execute(
                """
                UPDATE workers
                SET actual_gpu = COALESCE(?, actual_gpu), idle_minutes = COALESCE(?, idle_minutes),
                    keep_alive = COALESCE(?, keep_alive), max_concurrency = COALESCE(?, max_concurrency),
                    in_pool = COALESCE(?, in_pool)
                WHERE id = ?
                """,
                (actual_gpu, idle_minutes, keep_alive, max_concurrency, in_pool, worker_id),
            )
            row = db.execute("SELECT * FROM workers WHERE id = ?", (worker_id,)).fetchone()
            if row is None:
                raise KeyError(f"GPU 实例 {worker_id} 不存在。")
            return self._row_to_worker(row)

    def update_worker_runtime_meta(
        self,
        worker_id: str,
        *,
        desired_state: str | None = None,
        last_phase: str | None = None,
        hunt_interval_seconds: int | None = None,
        hunt_max_attempts: int | None = None,
        hunt_attempt: int | None = None,
        allocated_at: int | None = None,
        ready_at: int | None = None,
        last_kernel_exec_at: int | None = None,
    ) -> None:
        """Persist durable worker lifecycle & hunt checkpoint fields without overwriting unspecified fields."""
        fields: list[str] = []
        values: list[object] = []
        if desired_state is not None:
            fields.append("desired_state = ?")
            values.append(str(desired_state))
        if last_phase is not None:
            fields.append("last_phase = ?")
            values.append(str(last_phase))
        if hunt_interval_seconds is not None:
            fields.append("hunt_interval_seconds = ?")
            values.append(int(hunt_interval_seconds))
        if hunt_max_attempts is not None:
            fields.append("hunt_max_attempts = ?")
            values.append(int(hunt_max_attempts))
        if hunt_attempt is not None:
            fields.append("hunt_attempt = ?")
            values.append(int(hunt_attempt))
        if allocated_at is not None:
            fields.append("allocated_at = ?")
            values.append(int(allocated_at))
        if ready_at is not None:
            fields.append("ready_at = ?")
            values.append(int(ready_at))
        if last_kernel_exec_at is not None:
            fields.append("last_kernel_exec_at = ?")
            values.append(int(last_kernel_exec_at))
        if not fields:
            return
        values.append(worker_id)
        with self.transaction() as db:
            db.execute(f"UPDATE workers SET {', '.join(fields)} WHERE id = ?", tuple(values))

    def delete_worker(self, worker_id: str) -> None:
        with self.transaction() as db:
            db.execute("DELETE FROM worker_leases WHERE worker_id = ?", (worker_id,))
            db.execute("DELETE FROM workers WHERE id = ?", (worker_id,))

    # --- Samples & Observed Running ---

    def record_sample(self, account_id: str, balance: float, rate: float, count: int, at: int | None = None) -> int:
        ts = int(time.time()) if at is None else int(at)
        with self.transaction() as db:
            db.execute(
                "INSERT INTO samples(account, at, balance, rate, count) VALUES (?, ?, ?, ?, ?)",
                (account_id, ts, balance, rate, count),
            )
        return ts

    def recent_samples(self, account_id: str, limit: int = 12) -> list[SampleRecord]:
        with self.transaction() as db:
            rows = db.execute(
                """
                SELECT at, balance, rate, count
                FROM samples
                WHERE account = ?
                ORDER BY at DESC, rowid DESC
                LIMIT ?
                """,
                (account_id, limit),
            ).fetchall()
            return [
                SampleRecord(
                    at=int(row["at"]),
                    balance=float(row["balance"]),
                    rate=float(row["rate"]),
                    count=int(row["count"]),
                )
                for row in rows
            ]

    def latest_samples_by_account(self) -> dict[str, SampleRecord]:
        """Return the most recent usage sample for every account in one query."""
        if (snapshot := self._panel_rows.get()) is not None:
            return snapshot.samples.copy()
        with self.transaction() as db:
            return self._query_latest_samples(db)

    def sync_observed_running(self, account_id: str, live_refs: set[str], now: int) -> dict[str, int]:
        """Track first-observed timestamps for active endpoints and prune ended ones."""
        observed: dict[str, int] = {}
        with self.transaction() as db:
            for ref in live_refs:
                db.execute(
                    "INSERT OR IGNORE INTO running(account, ref, since) VALUES (?, ?, ?)",
                    (account_id, ref, now),
                )
                row = db.execute(
                    "SELECT since FROM running WHERE account = ? AND ref = ?",
                    (account_id, ref),
                ).fetchone()
                observed[ref] = int(row["since"]) if row else now
            for (existing_ref,) in db.execute(
                "SELECT ref FROM running WHERE account = ?",
                (account_id,),
            ).fetchall():
                if existing_ref not in live_refs:
                    db.execute(
                        "DELETE FROM running WHERE account = ? AND ref = ?",
                        (account_id, existing_ref),
                    )
        return observed

    # --- Settings ---

    def get_setting(self, key: str, default: str = "") -> str:
        if (snapshot := self._panel_rows.get()) is not None:
            return snapshot.settings.get(key, default)
        with self.transaction() as db:
            row = db.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self.transaction() as db:
            db.execute("INSERT OR REPLACE INTO settings(key, value) VALUES (?, ?)", (key, value))

    def get_channel_account(self) -> str:
        account_id = self.get_setting("channel_account", "")
        if account_id and self.get_account(account_id) is not None:
            return account_id
        accounts = self.list_accounts()
        return accounts[0].id if accounts else ""

    def set_channel_account(self, account_id: str) -> str:
        if self.get_account(account_id) is None:
            raise KeyError(f"账号 {account_id} 不存在。")
        self.set_setting("channel_account", account_id)
        return account_id

    def get_routing_mode(self) -> str:
        mode = self.get_setting("routing_mode", "pool")
        return mode if mode in ("pool", "single_account") else "pool"

    def set_routing_mode(self, mode: str) -> str:
        if mode not in ("pool", "single_account"):
            raise ValueError("路由模式仅支持 pool（多账号并发池）或 single_account（单账号）。")
        self.set_setting("routing_mode", mode)
        return mode

    # --- Worker Leases (Exclusive Single-GPU Sharing for API / SSH) ---

    @staticmethod
    def _row_to_lease(row: sqlite3.Row) -> WorkerLeaseRecord:
        return WorkerLeaseRecord(
            id=str(row["id"]),
            worker_id=str(row["worker_id"]),
            lease_type=str(row["lease_type"] or "api"),
            exclusive=bool(row["exclusive"]),
            assignee_name=str(row["assignee_name"]),
            api_key_hash=str(row["api_key_hash"] or ""),
            api_key_prefix=str(row["api_key_prefix"] or ""),
            view_token_hash=str(row["view_token_hash"] or ""),
            ssh_port=int(row["ssh_port"] or 0),
            ssh_user=str(row["ssh_user"] or "dev"),
            allow_stop=bool(row["allow_stop"]),
            auto_stop_on_expire=bool(row["auto_stop_on_expire"]),
            expires_at=int(row["expires_at"]) if row["expires_at"] is not None else None,
            revoked_at=int(row["revoked_at"]) if row["revoked_at"] is not None else None,
            served_requests=int(row["served_requests"] or 0),
            created_at=int(row["created_at"]),
        )

    @staticmethod
    def _lease_conflicts(db: sqlite3.Connection, worker_id: str, now: int, *, exclusive: bool) -> bool:
        return db.execute(
            """SELECT 1 FROM worker_leases
               WHERE worker_id = ? AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                 AND (? OR exclusive = 1) LIMIT 1""",
            (worker_id, now, exclusive),
        ).fetchone() is not None

    def create_lease(
        self,
        *,
        lease_id: str,
        worker_id: str,
        lease_type: str,
        assignee_name: str,
        exclusive: bool = True,
        api_key_hash: str = "",
        api_key_prefix: str = "",
        view_token_hash: str = "",
        ssh_port: int = 0,
        ssh_user: str = "dev",
        allow_stop: bool = False,
        auto_stop_on_expire: bool = True,
        expires_at: int | None = None,
        created_at: int | None = None,
    ) -> WorkerLeaseRecord:
        if lease_type not in ("api", "ssh"):
            raise ValueError("租约类型仅支持 api 或 ssh。")
        exclusive = exclusive or lease_type == "ssh"
        with self.transaction() as db:
            # Lock before checking, including when two PanelDatabase instances share one file.
            db.execute("BEGIN IMMEDIATE")
            ts = int(time.time()) if created_at is None else int(created_at)
            if db.execute("SELECT 1 FROM workers WHERE id = ?", (worker_id,)).fetchone() is None:
                raise KeyError(f"GPU 实例 {worker_id} 不存在。")
            if self._lease_conflicts(db, worker_id, ts, exclusive=exclusive):
                raise LeaseConflict("此 GPU 已有冲突的有效租约，请先收回租约。")
            if exclusive:
                db.execute("UPDATE workers SET in_pool = 0 WHERE id = ?", (worker_id,))
            db.execute(
                """
                INSERT INTO worker_leases(
                    id, worker_id, lease_type, assignee_name, exclusive,
                    api_key_hash, api_key_prefix, view_token_hash,
                    ssh_port, ssh_user, allow_stop, auto_stop_on_expire,
                    expires_at, revoked_at, served_requests, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, ?)
                """,
                (
                    lease_id,
                    worker_id,
                    lease_type,
                    assignee_name.strip()[:60] or "外部成员",
                    exclusive,
                    api_key_hash,
                    api_key_prefix,
                    view_token_hash,
                    int(ssh_port),
                    ssh_user.strip()[:32] or "dev",
                    int(allow_stop),
                    int(auto_stop_on_expire),
                    expires_at,
                    ts,
                ),
            )
            return self._row_to_lease(db.execute("SELECT * FROM worker_leases WHERE id = ?", (lease_id,)).fetchone())

    def get_lease(self, lease_id: str) -> WorkerLeaseRecord | None:
        with self.transaction() as db:
            row = db.execute("SELECT * FROM worker_leases WHERE id = ?", (lease_id,)).fetchone()
            return self._row_to_lease(row) if row is not None else None

    def list_leases(
        self,
        *,
        worker_id: str | None = None,
        active_only: bool = False,
        now: int | None = None,
    ) -> list[WorkerLeaseRecord]:
        snapshot = self._panel_rows.get()
        if snapshot is not None and active_only and now is None:
            return [item for item in snapshot.active_leases if worker_id is None or item.worker_id == worker_id]
        ts = int(time.time()) if now is None else int(now)
        clauses: list[str] = []
        params: list[object] = []
        if worker_id is not None:
            clauses.append("worker_id = ?")
            params.append(worker_id)
        if active_only:
            clauses.append("revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)")
            params.append(ts)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self.transaction() as db:
            rows = db.execute(
                f"SELECT * FROM worker_leases {where} ORDER BY created_at DESC",
                tuple(params),
            ).fetchall()
            return [self._row_to_lease(r) for r in rows]

    def find_active_lease_by_api_key_hash(self, key_hash: str, *, now: int | None = None) -> WorkerLeaseRecord | None:
        if not key_hash:
            return None
        ts = int(time.time()) if now is None else int(now)
        with self.transaction() as db:
            row = db.execute(
                """
                SELECT * FROM worker_leases
                WHERE api_key_hash = ? AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                LIMIT 1
                """,
                (key_hash, ts),
            ).fetchone()
            return self._row_to_lease(row) if row is not None else None

    def find_active_lease_by_view_token_hash(self, token_hash: str, *, now: int | None = None) -> WorkerLeaseRecord | None:
        if not token_hash:
            return None
        ts = int(time.time()) if now is None else int(now)
        with self.transaction() as db:
            row = db.execute(
                """
                SELECT * FROM worker_leases
                WHERE view_token_hash = ? AND revoked_at IS NULL AND (expires_at IS NULL OR expires_at > ?)
                LIMIT 1
                """,
                (token_hash, ts),
            ).fetchone()
            return self._row_to_lease(row) if row is not None else None

    def increment_lease_served(self, lease_id: str) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE worker_leases SET served_requests = served_requests + 1 WHERE id = ?",
                (lease_id,),
            )

    def renew_lease(self, lease_id: str, *, expected_expires_at: int, hours: int) -> WorkerLeaseRecord:
        """Extend one still-current, unexpired lease exactly once for this expected deadline."""
        if not 1 <= hours <= 720:
            raise ValueError("续期时长须在 1 到 720 小时之间。")
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute(
                """UPDATE worker_leases SET expires_at = expires_at + ?
                   WHERE id = ? AND revoked_at IS NULL AND expires_at = ? AND expires_at > ?""",
                (hours * 3600, lease_id, expected_expires_at, int(time.time())),
            )
            if not changed.rowcount:
                raise LeaseConflict("租约已变更、到期或已被收回，请刷新后再试。")
            return self._row_to_lease(db.execute("SELECT * FROM worker_leases WHERE id = ?", (lease_id,)).fetchone())

    def revoke_lease(
        self, lease_id: str, *, now: int | None = None, return_to_pool: bool = False, expired_only: bool = False
    ) -> WorkerLeaseRecord | None:
        """Claim a revocation once. Only the caller that revoked it may perform side effects."""
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            ts = int(time.time()) if now is None else int(now)
            changed = db.execute(
                """UPDATE worker_leases SET revoked_at = ?
                   WHERE id = ? AND revoked_at IS NULL AND (NOT ? OR expires_at <= ?)""",
                (ts, lease_id, expired_only, ts),
            )
            if not changed.rowcount:
                return None
            lease = self._row_to_lease(db.execute("SELECT * FROM worker_leases WHERE id = ?", (lease_id,)).fetchone())
            if return_to_pool and lease.lease_type == "api" and not self._lease_conflicts(
                db, lease.worker_id, ts, exclusive=True
            ):
                db.execute("UPDATE workers SET in_pool = 1 WHERE id = ?", (lease.worker_id,))
            return lease

    def revoke_leases_for_worker(self, worker_id: str, *, now: int | None = None) -> int:
        ts = int(time.time()) if now is None else int(now)
        with self.transaction() as db:
            cur = db.execute(
                "UPDATE worker_leases SET revoked_at = ? WHERE worker_id = ? AND revoked_at IS NULL",
                (ts, worker_id),
            )
            return int(cur.rowcount or 0)

    def list_expired_active_leases(self, *, now: int | None = None) -> list[WorkerLeaseRecord]:
        ts = int(time.time()) if now is None else int(now)
        with self.transaction() as db:
            rows = db.execute(
                """
                SELECT * FROM worker_leases
                WHERE revoked_at IS NULL AND expires_at IS NOT NULL AND expires_at <= ?
                """,
                (ts,),
            ).fetchall()
            return [self._row_to_lease(r) for r in rows]

    # --- Worker Display Details & Deployment Idempotency Claims ---

    def list_worker_details(self) -> dict[str, tuple[str, bool]]:
        if (snapshot := self._panel_rows.get()) is not None:
            return snapshot.worker_details.copy()
        with self.transaction() as db:
            return {
                str(row["worker_id"]): (str(row["name"] or ""), bool(row["pinned"]))
                for row in db.execute("SELECT worker_id, name, pinned FROM worker_details").fetchall()
            }

    def list_hunt_histories(self) -> dict[str, list[dict[str, Any]]]:
        with self.transaction() as db:
            return {
                str(row["worker_id"]): json.loads(row["hunt_history"])
                for row in db.execute(
                    "SELECT worker_id, hunt_history FROM worker_details WHERE hunt_history != '[]'"
                ).fetchall()
            }

    def set_hunt_history(self, worker_id: str, history: list[dict[str, Any]]) -> None:
        with self.transaction() as db:
            db.execute(
                """INSERT INTO worker_details(worker_id, hunt_history) VALUES (?, ?)
                   ON CONFLICT(worker_id) DO UPDATE SET hunt_history = excluded.hunt_history""",
                (worker_id, json.dumps(history)),
            )

    def update_worker_details(self, worker_id: str, name: str | None, pinned: bool | None) -> bool:
        with self.transaction() as db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM workers WHERE id = ?", (worker_id,)).fetchone():
                return False
            db.execute("INSERT OR IGNORE INTO worker_details(worker_id) VALUES (?)", (worker_id,))
            db.execute(
                "UPDATE worker_details SET name=COALESCE(?,name), pinned=COALESCE(?,pinned) WHERE worker_id=?",
                (name.strip() if name is not None else None, pinned, worker_id),
            )
            return True

    def claim_deployment_nonce(self, nonce: str, *, now: int | None = None, ttl_seconds: int = 86400) -> bool:
        ts = int(time.time()) if now is None else int(now)
        with self.transaction() as db:
            db.execute("DELETE FROM deployment_claims WHERE created_at < ?", (ts - ttl_seconds,))
            return bool(
                db.execute("INSERT OR IGNORE INTO deployment_claims(id, created_at) VALUES (?, ?)", (nonce, ts)).rowcount
            )
