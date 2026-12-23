"""
Database initialization and management.
Uses SQLite for market items, observations, scan runs, reviews and analyses.
"""
import json
import sqlite3
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import List, Literal, Optional

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import Alert, AnalysisResult, MarketItem, utc_now

SCHEMA_VERSION = 1

ItemChange = Literal["new", "changed", "unchanged", "repeated"]


def to_minor(price: float) -> int:
    """Convert a price to the smallest currency unit (cents)."""
    return int((Decimal(str(price)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def as_utc(value: Optional[str]) -> Optional[str]:
    """Return a stored timestamp as ISO text with UTC offset (old rows have none)."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.isoformat()


class Database:
    """Database manager for market items, their history and alerts."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize database connection."""
        if db_path is None:
            db_path = settings.DATABASE_URL.replace("sqlite:///", "")

        if str(db_path) == ":memory:":
            self.db_path = Path(db_path)
        else:
            self.db_path = settings.resolve_path(db_path)
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._init_tables()
        log.info(f"Database initialized at {self.db_path}")

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_tables(self):
        """Create the schema, or migrate an existing database after a backup."""
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"Database {self.db_path} has schema version {version}, "
                f"this program supports up to {SCHEMA_VERSION}"
            )
        if version == SCHEMA_VERSION:
            return

        has_old_data = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'market_items'"
        ).fetchone()
        if has_old_data:
            self._backup()

        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self._create_base_tables()
            self._migrate_to_v1()
            self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        log.info(f"Database schema is at version {SCHEMA_VERSION}")

    def _backup(self) -> Path:
        """Copy the database next to the original and verify the copy."""
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = self.db_path.with_name(f"{self.db_path.stem}.vor-v{SCHEMA_VERSION}-{stamp}.db")
        target = sqlite3.connect(str(path))
        try:
            self.conn.backup(target)
            count = "SELECT COUNT(*) FROM market_items"
            intact = target.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            if not intact or target.execute(count).fetchone()[0] != self.conn.execute(count).fetchone()[0]:
                raise RuntimeError(f"Backup {path} could not be verified, migration stopped")
        finally:
            target.close()
        log.info(f"Backup before migration: {path}")
        return path

    def _create_base_tables(self):
        """Create the original tables (version 0) if they don't exist."""
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS market_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                url TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                description TEXT,
                price REAL NOT NULL,
                currency TEXT DEFAULT 'EUR',
                seller TEXT,
                location TEXT,
                timestamp_found TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                image_hash TEXT,
                analysis_json TEXT,
                is_artwork BOOLEAN DEFAULT 0
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS market_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL,
                image_url TEXT NOT NULL,
                phash TEXT,
                FOREIGN KEY (item_id) REFERENCES market_items (id) ON DELETE CASCADE
            )
        """)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL,
                alert_level TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                notified BOOLEAN DEFAULT 0,
                FOREIGN KEY (item_id) REFERENCES market_items (id) ON DELETE CASCADE
            )
        """)
        for index in (
            "idx_market_items_source ON market_items(source)",
            "idx_market_items_is_artwork ON market_items(is_artwork)",
            "idx_market_items_price ON market_items(price)",
            "idx_market_images_phash ON market_images(phash)",
            "idx_alerts_item_id ON alerts(item_id)",
        ):
            self.conn.execute(f"CREATE INDEX IF NOT EXISTS {index}")

    def _migrate_to_v1(self):
        """Add origin, scan runs, observations, reviews, analyses and reports."""
        for column in (
            "external_id TEXT",
            "data_origin TEXT NOT NULL DEFAULT 'unknown'",
            "price_type TEXT NOT NULL DEFAULT 'unknown'",
            "last_seen_at TIMESTAMP",
        ):
            self.conn.execute(f"ALTER TABLE market_items ADD COLUMN {column}")

        self.conn.execute("""
            CREATE UNIQUE INDEX idx_market_items_external
            ON market_items(source, external_id) WHERE external_id IS NOT NULL
        """)
        self.conn.execute("""
            CREATE TABLE scan_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_key TEXT NOT NULL,
                source TEXT NOT NULL,
                mode TEXT NOT NULL,
                scenario TEXT,
                status TEXT NOT NULL,
                started_at TIMESTAMP NOT NULL,
                finished_at TIMESTAMP,
                items_read INTEGER NOT NULL DEFAULT 0,
                items_new INTEGER NOT NULL DEFAULT 0,
                items_changed INTEGER NOT NULL DEFAULT 0,
                items_unchanged INTEGER NOT NULL DEFAULT 0,
                items_failed INTEGER NOT NULL DEFAULT 0,
                artworks_found INTEGER NOT NULL DEFAULT 0,
                error TEXT,
                UNIQUE (run_key, source)
            )
        """)
        # run_id is NULL only for prices taken over from version 0
        self.conn.execute("""
            CREATE TABLE observations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                item_id INTEGER NOT NULL REFERENCES market_items (id) ON DELETE CASCADE,
                run_id INTEGER REFERENCES scan_runs (id),
                observed_at TIMESTAMP NOT NULL,
                price_minor INTEGER NOT NULL,
                currency TEXT NOT NULL,
                price_type TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT,
                UNIQUE (item_id, run_id)
            )
        """)
        self.conn.execute("""
            CREATE TABLE reviews (
                item_id INTEGER PRIMARY KEY REFERENCES market_items (id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                note TEXT,
                due_date TEXT,
                created_at TIMESTAMP NOT NULL,
                updated_at TIMESTAMP NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE analysis_runs (
                id TEXT PRIMARY KEY,
                created_at TIMESTAMP NOT NULL,
                model_state TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        """)
        self.conn.execute("""
            CREATE TABLE reports (
                id TEXT PRIMARY KEY,
                analysis_id TEXT NOT NULL REFERENCES analysis_runs (id) ON DELETE CASCADE,
                format TEXT NOT NULL,
                filename TEXT NOT NULL,
                created_at TIMESTAMP NOT NULL
            )
        """)

        # Existing rows: only the bundled mock sources are known to be samples
        self.conn.execute(
            "UPDATE market_items SET data_origin = 'demo' WHERE source IN ('mock_marketplace', 'mock_auction')"
        )
        self.conn.execute("UPDATE market_items SET last_seen_at = timestamp_found")
        for row in self.conn.execute("SELECT * FROM market_items").fetchall():
            self._insert_observation(
                row["id"], None, row["timestamp_found"] or utc_now().isoformat(),
                row["price"], row["currency"] or "EUR", "unknown", row["title"], row["description"]
            )

    # ------------------------------------------------------------------
    # Market items and observations
    # ------------------------------------------------------------------

    def _insert_observation(
        self, item_id: int, run_id: Optional[int], observed_at: str, price: float,
        currency: str, price_type: str, title: str, description: Optional[str]
    ):
        """Store what was seen, without committing."""
        self.conn.execute("""
            INSERT INTO observations (
                item_id, run_id, observed_at, price_minor, currency, price_type, title, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (item_id, run_id, observed_at, to_minor(price), currency, price_type, title, description))

    def _find_item(self, item: MarketItem) -> Optional[sqlite3.Row]:
        """Find a known item by source and external ID, or by URL as a fallback."""
        if item.external_id:
            row = self.conn.execute(
                "SELECT * FROM market_items WHERE source = ? AND external_id = ?",
                (item.source, item.external_id)
            ).fetchone()
            if row:
                return row

        row = self.conn.execute(
            "SELECT * FROM market_items WHERE source = ? AND url = ?", (item.source, item.url)
        ).fetchone()
        if row and item.external_id and row["external_id"]:
            raise ValueError(
                f"URL {item.url} already belongs to listing {row['external_id']}, not {item.external_id}"
            )
        return row

    def record_observation(self, item: MarketItem, run_id: int) -> tuple[int, ItemChange]:
        """
        Store an item as seen in a scan run.

        A known item keeps its ID and gets a further observation. Processing
        the same item twice in one run changes nothing.

        Args:
            item: Item as delivered by the source
            run_id: Scan run in which it was seen

        Returns:
            Tuple of (item ID, what changed compared to the last observation)
        """
        now = utc_now().isoformat()

        with self.conn:
            known = self._find_item(item)

            if known is None:
                item_id = self.conn.execute("""
                    INSERT INTO market_items (
                        source, external_id, data_origin, url, title, description, price, currency,
                        price_type, seller, location, timestamp_found, last_seen_at, image_hash, is_artwork
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    item.source, item.external_id, item.data_origin, item.url, item.title,
                    item.description, item.price, item.currency, item.price_type, item.seller,
                    item.location, now, now, item.image_hash, item.is_artwork
                )).lastrowid
                change: ItemChange = "new"
            else:
                item_id = known["id"]
                if self.conn.execute(
                    "SELECT 1 FROM observations WHERE item_id = ? AND run_id = ?", (item_id, run_id)
                ).fetchone():
                    return item_id, "repeated"

                same = (
                    to_minor(known["price"]) == to_minor(item.price)
                    and known["currency"] == item.currency
                    and known["title"] == item.title
                    and known["description"] == item.description
                )
                change = "unchanged" if same else "changed"
                self.conn.execute("""
                    UPDATE market_items SET
                        external_id = COALESCE(?, external_id), data_origin = ?, url = ?, title = ?,
                        description = ?, price = ?, currency = ?, price_type = ?, seller = ?,
                        location = ?, last_seen_at = ?, is_artwork = ?
                    WHERE id = ?
                """, (
                    item.external_id, item.data_origin, item.url, item.title, item.description,
                    item.price, item.currency, item.price_type, item.seller, item.location, now,
                    item.is_artwork, item_id
                ))

            self._insert_observation(
                item_id, run_id, now, item.price, item.currency,
                item.price_type, item.title, item.description
            )

            # Image addresses are only added, so earlier pictures stay on record
            for image_url in item.image_urls:
                self.conn.execute("""
                    INSERT INTO market_images (item_id, image_url)
                    SELECT ?, ? WHERE NOT EXISTS (
                        SELECT 1 FROM market_images WHERE item_id = ? AND image_url = ?
                    )
                """, (item_id, image_url, item_id, image_url))

        return item_id, change

    def get_price_history(self, item_id: int) -> List[dict]:
        """Get the observed prices of an item, oldest first, one entry per change."""
        history: List[dict] = []
        for row in self.conn.execute("""
            SELECT observed_at, price_minor, currency FROM observations
            WHERE item_id = ? ORDER BY observed_at, id
        """, (item_id,)):
            price, seen = row["price_minor"] / 100, as_utc(row["observed_at"])
            last = history[-1] if history else None
            if last and last["price"] == price and last["currency"] == row["currency"]:
                last["last_observed_at"] = seen
                last["observations"] += 1
            else:
                history.append({
                    "price": price, "currency": row["currency"],
                    "observed_at": seen, "last_observed_at": seen, "observations": 1
                })
        return history

    @staticmethod
    def _filter_items(
        source: Optional[str], is_artwork: Optional[bool], min_price: Optional[float],
        max_price: Optional[float], marked: Optional[bool]
    ) -> tuple[str, list]:
        """Build the shared WHERE clause for listing and counting items."""
        where, params = " WHERE 1=1", []
        if source:
            where += " AND source = ?"
            params.append(source)
        if is_artwork is not None:
            where += " AND is_artwork = ?"
            params.append(is_artwork)
        if min_price is not None:
            where += " AND price >= ?"
            params.append(min_price)
        if max_price is not None:
            where += " AND price <= ?"
            params.append(max_price)
        if marked is not None:
            where += f" AND id {'' if marked else 'NOT '}IN (SELECT item_id FROM reviews WHERE status = 'open')"
        return where, params

    def _item_dict(self, row: sqlite3.Row) -> dict:
        """Turn an item row into a dictionary with images, history and review."""
        item = dict(row)
        analysis = item.pop("analysis_json")
        item["analysis_result"] = json.loads(analysis) if analysis else None
        item["currency"] = item["currency"] or "EUR"
        item["is_artwork"] = bool(item["is_artwork"])
        item["timestamp_found"] = as_utc(item["timestamp_found"])
        item["last_seen_at"] = as_utc(item["last_seen_at"])
        item["image_urls"] = [r["image_url"] for r in self.conn.execute(
            "SELECT image_url FROM market_images WHERE item_id = ? ORDER BY id", (item["id"],)
        )]
        item["price_history"] = self.get_price_history(item["id"])
        item["review"] = self.get_review(item["id"])
        return item

    def get_market_items(
        self,
        source: Optional[str] = None,
        is_artwork: Optional[bool] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        limit: int = 100,
        offset: int = 0,
        marked: Optional[bool] = None
    ) -> List[dict]:
        """Query market items with filters."""
        where, params = self._filter_items(source, is_artwork, min_price, max_price, marked)
        rows = self.conn.execute(
            f"SELECT * FROM market_items{where} ORDER BY timestamp_found DESC, id LIMIT ? OFFSET ?",
            [*params, limit, offset]
        ).fetchall()
        return [self._item_dict(row) for row in rows]

    def count_market_items(
        self,
        source: Optional[str] = None,
        is_artwork: Optional[bool] = None,
        min_price: Optional[float] = None,
        max_price: Optional[float] = None,
        marked: Optional[bool] = None
    ) -> int:
        """Count all items matching the filters, regardless of paging."""
        where, params = self._filter_items(source, is_artwork, min_price, max_price, marked)
        return self.conn.execute(f"SELECT COUNT(*) FROM market_items{where}", params).fetchone()[0]

    def get_market_item(self, item_id: int) -> Optional[dict]:
        """Get one market item."""
        row = self.conn.execute("SELECT * FROM market_items WHERE id = ?", (item_id,)).fetchone()
        return self._item_dict(row) if row else None

    # ------------------------------------------------------------------
    # Scan runs
    # ------------------------------------------------------------------

    def find_scan_run(self, run_key: str, source: str) -> Optional[dict]:
        """Find the run of an earlier identical request."""
        row = self.conn.execute(
            "SELECT * FROM scan_runs WHERE run_key = ? AND source = ?", (run_key, source)
        ).fetchone()
        return dict(row) if row else None

    def start_scan_run(self, run_key: str, source: str, mode: str, scenario: Optional[str]) -> int:
        """Open a scan run. A failed run with the same key is reopened."""
        with self.conn:
            self.conn.execute("""
                INSERT INTO scan_runs (run_key, source, mode, scenario, status, started_at)
                VALUES (?, ?, ?, ?, 'running', ?)
                ON CONFLICT (run_key, source) DO UPDATE SET
                    status = 'running', started_at = excluded.started_at, finished_at = NULL,
                    mode = excluded.mode, scenario = excluded.scenario, error = NULL
            """, (run_key, source, mode, scenario, utc_now().isoformat()))
        return self.find_scan_run(run_key, source)["id"]

    def finish_scan_run(self, run_id: int, status: str, counts: dict, error: Optional[str] = None) -> dict:
        """Close a scan run with its counters."""
        with self.conn:
            self.conn.execute("""
                UPDATE scan_runs SET status = ?, finished_at = ?, items_read = ?, items_new = ?,
                    items_changed = ?, items_unchanged = ?, items_failed = ?, artworks_found = ?, error = ?
                WHERE id = ?
            """, (
                status, utc_now().isoformat(), counts["items_read"], counts["items_new"],
                counts["items_changed"], counts["items_unchanged"], counts["items_failed"],
                counts["artworks_found"], error, run_id
            ))
        return dict(self.conn.execute("SELECT * FROM scan_runs WHERE id = ?", (run_id,)).fetchone())

    def get_scan_runs(self, limit: int = 20) -> List[dict]:
        """Get the most recent scan runs."""
        return [dict(row) for row in self.conn.execute(
            "SELECT * FROM scan_runs ORDER BY id DESC LIMIT ?", (limit,)
        )]

    # ------------------------------------------------------------------
    # Reviews
    # ------------------------------------------------------------------

    def get_review(self, item_id: int) -> Optional[dict]:
        """Get the review mark of an item."""
        row = self.conn.execute("SELECT * FROM reviews WHERE item_id = ?", (item_id,)).fetchone()
        return dict(row) if row else None

    def set_review(self, item_id: int, status: str, note: Optional[str], due_date: Optional[str]) -> dict:
        """Create or update the review mark of an item."""
        now = utc_now().isoformat()
        with self.conn:
            self.conn.execute("""
                INSERT INTO reviews (item_id, status, note, due_date, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (item_id) DO UPDATE SET status = excluded.status, note = excluded.note,
                    due_date = excluded.due_date, updated_at = excluded.updated_at
            """, (item_id, status, note, due_date, now, now))
        return self.get_review(item_id)

    # ------------------------------------------------------------------
    # Analyses and reports
    # ------------------------------------------------------------------

    def add_analysis(self, result: AnalysisResult):
        """Store an analysis result unchanged under its ID."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO analysis_runs (id, created_at, model_state, result_json) VALUES (?, ?, ?, ?)",
                (result.analysis_id, utc_now().isoformat(), result.model.state, result.model_dump_json())
            )

    def get_analysis(self, analysis_id: str) -> Optional[AnalysisResult]:
        """Load a stored analysis result."""
        row = self.conn.execute(
            "SELECT result_json FROM analysis_runs WHERE id = ?", (analysis_id,)
        ).fetchone()
        return AnalysisResult.model_validate_json(row["result_json"]) if row else None

    def add_report(self, report_id: str, analysis_id: str, format: str, filename: str):
        """Register a generated report file."""
        with self.conn:
            self.conn.execute(
                "INSERT INTO reports (id, analysis_id, format, filename, created_at) VALUES (?, ?, ?, ?, ?)",
                (report_id, analysis_id, format, filename, utc_now().isoformat())
            )

    def get_report(self, report_id: str) -> Optional[dict]:
        """Get a registered report."""
        row = self.conn.execute("SELECT * FROM reports WHERE id = ?", (report_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # Alerts
    # ------------------------------------------------------------------

    def add_alert(self, alert: Alert) -> int:
        """Add an alert to the database."""
        cursor = self.conn.cursor()

        cursor.execute("""
            INSERT INTO alerts (item_id, alert_level, reason, notified)
            VALUES (?, ?, ?, ?)
        """, (alert.item_id, alert.alert_level, alert.reason, alert.notified))

        alert_id = cursor.lastrowid
        self.conn.commit()
        log.info(f"Created alert {alert_id} for item {alert.item_id}: {alert.reason}")
        return alert_id

    def get_alerts(self, notified: Optional[bool] = None, limit: int = 100) -> List[dict]:
        """Get alerts from the database."""
        cursor = self.conn.cursor()

        query = """
            SELECT a.*, m.title, m.url, m.price
            FROM alerts a
            JOIN market_items m ON a.item_id = m.id
            WHERE 1=1
        """
        params = []

        if notified is not None:
            query += " AND a.notified = ?"
            params.append(notified)

        query += " ORDER BY a.created_at DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        rows = cursor.fetchall()

        return [dict(row) for row in rows]

    def count_alerts(self, notified: Optional[bool] = None) -> int:
        """Count alerts."""
        if notified is None:
            return self.conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM alerts WHERE notified = ?", (notified,)).fetchone()[0]

    def mark_alert_notified(self, alert_id: int):
        """Mark an alert as notified."""
        cursor = self.conn.cursor()
        cursor.execute("UPDATE alerts SET notified = 1 WHERE id = ?", (alert_id,))
        self.conn.commit()

    def find_duplicate_by_hash(self, phash: str, threshold: int = 5) -> Optional[int]:
        """Find duplicate items by perceptual hash."""
        cursor = self.conn.cursor()

        # This is a simple exact match; for hamming distance, we'd need custom function
        cursor.execute("""
            SELECT item_id FROM market_images WHERE phash = ?
        """, (phash,))

        row = cursor.fetchone()
        return row[0] if row else None

    def close(self):
        """Close database connection."""
        self.conn.close()
        log.info("Database connection closed")


# Global database instance
db = Database()
