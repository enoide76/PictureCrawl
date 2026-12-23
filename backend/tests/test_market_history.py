"""Stage B: sources, counters, history, review marks and outages (T04, T05)."""
import sqlite3

import pytest

from backend.core.config import settings
from backend.core.database import SCHEMA_VERSION, Database
from backend.core.models import MarketItem

SCAN = "/api/monitoring/run-scan"


def scan(client, **params):
    return client.post(SCAN, params=params)


def items(client, **params):
    return client.get("/api/market/items", params=params).json()


def landscape(client):
    item_id = next(i["id"] for i in items(client)["items"] if i["external_id"] == "mock_001")
    return client.get(f"/api/market/items/{item_id}").json()


class TestSourcesAndCounters:
    """T04."""

    def test_source_filter_applies_to_the_scan(self, client):
        result = scan(client, sources="mock_auction").json()
        assert result["items_scanned"] == 1
        assert [i["external_id"] for i in items(client)["items"]] == ["mock_003"]

    def test_all_items_and_images(self, client):
        result = scan(client).json()
        assert (result["status"], result["mode"]) == ("completed", "demo")
        assert (result["items_scanned"], result["items_new"]) == (4, 4)
        found = items(client)["items"]
        assert sum(len(i["image_urls"]) for i in found) == 7
        assert {i["data_origin"] for i in found} == {"demo"}

    def test_total_is_independent_of_paging(self, client):
        scan(client)
        page = items(client, limit=1)
        assert (len(page["items"]), page["total"]) == (1, 4)
        assert page["items"][0]["image_urls"]
        assert len(landscape(client)["image_urls"]) == 2
        assert items(client, limit=1, offset=3)["items"][0]["id"] != page["items"][0]["id"]
        assert items(client, source="mock_auction")["total"] == 1

    def test_limit_counts_per_source(self, client):
        assert scan(client, max_items=1).json()["items_scanned"] == 2

    def test_every_item_shows_an_open_value(self, client):
        scan(client)
        for item in items(client)["items"]:
            assert item["market_value"]["status"] == "open"
            assert item["market_value"]["estimated_value"] is None
        assert client.get("/api/monitoring/alerts").json()["count"] == 0


class TestHistory:
    """T05."""

    def test_same_request_twice_changes_nothing(self, client, db):
        first = scan(client, run_key="A").json()
        second = scan(client, run_key="A").json()
        assert second["repeated"] is True
        assert second["runs"] == first["runs"]
        assert db.conn.execute("SELECT COUNT(*) FROM observations").fetchone()[0] == 4

    def test_same_item_twice_in_one_run(self, db):
        run = db.start_scan_run("k", "x", "live", None)
        item = MarketItem(source="x", external_id="1", url="https://x.test", title="x", price=5)
        assert db.record_observation(item, run)[1] == "new"
        assert db.record_observation(item, run)[1] == "repeated"

    def test_price_change_keeps_id_and_both_prices(self, client):
        scan(client)
        before = landscape(client)
        assert scan(client).json()["items_unchanged"] == 4

        result = scan(client, scenario="price_drop").json()
        assert (result["items_new"], result["items_changed"], result["items_unchanged"]) == (0, 1, 3)

        after = landscape(client)
        assert after["id"] == before["id"]
        assert items(client)["total"] == 4
        assert [(p["price"], p["observations"]) for p in after["price_history"]] == [(450, 2), (320, 1)]
        assert after["price"] == 320
        assert after["price_change"] == {
            "previous": 450, "current": 320, "currency": "EUR", "difference": -130, "percent": -28.9
        }

    def test_changed_url_is_still_the_same_item(self, db):
        def seen(run_key, **fields):
            item = MarketItem(source="x", title="x", price=5, **fields)
            return db.record_observation(item, db.start_scan_run(run_key, "x", "live", None))
        first, _ = seen("a", external_id="1", url="https://x.test/a")
        second, _ = seen("b", external_id="1", url="https://x.test/b")
        assert first == second
        with pytest.raises(ValueError):
            seen("c", external_id="2", url="https://x.test/b")

    def test_currency_change_gives_no_difference(self, client, db):
        for key, currency in (("a", "EUR"), ("b", "CHF")):
            run = db.start_scan_run(key, "x", "live", None)
            db.record_observation(
                MarketItem(source="x", url="https://x.test", title="x", price=5, currency=currency), run
            )
        item = items(client)["items"][0]
        assert item["currency"] == "CHF"
        assert item["price_change"] is None


class TestOutage:
    """An outage is neither an empty market nor a sale."""

    def test_partial_outage_keeps_known_items(self, client):
        scan(client)
        before = landscape(client)
        response = scan(client, scenario="source_down")
        result = response.json()
        assert response.status_code == 200
        assert (result["success"], result["status"]) == (False, "partial")
        assert {r["source"]: r["status"] for r in result["runs"]} == {
            "mock_marketplace": "failed", "mock_auction": "completed"
        }
        assert landscape(client) == before

        runs = client.get("/api/monitoring/runs").json()
        failed = [r for r in runs if r["status"] == "failed"]
        assert len(failed) == 1
        assert "Abruf fehlgeschlagen" in failed[0]["error"]

    def test_complete_outage_is_an_error(self, client):
        response = scan(client, sources="mock_marketplace", scenario="source_down")
        assert response.status_code == 502
        assert response.json()["status"] == "failed"

    def test_failed_run_can_be_retried(self, client):
        scan(client, sources="mock_marketplace", scenario="source_down", run_key="A")
        retry = scan(client, sources="mock_marketplace", run_key="A").json()
        assert (retry["status"], retry["items_new"], retry["error"]) == ("completed", 3, None)

    def test_disabled_missing_and_unknown_sources(self, client, db, monkeypatch):
        assert scan(client, sources="ebay").status_code == 400
        assert scan(client, scenario="x").status_code == 400
        monkeypatch.setattr(settings, "MOCK_MARKETPLACES", False)
        assert scan(client).status_code == 501
        monkeypatch.setattr(settings, "MONITORING_ENABLED", False)
        assert scan(client).status_code == 403
        assert db.count_market_items() == 0
        assert db.get_scan_runs() == []


class TestReview:
    """A review mark needs no valuation and survives further scans."""

    def test_mark_filter_and_close(self, client):
        scan(client)
        url = f"/api/market/items/{landscape(client)['id']}/review"
        review = client.put(url, json={"note": " Rückseite prüfen ", "due_date": "2027-01-10"})
        assert review.status_code == 200

        scan(client, scenario="price_drop")
        marked = items(client, marked=True)
        assert (marked["total"], items(client, marked=False)["total"]) == (1, 3)
        assert marked["items"][0]["review"]["note"] == "Rückseite prüfen"
        assert marked["items"][0]["review"]["due_date"] == "2027-01-10"
        assert client.get("/api/stats/overview").json()["marked_items"] == 1

        client.put(url, json={"status": "closed", "note": "erledigt"})
        assert items(client, marked=True)["total"] == 0
        assert landscape(client)["review"]["note"] == "erledigt"

    def test_unknown_item(self, client):
        assert client.put("/api/market/items/99/review", json={}).status_code == 404
        assert client.get("/api/market/items/99").status_code == 404


class TestMigration:
    """Existing databases are backed up and keep their data."""

    @pytest.fixture
    def old_db(self, tmp_path):
        """A database as written by commit 262dc237."""
        path = tmp_path / "alt.db"
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE market_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, url TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL, description TEXT, price REAL NOT NULL, currency TEXT DEFAULT 'EUR',
                seller TEXT, location TEXT, timestamp_found TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                image_hash TEXT, analysis_json TEXT, is_artwork BOOLEAN DEFAULT 0
            );
            CREATE TABLE market_images (
                id INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER NOT NULL, image_url TEXT NOT NULL,
                phash TEXT, FOREIGN KEY (item_id) REFERENCES market_items (id) ON DELETE CASCADE
            );
            CREATE TABLE alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT, item_id INTEGER NOT NULL, alert_level TEXT NOT NULL,
                reason TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, notified BOOLEAN DEFAULT 0,
                FOREIGN KEY (item_id) REFERENCES market_items (id) ON DELETE CASCADE
            );
            INSERT INTO market_items (id, source, url, title, price, timestamp_found) VALUES
                (7, 'mock_marketplace', 'https://example.com/item/12345', 'Alt', 450, '2025-11-21 10:00:00'),
                (8, 'flohmarkt', 'https://x.test/1', 'Fremd', 20, '2025-11-21 10:00:00');
            INSERT INTO market_images (item_id, image_url) VALUES (7, 'https://example.com/images/12345_1.jpg');
        """)
        conn.close()
        return path

    def test_backup_history_and_origin(self, old_db, client, monkeypatch):
        from backend.api import main
        from backend.monitoring import scanner

        migrated = Database(str(old_db))
        for module in (main, scanner):
            monkeypatch.setattr(module, "db", migrated)

        backup, = old_db.parent.glob("alt.vor-v1-*.db")
        copy = sqlite3.connect(backup)
        assert copy.execute("SELECT COUNT(*) FROM market_items").fetchone()[0] == 2
        assert copy.execute("PRAGMA user_version").fetchone()[0] == 0
        copy.close()

        assert migrated.get_market_item(8)["data_origin"] == "unknown"

        scan(client, scenario="price_drop")
        item = client.get("/api/market/items/7").json()
        assert item["external_id"] == "mock_001"
        assert [p["price"] for p in item["price_history"]] == [450, 320]
        assert item["price_history"][0]["observed_at"].startswith("2025-11-21T10:00:00")
        assert len(item["image_urls"]) == 2
        assert items(client)["total"] == 5
        migrated.close()

        Database(str(old_db)).close()
        assert len(list(old_db.parent.glob("alt.vor-v1-*.db"))) == 1

    def test_failed_migration_leaves_the_database_unchanged(self, old_db, monkeypatch):
        def fail(self, *args):
            raise RuntimeError("abgebrochen")
        monkeypatch.setattr(Database, "_insert_observation", fail)
        with pytest.raises(RuntimeError):
            Database(str(old_db))

        conn = sqlite3.connect(old_db)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 0
        assert "data_origin" not in [r[1] for r in conn.execute("PRAGMA table_info(market_items)")]
        conn.close()

    def test_newer_database_is_refused(self, tmp_path):
        path = tmp_path / "neu.db"
        conn = sqlite3.connect(path)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
        conn.close()
        with pytest.raises(RuntimeError):
            Database(str(path))
