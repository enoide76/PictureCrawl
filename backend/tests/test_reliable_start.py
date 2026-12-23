"""Stage A: configuration, model status, valuation, alerts, reports and uploads (T01-T03)."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from docx import Document
from PIL import Image
from pydantic import ValidationError

from backend.analysis.artist_matching import artist_matcher
from backend.core.config import Settings, settings
from backend.core.models import (
    ArtistCandidate,
    ConditionAnalysis,
    MarketItem,
    ModelStatus,
    ValuationResult,
)
from backend.core.pipeline import analyze_artwork
from backend.monitoring.alerting.alert_manager import AlertManager
from backend.valuation.valuation import ValuationEngine
from backend.vision.embedding_generator import (
    EmbeddingGenerator,
    ModelUnavailableError,
    embedding_generator,
)

CONDITION = ConditionAnalysis(
    craquele=False, yellowing=False, stains=False, damage_score=0, notes="synthetisch"
)
MONET = ArtistCandidate(name="Claude Monet", similarity=0.9)


def upload(client, data, path="/api/analyze-image", name="bild.png", **form):
    return client.post(path, files={"image": (name, data, "image/png")}, data=form)


class TestColdStart:
    """T01."""

    def test_example_configuration_loads(self):
        example = Settings(_env_file=settings.PROJECT_ROOT / ".env.example")
        assert example.REVERSE_IMAGE_SEARCH_ENABLED is False
        assert example.DEVICE == "cpu"
        assert example.API_HOST == "127.0.0.1"

    def test_alert_module_imports_in_fresh_process(self):
        subprocess.run(
            [sys.executable, "-c", "import backend.monitoring.alerting.alert_manager"],
            cwd=settings.PROJECT_ROOT, check=True, capture_output=True
        )

    def test_paths_do_not_depend_on_working_directory(self):
        assert settings.resolve_path("data/x.db") == settings.PROJECT_ROOT / "data" / "x.db"

    def test_path_and_bytes_give_the_same_result(self, no_model, tmp_path, png):
        path = tmp_path / "bild.png"
        path.write_bytes(png)
        for image in (str(path), png):
            result = analyze_artwork(image)
            assert result.model.state == "unavailable"
            assert result.valuation.status == "open"


class TestMissingModel:
    """T02."""

    def test_no_vector_and_no_index(self, no_model):
        image = Image.new("RGB", (50, 50))
        with pytest.raises(ModelUnavailableError):
            embedding_generator.generate_embedding(image)
        with pytest.raises(ModelUnavailableError):
            embedding_generator.generate_text_embedding("oil painting")
        with pytest.raises(ModelUnavailableError):
            artist_matcher.match_artist(np.ones(512))
        assert not artist_matcher.index_path.exists()

    def test_result_is_empty_repeatable_and_stored(self, no_model, client, png):
        results = [upload(client, png).json()["result"] for _ in range(3)]
        for result in results:
            assert result["model"]["state"] == "unavailable"
            assert result["style_estimation"] is None
            assert result["artist_candidates"] == []
            assert result["authenticity_score"] is None
            assert result["valuation"] == results[0]["valuation"]
            assert result["valuation"]["estimated_value"] is None
            assert client.get(f"/api/analyses/{result['analysis_id']}").json() == result

    def test_failure_on_one_image_is_reported(self, stub_model, monkeypatch, png):
        def fail(self, image):
            raise RuntimeError("out of memory")
        monkeypatch.setattr(EmbeddingGenerator, "_encode_image", fail)

        result = analyze_artwork(png)
        assert result.model.state == "error"
        assert "out of memory" in result.model.detail
        assert result.valuation.status == "open"

    def test_no_alert_without_model(self, no_model, db, png):
        item = MarketItem(id=1, source="x", url="https://x.test", title="x", price=1)
        assert AlertManager().evaluate_item(item, analyze_artwork(png)) == []

    def test_scan_works_without_model(self, no_model, client):
        assert client.post("/api/monitoring/run-scan").json()["items_new"] == 4


class TestArtistIndex:
    """An index is only reused if its origin is documented."""

    def test_verified_index_is_reused(self, stub_model, monkeypatch):
        artist_matcher.match_artist(embedding_generator.generate_text_embedding("a"))
        monkeypatch.setattr(artist_matcher, "index", None)
        monkeypatch.setattr(
            artist_matcher, "_create_index", lambda: pytest.fail("index was rebuilt")
        )
        assert artist_matcher.match_artist(embedding_generator.generate_text_embedding("a"))

    def test_unverified_index_is_set_aside(self, stub_model):
        artist_matcher.index_path.write_bytes(b"old index")
        artist_matcher.match_artist(embedding_generator.generate_text_embedding("a"))

        info = json.loads(artist_matcher.index_info_path.read_text(encoding="utf-8"))
        assert info["model"] == settings.VISION_MODEL
        kept = list(artist_matcher.index_path.parent.glob("*.ungeprueft-*.faiss"))
        assert [path.read_bytes() for path in kept] == [b"old index"]


class TestValuation:
    """T03."""

    def value(self, engine=None, candidates=()):
        return (engine or ValuationEngine()).estimate_value(
            list(candidates), "Landscape", "Impressionism", CONDITION, 90
        )

    def engine_with(self, tmp_path, count, **extra):
        path = tmp_path / "prices.json"
        path.write_text(json.dumps([
            {"artist": "Claude Monet", "price_realized_eur": 5000, **extra} for _ in range(count)
        ]), encoding="utf-8")
        return ValuationEngine(path)

    def test_450_euro_case_stays_open_without_alert(self):
        value = self.value()
        assert value.status == "open"
        assert value.comparable_sales == 0
        assert value.estimated_value is value.min is value.max is None

        item = MarketItem(id=1, source="x", url="https://x.test", title="x", price=450)
        assert AlertManager()._check_bargain(item, SimpleNamespace(valuation=value)) is None

    def test_sample_prices_are_not_evidence(self):
        value = self.value(candidates=[MONET])
        assert value.status == "open"
        assert "sample_data_excluded" in value.reason_codes

    def test_documented_sales_give_a_value_and_an_alert(self, tmp_path):
        documented = {"data_origin": "documented", "source_url": "https://auction.test/1"}

        few = self.value(self.engine_with(tmp_path, 2, **documented), [MONET])
        assert few.status == "open"
        assert few.reason_codes == ["too_few_comparable_sales"]
        assert few.comparable_sales == 2

        enough = self.value(self.engine_with(tmp_path, 3, **documented), [MONET])
        assert enough.status == "estimated"
        item = MarketItem(id=1, source="x", url="https://x.test", title="x", price=450)
        alert = AlertManager()._check_bargain(item, SimpleNamespace(valuation=enough))
        assert alert.alert_level == "critical"

    def test_open_value_cannot_carry_amounts(self):
        with pytest.raises(ValidationError):
            ValuationResult(status="open", estimated_value=5000, rationale="x")
        with pytest.raises(ValidationError):
            ValuationResult(status="estimated", rationale="x")


class TestReports:
    """T03 and T07: reports come from the stored analysis."""

    @pytest.fixture
    def analysis(self, no_model, client, png):
        # The note must appear as text. ReportLab would otherwise read the tag.
        return upload(client, png, notes='Fund <b>&</b> <img src="/etc/hostname"/>').json()["result"]

    def report(self, client, analysis, format):
        created = client.post(f"/api/analyses/{analysis['analysis_id']}/report?format={format}")
        assert created.status_code == 200
        return client.get(created.json()["download_url"])

    def test_docx(self, client, analysis, tmp_path):
        path = tmp_path / "bericht.docx"
        path.write_bytes(self.report(client, analysis, "docx").content)
        text = "\n".join(p.text for p in Document(str(path)).paragraphs)
        assert "Marktwert offen" in text
        assert "€" not in text
        assert analysis["analysis_id"] in text

    def test_pdf(self, client, analysis, monkeypatch):
        from reportlab import rl_config
        monkeypatch.setattr(rl_config, "pageCompression", 0)
        response = self.report(client, analysis, "pdf")
        assert response.headers["content-type"] == "application/pdf"
        assert response.content.startswith(b"%PDF")
        assert b"Marktwert offen" in response.content
        assert analysis["analysis_id"].encode() in response.content
        assert b"/etc/hostname" in response.content

    def test_unknown_format_and_analysis(self, client, analysis):
        assert client.post(f"/api/analyses/{analysis['analysis_id']}/report?format=exe").status_code == 422
        assert client.post("/api/analyses/unbekannt/report").status_code == 404

    def test_download_never_serves_other_files(self, client, tmp_path):
        secret = tmp_path / "geheim.txt"
        secret.write_text("geheim", encoding="utf-8")
        for url in (
            f"/api/reports/download?path={secret}",
            "/api/reports/..%2F..%2F.env.example/download",
            f"/api/reports/{str(secret).replace('/', '%2F')}/download",
            "/app/..%2F.env.example",
        ):
            response = client.get(url)
            assert response.status_code == 404, url
            assert "geheim" not in response.text


class TestUploads:
    """Both upload routes reject bad files with an error status."""

    @pytest.mark.parametrize("path", ["/api/analyze-image", "/api/analyze-and-report"])
    def test_rejects_unreadable_wrong_and_large_files(self, client, path, monkeypatch, png):
        assert upload(client, b"hallo", path).status_code == 400
        assert upload(client, png[:80], path).status_code == 400

        import io
        gif = io.BytesIO()
        Image.new("RGB", (5, 5)).save(gif, "GIF")
        assert upload(client, gif.getvalue(), path).status_code == 400

        monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 0)
        assert upload(client, png, path).status_code == 413


def test_undelivered_notification_stays_open(db, monkeypatch):
    """T07: a channel that did not deliver must not close the alert."""
    monkeypatch.setattr(settings, "ALERT_EMAIL_ENABLED", True)
    run = db.start_scan_run("k", "x", "live", None)
    item = MarketItem(source="x", url="https://x.test", title="x", price=1)
    item.id, _ = db.record_observation(item, run)
    analysis = SimpleNamespace(
        model=ModelStatus(state="ready", name="m", device="cpu"),
        style_estimation=SimpleNamespace(epoch="Impressionism"),
        valuation=ValuationEngine().open_value(["no_comparable_sales"]),
        authenticity_score=50,
    )
    alert, = AlertManager().evaluate_item(item, analysis)
    assert alert.id is not None
    assert AlertManager().send_notification(alert, item) is False
    assert db.count_alerts(notified=False) == 1
