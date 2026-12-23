"""
Shared test setup.

Tests never touch the project's own database, reports, logs or index: the
paths are redirected before the first backend module is imported.
"""
import hashlib
import io
import os
import tempfile
from pathlib import Path

_WORK_DIR = Path(tempfile.mkdtemp(prefix="gemaeldeagent-tests-"))
os.environ.update(
    DATABASE_URL=f"sqlite:///{_WORK_DIR / 'test.db'}",
    LOG_FILE=str(_WORK_DIR / "test.log"),
    REPORT_OUTPUT_DIR=str(_WORK_DIR / "reports"),
    MONITORING_ENABLED="true",
    MOCK_MARKETPLACES="true",
)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from backend.analysis.artist_matching import artist_matcher  # noqa: E402
from backend.api import main  # noqa: E402
from backend.core.database import Database  # noqa: E402
from backend.monitoring import scanner  # noqa: E402
from backend.monitoring.alerting import alert_manager as alerting  # noqa: E402
from backend.vision.embedding_generator import EmbeddingGenerator, embedding_generator  # noqa: E402
from backend.vision.style_classifier import style_classifier  # noqa: E402


@pytest.fixture
def db(tmp_path, monkeypatch):
    """Fresh database, used by API, scanner and alerts."""
    database = Database(str(tmp_path / "market.db"))
    for module in (main, scanner, alerting):
        monkeypatch.setattr(module, "db", database)
    yield database
    database.close()


@pytest.fixture
def client(db):
    """API client on a fresh database."""
    return TestClient(main.app)


@pytest.fixture
def fresh_model_state(tmp_path, monkeypatch):
    """Reset everything derived from the model, with the index in a temporary folder."""
    monkeypatch.setattr(embedding_generator, "_state", "not_loaded")
    monkeypatch.setattr(embedding_generator, "_detail", None)
    monkeypatch.setattr(style_classifier, "epoch_embeddings", {})
    monkeypatch.setattr(style_classifier, "style_embeddings", {})
    monkeypatch.setattr(artist_matcher, "index", None)
    monkeypatch.setattr(artist_matcher, "index_path", tmp_path / "artist_embeddings.faiss")
    monkeypatch.setattr(artist_matcher, "index_info_path", tmp_path / "artist_embeddings.meta.json")


@pytest.fixture
def no_model(fresh_model_state, monkeypatch):
    """The model cannot be loaded."""
    def fail(self):
        raise OSError("model files missing (test)")
    monkeypatch.setattr(EmbeddingGenerator, "_load_model", fail)


def _stub_vector(data: bytes) -> np.ndarray:
    """Repeatable positive vector derived from the input, without any meaning."""
    seed = int.from_bytes(hashlib.sha256(data).digest()[:8], "big")
    return np.random.default_rng(seed).random(512)


@pytest.fixture
def stub_model(fresh_model_state, monkeypatch):
    """Stand-in for a loaded model. Says nothing about the quality of real results."""
    monkeypatch.setattr(EmbeddingGenerator, "_load_model", lambda self: None)
    monkeypatch.setattr(
        EmbeddingGenerator, "_encode_image", lambda self, image: _stub_vector(image.tobytes())
    )
    monkeypatch.setattr(
        EmbeddingGenerator, "_encode_text", lambda self, text: _stub_vector(text.encode("utf-8"))
    )


@pytest.fixture
def png() -> bytes:
    """A small valid PNG."""
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), (100, 150, 90)).save(buffer, "PNG")
    return buffer.getvalue()
