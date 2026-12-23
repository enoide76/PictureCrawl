"""
Artist matching using embedding similarity search with FAISS.
"""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import ArtistCandidate
from backend.vision.embedding_generator import embedding_generator


class ArtistMatcher:
    """
    Matches artworks to known artists using embedding similarity.

    Uses FAISS for efficient nearest neighbor search in embedding space.
    """

    def __init__(
        self,
        metadata_path: Optional[Path] = None,
        index_path: Optional[Path] = None
    ):
        """
        Initialize artist matcher.

        Args:
            metadata_path: Path to artist metadata JSON file
            index_path: Path to FAISS index file (optional, will be created if not exists)
        """
        self.metadata_path = metadata_path or (
            settings.EMBEDDINGS_DIR / "artist_metadata.json"
        )
        self.index_path = index_path or (
            settings.EMBEDDINGS_DIR / "artist_embeddings.faiss"
        )

        # Records which model and which profiles an index was built from
        self.index_info_path = self.index_path.with_suffix(".meta.json")

        self.artists = []
        self.index = None
        self.embedding_dim = settings.EMBEDDING_DIM

        self._load_metadata()

    def _load_metadata(self):
        """Load artist metadata from JSON file."""
        if not self.metadata_path.exists():
            log.warning(f"Artist metadata not found at {self.metadata_path}")
            self.artists = []
            return

        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.artists = json.load(f)

        log.info(f"Loaded {len(self.artists)} artist records")

    def _index_info(self) -> dict:
        """Describe the model and profiles that the current index must match."""
        profiles = json.dumps(self.artists, sort_keys=True, ensure_ascii=False)
        return {
            "model": embedding_generator.model_name,
            "model_revision": embedding_generator.revision,
            "dimension": self.embedding_dim,
            "artists": len(self.artists),
            "profiles_sha256": hashlib.sha256(profiles.encode("utf-8")).hexdigest(),
        }

    def _ensure_index(self):
        """
        Load the stored index or build it on first use.

        An index without matching origin data may contain random vectors from
        an earlier version. It is moved aside, not used and not deleted.

        Raises:
            ModelUnavailableError: If the model is not available
        """
        embedding_generator.ensure_ready()
        if self.index is not None:
            return

        if self.index_path.exists():
            try:
                info = json.loads(self.index_info_path.read_text(encoding="utf-8"))
                if info == self._index_info():
                    index = faiss.read_index(str(self.index_path))
                    if index.ntotal == len(self.artists) and index.d == self.embedding_dim:
                        self.index = index
                        log.info(f"Loaded FAISS index from {self.index_path}")
                        return
            except Exception as e:
                log.warning(f"Stored FAISS index cannot be verified: {e}")

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            backup = self.index_path.with_name(f"{self.index_path.stem}.ungeprueft-{stamp}.faiss")
            self.index_path.rename(backup)
            log.warning(f"Unverified FAISS index moved to {backup}")

        # Create new index
        log.info("Creating new FAISS index...")
        self._create_index()

    def _create_index(self):
        """Create FAISS index from artist metadata."""
        if not self.artists:
            log.warning("No artists loaded, creating empty index")
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            return

        # Generate embeddings for each artist's representative works
        embeddings = []

        for artist in self.artists:
            # Generate embedding from text description
            text = (
                f"{artist['artist_name']} painting in {artist['style']} style, "
                f"{artist['epoch']} period, {artist['signature_style']}"
            )

            embedding = embedding_generator.generate_text_embedding(text)
            embeddings.append(embedding)

        embeddings_array = np.array(embeddings, dtype=np.float32)

        # Create FAISS index
        index = faiss.IndexFlatL2(self.embedding_dim)
        index.add(embeddings_array)
        self.index = index

        # Save index
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(self.index_path))
        self.index_info_path.write_text(
            json.dumps(self._index_info(), indent=2), encoding="utf-8"
        )

        log.info(f"Created FAISS index with {len(embeddings)} artist embeddings")

    def match_artist(
        self,
        image_embedding: np.ndarray,
        top_k: int = 5,
        min_similarity: float = 0.0
    ) -> List[ArtistCandidate]:
        """
        Find artists most similar to the given image embedding.

        Args:
            image_embedding: Image embedding vector
            top_k: Number of top matches to return
            min_similarity: Minimum similarity threshold (0-1)

        Returns:
            List of ArtistCandidate objects
        """
        if len(self.artists) == 0:
            log.warning("No artist profiles available")
            return []

        self._ensure_index()

        # Ensure embedding is the right shape
        if len(image_embedding.shape) == 1:
            query_embedding = image_embedding.reshape(1, -1).astype(np.float32)
        else:
            query_embedding = image_embedding.astype(np.float32)

        # Search in FAISS index
        k = min(top_k, len(self.artists))
        distances, indices = self.index.search(query_embedding, k)

        # Convert L2 distances to similarities
        # L2 distance to cosine similarity approximation
        # For normalized vectors: similarity ≈ 1 - (distance^2 / 2)
        distances = distances[0]  # Get first query result
        indices = indices[0]

        candidates = []

        for idx, distance in zip(indices, distances):
            if idx == -1:  # Invalid index
                continue

            artist = self.artists[idx]

            # Convert L2 distance to similarity (approximate)
            # For normalized vectors, cosine_sim ≈ 1 - (L2_dist^2 / 2)
            similarity = max(0.0, 1.0 - (distance / 2.0))

            if similarity < min_similarity:
                continue

            candidate = ArtistCandidate(
                name=artist["artist_name"],
                similarity=float(similarity),
                epoch=artist.get("epoch"),
                style=artist.get("style")
            )

            candidates.append(candidate)

        log.info(f"Found {len(candidates)} artist matches")
        return candidates

    def match_by_style_and_epoch(
        self,
        epoch: str,
        style: str,
        max_results: int = 10
    ) -> List[dict]:
        """
        Find artists matching specific epoch and style.

        Args:
            epoch: Art epoch (e.g., "Impressionism")
            style: Art style
            max_results: Maximum number of results

        Returns:
            List of artist metadata dictionaries
        """
        matches = []

        for artist in self.artists:
            if artist.get("epoch") == epoch or artist.get("style") == style:
                matches.append(artist)

            if len(matches) >= max_results:
                break

        log.info(f"Found {len(matches)} artists for {epoch}/{style}")
        return matches

    def get_artist_by_name(self, name: str) -> Optional[dict]:
        """
        Get artist metadata by name.

        Args:
            name: Artist name

        Returns:
            Artist metadata dictionary or None
        """
        for artist in self.artists:
            if artist["artist_name"].lower() == name.lower():
                return artist

        return None

    def add_artist(
        self,
        artist_data: dict,
        embedding: Optional[np.ndarray] = None
    ):
        """
        Add a new artist to the database.

        Args:
            artist_data: Artist metadata dictionary
            embedding: Optional pre-computed embedding
        """
        # Add to metadata
        self.artists.append(artist_data)

        # Save updated metadata
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self.artists, f, indent=2, ensure_ascii=False)

        # Regenerate index
        self._create_index()

        log.info(f"Added artist: {artist_data['artist_name']}")

    def rebuild_index(self):
        """Rebuild the FAISS index from current metadata."""
        log.info("Rebuilding artist index...")
        self._create_index()


# Global artist matcher instance
artist_matcher = ArtistMatcher()
