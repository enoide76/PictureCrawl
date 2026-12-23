"""
Embedding generation using CLIP or similar vision models.

There is no substitute for a missing model: if the model cannot be loaded or
fails on an image, callers get ``ModelUnavailableError`` instead of a vector.
"""
import threading
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image

from backend.core.config import settings
from backend.core.logging import log
from backend.core.models import ModelStatus


class ModelUnavailableError(RuntimeError):
    """The vision model could not be loaded or did not produce a result."""


class EmbeddingGenerator:
    """Generates embeddings for images and texts. The model is loaded on first use."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize embedding generator without loading the model.

        Args:
            model_name: Model identifier (e.g., 'openai/clip-vit-base-patch32')
            device: Device to use ('cuda', 'mps', 'cpu')
        """
        self.model_name = model_name or settings.VISION_MODEL
        self.device = device or settings.DEVICE
        self.model = None
        self.processor = None
        self.revision: Optional[str] = None
        self._state = "not_loaded"
        self._detail: Optional[str] = None
        self._lock = threading.Lock()

    def status(self) -> ModelStatus:
        """Report the model state without triggering a load."""
        return ModelStatus(
            state=self._state,
            name=self.model_name,
            device=self.device,
            revision=self.revision,
            detail=self._detail
        )

    def ensure_ready(self):
        """
        Load the model if needed.

        A failed load is remembered until the process restarts, so that a
        missing model does not slow down every single image.

        Raises:
            ModelUnavailableError: If the model cannot be loaded
        """
        with self._lock:
            if self._state == "not_loaded":
                log.info(f"Loading model {self.model_name} on {self.device}")
                try:
                    self._load_model()
                    self._state = "ready"
                    log.info(f"Model loaded successfully: {self.model_name}")
                except Exception as e:
                    self.model = None
                    self.processor = None
                    self._state = "unavailable"
                    self._detail = f"{type(e).__name__}: {e}"[:300]
                    log.error(f"Failed to load model {self.model_name}: {e}")

        if self._state != "ready":
            raise ModelUnavailableError(self._detail or "Model not loaded")

    def _load_model(self):
        """Load the vision model and processor."""
        from transformers import CLIPModel, CLIPProcessor

        cache_dir = str(settings.resolve_path(settings.MODEL_CACHE_DIR))
        self.processor = CLIPProcessor.from_pretrained(self.model_name, cache_dir=cache_dir)
        self.model = CLIPModel.from_pretrained(self.model_name, cache_dir=cache_dir)
        self.model.to(self.device)
        self.model.eval()
        self.revision = getattr(self.model.config, "_commit_hash", None)

    def _encode_image(self, image: Image.Image) -> np.ndarray:
        """Run the image encoder."""
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            return self.model.get_image_features(**inputs).cpu().numpy().squeeze()

    def _encode_text(self, text: str) -> np.ndarray:
        """Run the text encoder."""
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            return self.model.get_text_features(**inputs).cpu().numpy().squeeze()

    def _generate(self, encode, value, normalize: bool) -> np.ndarray:
        """Encode a value and turn every inference error into ModelUnavailableError."""
        self.ensure_ready()
        try:
            embedding = encode(value)
            norm = np.linalg.norm(embedding)
            if not np.isfinite(norm) or norm == 0:
                raise ValueError("model returned an unusable vector")
        except Exception as e:
            log.error(f"Failed to generate embedding: {e}")
            raise ModelUnavailableError(f"{type(e).__name__}: {e}"[:300]) from e

        return embedding / norm if normalize else embedding

    def generate_embedding(
        self,
        image: Union[Image.Image, str, Path],
        normalize: bool = True
    ) -> np.ndarray:
        """
        Generate embedding vector for an image.

        Args:
            image: PIL Image or path to image file
            normalize: Whether to normalize the embedding to unit length

        Returns:
            Embedding vector as numpy array

        Raises:
            ModelUnavailableError: If no model result is available
        """
        if isinstance(image, (str, Path)):
            from backend.vision.image_processor import processor as img_processor
            image = img_processor.load_image(image)

        return self._generate(self._encode_image, image, normalize)

    def generate_text_embedding(self, text: str, normalize: bool = True) -> np.ndarray:
        """
        Generate embedding for text (useful for text-to-image search).

        Args:
            text: Input text
            normalize: Whether to normalize the embedding

        Returns:
            Embedding vector as numpy array

        Raises:
            ModelUnavailableError: If no model result is available
        """
        return self._generate(self._encode_text, text, normalize)

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.

        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector

        Returns:
            Cosine similarity score (0 to 1)
        """
        # Ensure embeddings are normalized
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 > 0:
            embedding1 = embedding1 / norm1
        if norm2 > 0:
            embedding2 = embedding2 / norm2

        similarity = np.dot(embedding1, embedding2)

        # Clip to [0, 1] range
        similarity = np.clip(similarity, 0.0, 1.0)

        return float(similarity)

    def batch_generate_embeddings(
        self,
        images: list[Union[Image.Image, str, Path]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Generate embeddings for multiple images in batches.

        Args:
            images: List of PIL Images or paths
            batch_size: Batch size for processing

        Returns:
            Array of embeddings (N, embedding_dim)
        """
        embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_embeddings = [self.generate_embedding(img) for img in batch]
            embeddings.extend(batch_embeddings)

        return np.array(embeddings)


# Global embedding generator instance (the model itself is loaded on first use)
embedding_generator = EmbeddingGenerator()
