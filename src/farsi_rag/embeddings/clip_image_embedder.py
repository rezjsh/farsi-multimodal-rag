"""CLIP image embedder (shared image/text space).

CLIP's text tower is English-centric, so Persian text queries are matched to images
mainly through the caption/OCR text index; CLIP adds visual similarity on top.
"""

from __future__ import annotations

from PIL import Image

from farsi_rag.logging import get_logger

logger = get_logger(__name__)


class ClipImageEmbedder:
    """Wraps a Hugging Face CLIP model."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32") -> None:
        self.name = model_name
        self._model = None
        self._processor = None

    def _load(self):  # noqa: ANN202
        if self._model is None:
            from transformers import CLIPModel, CLIPProcessor

            logger.info("loading CLIP model %s", self.name)
            self._model = CLIPModel.from_pretrained(self.name).eval()
            self._processor = CLIPProcessor.from_pretrained(self.name)
        return self._model, self._processor

    def load(self) -> None:
        """Force-load the model."""
        self._load()

    @staticmethod
    def _norm(t):  # noqa: ANN001, ANN205
        return t / t.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    def embed_images(self, paths: list[str]) -> list[list[float]]:
        """Embed image files."""
        import torch

        if not paths:
            return []
        model, proc = self._load()
        images = [Image.open(p).convert("RGB") for p in paths]
        with torch.no_grad():
            feats = model.get_image_features(**proc(images=images, return_tensors="pt"))
        return self._norm(feats).cpu().tolist()

    def embed_text(self, text: str) -> list[float]:
        """Embed a text query into the CLIP space."""
        import torch

        model, proc = self._load()
        with torch.no_grad():
            feats = model.get_text_features(
                **proc(text=[text], return_tensors="pt", padding=True, truncation=True)
            )
        return self._norm(feats).cpu().tolist()[0]
