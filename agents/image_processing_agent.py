"""
Görüntü İşleme Ajanı — Ham fotoğrafları modele hazır hale getirir.

SOLID — SRP: Sadece görüntü ön işlemeden sorumludur.
SOLID — LSP: AgentInterface'i tam olarak uygular, davranışı bozmaz.
"""

import os
from PIL import Image
import torch
from torchvision import transforms

from interfaces.agent_interface import AgentInterface
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

# EfficientNet için standart ImageNet normalizasyonu
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class ImageProcessingAgent(AgentInterface):
    """
    İndirilen görüntüleri yeniden boyutlandırır, normalize eder
    ve modele beslenecek tensor'lara dönüştürür.
    """

    def __init__(self) -> None:
        self._transform = transforms.Compose([
            transforms.Resize(Config.IMAGE_SIZE),
            transforms.CenterCrop(Config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
        ])

    @property
    def name(self) -> str:
        return "ImageProcessingAgent"

    def run(self, context: dict) -> dict:
        logger.info("%s başlatıldı.", self.name)
        downloaded: dict[str, list[str]] = context.get("downloaded_images", {})
        processed: dict[str, list[dict]] = {}

        for species, paths in downloaded.items():
            processed[species] = []
            for path in paths:
                result = self._process_single_image(path)
                if result:
                    processed[species].append(result)

            logger.info("  %s → %d görüntü işlendi.", species, len(processed[species]))

        context["processed_images"] = processed
        logger.info("%s tamamlandı.", self.name)
        return context

    def preprocess(self, image_path: str) -> torch.Tensor | None:
        """
        Tek bir görüntüyü tensor'a dönüştürür.
        Dışarıdan test edilebilir public metod.
        """
        try:
            image = Image.open(image_path).convert("RGB")
            return self._transform(image).unsqueeze(0)  # batch boyutu ekle
        except (OSError, ValueError) as exc:
            logger.warning("Görüntü işlenemedi (%s): %s", image_path, exc)
            return None

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    def _process_single_image(self, path: str) -> dict | None:
        tensor = self.preprocess(path)
        if tensor is None:
            return None
        return {"path": path, "tensor": tensor}
