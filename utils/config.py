"""
Central configuration — Single Responsibility Principle.
Tüm ayarlar tek yerde toplanır, dağıtık magic string yoktur.
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    # iNaturalist API
    INATURALIST_API_URL: str = "https://api.inaturalist.org/v1"
    TURTLE_TAXON_ID: int = 3055          # Testudines (tüm kaplumbağalar)
    IMAGES_PER_SPECIES: int = 10
    TARGET_SPECIES: list[str] = [
        "Caretta caretta",               # Akdeniz caretta
        "Chelonia mydas",                # Yeşil deniz kaplumbağası
        "Testudo graeca",                # Tosbağa
        "Mauremys rivulata",             # Balkan su kaplumbağası
        "Trionyx triunguis",             # Nil yumuşak kabuklu kaplumbağası
    ]

    # Paths
    BASE_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR: str = os.path.join(BASE_DIR, "data", "turtle_images")
    REPORTS_DIR: str = os.path.join(BASE_DIR, "reports", "identity_cards")

    # Image processing
    IMAGE_SIZE: tuple[int, int] = (224, 224)  # EfficientNet input size

    # Model
    MODEL_NAME: str = "efficientnet_b0"
    CONFIDENCE_THRESHOLD: float = 0.60

    # Logging
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
