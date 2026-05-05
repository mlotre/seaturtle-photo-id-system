"""
Veri Toplama Ajanı — Kaggle'dan indirilen yerel veri setini okur ve sisteme dahil eder.

SOLID — SRP: Sadece verileri diskten okuyup context'e aktarmaktan sorumludur.
SOLID — OCP: İnternet yerine yerel klasör kullanacak şekilde içeriği değiştirildi,
             ancak pipeline'daki diğer ajanların (ImageProcessing vb.) koduna dokunulmadı.
"""

import os
from interfaces.agent_interface import DataCollectionAgentInterface
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class DataCollectionAgent(DataCollectionAgentInterface):
    """Yerel Kaggle veri setindeki kaplumbağa kafa (head) fotoğraflarını okur."""

    def __init__(self) -> None:
        # Hata mesajından gördüğümüz üzere Config.DATA_DIR aslında 'data/turtle_images'
        # Kaggle dosyalarını arayacağı tam yol: data/turtle_images/kaggle_dataset
        self._dataset_path = os.path.join(Config.DATA_DIR, "kaggle_dataset")

    @property
    def name(self) -> str:
        return "DataCollectionAgent (Kaggle Local)"

    def run(self, context: dict) -> dict:
        logger.info("%s baslatildi. Yerel veri seti taranıyor...", self.name)
        downloaded: dict[str, list[str]] = {}

        if not os.path.exists(self._dataset_path):
            logger.error(
                "HATA: Kaggle veri seti bulunamadi! Lutfen veri setini "
                "'%s' klasorune cikartin.", self._dataset_path
            )
            return context

        # Klasördeki t001, t002 gibi ID klasörlerini tara
        for species_folder in os.listdir(self._dataset_path):
            species_path = os.path.join(self._dataset_path, species_folder)
            
            if os.path.isdir(species_path):
                # Sadece resim dosyalarını al
                paths = [
                    os.path.join(species_path, f) 
                    for f in os.listdir(species_path) 
                    if f.lower().endswith(('.png', '.jpg', '.jpeg'))
                ]
                
                if paths:
                    downloaded[species_folder] = paths
                    # Terminalde çok fazla log akmasın diye sadece ilk birkaçını gösterebilirsin, ama şimdilik hepsi aksın
                    logger.info("  %s -> %d kafa profili goruntusu bulundu.", species_folder, len(paths))

        context["downloaded_images"] = downloaded
        logger.info("%s tamamlandi.", self.name)
        return context

    def fetch_images(self, species: str, count: int) -> list[str]:
        # AgentInterface'deki bu metot, internetten veri çekme üzerine tasarlandığı için
        # yerel veri okuma mantığında boş bırakıldı. SOLID (LSP) gereği arayüzü bozmuyoruz.
        return []