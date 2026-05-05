"""
Sınıflandırma Ajanı — Her görüntü için tür tahmini yapar.

SOLID — SRP: Sadece sınıflandırma sorumluluğu taşır.
SOLID — DIP: TurtleClassifier'a constructor injection ile bağlıdır.
"""

from agents.image_processing_agent import ImageProcessingAgent
from models.turtle_classifier import TurtleClassifier
from interfaces.agent_interface import ClassificationAgentInterface
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)


class ClassificationAgent(ClassificationAgentInterface):
    """
    İşlenmiş görüntüler üzerinde tür sınıflandırması gerçekleştirir.
    """

    def __init__(
        self,
        classifier: TurtleClassifier | None = None,
        processor: ImageProcessingAgent | None = None,
    ) -> None:
        # Dependency Injection: dışarıdan mock verilebilir → test kolaylaşır
        self._classifier = classifier or TurtleClassifier()
        self._processor = processor or ImageProcessingAgent()

    @property
    def name(self) -> str:
        return "ClassificationAgent"

    def run(self, context: dict) -> dict:
        logger.info("%s baslatildi.", self.name)
        processed: dict[str, list[dict]] = context.get("processed_images", {})
        results: list[dict] = []

        for true_species, image_list in processed.items():
            for item in image_list:
                # DÜZELTME (Optimizasyon): 
                # Görüntüyü diskten baştan okumak (self.classify) yerine, 
                # önceki ajanın RAM'de (context içinde) hazırladığı tensörü doğrudan kullanıyoruz.
                tensor = item.get("tensor")
                
                if tensor is not None:
                    prediction = self._classifier.predict(tensor)
                else:
                    # Beklenmedik bir durumda tensör gelmezse eski metoda (fallback) dön
                    prediction = self.classify(item["path"])
                
                top_species, confidence = self._top_prediction(prediction)

                results.append({
                    "image_path": item["path"],
                    "true_species": true_species,
                    "predicted_species": top_species,
                    "confidence": confidence,
                    "all_scores": prediction,
                    "low_confidence": confidence < Config.CONFIDENCE_THRESHOLD,
                })

        context["classification_results"] = results
        self._log_summary(results)
        logger.info("%s tamamlandi.", self.name)
        return context

    def classify(self, image_path: str) -> dict[str, float]:
        """Tek görüntü için tür olasılık dağılımı döner."""
        tensor = self._processor.preprocess(image_path)
        if tensor is None:
            return {}
        return self._classifier.predict(tensor)

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _top_prediction(scores: dict[str, float]) -> tuple[str, float]:
        if not scores:
            return "unknown", 0.0
        top = max(scores, key=scores.get)
        return top, scores[top]

    @staticmethod
    def _log_summary(results: list[dict]) -> None:
        total = len(results)
        low = sum(1 for r in results if r["low_confidence"])
        logger.info(
            "  Toplam: %d goruntu | Dusuk guven: %d (%d%%)",
            total, low, int(low / total * 100) if total else 0,
        )
