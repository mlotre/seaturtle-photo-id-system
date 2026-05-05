"""
Giriş noktası — Sistemi başlatır.

Kullanım:
    python main.py
"""

from agents.orchestrator_agent import OrchestratorAgent
from agents.data_collection_agent import DataCollectionAgent
from agents.image_processing_agent import ImageProcessingAgent
from agents.classification_agent import ClassificationAgent
from agents.reporting_agent import ReportingAgent
from utils.logger import get_logger

logger = get_logger(__name__)


def build_pipeline() -> OrchestratorAgent:
    """
    Ajan pipeline'ını oluşturur ve Orchestrator'a verir.

    OCP prensibi: buraya yeni bir ajan eklemek sistemin geri kalanını bozmaz.
    """
    pipeline = [
        DataCollectionAgent(),
        ImageProcessingAgent(),
        ClassificationAgent(),
        ReportingAgent(),
    ]
    return OrchestratorAgent(pipeline)


def main() -> None:
    logger.info("Kaplumbağa Tür Tanımlama Sistemi başlatılıyor...")
    orchestrator = build_pipeline()
    context = orchestrator.run()

    cards = context.get("identity_card_paths", [])
    logger.info("\n✅ İşlem tamamlandı. %d kimlik kartı oluşturuldu:", len(cards))
    for card in cards:
        logger.info("   📄 %s", card)


if __name__ == "__main__":
    main()
