"""
Orchestrator Ajanı — Tüm ajanları koordine eder.

SOLID — SRP: Sadece iş akışı koordinasyonundan sorumludur.
SOLID — DIP: Somut ajan sınıflarına değil, AgentInterface'e bağlıdır.
SOLID — OCP: Yeni ajan eklemek için sadece pipeline listesini güncellemek yeter.
"""

from typing import Any

from interfaces.agent_interface import AgentInterface
from utils.logger import get_logger

logger = get_logger(__name__)


class OrchestratorAgent:
    """
    Bağımsız ajanları sırayla çalıştırır ve aralarındaki
    bağlamı (context) taşır.

    Ajanlar birbirinden haberdar değildir; yalnızca context dict'ini okuyup yazar.
    Bu tasarım ajanların bağımsız test edilmesini sağlar.
    """

    def __init__(self, pipeline: list[AgentInterface]) -> None:
        """
        Args:
            pipeline: Çalıştırılacak ajanların sıralı listesi.
                      AgentInterface tipine bağlımlıdır — DIP.
        """
        self._pipeline = pipeline

    def run(self) -> dict[str, Any]:
        """
        Pipeline'ı çalıştırır, her ajanın çıktısını bir sonrakine taşır.

        Returns:
            Tüm ajanların yazdığı birleşik context sözlüğü.
        """
        context: dict[str, Any] = {}
        logger.info("=== Orchestrator başlatıldı. %d ajan çalışacak. ===", len(self._pipeline))

        for agent in self._pipeline:
            logger.info("▶ %s çalışıyor...", agent.name)
            try:
                context = agent.run(context)
            except Exception as exc:
                logger.error("✗ %s başarısız: %s", agent.name, exc)
                raise

            logger.info("✓ %s tamamlandı.", agent.name)

        logger.info("=== Tüm ajanlar başarıyla tamamlandı. ===")
        return context
