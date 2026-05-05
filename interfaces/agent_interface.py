"""
Soyut Ajan Arayüzü — Dependency Inversion & Interface Segregation Principle.

Tüm ajanlar bu arayüzü uygular. Orchestrator somut sınıfları değil,
bu soyut arayüzü kullanır → bağımlılık tersine çevrilmiş olur.
"""

from abc import ABC, abstractmethod
from typing import Any


class AgentInterface(ABC):
    """
    Her ajanın uygulaması gereken temel sözleşme.

    SOLID — DIP: Orchestrator bu soyut tipe bağlıdır, somut sınıflara değil.
    SOLID — ISP: Arayüz minimum tutulmuştur; özel davranışlar alt sınıflarda.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Ajanın kendini tanıttığı isim."""

    @abstractmethod
    def run(self, context: dict[str, Any]) -> dict[str, Any]:
        """
        Ajanın ana iş mantığını çalıştırır.

        Args:
            context: Önceki ajanlardan gelen paylaşımlı veri sözlüğü.

        Returns:
            Güncellenmiş context sözlüğü.
        """


class DataCollectionAgentInterface(AgentInterface):
    """Veri toplama ajanlarına özgü ek sözleşme."""

    @abstractmethod
    def fetch_images(self, species: str, count: int) -> list[str]:
        """Belirtilen tür için görüntü URL'lerini getirir."""


class ClassificationAgentInterface(AgentInterface):
    """Sınıflandırma ajanlarına özgü ek sözleşme."""

    @abstractmethod
    def classify(self, image_path: str) -> dict[str, float]:
        """Görüntüden tür olasılık dağılımı döner."""
