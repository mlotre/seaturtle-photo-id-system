"""
Raporlama Ajanı — Her kaplumbağa için PDF kimlik kartı üretir.

SOLID — SRP: Sadece rapor oluşturma sorumluluğu taşır.
SOLID — OCP: Farklı çıktı formatları (HTML, JSON) için sub-class yazılabilir.
"""

import os
from fpdf import FPDF

from interfaces.agent_interface import AgentInterface
from utils.config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

SPECIES_INFO: dict[str, dict] = {
    "Caretta caretta": {
        "common_name": "Akdeniz Caretta Caretta",
        "habitat": "Akdeniz, Ege ve Karadeniz kiyilari",
        "status": "Nesli Tehlike Altinda (EN)",
        "fun_fact": "Yuzlerce kilometre acik denizde yon bulabilir.",
    },
    "Chelonia mydas": {
        "common_name": "Yesil Deniz Kaplumbagasi",
        "habitat": "Tropikal ve subtropikal okyanuslar",
        "status": "Nesli Tehlike Altinda (EN)",
        "fun_fact": "Yag dokusu yesil renk verir; adi buradan gelir.",
    },
    "Testudo graeca": {
        "common_name": "Tosbaga (Yunan Kaplumbagasi)",
        "habitat": "Kuru ve yari kurak caliliklar",
        "status": "Savunmasiz (VU)",
        "fun_fact": "100 yila kadar yasayabilir.",
    },
    "Mauremys rivulata": {
        "common_name": "Balkan Su Kaplumbagasi",
        "habitat": "Tatli su gol ve akarsulari",
        "status": "En Az Endise Verici (LC)",
        "fun_fact": "Turkiye'nin en yaygin tatli su kaplumbagasidir.",
    },
    "Trionyx triunguis": {
        "common_name": "Nil Yumusak Kabuklu Kaplumbaga",
        "habitat": "Buyuk nehirler ve kiyi lagunleri",
        "status": "Savunmasiz (VU)",
        "fun_fact": "Kabugu leatherback gibi yumusaktir, kemikli degildir.",
    },
}

class ReportingAgent(AgentInterface):
    """
    Sınıflandırma sonuçlarından her tür için PDF kimlik kartı üretir.
    """

    @property
    def name(self) -> str:
        return "ReportingAgent"

    def run(self, context: dict) -> dict:
        logger.info("%s baslatildi.", self.name)
        results: list[dict] = context.get("classification_results", [])

        by_species: dict[str, list[dict]] = {}
        for result in results:
            species = result["predicted_species"]
            by_species.setdefault(species, []).append(result)

        generated_paths = []
        for species, items in by_species.items():
            best = self._best_result(items)
            path = self._generate_identity_card(species, best)
            generated_paths.append(path)
            logger.info("  Kimlik karti olusturuldu: %s", os.path.basename(path))

        context["identity_card_paths"] = generated_paths
        logger.info("%s tamamlandi. %d kart olusturuldu.", self.name, len(generated_paths))
        return context

    def generate_card(self, species: str, result: dict) -> str:
        return self._generate_identity_card(species, result)

    # ------------------------------------------------------------------ #
    #  Private helpers                                                     #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _best_result(items: list[dict]) -> dict:
        return max(items, key=lambda x: x["confidence"])

    def _generate_identity_card(self, species: str, result: dict) -> str:
        info = SPECIES_INFO.get(species, {
            "common_name": species,
            "habitat": "Bilinmiyor",
            "status": "Bilinmiyor",
            "fun_fact": "-",
        })

        pdf = FPDF()
        pdf.add_page()

        # Başlık — Helvetica ASCII-safe
        pdf.set_fill_color(34, 85, 34)
        pdf.rect(0, 0, 210, 30, "F")
        pdf.set_font("Helvetica", "B", 18)
        pdf.set_text_color(255, 255, 255)
        pdf.set_xy(10, 8)
        pdf.cell(190, 12, "KAPLUMBAGA KIMLIK KARTI", align="C")

        pdf.set_text_color(0, 0, 0)
        pdf.set_xy(15, 38)
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, f"Tur: {species}")

        fields = [
            ("Yaygin Ad", info["common_name"]),
            ("Habitat", info["habitat"]),
            ("Koruma Durumu", info["status"]),
            ("Guven Skoru", f"{result['confidence'] * 100:.1f}%"),
            ("Ilginc Bilgi", info["fun_fact"]),
        ]

        y = 52
        for label, value in fields:
            pdf.set_xy(15, y)
            pdf.set_font("Helvetica", "B", 11)
            pdf.cell(50, 7, f"{label}:")
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(130, 7, value)
            y += 12

        image_path = result.get("image_path", "")
        if image_path and os.path.exists(image_path):
            try:
                pdf.image(image_path, x=15, y=y + 5, w=80)
            except Exception:
                pass

        os.makedirs(Config.REPORTS_DIR, exist_ok=True)
        safe_name = species.replace(" ", "_")
        output_path = os.path.join(Config.REPORTS_DIR, f"{safe_name}_kimlik_karti.pdf")
        pdf.output(output_path)
        return output_path
