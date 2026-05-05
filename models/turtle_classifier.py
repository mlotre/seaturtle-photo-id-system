"""
Kaplumbağa Sınıflandırma Modeli — Eğitilmiş (Fine-Tuned) modeli yükler ve tahmin yapar.
"""

import os
import torch
import torch.nn as nn
from torchvision import models
from utils.logger import get_logger

logger = get_logger(__name__)


class TurtleClassifier:
    def __init__(self) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._class_names = self._load_class_names()
        self._model = self._build_model()
        logger.info("Finetuned TurtleClassifier hazir. Cihaz: %s", self._device)

    def _load_class_names(self) -> list[str]:
        # Eğitim sırasında oluşturduğumuz t001, t002 listesini oku
        names_path = os.path.join("models", "class_names.txt")
        if os.path.exists(names_path):
            with open(names_path, "r") as f:
                return [line.strip() for line in f.readlines()]
        logger.warning("class_names.txt bulunamadi! Model hata verebilir.")
        return []

    def _build_model(self):
        # 1. Modeli ImageNet ağırlıkları olmadan kur
        model = models.efficientnet_b0(weights=None)
        
        # 2. Son katmanı bizim 400 kaplumbağa sayımıza göre uyarla
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, len(self._class_names))
        
        # 3. Kendi eğittiğimiz beyin dosyasını yükle!
        weights_path = os.path.join("models", "turtle_efficientnet_finetuned.pth")
        
        if os.path.exists(weights_path):
             state_dict = torch.load(weights_path, map_location=self._device, weights_only=True)
             model.load_state_dict(state_dict)
             logger.info("Kendi egitimimiz olan model agirliklari basariyla yuklendi!")
        else:
             logger.error("HATA: %s bulunamadi! train_model.py bitene kadar bekleyin.", weights_path)
             
        model = model.to(self._device)
        model.eval() # Modeli test moduna alıyoruz
        return model

    def predict(self, tensor: torch.Tensor) -> dict[str, float]:
        """Gelen tensor için 400 bireyin olasılıklarını döndürür."""
        if not self._class_names:
            return {}
            
        tensor = tensor.to(self._device)
        with torch.no_grad():
            outputs = self._model(tensor)
            # Çıktıları olasılık yüzdelerine (Softmax) dönüştür
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)

        # En yüksek ihtimalli ilk 5 sonucu sözlük olarak döndür (hepsini döndürmek kalabalık yapar)
        top5_prob, top5_catid = torch.topk(probabilities, 5)
        
        result = {}
        for i in range(top5_prob.size(0)):
            score = top5_prob[i].item()
            idx = top5_catid[i].item()
            species_id = self._class_names[idx]
            result[species_id] = score

        return result