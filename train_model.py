"""
Sınıflandırma Modeli İçin İnce Ayar (Fine-Tuning) Betiği
Kaggle SeaTurtleIDHeads veri setini kullanarak EfficientNet-B0 modelini eğitir.
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from utils.logger import get_logger
from utils.config import Config

logger = get_logger(__name__)

# Hiperparametreler
BATCH_SIZE = 32
EPOCHS = 10 # Zamanın varsa bunu 20 veya 30 yapabilirsin
LEARNING_RATE = 0.001

def train():
    # 1. Cihaz (Device) Seçimi (Ekran kartın destekliyorsa CUDA kullanır, yoksa CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Egitim su cihazda yapilacak: %s", device)

    # 2. Veri Hazırlığı ve Veri Artırma (Data Augmentation)
    dataset_path = os.path.join(Config.DATA_DIR, "kaggle_dataset")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(), # Model ezberlemesin diye resimleri rastgele çeviriyoruz
        transforms.RandomRotation(15),     # Hafifçe döndürüyoruz
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    num_classes = len(dataset.classes)
    
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    logger.info("Toplam %d sinif (kaplumbaga bireyi) ve %d fotograf bulundu.", num_classes, len(dataset))

    # Sınıf isimlerini (klasör adlarını) bir txt dosyasına kaydedelim ki sonra tahmin ederken kullanalım
    os.makedirs("models", exist_ok=True)
    with open("models/class_names.txt", "w") as f:
        f.write("\n".join(dataset.classes))

    # 3. Modelin Hazırlanması (Transfer Learning)
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    
    # Modelin son katmanını kendi sınıf sayımıza göre değiştiriyoruz
    num_ftrs = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(num_ftrs, num_classes)
    model = model.to(device)

    # 4. Kayıp Fonksiyonu ve Optimizasyon
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 5. Eğitim Döngüsü (Training Loop)
    logger.info("Egitim basliyor...")
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad() # Gradyanları sıfırla
            outputs = model(inputs) # İleri besleme
            loss = criterion(outputs, labels) # Hatayı hesapla
            loss.backward() # Geri yayılım (Backpropagation)
            optimizer.step() # Ağırlıkları güncelle

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if batch_idx % 10 == 0:
                logger.info("Epoch: %d/%d | Batch: %d/%d | Loss: %.4f", 
                            epoch+1, EPOCHS, batch_idx, len(dataloader), loss.item())

        epoch_acc = 100. * correct / total
        logger.info(">>> Epoch %d tamamlandi. Ortalama Loss: %.4f | Accuracy: %%%.2f", 
                    epoch+1, running_loss/len(dataloader), epoch_acc)

    # 6. Eğitilmiş Modeli Kaydetme
    save_path = "models/turtle_efficientnet_finetuned.pth"
    torch.save(model.state_dict(), save_path)
    logger.info("Harika! Egitilmis model %s adresine kaydedildi.", save_path)

if __name__ == "__main__":
    train()