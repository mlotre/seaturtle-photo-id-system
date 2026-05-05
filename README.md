# Kaplumbağa Tür Tanımlama Sistemi 🐢

Çoklu ajan mimarisi ile kaplumbağa türü tespit eden yapay zeka sistemi.

## Kurulum

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

## Çalıştırma

```bash
python main.py
```

## Testler

```bash
pytest tests/ -v
```

## Mimari

```
Orchestrator
├── DataCollectionAgent     → iNaturalist API'den görüntü toplar
├── ImageProcessingAgent    → OpenCV/PIL ile ön işleme
├── ClassificationAgent     → EfficientNet-B0 ile tür tespiti
└── ReportingAgent          → PDF kimlik kartı üretir
```

## SOLID Prensipleri

| Prensip | Uygulama |
|---------|----------|
| SRP | Her ajan tek sorumluluğa sahip |
| OCP | Yeni ajan eklemek mevcut kodu değiştirmez |
| LSP | Tüm ajanlar AgentInterface'i tam uygular |
| ISP | Arayüzler minimum tutuldu |
| DIP | Orchestrator soyut tipe bağlıdır |
