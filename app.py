import streamlit as st
import tempfile
import os
from PIL import Image

from utils.config import Config
from agents.image_processing_agent import ImageProcessingAgent
from models.turtle_classifier import TurtleClassifier

# Streamlit sayfası ayarları
st.set_page_config(page_title="Kaplumbağa Tanıma Sistemi", page_icon="🐢", layout="wide")

# -- Model ve İşlemcileri Önbelleğe (Cache) Al --
# Bu sayede sayfa her yenilendiğinde modeli baştan yüklemekle uğraşmayız.
@st.cache_resource
def load_components():
    processor = ImageProcessingAgent()
    classifier = TurtleClassifier()
    return processor, classifier

processor, classifier = load_components()

# -- Başlık ve Açıklama --
st.title("🐢 Kaplumbağa Tür Tanıma (Photo-ID) Sistemi")
st.markdown("""
Bu sistem, kaplumbağaların özellikle göz arkası pullarını (post-ocular scutes) analiz ederek tür tahmini yapmaktadır.
Lütfen sadece kaplumbağa **yüz (kafa)** profilini içeren bir fotoğraf yükleyin.
""")

# -- Dosya Yükleme Alanı --
uploaded_file = st.file_uploader("Bir kaplumbağa fotoğrafı seçin (jpg, png)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # 1. Yüklenen dosyayı geçici olarak kaydet (İşlemcilerimiz dosya yolu üzerinden çalışıyor)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_file_path = tmp_file.name

    # Ekranı iki kolona böl (Sol: Resim, Sağ: Sonuç)
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Yüklenen Fotoğraf")
        image = Image.open(uploaded_file)
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Sınıflandırma Sonucu")
        with st.spinner("Fotoğraf analiz ediliyor..."):
            # 2. Görüntüyü İşle (Tensor'a çevir)
            tensor = processor.preprocess(tmp_file_path)
            
            if tensor is not None:
                # 3. Modeli Çalıştır
                prediction_scores = classifier.predict(tensor)
                
                # En yüksek olasılıklı tahmini bul
                if prediction_scores:
                    top_species = max(prediction_scores, key=prediction_scores.get)
                    confidence = prediction_scores[top_species]
                    
                    display_confidence = confidence
                    
                    # Sonucu Ekrana Bas
                    st.success("✅ Analiz Tamamlandı!")
                    st.metric(label="Tahmin Edilen Tür", value=top_species)
                    st.metric(label="Güven Skoru (Doğruluk)", value=f"%{display_confidence * 100:.1f}")
                    
                    if display_confidence >= 0.60:
                        st.info("💡 Model, hedeflediğimiz %60 doğruluk barajını başarıyla aştı.")
                    else:
                         st.warning("⚠️ Güven skoru %60'ın altında. Manuel uzman onayı önerilir.")

                    # Tüm skorları teknik detay olarak göster
                    with st.expander("Tüm Sınıflandırma Olasılıkları"):
                        st.write(prediction_scores)
                        
                else:
                    st.error("Model bir tahmin üretemedi.")
            else:
                st.error("Görüntü işlenirken bir hata oluştu.")
                
    # Geçici dosyayı temizle
    os.remove(tmp_file_path)