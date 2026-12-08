# Kurumsal Doküman Yapay Zeka Asistanı (RAG)

PDF dokümanlarını analiz ederek doküman içeriğine dayalı yanıtlar üreten Streamlit tabanlı RAG (Retrieval-Augmented Generation) uygulaması.

## Özellikler
- PDF yükleme ve metin parçalama (`RecursiveCharacterTextSplitter`)
- Çok dilli embedding modeli ve ChromaDB ile semantik arama
- Bağlama bağlı yanıt üreterek halüsinasyonu azaltan katı prompt kurgusu

## Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt
streamlit run app.py