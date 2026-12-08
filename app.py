import streamlit as ui
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
import os

# Web arayüzü başlıkları
ui.title("🏢 Kurumsal Doküman Yapay Zeka Asistanı")
ui.write("SUBÜ +1 Staj Projesi - Tam Fonksiyonlu RAG Sistemi")

api_key = os.getenv("GOOGLE_API_KEY") or ui.text_input(
    "Google Gemini API Anahtarı", type="password"
)

if not api_key:
    ui.warning("Devam etmek için lütfen Google Gemini API anahtarınızı girin.")
    ui.caption("🔑 Ücretsiz API anahtarınızı [Google AI Studio](https://aistudio.google.com/app/apikey) üzerinden alabilirsiniz.")
    ui.stop()

os.environ["GOOGLE_API_KEY"] = api_key


# Modelleri Önbelleğe Alarak Yüklüyoruz (Her aramada tekrar yüklenmesin diye)
@ui.cache_resource
def modelleri_hazirla():
    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    # Cevap üretecek akıllı yapay zeka modelimiz (Gemini 1.5 Flash - Çok hızlı ve ücretsizdir)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.3)
    return embedding, llm

embedding_araci, akilli_llm = modelleri_hazirla()

# Arayüze PDF Yükleme Butonu
yuklenen_dosya = ui.file_uploader("Lütfen sisteme öğretmek istediğiniz kurumsal PDF belgesini yükleyin:", type=["pdf"])

if yuklenen_dosya is not None:
    ui.success(f"'{yuklenen_dosya.name}' başarıyla algılandı! Yapay zeka hafızasına alınıyor...")

    gecici_yol = os.path.join(".", yuklenen_dosya.name)
    with open(gecici_yol, "wb") as f:
        f.write(yuklenen_dosya.getbuffer())

    try:
        # Doküman parçalama adımları
        okuyucu = PyPDFLoader(gecici_yol)
        doküman_sayfalari = okuyucu.load()
        parçalayici = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
        kucuk_parcalar = parçalayici.split_documents(doküman_sayfalari)

        # Vektör Veritabanı Kaydı
        veritabanı = Chroma.from_documents(documents=kucuk_parcalar, embedding=embedding_araci)
        ui.success("✅ Doküman analizi tamamlandı. Sorularınızı sorabilirsiniz!")

        # Soru Cevap Bölümü
        ui.subheader("🤖 Dokümana Dair Sorunuzu Sorun")
        kullanici_sorusu = ui.text_input("Örneğin: Bu çalışmanın temel bulguları veya yazarları kimlerdir?")

        if kullanici_sorusu:
            # 1. Aşama: Veritabanından en ilgili 3 parçayı buluyoruz (Retrieval)
            en_yakin_parcalar = veritabanı.similarity_search(kullanici_sorusu, k=3)
            
            # Bulunan paragrafları tek bir metin haline getiriyoruz
            referans_metinler = "\n\n".join([parca.page_content for parca in en_yakin_parcalar])

            # 2. Aşama: Yapay zekaya (LLM) talimat (Prompt) hazırlıyoruz
            # Mülakat Notu: Uydurmayı (Hallucination) önlemek için kesin sınır çiziyoruz.
            talimat = f"""
            Sen kurumsal bir doküman analiz asistanısın. 
            Aşağıda sana verilen 'Referans Belgeler' kısmındaki bilgilere dayanarak kullanıcının sorusunu yanıtla.
            Eğer sorunun cevabı verilen belgelerde yoksa kesinlikle uydurma, 'Bu bilgi dokümanda yer almamaktadır' de.
            Cevabı net, profesyonel ve birkaç Türkçe cümle ile özetle.

            Referans Belgeler:
            {referans_metinler}

            Kullanıcı Sorusu: {kullanici_sorusu}
            Cevap:
            """

            # 3. Aşama: Yapay zekayı tetikliyoruz (Generation)
            with ui.spinner("Yapay zeka dokümanı okuyor ve cevap üretiyor..."):
                yapay_zekanin_cevabi = akilli_llm.invoke(talimat)
            
            # Ekrandaki nihai rafine cevap
            ui.subheader("✨ Yapay Zekanın Cevabı:")
            icerik = yapay_zekanin_cevabi.content
        if isinstance(icerik, list):
            icerik = "".join(str(p.get("text", "")) for p in icerik if isinstance(p, dict))
        ui.success(str(icerik))

        # Şeffaflık adına mülakatta jüriye göstermek için kaynakları altta gizli tutalım
        with ui.expander("🔍 Yapay Zekanın Cevap Verirken Kullandığı Ham Paragrafları Gör (Kaynaklar)"):
            for i, parca in enumerate(en_yakin_parcalar):
                ui.caption(f"Kaynak Parça {i+1}:")
                ui.code(parca.page_content)

    finally:
        if os.path.exists(gecici_yol):
            os.remove(gecici_yol)
