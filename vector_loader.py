import os
import shutil
import warnings
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

warnings.filterwarnings("ignore")
load_dotenv()

# Ensure directories exist
os.makedirs("data/gunlukler", exist_ok=True)
os.makedirs("data/bilgiler", exist_ok=True)

# Auto migrate ornek.txt if it exists
if os.path.exists("ornek.txt") and not os.path.exists("data/bilgiler/ornek.txt"):
    try:
        os.rename("ornek.txt", "data/bilgiler/ornek.txt")
        print("✅ ornek.txt -> data/bilgiler/ornek.txt konumuna taşındı.")
    except Exception as e:
        print("⚠️ Taşıma hatası:", e)

# Clear old database
if os.path.exists("./vektor_db"):
    try:
        shutil.rmtree("./vektor_db")
        print("Eski veritabanı temizlendi, yenisi oluşturuluyor...\n")
    except Exception as e:
        print("Veritabanı silinirken hata (kilitli olabilir):", e)

documents = []

# Load data/bilgiler/*.txt
bilgiler_dir = "data/bilgiler"
for filename in os.listdir(bilgiler_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(bilgiler_dir, filename)
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            loaded_docs = loader.load()
            for doc in loaded_docs:
                doc.metadata["source"] = f"bilgi:{filename}"
            documents.extend(loaded_docs)
        except Exception as e:
            print(f"Hata: {filename} yüklenemedi:", e)

# Load data/gunlukler/*.txt
gunlukler_dir = "data/gunlukler"
for filename in os.listdir(gunlukler_dir):
    if filename.endswith(".txt"):
        file_path = os.path.join(gunlukler_dir, filename)
        try:
            loader = TextLoader(file_path, encoding="utf-8")
            loaded_docs = loader.load()
            for doc in loaded_docs:
                doc.metadata["source"] = f"gunluk:{filename}"
            documents.extend(loaded_docs)
        except Exception as e:
            print(f"Hata: {filename} yüklenemedi:", e)

if not documents:
    print("⚠️ Uyarı: Yüklenecek hiçbir belge bulunamadı! Lütfen data/bilgiler/ veya data/gunlukler/ klasörüne .txt dosyaları ekleyin.")
else:
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    parcalar = text_splitter.split_documents(documents)

    embedding_model = OpenAIEmbeddings(
        openai_api_key=os.getenv("API_KEY"),
        openai_api_base=os.getenv("API_BASE"), 
        model=os.getenv("EMBEDDING_MODEL_NAME"),
        check_embedding_ctx_length=False,
        chunk_size=1
    )

    vectordb = Chroma.from_documents(
        documents=parcalar,
        embedding=embedding_model,
        persist_directory="./vektor_db"
    )
    print(f"✅ Toplam {len(parcalar)} parça başarıyla vektör veritabanına kaydedildi!\n")