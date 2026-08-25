from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import OpenAI
import subprocess
import json
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
import re
import warnings
import os
import time
from dotenv import load_dotenv


warnings.filterwarnings("ignore")

import sqlite3
import uuid

# Environment değişkenlerini yükle
load_dotenv(override=True)

# Klasörleri oluştur ve migration'ı yap
os.makedirs("data/gunlukler", exist_ok=True)
os.makedirs("data/bilgiler", exist_ok=True)

DB_PATH = "data/chat_history.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Yabancı anahtar kısıtlamalarını etkinleştir
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    # Oturumlar tablosu
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )
    """)
    
    # Mesajlar tablosu (sources JSON olarak, duration ise float olarak saklanır)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        sources TEXT,
        duration REAL,
        FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
    )
    """)
    conn.commit()
    conn.close()

init_db()

if os.path.exists("ornek.txt") and not os.path.exists("data/bilgiler/ornek.txt"):
    try:
        os.rename("ornek.txt", "data/bilgiler/ornek.txt")
        print("[OK] ornek.txt, data/bilgiler/ornek.txt konumuna tasindi!")
    except Exception as e:
        print("[WARN] ornek.txt tasinirken hata olustu:", e)

app = FastAPI()
app.mount("/assets", StaticFiles(directory="assets"), name="assets")

# 1. LLM ve Embedding Bağlantıları
client = OpenAI(
    base_url=os.getenv("API_BASE"), 
    api_key=os.getenv("API_KEY")
)

embedding_model = OpenAIEmbeddings(
    openai_api_key=os.getenv("API_KEY"),
    openai_api_base=os.getenv("API_BASE"), 
    model=os.getenv("EMBEDDING_MODEL_NAME"),
    check_embedding_ctx_length=False,
    chunk_size=1
)

vectordb = Chroma(persist_directory="./vektor_db", embedding_function=embedding_model)
print("[OK] Vektor veritabani basariyla yuklendi!")

# --- YENİ EKLENEN KISIM: HAFIZA VE SEANSLAR ---
class MessageRequest(BaseModel):
    text: str
    session_id: str

class SessionCreateRequest(BaseModel):
    title: str = "Yeni Sohbet"

class SessionUpdateRequest(BaseModel):
    title: str

@app.get("/", response_class=HTMLResponse)
async def get_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/chat")
async def chat(request: MessageRequest):
    try:
        kullanici_sorusu = request.text
        session_id = request.session_id
        print(f"\n--- Yeni Soru: {kullanici_sorusu} (Seans: {session_id}) ---")
        
        # 1. Veritabanından bu oturumun geçmiş mesajlarını çek
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        
        # Son 6 mesajı (3 çift soru-cevap) tarihe göre artan çekmek için son id'lere bakarız
        cursor.execute("""
            SELECT role, content FROM chat_messages 
            WHERE session_id = ? 
            ORDER BY id DESC LIMIT 6
        """, (session_id,))
        db_history = cursor.fetchall()
        db_history.reverse() # Eski tarihten yeniye doğru sırala
        
        # 2. Veritabanında Arama (Benzerlik skoru ile)
        sonuclar = vectordb.similarity_search_with_relevance_scores(kullanici_sorusu, k=3)
        alakali_sonuclar = [(doc, skor) for doc, skor in sonuclar if skor >= 0.1]
        print(f"   Bulunan skorlar: {[(round(skor, 3)) for _, skor in sonuclar]}")
        
        # Eğer hiçbir sonuç yeterince alakalı değilse, modele sormadan direkt cevap ver
        if not alakali_sonuclar:
            print("   → Alakalı sonuç bulunamadı, modele sorulmadan cevaplandı.")
            # Mesajları kaydet
            cursor.execute("""
                INSERT INTO chat_messages (session_id, role, content)
                VALUES (?, 'user', ?)
            """, (session_id, kullanici_sorusu))
            
            cursor.execute("""
                INSERT INTO chat_messages (session_id, role, content, sources, duration)
                VALUES (?, 'assistant', ?, ?, NULL)
            """, (session_id, "Bu bilgi belgelerde bulunamadı.", "[]"))
            
            # İlk soru ise oturum başlığını güncelle
            cursor.execute("SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (session_id,))
            msg_count = cursor.fetchone()[0]
            if msg_count <= 2:
                title = kullanici_sorusu[:35] + "..." if len(kullanici_sorusu) > 35 else kullanici_sorusu
                cursor.execute("UPDATE chat_sessions SET title = ? WHERE id = ?", (title, session_id))
                
            conn.commit()
            conn.close()
            return {"reply": "Bu bilgi belgelerde bulunamadı.", "sources": []}
        
        # Kaynakları topla
        sources = []
        for doc, skor in alakali_sonuclar:
            source_name = doc.metadata.get("source", "Bilinmeyen Kaynak")
            sources.append({
                "source": source_name,
                "score": round(float(skor), 3),
                "content": doc.page_content
            })
                
        baglam_metni = "\n\n".join([doc.page_content for doc, skor in alakali_sonuclar])

        # 3. Sistem Mesajı (Kurallar ve Bağlam)
        sistem_mesaji = """Sen sadece sana verilen 'Bağlam Metni'ndeki bilgilere dayanarak cevap veren bir asistansın.
Bağlamda olmayan hiçbir bilgi, sayı, isim veya detay ekleme, kendi ön bilgilerini KULLANMA.
Eğer sorunun cevabı bağlamda yoksa KESİNLİKLE sadece 'Bu bilgi belgelerde bulunamadı.' yaz."""

        # Model mesaj paketini oluştur
        messages = [{"role": "system", "content": sistem_mesaji}]
        
        # Geçmiş mesajları ekle
        for role, content in db_history:
            messages.append({"role": role, "content": content})
            
        # Yeni soruyu ekle
        user_prompt = f"Bağlam Metni:\n{baglam_metni}\n\nSoru: {kullanici_sorusu}\n\nLütfen sadece bağlam metnindeki bilgileri kullanarak cevapla, cevap bağlamda yoksa 'Bu bilgi belgelerde bulunamadı.' de. /no_think"
        messages.append({"role": "user", "content": user_prompt})

        # 4. Modele Gönderme
        startTime = time.time()
        response = client.chat.completions.create(
            model=os.getenv("CHAT_MODEL_NAME", "qwen3-4b"),
            messages=messages,
            temperature=0.2,
            max_tokens=100, # Hızlı yanıt için kelime sınırı düşük tutuldu
            frequency_penalty=1.2 # Modelin aynı kelimeleri tekrar etmesini engeller!
        )
        duration = round(time.time() - startTime, 2)

        raw_reply = response.choices[0].message.content or ""
        # Düşünme bloklarını temizle
        clean_reply = re.sub(r'<think>.*?(?:</think>|$)', '', raw_reply, flags=re.DOTALL).strip()
        # Markdown biçimlendirme sembollerini temizle
        clean_reply = re.sub(r'#{1,6}\s*', '', clean_reply)
        clean_reply = re.sub(r'---+', '', clean_reply)
        clean_reply = clean_reply.replace('**', '')
        clean_reply = re.sub(r'\n{3,}', '\n\n', clean_reply).strip()
        
        if not clean_reply:
            clean_reply = "Model düşünme sınırını aştığı için yanıt üretilemedi. Lütfen sorunuzu tekrar sorun."
            
        # Eğer bulunamadı yanıtı verildiyse kaynakları temizle
        if "Bu bilgi belgelerde bulunamadı" in clean_reply:
            sources = []

        # 5. Mesajları ve oturumu veritabanına kaydet
        cursor.execute("""
            INSERT INTO chat_messages (session_id, role, content)
            VALUES (?, 'user', ?)
        """, (session_id, kullanici_sorusu))
        
        sources_json = json.dumps(sources, ensure_ascii=False)
        cursor.execute("""
            INSERT INTO chat_messages (session_id, role, content, sources, duration)
            VALUES (?, 'assistant', ?, ?, ?)
        """, (session_id, clean_reply, sources_json, duration))
        
        # Eğer ilk mesaj ise oturum başlığını güncelle
        cursor.execute("SELECT COUNT(*) FROM chat_messages WHERE session_id = ?", (session_id,))
        msg_count = cursor.fetchone()[0]
        if msg_count <= 2:
            title = kullanici_sorusu[:35] + "..." if len(kullanici_sorusu) > 35 else kullanici_sorusu
            cursor.execute("UPDATE chat_sessions SET title = ? WHERE id = ?", (title, session_id))
            
        conn.commit()
        conn.close()
        
        return {"reply": clean_reply, "sources": sources}
        
    except Exception as e:
        print(f"HATA OLUŞTU: {str(e)}")
        return {"reply": f"Bir hata oluştu: {str(e)}", "sources": []}

@app.get("/api/sessions")
async def get_sessions():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT id, title, created_at FROM chat_sessions ORDER BY created_at DESC")
        rows = cursor.fetchall()
        conn.close()
        
        sessions = [{"id": r[0], "title": r[1], "created_at": r[2]} for r in rows]
        return {"sessions": sessions}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/api/sessions")
async def create_session(request: SessionCreateRequest):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        session_id = str(uuid.uuid4())
        cursor.execute("""
            INSERT INTO chat_sessions (id, title)
            VALUES (?, ?)
        """, (session_id, request.title))
        conn.commit()
        conn.close()
        return {"success": True, "session": {"id": session_id, "title": request.title}}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.get("/api/sessions/{session_id}/messages")
async def get_session_messages(session_id: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT role, content, sources, duration 
            FROM chat_messages 
            WHERE session_id = ? 
            ORDER BY id ASC
        """, (session_id,))
        rows = cursor.fetchall()
        conn.close()
        
        messages = []
        for r in rows:
            sources_list = []
            if r[2]:
                try:
                    sources_list = json.loads(r[2])
                except Exception:
                    pass
            messages.append({
                "role": r[0],
                "content": r[1],
                "sources": sources_list,
                "duration": r[3]
            })
            
        return {"messages": messages}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.put("/api/sessions/{session_id}")
async def update_session(session_id: str, request: SessionUpdateRequest):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("UPDATE chat_sessions SET title = ? WHERE id = ?", (request.title, session_id))
        conn.commit()
        conn.close()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
        conn.commit()
        conn.close()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

def update_env_file(updates: dict):
    env_path = ".env"
    lines = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            
    new_lines = []
    keys_updated = set()
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            parts = stripped.split("=", 1)
            key = parts[0].strip()
            if key in updates:
                new_lines.append(f"{key}={updates[key]}\n")
                keys_updated.add(key)
                continue
        new_lines.append(line)
        
    for key, value in updates.items():
        if key not in keys_updated:
            new_lines.append(f"{key}={value}\n")
            
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

def reinitialize_connections(api_base: str = None, chat_model: str = None, embedding_model_name: str = None):
    global client, embedding_model, vectordb
    
    # Reload dotenv to overwrite os.environ from file
    load_dotenv(override=True)
    
    api_base = api_base or os.getenv("API_BASE")
    chat_model = chat_model or os.getenv("CHAT_MODEL_NAME", "qwen3-4b")
    embedding_model_name = embedding_model_name or os.getenv("EMBEDDING_MODEL_NAME", "qwen3-embedding-0.6b")
    api_key = os.getenv("API_KEY", "local-key")
    
    # Reinitialize OpenAI client
    client = OpenAI(
        base_url=api_base,
        api_key=api_key
    )
    
    # Reinitialize Embedding Model
    embedding_model = OpenAIEmbeddings(
        openai_api_key=api_key,
        openai_api_base=api_base,
        model=embedding_model_name,
        check_embedding_ctx_length=False,
        chunk_size=1
    )
    
    # Reconnect Chroma DB
    vectordb = Chroma(persist_directory="./vektor_db", embedding_function=embedding_model)
    print(f"[OK] LLM ve Embedding baglantilari yeniden baslatildi: API_BASE={api_base}, CHAT={chat_model}, EMBEDDING={embedding_model_name}")

class LoadModelRequest(BaseModel):
    model_name: str

class LoadModelsRequest(BaseModel):
    chat_model: str
    embedding_model: str

@app.get("/api/setup/status")
async def get_setup_status():
    try:
        # 1. Check if foundry server is running
        status_result = subprocess.run(
            ["foundry", "server", "status", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if status_result.returncode != 0:
            return {"foundry_running": False, "ready": False, "error": "Daemon check failed"}
            
        status_data = json.loads(status_result.stdout.strip())
        running = status_data.get("running", False)
        
        api_base = os.getenv("API_BASE")
        chat_model_env = os.getenv("CHAT_MODEL_NAME", "")
        emb_model_env = os.getenv("EMBEDDING_MODEL_NAME", "")
        
        web_url = status_data.get("webUrls", [None])[0] if status_data.get("webUrls") else None
        
        loaded_count = 0
        if running:
            # Query foundry status to see loaded models count
            status_text_result = subprocess.run(
                ["foundry", "status"],
                capture_output=True,
                encoding="utf-8"
            )
            match = re.search(r"\|\s*Models\s*\|\s*Loaded\s*\|\s*(\d+)", status_text_result.stdout)
            if match:
                loaded_count = int(match.group(1))
                
        # If we have loaded models, let's check which ones they are
        models_ready = False
        if running and loaded_count >= 2 and chat_model_env and emb_model_env:
            models_ready = True
            
        return {
            "foundry_running": running,
            "api_base": api_base,
            "web_url": web_url,
            "chat_model": chat_model_env,
            "embedding_model": emb_model_env,
            "models_ready": models_ready,
            "ready": bool(running and models_ready and api_base and web_url and (web_url in api_base))
        }
    except Exception as e:
        return {"foundry_running": False, "ready": False, "error": str(e)}

@app.get("/api/setup/cached-models")
async def get_cached_models():
    try:
        result = subprocess.run(
            ["foundry", "model", "list", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if result.returncode != 0:
            return {"success": False, "error": result.stderr or result.stdout}
            
        data = json.loads(result.stdout.strip())
        models = data.get("models", []) if isinstance(data, dict) else data
        cached_models = [m for m in models if isinstance(m, dict) and m.get("cached") == True]
        
        chat_models = []
        emb_models = []
        
        for m in cached_models:
            model_info = {
                "alias": m.get("alias"),
                "displayName": m.get("displayName"),
                "fileSizeMb": m.get("fileSizeMb"),
                "device": m.get("device")
            }
            if m.get("type") == "Chat":
                chat_models.append(model_info)
            elif m.get("type") == "Embedding":
                emb_models.append(model_info)
                
        return {
            "success": True,
            "chat_models": chat_models,
            "embedding_models": emb_models
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.post("/api/setup/start")
async def start_setup_server():
    try:
        # Start foundry
        start_result = subprocess.run(
            ["foundry", "server", "start"],
            capture_output=True,
            encoding="utf-8"
        )
        if start_result.returncode != 0:
            return {"success": False, "error": start_result.stderr or start_result.stdout}
            
        # Get port info
        status_result = subprocess.run(
            ["foundry", "server", "status", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if status_result.returncode != 0:
            return {"success": False, "error": "Could not get foundry server status"}
            
        status_data = json.loads(status_result.stdout.strip())
        if not status_data.get("running") or not status_data.get("webUrls"):
            return {"success": False, "error": "Foundry is not running or has no web URLs"}
            
        web_url = status_data["webUrls"][0]
        api_base = web_url.rstrip("/") + "/v1"
        
        # Update env
        update_env_file({"API_BASE": api_base})
        
        # Reinitialize
        reinitialize_connections(api_base=api_base)
        
        return {
            "success": True,
            "web_url": web_url,
            "api_base": api_base
        }
    except Exception as e:
        return {"success": False, "error": str(e)}

def unload_all_except(keep_models: list):
    try:
        # Query currently loaded models
        result = subprocess.run(
            ["foundry", "model", "list", "--loaded", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if result.returncode != 0:
            print(f"[WARN] Yuklu modeller listelenemedi: {result.stderr or result.stdout}")
            return
            
        data = json.loads(result.stdout.strip())
        loaded_models = data.get("models", []) if isinstance(data, dict) else []
        
        for m in loaded_models:
            alias = m.get("alias")
            if alias and alias not in keep_models:
                print(f"[UNLOAD] Model bellekten bosaltiliyor: {alias}")
                subprocess.run(
                    ["foundry", "model", "unload", alias],
                    capture_output=True,
                    encoding="utf-8"
                )
    except Exception as e:
        print(f"[WARN] Modeller bosaltilirken hata: {str(e)}")

@app.post("/api/setup/load")
async def load_setup_models(request: LoadModelsRequest):
    try:
        # Unload all models except the target chat and embedding model
        unload_all_except([request.chat_model, request.embedding_model])

        # Load chat model
        chat_load = subprocess.run(
            ["foundry", "model", "load", request.chat_model],
            capture_output=True,
            encoding="utf-8"
        )
        if chat_load.returncode != 0:
            return {"success": False, "error": f"Chat model '{request.chat_model}' load failed: {chat_load.stderr or chat_load.stdout}"}
            
        # Load embedding model
        emb_load = subprocess.run(
            ["foundry", "model", "load", request.embedding_model],
            capture_output=True,
            encoding="utf-8"
        )
        if emb_load.returncode != 0:
            return {"success": False, "error": f"Embedding model '{request.embedding_model}' load failed: {emb_load.stderr or emb_load.stdout}"}
            
        # Update env
        update_env_file({
            "CHAT_MODEL_NAME": request.chat_model,
            "EMBEDDING_MODEL_NAME": request.embedding_model
        })
        
        # Reinitialize connections
        reinitialize_connections(chat_model=request.chat_model, embedding_model_name=request.embedding_model)
        
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.get("/api/models")
async def get_models():
    active = os.getenv("CHAT_MODEL_NAME", "")
    return {
        "active_model": active,
        "models": [
            {"alias": "qwen3-4b", "fileSizeMb": 2662, "device": "GPU"},
            {"alias": "phi-4-mini", "fileSizeMb": 3686, "device": "GPU"},
            {"alias": "qwen2.5-1.5b", "fileSizeMb": 1331, "device": "GPU"},
            {"alias": "qwen2.5-7b", "fileSizeMb": 5632, "device": "GPU"},
            {"alias": "qwen3-0.6b", "fileSizeMb": 492, "device": "GPU"},
            {"alias": "qwen3-1.7b", "fileSizeMb": 1331, "device": "GPU"},
            {"alias": "qwen3-8b", "fileSizeMb": 5632, "device": "GPU"}
        ]
    }

@app.put("/api/models/load")
async def load_model(request: LoadModelRequest):
    try:
        model_name = request.model_name
        
        # Unload all chat models except the target model, keeping the embedding model
        active_emb = os.getenv("EMBEDDING_MODEL_NAME", "qwen3-embedding-0.6b")
        unload_all_except([model_name, active_emb])

        subprocess.run(
            ["foundry", "model", "load", model_name],
            capture_output=True,
            encoding="utf-8",
            check=True
        )
        os.environ["CHAT_MODEL_NAME"] = model_name
        update_env_file({"CHAT_MODEL_NAME": model_name})
        reinitialize_connections(chat_model=model_name)
        return {"success": True, "active_model": model_name}
    except Exception as e:
        return {"success": False, "error": str(e)}


@app.post("/clear_history")
async def clear_history_api():
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM chat_messages")
        conn.commit()
        conn.close()
        return {"status": "success"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.get("/api/document")
async def get_document():
    try:
        file_path = "data/bilgiler/ornek.txt"
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            return {"content": content}
        return {"content": "Bilgi belgesi (data/bilgiler/ornek.txt) bulunamadı."}
    except Exception as e:
        return {"content": f"Belge okunamadı: {str(e)}"}

# --- DINAMIK VEKTOR INDEKSLEME VE GUNLUK API ROTARI ---

from langchain_text_splitters import RecursiveCharacterTextSplitter

def rebuild_vector_db():
    global vectordb
    documents = []
    
    # 1. data/bilgiler/ yükle
    bilgiler_dir = "data/bilgiler"
    if os.path.exists(bilgiler_dir):
        for filename in os.listdir(bilgiler_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(bilgiler_dir, filename)
                try:
                    from langchain_community.document_loaders import TextLoader
                    loader = TextLoader(file_path, encoding="utf-8")
                    loaded_docs = loader.load()
                    for doc in loaded_docs:
                        doc.metadata["source"] = f"bilgi:{filename}"
                    documents.extend(loaded_docs)
                except Exception as e:
                    print(f"Hata: {filename} yüklenemedi:", e)

    # 2. data/gunlukler/ yükle
    gunlukler_dir = "data/gunlukler"
    if os.path.exists(gunlukler_dir):
        for filename in os.listdir(gunlukler_dir):
            if filename.endswith(".txt"):
                file_path = os.path.join(gunlukler_dir, filename)
                try:
                    from langchain_community.document_loaders import TextLoader
                    loader = TextLoader(file_path, encoding="utf-8")
                    loaded_docs = loader.load()
                    for doc in loaded_docs:
                        doc.metadata["source"] = f"gunluk:{filename}"
                    documents.extend(loaded_docs)
                except Exception as e:
                    print(f"Hata: {filename} yüklenemedi:", e)

    # Veritabanını temizle
    try:
        all_data = vectordb.get()
        if all_data and "ids" in all_data and all_data["ids"]:
            vectordb.delete(ids=all_data["ids"])
            print(f"Eski veritabanı temizlendi ({len(all_data['ids'])} parça silindi).")
    except Exception as e:
        print("Veritabanı temizlenirken hata oluştu:", e)

    if not documents:
        print("Uyarı: İndekslenecek yeni belge bulunamadı.")
        return

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
    parcalar_ham = text_splitter.split_documents(documents)
    
    # Çok kısa parçaları (tek kelime gibi) filtrele ki aramayı bozmasın
    parcalar = [p for p in parcalar_ham if len(p.page_content.strip()) > 40]

    # Yeni dökümanları ekle
    vectordb.add_documents(parcalar)
    print(f"Vektör veritabanı başarıyla güncellendi! ({len(parcalar)} yeni parça eklendi).")

class DiaryCreateRequest(BaseModel):
    filename: str
    content: str

class DiaryUpdateRequest(BaseModel):
    content: str

@app.get("/api/diary")
async def get_diaries():
    diaries = []
    diaries_dir = "data/gunlukler"
    os.makedirs(diaries_dir, exist_ok=True)
    for filename in sorted(os.listdir(diaries_dir)):
        if filename.endswith(".txt"):
            file_path = os.path.join(diaries_dir, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                diaries.append({"filename": filename, "content": content})
            except Exception as e:
                print(f"Hata: {filename} okunamadı:", e)
    return {"diaries": diaries}

@app.post("/api/diary")
async def create_diary(request: DiaryCreateRequest):
    try:
        diaries_dir = "data/gunlukler"
        os.makedirs(diaries_dir, exist_ok=True)
        filename = request.filename
        if not filename.endswith(".txt"):
            filename += ".txt"
        file_path = os.path.join(diaries_dir, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(request.content)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.put("/api/diary/{filename}")
async def update_diary(filename: str, request: DiaryUpdateRequest):
    try:
        diaries_dir = "data/gunlukler"
        file_path = os.path.join(diaries_dir, filename)
        if not os.path.exists(file_path):
            return {"success": False, "error": "Dosya bulunamadı."}
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(request.content)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.delete("/api/diary/{filename}")
async def delete_diary(filename: str):
    try:
        diaries_dir = "data/gunlukler"
        file_path = os.path.join(diaries_dir, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

# --- BILGI BELGELERI CRUD API ROTARI ---

class DocumentCreateRequest(BaseModel):
    filename: str
    content: str

class DocumentUpdateRequest(BaseModel):
    content: str

@app.get("/api/documents")
async def get_documents():
    docs = []
    bilgiler_dir = "data/bilgiler"
    os.makedirs(bilgiler_dir, exist_ok=True)
    for filename in sorted(os.listdir(bilgiler_dir)):
        if filename.endswith(".txt"):
            file_path = os.path.join(bilgiler_dir, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                docs.append({"filename": filename, "content": content})
            except Exception as e:
                print(f"Hata: {filename} okunamadı:", e)
    return {"documents": docs}

@app.post("/api/documents")
async def create_document(request: DocumentCreateRequest):
    try:
        bilgiler_dir = "data/bilgiler"
        os.makedirs(bilgiler_dir, exist_ok=True)
        filename = request.filename
        if not filename.endswith(".txt"):
            filename += ".txt"
        file_path = os.path.join(bilgiler_dir, filename)
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(request.content)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.put("/api/documents/{filename}")
async def update_document(filename: str, request: DocumentUpdateRequest):
    try:
        bilgiler_dir = "data/bilgiler"
        file_path = os.path.join(bilgiler_dir, filename)
        if not os.path.exists(file_path):
            return {"success": False, "error": "Dosya bulunamadı."}
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(request.content)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

@app.delete("/api/documents/{filename}")
async def delete_document(filename: str):
    try:
        bilgiler_dir = "data/bilgiler"
        file_path = os.path.join(bilgiler_dir, filename)
        if os.path.exists(file_path):
            os.remove(file_path)
        rebuild_vector_db()
        return {"success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}

def ensure_models_loaded_on_startup():
    try:
        load_dotenv(override=True)
        api_base = os.getenv("API_BASE")
        chat_model = os.getenv("CHAT_MODEL_NAME")
        emb_model = os.getenv("EMBEDDING_MODEL_NAME")
        
        if not api_base or not chat_model or not emb_model:
            return
            
        status_result = subprocess.run(
            ["foundry", "server", "status", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if status_result.returncode != 0:
            return
            
        status_data = json.loads(status_result.stdout.strip())
        if not status_data.get("running"):
            return
            
        list_result = subprocess.run(
            ["foundry", "model", "list", "--loaded", "-o", "json"],
            capture_output=True,
            encoding="utf-8"
        )
        if list_result.returncode != 0:
            return
            
        data = json.loads(list_result.stdout.strip())
        loaded_models = [m.get("alias") for m in data.get("models", []) if isinstance(m, dict)]
        
        needs_reload = False
        if chat_model not in loaded_models or emb_model not in loaded_models:
            needs_reload = True
            
        for model in loaded_models:
            if model not in [chat_model, emb_model]:
                needs_reload = True
                
        if needs_reload:
            print(f"[STARTUP] Modeller senkronize ediliyor. Hedef: Chat={chat_model}, Embedding={emb_model}")
            unload_all_except([chat_model, emb_model])
            
            print(f"[STARTUP] Sohbet modeli yukleniyor: {chat_model}")
            subprocess.run(["foundry", "model", "load", chat_model], capture_output=True, encoding="utf-8")
            
            print(f"[STARTUP] Embedding modeli yukleniyor: {emb_model}")
            subprocess.run(["foundry", "model", "load", emb_model], capture_output=True, encoding="utf-8")
            
            print("[STARTUP] Modeller basariyla senkronize edildi!")
    except Exception as e:
        print(f"[STARTUP] Model senkronizasyon hatasi: {str(e)}")

ensure_models_loaded_on_startup()