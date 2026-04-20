import json
from pathlib import Path
from typing import List, Dict

from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


app = FastAPI(title="CampusAI NLP Assistant")


# =========================
# Dosya yolları
# =========================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

INTENT_FILE = DATA_DIR / "intent_dataset.json"
CHUNKS_FILE = DATA_DIR / "regulation_chunks.json"


# =========================
# Veri yükleme
# =========================
def load_json(file_path: Path):
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


intent_data: List[Dict] = load_json(INTENT_FILE)
chunk_data: List[Dict] = load_json(CHUNKS_FILE)


# =========================
# TF-IDF modelleri
# =========================
intent_questions = [item["question"] for item in intent_data]
intent_labels = [item["intent"] for item in intent_data]

chunk_texts = [item["text"] for item in chunk_data]

intent_vectorizer = TfidfVectorizer()
intent_vectors = intent_vectorizer.fit_transform(intent_questions)

chunk_vectorizer = TfidfVectorizer()
chunk_vectors = chunk_vectorizer.fit_transform(chunk_texts)


# =========================
# İstek / Yanıt modelleri
# =========================
class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    question: str
    predicted_intent: str
    matched_section: str
    answer: str
    source_text: str


# =========================
# Yardımcı fonksiyonlar
# =========================
def predict_intent(user_question: str) -> str:
    """
    Kullanıcı sorusuna en yakın intent'i bulur.
    """
    user_vector = intent_vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, intent_vectors)
    best_index = similarities.argmax()
    return intent_labels[best_index]


def find_best_chunk(user_question: str, predicted_intent: str) -> Dict:
    """
    Önce intent'e göre chunkları filtreler,
    sonra soru ile en benzer chunk'ı bulur.
    """
    filtered_chunks = [chunk for chunk in chunk_data if chunk["intent"] == predicted_intent]

    if not filtered_chunks:
        return {
            "section": "Bulunamadı",
            "text": "Bu soruya uygun bir yönetmelik metni bulunamadı."
        }

    filtered_texts = [chunk["text"] for chunk in filtered_chunks]

    local_vectorizer = TfidfVectorizer()
    local_vectors = local_vectorizer.fit_transform(filtered_texts)

    user_vector = local_vectorizer.transform([user_question])
    similarities = cosine_similarity(user_vector, local_vectors)
    best_index = similarities.argmax()

    return filtered_chunks[best_index]


def generate_answer(chunk: Dict) -> str:
    """
    İlk sürüm için cevabı doğrudan seçilen chunk metninden üretir.
    İleride özetleme / LLM desteği eklenebilir.
    """
    return chunk["text"]


# =========================
# API endpointleri
# =========================
@app.get("/")
def root():
    return {"message": "CampusAI backend çalışıyor."}


@app.get("/status")
def status():
    return {
        "status": "ok",
        "intent_count": len(intent_data),
        "chunk_count": len(chunk_data)
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(request: QuestionRequest):
    predicted_intent = predict_intent(request.question)
    best_chunk = find_best_chunk(request.question, predicted_intent)
    answer = generate_answer(best_chunk)

    return AnswerResponse(
        question=request.question,
        predicted_intent=predicted_intent,
        matched_section=best_chunk.get("section", "Bilinmiyor"),
        answer=answer,
        source_text=best_chunk.get("text", "")
    )