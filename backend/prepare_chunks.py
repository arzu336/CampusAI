import json
import re
from pathlib import Path
from docx import Document


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

INPUT_FILE = RAW_DIR / "yonetmelik.docx"
OUTPUT_FILE = DATA_DIR / "regulation_chunks.json"


def load_docx_text(file_path: Path) -> list[str]:
    """
    DOCX dosyasındaki paragrafları okur.
    """
    doc = Document(file_path)
    paragraphs = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            paragraphs.append(text)

    return paragraphs


def clean_text(text: str) -> str:
    """
    Gereksiz boşlukları temizler.
    """
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_chunks(paragraphs: list[str], min_length: int = 80) -> list[str]:
    """
    Kısa paragrafları birleştirerek daha anlamlı chunklar üretir.
    """
    chunks = []
    buffer = ""

    for para in paragraphs:
        para = clean_text(para)

        if len(buffer) + len(para) < min_length:
            buffer += " " + para if buffer else para
        else:
            if buffer:
                chunks.append(buffer)
            buffer = para

    if buffer:
        chunks.append(buffer)

    return chunks


def guess_intent(text: str) -> str:
    """
    Basit anahtar kelime tabanlı intent tahmini.
    """
    text_lower = text.lower()

    intent_keywords = {
        "ders_kayit": [
            "ders kaydı", "kayıt yenileme", "danışman", "ders seçimi", "akademik takvim"
        ],
        "sinav": [
            "sınav", "ara sınav", "final", "bütünleme", "not", "değerlendirme"
        ],
        "devam": [
            "devam", "devamsızlık", "derse katılım", "yoklama"
        ],
        "staj": [
            "staj", "iş günü", "staj komisyonu", "staj belgesi"
        ],
        "yatay_gecis": [
            "yatay geçiş", "dikey geçiş", "çift anadal", "yandal", "başvuru"
        ],
        "mezuniyet": [
            "mezuniyet", "kredi", "gano", "genel not ortalaması", "mezun"
        ],
        "belge_islemleri": [
            "transkript", "öğrenci belgesi", "kayıt dondurma", "belge", "öğrenci işleri"
        ]
    }

    best_intent = "genel"
    best_score = 0

    for intent, keywords in intent_keywords.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_intent = intent

    return best_intent


def guess_section(text: str, intent: str) -> str:
    """
    Intent'e göre section adı üretir.
    """
    section_map = {
        "ders_kayit": "Ders Kaydı",
        "sinav": "Sınavlar",
        "devam": "Devam Zorunluluğu",
        "staj": "Staj",
        "yatay_gecis": "Yatay Geçiş ve Programlar",
        "mezuniyet": "Mezuniyet",
        "belge_islemleri": "Belge İşlemleri",
        "genel": "Genel"
    }

    return section_map.get(intent, "Genel")


def create_chunk_records(chunks: list[str]) -> list[dict]:
    """
    Chunk listesini JSON kayıtlarına dönüştürür.
    """
    records = []

    for i, chunk in enumerate(chunks, start=1):
        intent = guess_intent(chunk)
        section = guess_section(chunk, intent)

        records.append({
            "doc_id": f"chunk_{i:03d}",
            "section": section,
            "intent": intent,
            "text": chunk
        })

    return records


def save_json(data: list[dict], file_path: Path):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    if not INPUT_FILE.exists():
        print(f"Dosya bulunamadı: {INPUT_FILE}")
        return

    paragraphs = load_docx_text(INPUT_FILE)
    chunks = split_into_chunks(paragraphs)
    records = create_chunk_records(chunks)
    save_json(records, OUTPUT_FILE)

    print(f"{len(records)} adet chunk oluşturuldu.")
    print(f"Kayıt dosyası: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()