import json
import re
from pathlib import Path
import pdfplumber


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"

INPUT_FILE = RAW_DIR / "yonetmelik.pdf"
OUTPUT_FILE = DATA_DIR / "regulation_chunks.json"
DEBUG_TEXT_FILE = DATA_DIR / "extracted_text_preview.txt"


def extract_text_from_pdf(file_path: Path) -> str:
    full_text = []

    with pdfplumber.open(file_path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text:
                full_text.append(text)

    return "\n".join(full_text)


def normalize_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("—", "-").replace("–", "-").replace("−", "-")

    # Fazla boşlukları sadeleştir
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)

    # MADDE1, MADDE 1, Madde1 gibi yapıları satır başına çek
    text = re.sub(r"(MADDE\s*\d+\s*[-]?)", r"\n\1", text, flags=re.IGNORECASE)

    return text.strip()


def split_by_articles(text: str) -> list[str]:
    """
    PDF'den gelen şu tür yapıları yakalar:
    MADDE1-
    MADDE 1-
    Madde 1 -
    """
    pattern = r"(MADDE\s*\d+\s*[-–—]?.*?)(?=MADDE\s*\d+\s*[-–—]?|\Z)"
    matches = re.findall(pattern, text, flags=re.IGNORECASE | re.DOTALL)

    cleaned = []
    for m in matches:
        chunk = re.sub(r"\s+", " ", m).strip()
        if len(chunk) > 25:
            cleaned.append(chunk)

    return cleaned

def guess_intent(text: str) -> str:
    text_lower = text.lower()

    intent_keywords = {
        "ders_kayit": ["ders kaydı", "kayıt yenileme", "danışman", "ders alma", "ders seçimi"],
        "sinav": ["sınav", "ara sınav", "final", "bütünleme", "not", "değerlendirme"],
        "devam": ["devam", "devamsızlık", "yoklama", "derse katılım"],
        "staj": ["staj", "iş günü", "staj komisyonu", "staj belgesi"],
        "yatay_gecis": ["yatay geçiş", "dikey geçiş", "çift anadal", "yandal"],
        "mezuniyet": ["mezuniyet", "mezun", "kredi", "gano", "genel not ortalaması"],
        "belge_islemleri": ["transkript", "öğrenci belgesi", "kayıt dondurma", "belge"]
    }

    best_intent = "genel"
    best_score = 0

    for intent, keywords in intent_keywords.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > best_score:
            best_score = score
            best_intent = intent

    return best_intent


def guess_section(intent: str) -> str:
    section_map = {
        "ders_kayit": "Ders Kaydı",
        "sinav": "Sınavlar",
        "devam": "Devam",
        "staj": "Staj",
        "yatay_gecis": "Yatay Geçiş",
        "mezuniyet": "Mezuniyet",
        "belge_islemleri": "Belge İşlemleri",
        "genel": "Genel"
    }
    return section_map.get(intent, "Genel")


def create_chunks(article_list: list[str]) -> list[dict]:
    chunks = []

    for i, article in enumerate(article_list, start=1):
        article = clean_article_text(article)
        intent = guess_intent(article)
        section = guess_section(intent)

        chunks.append({
            "doc_id": f"chunk_{i:03d}",
            "section": section,
            "intent": intent,
            "text": article
        })

    return chunks


def save_json(data, file_path: Path):
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_debug_text(text: str, file_path: Path):
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(text[:10000])  # ilk 10k karakteri yaz


def main():
    if not INPUT_FILE.exists():
        print(f"PDF bulunamadı: {INPUT_FILE}")
        return

    print("PDF okunuyor...")
    raw_text = extract_text_from_pdf(INPUT_FILE)

    if not raw_text.strip():
        print("PDF'den metin okunamadı. PDF taranmış görüntü olabilir.")
        return

    print("Normalize ediliyor...")
    normalized_text = normalize_text(raw_text)

    save_debug_text(normalized_text, DEBUG_TEXT_FILE)
    print(f"Önizleme metni kaydedildi: {DEBUG_TEXT_FILE}")

    print("MADDE'lere bölünüyor...")
    articles = split_by_articles(normalized_text)

    print(f"{len(articles)} madde bulundu.")

    if articles:
        print("\nİlk bulunan madde önizleme:")
        print(articles[0][:500])

    chunks = create_chunks(articles)
    save_json(chunks, OUTPUT_FILE)

    print("\nChunk dosyası oluşturuldu!")
    print(f"Dosya: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()