import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader, Configuration

Configuration.PAGE_TREE_MAXIMUM_DEPTH = 500

BOOKS_DIR = Path("kitaplar")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "forex_kitaplar_multi"
CHUNK_SIZE = 850
OVERLAP = 120
MIN_CHUNK_LEN = 80

# Türkçe + İngilizce ve diğer dillerde anlam eşleşmesi için çok dilli model
embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

client = chromadb.PersistentClient(path=DB_PATH)
# Yeni modelle temiz koleksiyon açalım ki eski vektörlerle karışmasın
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embed_fn,
)


def temizle_metin(ham: str) -> str:
    # Fazla boşluk ve satır sonlarını toparla
    metin = re.sub(r"[ \t]+", " ", ham)
    metin = re.sub(r"\n{2,}", "\n", metin)
    return metin.strip()


def parcalara_bol(metin: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    if len(metin) < MIN_CHUNK_LEN:
        return []

    parcalar = []
    start = 0
    uzunluk = len(metin)

    while start < uzunluk:
        end = min(start + size, uzunluk)

        # Metnin sonuna gelmediysek cümle sonu veya boşluktan kesmeye çalış
        if end < uzunluk:
            kesim = max(
                metin.rfind(". ", start + size // 2, end),
                metin.rfind(".\n", start + size // 2, end),
                metin.rfind("! ", start + size // 2, end),
                metin.rfind("? ", start + size // 2, end),
            )
            if kesim == -1:
                kesim = metin.rfind(" ", start + size // 2, end)
            if kesim != -1 and kesim > start:
                end = kesim + 1

        parca = metin[start:end].strip()
        if len(parca) >= MIN_CHUNK_LEN:
            parcalar.append(parca)

        if end >= uzunluk:
            break

        sonraki_start = max(end - overlap, start + 1)
        start = sonraki_start

    return parcalar


pdf_files = sorted(BOOKS_DIR.glob("*.pdf"))
print(f"Bulunan PDF sayısı: {len(pdf_files)}")

for pdf_path in pdf_files:
    try:
        reader = PdfReader(str(pdf_path))
        book_chunks = []
        book_ids = []
        book_metas = []

        idx = 0
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            clean_page = temizle_metin(raw_text)
            for piece in parcalara_bol(clean_page):
                book_chunks.append(piece)
                book_ids.append(f"{pdf_path.stem}_p{page_num}_{idx}")
                book_metas.append({"kitap": pdf_path.name, "sayfa": page_num})
                idx += 1

        if book_chunks:
            batch_size = 100
            for i in range(0, len(book_chunks), batch_size):
                collection.upsert(
                    ids=book_ids[i : i + batch_size],
                    documents=book_chunks[i : i + batch_size],
                    metadatas=book_metas[i : i + batch_size],
                )
            print(f"OK: {pdf_path.name} -> {len(book_chunks)} parça eklendi.")
        else:
            print(f"UYARI: {pdf_path.name} -> metin okunamadı veya çok kısa.")

    except Exception as e:
        print(f"ATLANDI: {pdf_path.name} -> Hata: {e}")