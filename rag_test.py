import chromadb
from pypdf import PdfReader

PDF_PATH = "ornek.pdf"
CHUNK_SIZE = 800
OVERLAP = 100

# 1. PDF metnini oku
reader = PdfReader(PDF_PATH)
full_text = ""
for page in reader.pages:
    text = page.extract_text()
    if text:
        full_text += text + "\n"

# 2. Metni parçalara böl
chunks = []
start = 0
while start < len(full_text):
    end = start + CHUNK_SIZE
    chunk = full_text[start:end].strip()
    if chunk:
        chunks.append(chunk)
    start += CHUNK_SIZE - OVERLAP

# 3. ChromaDB'ye kaydet
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="forex_kitaplar")

ids = [f"doc_{i}" for i in range(len(chunks))]
collection.upsert(ids=ids, documents=chunks)

print(f"Tamamlandı: {len(chunks)} parça eklendi.")

# 4. Hızlı arama testi
results = collection.query(query_texts=["destek direnç risk"], n_results=2)
print("\n--- En yakın 2 parça ---")
for doc in results["documents"][0]:
    print("-", doc[:250].replace("\n", " "), "\n")