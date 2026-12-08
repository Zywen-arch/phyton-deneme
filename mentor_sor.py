from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

BOOKS_DIR = Path("kitaplar")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "forex_kitaplar_multi"
SONUC_SAYISI = 10  # Sadece en yakın 1 sonucu göstermek için 1

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)

client = chromadb.PersistentClient(path=DB_PATH)
collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embed_fn,
)

soru = input("Forex sorusunu yaz: ").strip()
pdf_dosyalari = sorted(BOOKS_DIR.glob("*.pdf"))

tum_adaylar = []
taranan_kitap = 0

for pdf_path in pdf_dosyalari:
    kitap_adi = pdf_path.name
    try:
        # Her kitaptan yalnızca en yakın 1 parçayı al
        res = collection.query(
            query_texts=[soru],
            n_results=1,
            where={"kitap": kitap_adi},
        )
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else [None]

        if docs:
            taranan_kitap += 1
            tum_adaylar.append(
                {
                    "kitap": metas[0].get("kitap", kitap_adi),
                    "sayfa": metas[0].get("sayfa", "?"),
                    "mesafe": dists[0],
                    "metin": docs[0],
                }
            )
    except Exception:
        continue

# En yakın (mesafesi en küçük) parçaları en üste al
tum_adaylar.sort(
    key=lambda x: (x["mesafe"] is None, x["mesafe"] if x["mesafe"] is not None else 999)
)

print(f"\n20 kitap içinden taranan: {taranan_kitap} | En yakın {SONUC_SAYISI} sonuç:\n")

for i, item in enumerate(tum_adaylar[:SONUC_SAYISI], start=1):
    temiz_metin = " ".join(item["metin"].split())
    dist_str = f"{item['mesafe']:.3f}" if isinstance(item["mesafe"], (int, float)) else "-"
    print(f"[{i}] {item['kitap']} — Sayfa {item['sayfa']} (mesafe: {dist_str})")
    print(f"{temiz_metin}\n")