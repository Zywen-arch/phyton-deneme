import os
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from google import genai
from google.genai import types

BOOKS_DIR = Path("kitaplar")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "forex_kitaplar_multi"
SONUC_SAYISI = 10
MODEL_NAME = "gemini-3.5-flash-lite"

if not os.environ.get("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY ayarlanmamis.")

embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="paraphrase-multilingual-MiniLM-L12-v2"
)
db_client = chromadb.PersistentClient(path=DB_PATH)
collection = db_client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embed_fn,
)
ai_client = genai.Client()

def temizle_parca(metin: str) -> str:
    metin = re.sub(r"(?<!\S)([A-Za-zÇĞİÖŞÜçğıöşü]) (?=[A-Za-zÇĞİÖŞÜçğıöşü](?!\S))", r"\1", metin)
    metin = re.sub(r"\s+", " ", metin)
    return metin.strip()


soru = input("Forex sorusunu yaz: ").strip()
tum_adaylar = []

for pdf_path in sorted(BOOKS_DIR.glob("*.pdf")):
    try:
        res = collection.query(
            query_texts=[soru],
            n_results=1,
            where={"kitap": pdf_path.name},
        )
        docs = res["documents"][0] if res["documents"] else []
        metas = res["metadatas"][0] if res["metadatas"] else []
        dists = res["distances"][0] if res["distances"] else [None]
        if docs:
            tum_adaylar.append({
                "kitap": metas[0].get("kitap", pdf_path.name),
                "sayfa": metas[0].get("sayfa", "?"),
                "mesafe": dists[0],
                "metin": temizle_parca(docs[0]),
            })
    except Exception:
        continue

tum_adaylar.sort(
    key=lambda x: (x["mesafe"] is None, x["mesafe"] if x["mesafe"] is not None else 999)
)
secilen = tum_adaylar[:SONUC_SAYISI]

kaynak_metni = "\n\n".join(
    f"[Kaynak {i}] Kitap: {item['kitap']} | Sayfa: {item['sayfa']}\nMetin: {item['metin']}"
    for i, item in enumerate(secilen, start=1)
)

system_prompt = (
    "Sen disiplinli ve pratik bir Forex/piyasa mentorusun. "
    "Sadece sana verilen kaynak parcalardaki bilgilere dayanarak Turkce cevap ver; "
    "kaynaklarda olmayan iddialar uydurma veya dis bilgiden kesin hukum cikarma. "
    "Parcalardaki kopuk cumleleri ve hece/bosluk bozukluklarini baglamdan duzelt, "
    "alakasiz veya kirik parcalari elemeyi bil. "
    "Kullandigin her bilgi icin (Kitap Adi, Sayfa X) seklinde kaynak goster. "
    "Kisa, net ve uygulanabilir bir strateji/risk notu ekle; son islem kararini her zaman kullaniciya birak."
)

response = ai_client.models.generate_content(
    model=MODEL_NAME,
    contents=f"Soru: {soru}\n\nKaynak Parcalar:\n{kaynak_metni}",
    config=types.GenerateContentConfig(
        system_instruction=system_prompt,
        max_output_tokens=1200,
    ),
)

print("\n--- MENTOR CEVABI ---\n")
print(response.text)