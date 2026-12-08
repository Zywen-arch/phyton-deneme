import os
import chromadb
import numpy as np
import pandas as pd
import yfinance as yf
from google import genai
from google.genai import types

SEMBOLLER = ["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X", "USDCHF=X", "NZDUSD=X", "EURGBP=X", "EURJPY=X"]
PERIYOT = "5d"
ARALIK = "1h"

DB_PATH = "./chroma_db"
COLLECTION_NAME = "forex_kitaplar_multi"
MODEL_NAME = "gemini-3.5-flash-lite"

API_KEY = os.environ.get("GEMINI_API_KEY") or "AQ.SENIN_GERCEK_ANAHTARIN"
ai_client = genai.Client(api_key=API_KEY)

db_client = chromadb.PersistentClient(path=DB_PATH)
collection = db_client.get_or_create_collection(name=COLLECTION_NAME)
SABIT_KITAP_KURALLARI = "\n".join(
    f"- {d[:280]}" for d in (collection.peek(limit=5).get("documents") or [])
)


def veri_cek(sembol: str) -> dict:
    df = yf.download(sembol, period=PERIYOT, interval=ARALIK, progress=False, auto_adjust=True)
    if df is None or df.empty or len(df) < 25:
        return {"sembol": sembol, "hata": "Veri yok"}

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    close = df["Close"].dropna()
    high = df["High"].dropna()
    low = df["Low"].dropna()

    ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema50 = float(close.ewm(span=50, adjust=False).mean().iloc[-1])

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = float((100 - (100 / (1 + rs))).iloc[-1])

    tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
    atr = float(tr.rolling(14).mean().iloc[-1])

    return {
        "sembol": sembol,
        "fiyat": round(float(close.iloc[-1]), 5),
        "ema20": round(ema20, 5),
        "ema50": round(ema50, 5),
        "rsi": round(rsi, 1),
        "atr": round(atr, 5),
    }


def yerel_sinyal(veriler: list[dict]) -> str:
    satirlar = []
    for v in veriler:
        if "hata" in v:
            satirlar.append(f"{v['sembol']} | KARAR: BEKLE | Guven: %0 | Giris: - | Stop: - | TP1: - | TP2: -")
            continue

        f, e20, e50, rsi, atr = v["fiyat"], v["ema20"], v["ema50"], v["rsi"], v["atr"]

        if f > e20 > e50 and 50 <= rsi <= 72:
            guven = min(85, int(65 + (rsi - 50) * 0.8))
            satirlar.append(
                f"{v['sembol']} | KARAR: AL | Guven: %{guven} | "
                f"Giris: {f} | Stop: {round(f - 1.5 * atr, 5)} | "
                f"TP1: {round(f + 1.5 * atr, 5)} | TP2: {round(f + 3.0 * atr, 5)}"
            )
        elif f < e20 < e50 and 28 <= rsi <= 50:
            guven = min(85, int(65 + (50 - rsi) * 0.8))
            satirlar.append(
                f"{v['sembol']} | KARAR: SAT | Guven: %{guven} | "
                f"Giris: {f} | Stop: {round(f + 1.5 * atr, 5)} | "
                f"TP1: {round(f - 1.5 * atr, 5)} | TP2: {round(f - 3.0 * atr, 5)}"
            )
        else:
            satirlar.append(f"{v['sembol']} | KARAR: BEKLE | Guven: %45 | Giris: - | Stop: - | TP1: - | TP2: -")

    return "\n".join(satirlar)


def rapor_uret(veriler: list[dict]) -> str:
    sistem = (
        "Sen Forex sinyal motorusun. Kitap/ders anlatma. "
        "Her sembol icin tek satir karar ve seviye ver."
    )
    prompt = (
        f"Kurallar:\n{SABIT_KITAP_KURALLARI}\n\n"
        f"1H Veriler:\n{veriler}\n\n"
        "Format:\n"
        "SEMBOL | KARAR: [AL/SAT/BEKLE] | Guven: %XX | Giris: ... | Stop: ... | TP1: ... | TP2: ..."
    )
    try:
        res = ai_client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=sistem,
                temperature=0.1,
                max_output_tokens=700,
            ),
        )
        metin = (res.text or "").strip()
        return metin if metin else yerel_sinyal(veriler)
    except Exception:
        return yerel_sinyal(veriler)


def main():
    veriler = [veri_cek(s) for s in SEMBOLLER]
    print("--- SINYAL RAPORU ---")
    print(rapor_uret(veriler))


if __name__ == "__main__":
    main()