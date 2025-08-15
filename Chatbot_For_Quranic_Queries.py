#Done  ----> output : Terminal

# ===================== Quranic Query System (Local LLM with Ollama) ===================== #
import os
import pandas as pd
import re
import requests

# ===================== CONFIG ===================== #
BASE_DIR = r"C:\Users\GenITeam\Downloads\archive\data"

QURAN_CSV = os.path.join(BASE_DIR, "quran", "quran.csv")

TAFSEER_PATHS = {
    "Al Qushairi": os.path.join(BASE_DIR, "tafaseer", "english", "Al_Qushairi_Tafsir_tafseer.csv"),
    "Kashani": os.path.join(BASE_DIR, "tafaseer", "english", "Kashani_Tafsir_tafseer.csv"),
    "Jalalayn": os.path.join(BASE_DIR, "tafaseer", "english", "Tafsir_al-Jalalayn_tafseer.csv"),
    "Ibn Abbas": os.path.join(BASE_DIR, "tafaseer", "english", "Tanwir_al-Miqbas_min_Tafsir_Ibn_Abbas_tafseer.csv"),
}

TRANSLATION_PATHS = {
    "Yusuf Ali": os.path.join(BASE_DIR, "translation", "english", "Abdullah_Yusuf_Ali_translation.csv"),
    "Pickthall": os.path.join(BASE_DIR, "translation", "english", "Marmaduke_Pickthall_translation.csv"),
    "Asad": os.path.join(BASE_DIR, "translation", "english", "Muhammad_Asad_translation.csv"),
}

OLLAMA_MODEL = "llama3"  # Change to the model you have in Ollama (e.g., mistral, llama2, etc.)

# ===================== LOAD DATA ===================== #
def load_all_data():
    quran_df = pd.read_csv(QURAN_CSV)
    tafseers = {k: pd.read_csv(v) for k, v in TAFSEER_PATHS.items()}
    translations = {k: pd.read_csv(v) for k, v in TRANSLATION_PATHS.items()}
    return quran_df, tafseers, translations

quran_df, tafseer_dfs, translation_dfs = load_all_data()

# ===================== SEARCH UTILS ===================== #
def search_quran_by_keywords(query, top_n=5):
    all_verses = []

    for name, df in translation_dfs.items():
        if "Verse" not in df.columns:
            continue

        df["Verse_lower"] = df["Verse"].astype(str).str.lower()
        for _, row in df.iterrows():
            all_verses.append({
                "translation_name": name,
                "surah": row["Surah"],
                "ayah": row["Ayat"],
                "verse": row["Verse"],
                "verse_lower": row["Verse_lower"]
            })

    all_df = pd.DataFrame(all_verses)

    cleaned_query = re.sub(r"[^\w\s]", "", query.lower())
    words = cleaned_query.split()

    mask = all_df["verse_lower"].apply(lambda v: any(word in v for word in words))
    filtered = all_df[mask].drop_duplicates(subset=["surah", "ayah"]).head(top_n)

    print("\n🔍 Matching Ayahs:")
    if filtered.empty:
        print("None found.")
    else:
        print(filtered[["surah", "ayah", "verse"]])

    results = []
    for _, row in filtered.iterrows():
        surah = int(row["surah"])
        ayah = int(row["ayah"])
        match = quran_df[(quran_df["surah_no"] == surah) & (quran_df["ayah_no_surah"] == ayah)]
        if not match.empty:
            results.append(match.iloc[0])

    return pd.DataFrame(results)

# ===================== TAFSEER + TRANSLATION FETCH ===================== #
def fetch_related_tafseer(ayah_text):
    tafseers = {}
    for name, df in tafseer_dfs.items():
        if "Arabic" in df.columns and pd.notna(ayah_text):
            match = df[df["Arabic"].str.contains(ayah_text[:10], na=False)]
            tafseers[name] = match.iloc[0]["Tafseer"] if not match.empty and "Tafseer" in match.columns else "Not found"
        else:
            tafseers[name] = "Not found"
    return tafseers

def fetch_related_translations(surah, ayah):
    translations = {}
    for name, df in translation_dfs.items():
        row = df[(df["Surah"] == surah) & (df["Ayat"] == ayah)]
        translations[name] = row["Verse"].values[0] if not row.empty else "Not found"
    return translations

# ===================== PROMPT BUILDER ===================== #
def build_prompt(user_question, results):
    sections = ""
    for _, row in results.iterrows():
        ayah_text = row["ayah"]
        surah = row["surah_name"]
        surah_no = row["surah_no"]
        ayah_no = row["ayah_no_surah"]

        tafseers = fetch_related_tafseer(ayah_text)
        translations = fetch_related_translations(surah_no, ayah_no)

        tafseer_text = "\n".join([f"{k}: {v}" for k, v in tafseers.items()])
        translation_text = "\n".join([f"{k}: {v}" for k, v in translations.items()])

        sections += f"""
📖 Surah {surah} (Ayah {ayah_no}):
Quran: {ayah_text}
Translations:
{translation_text}
Tafseer:
{tafseer_text}
---
"""

    final_prompt = f"""
You are a Quranic scholar.

The user asked:
"{user_question}"

Based ONLY on the following Quranic evidence and tafseer, provide an accurate and relevant answer. 
Always reference the surah and ayah number when answering. 
Do not invent new information outside of the provided content.

{sections}
"""
    return final_prompt

# ===================== OLLAMA QUERY ===================== #
def query_ollama(prompt, model=OLLAMA_MODEL):
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False
    }
    response = requests.post(url, json=payload)
    if response.status_code == 200:
        data = response.json()
        return data.get("response", "").strip()
    else:
        raise Exception(f"Ollama request failed: {response.text}")

# ===================== MAIN LOOP ===================== #
def main():
    print("📘 Quranic Query System (Local Ollama) - Ask me anything! (type 'exit' to quit)\n")

    while True:
        question = input("🧠 Ask your question: ").strip()
        if question.lower() == 'exit':
            break

        try:
            matched_ayahs = search_quran_by_keywords(question, top_n=3)

            if matched_ayahs.empty:
                print("❗ No direct ayah matches found. Trying to answer anyway using local model.")
                fallback_prompt = f"""
The user asked:
"{question}"

Try to answer this based on Quranic teachings and tafseer knowledge. 
If possible, reference related concepts or verses.
"""
                answer = query_ollama(fallback_prompt)
            else:
                prompt = build_prompt(question, matched_ayahs)
                answer = query_ollama(prompt)

            print("\n📜 Local LLM Answer:\n")
            print(answer)
            print("-" * 100)

        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
