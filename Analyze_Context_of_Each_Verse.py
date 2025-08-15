
#Done   ----> output : translation_tafseer_contextual_similarity.csv

import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =========================
# PATHS
# =========================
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

OUTPUT_FILE = r"C:\Users\GenITeam\Desktop\Islamic_Content\translation_tafseer_contextual_similarity.csv"

# =========================
# LOAD QURAN MASTER FILE
# =========================
quran_df = pd.read_csv(QURAN_CSV)
quran_df = quran_df[["surah_no", "ayah_no_surah", "ayah"]]
quran_df["surah_no"] = quran_df["surah_no"].astype(int)
quran_df["ayah_no_surah"] = quran_df["ayah_no_surah"].astype(int)

# =========================
# LOAD TRANSLATIONS
# =========================
translation_dfs = []
for name, path in TRANSLATION_PATHS.items():
    df = pd.read_csv(path)
    df.rename(columns={"Surah": "surah_no", "Ayat": "ayah_no_surah", "Verse": f"Translation_{name}"}, inplace=True)
    df["surah_no"] = df["surah_no"].astype(int)
    df["ayah_no_surah"] = df["ayah_no_surah"].astype(int)
    translation_dfs.append(df[["surah_no", "ayah_no_surah", f"Translation_{name}"]])

# Merge translations into Quran base
merged_df = quran_df.copy()
for tdf in translation_dfs:
    merged_df = pd.merge(merged_df, tdf, on=["surah_no", "ayah_no_surah"], how="left")

# =========================
# LOAD TAFSEER FILES
# =========================
tafseer_dfs = []
for name, path in TAFSEER_PATHS.items():
    df = pd.read_csv(path)
    df[f"Tafseer_{name}"] = df["Tafseer"]
    df["surah_no"] = quran_df["surah_no"]
    df["ayah_no_surah"] = quran_df["ayah_no_surah"]
    tafseer_dfs.append(df[["surah_no", "ayah_no_surah", f"Tafseer_{name}"]])

# Merge tafseers
for tdf in tafseer_dfs:
    merged_df = pd.merge(merged_df, tdf, on=["surah_no", "ayah_no_surah"], how="left")

# =========================
# CONTEXT FUNCTIONS
# =========================
def get_surah_context(surah_no, column_name):
    verses = merged_df[merged_df["surah_no"] == surah_no][column_name].dropna().tolist()
    return " ".join(str(v) for v in verses)

def get_local_context(surah_no, ayah_no, column_name, window=2):
    verses = merged_df[
        (merged_df["surah_no"] == surah_no) &
        (merged_df["ayah_no_surah"].between(ayah_no - window, ayah_no + window))
    ][column_name].dropna().tolist()
    return " ".join(str(v) for v in verses)

# =========================
# SIMILARITY FUNCTION
# =========================
def calculate_similarity(text1, text2):
    if pd.isna(text1) or pd.isna(text2):
        return None
    text1, text2 = str(text1).strip(), str(text2).strip()
    if not text1 or not text2:
        return None
    vectorizer = TfidfVectorizer().fit([text1, text2])
    vecs = vectorizer.transform([text1, text2])
    return cosine_similarity(vecs[0], vecs[1])[0][0]

# =========================
# BUILD CONTEXT COLUMNS & CALCULATE SIMILARITIES
# =========================
for t_name in TRANSLATION_PATHS.keys():
    print(f"Processing translation: {t_name}")
    
    # Create Surah & Local context columns
    merged_df[f"Surah_Context_{t_name}"] = merged_df.apply(
        lambda row: get_surah_context(row["surah_no"], f"Translation_{t_name}"), axis=1
    )
    merged_df[f"Local_Context_{t_name}"] = merged_df.apply(
        lambda row: get_local_context(row["surah_no"], row["ayah_no_surah"], f"Translation_{t_name}", window=2), axis=1
    )
    
    # Calculate similarity for each Tafseer
    for taf_name in TAFSEER_PATHS.keys():
        print(f"  ↳ Comparing with Tafseer: {taf_name}")
        
        # Single verse similarity
        merged_df[f"Sim_{t_name}_{taf_name}_Single"] = merged_df.apply(
            lambda row: calculate_similarity(
                row[f"Translation_{t_name}"], row[f"Tafseer_{taf_name}"]
            ), axis=1
        )
        
        # Local context similarity
        merged_df[f"Sim_{t_name}_{taf_name}_Local"] = merged_df.apply(
            lambda row: calculate_similarity(
                row[f"Local_Context_{t_name}"], row[f"Tafseer_{taf_name}"]
            ), axis=1
        )
        
        # Surah context similarity
        merged_df[f"Sim_{t_name}_{taf_name}_Surah"] = merged_df.apply(
            lambda row: calculate_similarity(
                row[f"Surah_Context_{t_name}"], row[f"Tafseer_{taf_name}"]
            ), axis=1
        )
        
        
# =========================
# SAVE OUTPUT
# =========================
merged_df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
print(f"✅ Contextual similarity index saved to {OUTPUT_FILE}")
