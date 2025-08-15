import os
import sys
import pandas as pd
import re
import subprocess
from time import sleep
from tqdm import tqdm

# ✅ Force UTF-8 for all subprocess outputs (Windows fix)
os.environ["PYTHONIOENCODING"] = "utf-8"
sys.stdout.reconfigure(encoding="utf-8")

# === Paths ===
dict_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\corpus\quran_dictionary.csv"
morph_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\corpus\quran_morphology.csv"
output_file = "quran_named_entities_ollama.csv"

# === Load data ===
df_dict = pd.read_csv(dict_path)
df_morph = pd.read_csv(morph_path)

# === Clean column names ===
df_dict.columns = df_dict.columns.str.strip()
df_morph.columns = df_morph.columns.str.strip()

# === Extract Surah and Ayah ===
df_dict[['surah_no', 'ayah_no']] = df_dict['location'].str.extract(r'(\d+):(\d+)').astype(int)
df_morph[['surah_no', 'ayah_no']] = df_morph['LOCATION'].str.extract(r'(\d+):(\d+)').astype(int)

# === Filter for named entities and first two Surahs ===
df_morph_named = df_morph[df_morph['TAG'].str.contains(r'PN|NOUN_PROP|PROP', na=False)]
df_morph_named = df_morph_named[df_morph_named['surah_no'] <= 2]
df_dict = df_dict[df_dict['surah_no'] <= 2]

# === Normalize Arabic ===
def normalize_arabic(text):
    if pd.isna(text):
        return ''
    return re.sub(r'[\u064B-\u065F\u0610-\u061A\u06D6-\u06ED]', '', str(text)).strip()

df_morph_named['FORM_norm'] = df_morph_named['FORM'].apply(normalize_arabic)

# === Join with translations ===
df_dict['translation'] = df_dict['translation'].astype(str).str.lower()
verse_trans = df_dict.groupby(['surah_no', 'ayah_no'])['translation'].apply(lambda x: ' '.join(x)).reset_index()
entities = pd.merge(df_morph_named, verse_trans, on=['surah_no', 'ayah_no'], how='left')
entities = entities[['FORM_norm', 'TAG', 'surah_no', 'ayah_no', 'translation']].drop_duplicates()

# === Cache for Ollama ===
ollama_cache = {}

# === Classification function ===
def classify_with_ollama(arabic_word, translation):
    prompt = f"""
Given the Arabic word: '{arabic_word}'
And the Quranic verse translation: "{translation}"

Classify the word '{arabic_word}' as one of the following categories:
- Prophet
- Place
- Event
- Not a named entity

Just respond with one of the following exactly: Prophet, Place, Event, Not a named entity.
"""
    try:
        result = subprocess.run(
            ["ollama", "run", "llama3"],
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore"
        )
        answer = result.stdout.strip()
        return answer if answer in ["Prophet", "Place", "Event"] else None
    except Exception as e:
        print(f"[ERROR] Ollama call failed: {e}")
        return None

# === Main loop ===
results = []
print("🔍 Classifying named entities with Ollama (first 2 Surahs only)...")
for _, row in tqdm(entities.iterrows(), total=len(entities)):
    key = (row['FORM_norm'], row['translation'])
    if key in ollama_cache:
        entity_type = ollama_cache[key]
    else:
        entity_type = classify_with_ollama(row['FORM_norm'], row['translation'])
        ollama_cache[key] = entity_type
        sleep(0.1)

    if entity_type:
        results.append({
            "entity_type": entity_type,
            "entity_arabic": row['FORM_norm'],
            "tag": row['TAG'],
            "surah_no": row['surah_no'],
            "ayah_no": row['ayah_no']
        })

# === Save results ===
df_out = pd.DataFrame(results).sort_values(by=['entity_type', 'surah_no', 'ayah_no'])
df_out.to_csv(output_file, index=False, encoding="utf-8-sig")

print(f"\n✅ Saved to: {os.path.abspath(output_file)}")
print("\n=== Entity Counts ===")
print(df_out['entity_type'].value_counts())
