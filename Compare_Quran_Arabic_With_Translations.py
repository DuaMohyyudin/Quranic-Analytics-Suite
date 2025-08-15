#Done -----> output: quran_translation_comparison.csv


import pandas as pd
from difflib import ndiff
import time
import ollama  # pip install ollama

# === 1. File Paths ===
quran_arabic_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\quran.csv"
translation_files = {
    'Yusuf Ali': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Abdullah_Yusuf_Ali_translation.csv",
    'Arberry': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Arthur_J._Arberry_translation.csv",
    'Pickthall': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Marmaduke_Pickthall_translation.csv",
    'Martin Lings': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Martin_Lings_translation.csv",
    'Muhammad Asad': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Muhammad_Asad_translation.csv",
    'Tahir-ul-Qadri': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Muhammad_Tahir-ul-Qadri_translation.csv",
    'Saheeh International': r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Recitations_of_Ibrahim_walk_from_saheeh_international_translation.csv",
}

# === 2. Load Arabic Text ===
df_arabic = pd.read_csv(quran_arabic_path)
df_arabic = df_arabic[['surah_no', 'ayah_no_surah', 'ayah']].rename(columns={'ayah': 'Arabic'})

# === 3. Load Translations and Merge ===
combined = df_arabic.copy()
for name, path in translation_files.items():
    df_trans = pd.read_csv(path)
    df_trans = df_trans.rename(columns={'Surah': 'surah_no', 'Ayat': 'ayah_no_surah', 'Verse': name})
    combined = pd.merge(combined, df_trans[['surah_no', 'ayah_no_surah', name]], on=['surah_no', 'ayah_no_surah'], how='left')

# === 4. Highlight Lexical Differences ===
def highlight_diff(base, compare):
    diff = list(ndiff(base.split(), compare.split()))
    return ' '.join([
        f"[{word[2:]}]" if word.startswith('+ ') or word.startswith('- ') else word[2:]
        for word in diff if not word.startswith('? ')
    ])

# === 5. Use Ollama to Explain Differences ===
def explain_with_ollama(arabic, trans1, trans2):
    prompt = f"""You are a Quran translation analyst. Compare the following two English translations of this Arabic Quranic verse:

Arabic: "{arabic}"

Translation 1: {trans1}
Translation 2: {trans2}

Please explain the key differences in wording, tone, or interpretation, and why they might have used different words."""
    
    try:
        response = ollama.chat(
            model="llama3.1",  # Change to your preferred Ollama model
            messages=[{"role": "user", "content": prompt}]
        )
        return response["message"]["content"].strip()
    except Exception as e:
        print(f"Ollama Error: {e}")
        return "Error during Ollama explanation."

# === 6. Process Verses and Compare Translations ===
highlighted_diffs = []
explanations = []

for idx, row in combined.iterrows():
    trans1 = row['Yusuf Ali']
    trans2 = row['Pickthall']
    
    if pd.isna(trans1) or pd.isna(trans2):
        highlighted_diffs.append("N/A")
        explanations.append("Translation missing.")
        continue
    
    diff = highlight_diff(trans1, trans2)
    explanation = explain_with_ollama(row['Arabic'], trans1, trans2)
    
    highlighted_diffs.append(diff)
    explanations.append(explanation)
    
    print(f"Processed Surah {row['surah_no']}, Ayah {row['ayah_no_surah']}")
    time.sleep(0.5)  # Small delay to avoid overloading CPU

# === 7. Save Results ===
combined['Diff_YusufAli_vs_Pickthall'] = highlighted_diffs
combined['LLM_Explanation'] = explanations

output_path = "quran_translation_analysis_ollama.csv"
combined.to_csv(output_path, index=False, encoding="utf-8-sig")

print(f"✅ All done! Output saved to: {output_path}")
