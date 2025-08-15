#Done ----> output : top_1000_quran_words.csv, plot of top 30 words

import pandas as pd
import matplotlib.pyplot as plt

# === Configurable parameters ===
TOP_N_CSV = 1000  # How many top words to save in CSV
TOP_N_PLOT = 30   # How many top words to show in the plot

# === File path ===
file_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\corpus\quran_lemmas.csv"

# === Load the dataset ===
df = pd.read_csv(file_path)

# === Preview the dataset (optional) ===
print("Columns available:", df.columns)
print(df.head())

# === Ensure 'frequency' is numeric ===
df['frequency'] = pd.to_numeric(df['frequency'], errors='coerce')

# === Drop rows with missing frequency or lemma ===
df = df.dropna(subset=['frequency', 'lemma'])

# === Sort by frequency in descending order ===
df_sorted = df.sort_values(by='frequency', ascending=False)

# === Take top N words for CSV ===
top_n_csv = df_sorted.head(TOP_N_CSV)

# === Save to CSV ===
output_csv = f"top_{TOP_N_CSV}_quran_words.csv"
top_n_csv.to_csv(output_csv, index=False, encoding='utf-8-sig')
print(f"✅ Saved top {TOP_N_CSV} words to '{output_csv}'")

# === Plot top M words for visualization ===
top_n_plot = df_sorted.head(TOP_N_PLOT)
plt.figure(figsize=(12, 6))
plt.bar(top_n_plot['lemma'], top_n_plot['frequency'])
plt.title(f"Top {TOP_N_PLOT} Most Frequent Words in the Quran")
plt.xlabel("Word (Lemma)")
plt.ylabel("Frequency")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
