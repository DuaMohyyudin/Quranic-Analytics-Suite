
#Done  -----> output: quran_summary_gpt4o.txt

import pandas as pd
import os
from openai import OpenAI
import textwrap


client = OpenAI(api_key=os.getenv(""))

# --- CONFIG ---
QURAN_CSV_PATH = r"C:\Users\GenITeam\Downloads\archive\data\quran\quran.csv"
OUTPUT_PATH = r"C:\Users\GenITeam\Desktop\Islamic_Content\quran_summary_gpt4o.txt"
MAX_TOKENS_PER_CHUNK = 3000  # conservative chunking

# --- Summarization Function ---
def generate_summary(text, chunk_id=None):
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {
                    "role": "system",
                    "content": "You are an expert Islamic scholar and summarizer. Summarize the following Quranic content clearly and concisely, while respecting its spiritual context.",
                },
                {"role": "user", "content": text},
            ],
            temperature=0.3,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[Error during summarization of Part {chunk_id or ''}: {e}]"

# --- Load Quran Data ---
def load_quran_csv(path):
    df = pd.read_csv(path)
    df = df[['surah_no', 'surah_name', 'ayah_no_surah', 'ayah']]
    return df

# --- Chunk Text ---
def chunk_text(text, max_words=MAX_TOKENS_PER_CHUNK):
    words = text.split()
    return [' '.join(words[i:i + max_words]) for i in range(0, len(words), max_words)]

# --- Summarize Given Ayahs ---
def summarize_ayahs(df, title="Quran"):
    full_text = "\n".join(df["ayah"].astype(str).tolist())
    chunks = chunk_text(full_text)
    summaries = []
    for i, chunk in enumerate(chunks, 1):
        print(f"⏳ Summarizing part {i}/{len(chunks)}...")
        summary = generate_summary(chunk, chunk_id=i)
        summaries.append(f"### Part {i} Summary:\n{summary}\n\n")
    return "\n".join(summaries)

# --- Main Interface ---
def main():
    df = load_quran_csv(QURAN_CSV_PATH)

    print("\n📖 Do you want to summarize:")
    print("1. Whole Quran")
    print("2. One or more Surahs (comma separated numbers)")
    choice = input("Enter 1 or 2: ").strip()

    if choice == "1":
        result = summarize_ayahs(df)
        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            f.write("## Quran Summary\n\n" + result)
        print(f"\n✅ Full Quran summary saved to: {OUTPUT_PATH}")

    elif choice == "2":
        surah_input = input("📌 Enter Surah number(s), comma separated (e.g., 1,2,3): ").strip()
        try:
            surah_numbers = [int(num.strip()) for num in surah_input.split(",")]
            selected_df = df[df["surah_no"].isin(surah_numbers)]
            if selected_df.empty:
                print("⚠️ No matching Surahs found.")
                return

            summaries = []
            for surah_no in surah_numbers:
                surah_df = df[df["surah_no"] == surah_no]
                surah_name = surah_df["surah_name"].iloc[0]
                print(f"\n📕 Summarizing Surah {surah_no} - {surah_name}...")
                summary = summarize_ayahs(surah_df, title=surah_name)
                summaries.append(f"## Surah {surah_no} - {surah_name} Summary:\n{summary}\n")

            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                f.writelines(summaries)
            print(f"\n✅ Surah summary saved to: {OUTPUT_PATH}")

        except Exception as e:
            print(f"❌ Invalid input or error: {e}")
    else:
        print("❌ Invalid choice.")

if __name__ == "__main__":
    main()
