# Done -----> output: quran_classified_stream.jsonl


import pandas as pd
import ollama
import json
import os
import re

# ==== CONFIG ====
TRANSLATION_FILE = r"C:\Users\GenITeam\Downloads\archive\data\translation\english\Abdullah_Yusuf_Ali_translation.csv"
MODEL_NAME = "llama3:8b"  # Smaller, faster model
BATCH_SIZE = 10  # Fewer verses per batch = faster response
OUTPUT_FILE = "quran_classified_stream.jsonl"
# ================

def load_translation(file_path):
    # Handle CSV parsing issues by forcing correct delimiter/quoting
    df = pd.read_csv(file_path, encoding="utf-8", on_bad_lines="skip")
    df.columns = [c.strip().lower() for c in df.columns]
    if not {"surah", "ayat", "verse"}.issubset(df.columns):
        raise ValueError(f"CSV missing required columns. Found: {df.columns}")
    return df

def classify_batch(batch_df):
    verses_text = "\n".join(
        [f"{row.surah}:{row.ayat} - {row.verse}" for _, row in batch_df.iterrows()]
    )

    prompt = f"""
You are a Quranic verse classifier.

Classify each verse into exactly ONE of these categories:
- Theology (beliefs about God, angels, afterlife)
- Law (rules, punishments, conduct)
- Morality/Ethics (kindness, justice, humility)
- Stories/Narratives (prophets, historical events)
- Worship/Ritual (prayer, fasting, pilgrimage)
- Other

⚠️ IMPORTANT:
- Every item MUST have a **non-empty explanation** (1-2 sentences) describing why you chose that category.
- No verse should have an empty explanation.
- If you are unsure, choose the closest category and explain your reasoning.

Return ONLY a valid JSON array, where each element has:
"surah": int,
"ayat": int,
"category": string,
"explanation": string

Here are the verses:
{verses_text}
"""

    response_stream = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )

    collected_output = ""
    for chunk in response_stream:
        if "message" in chunk and "content" in chunk["message"]:
            piece = chunk["message"]["content"]
            print(piece, end="", flush=True)
            collected_output += piece

    print("\n--- End of Batch ---\n")

    # Extract JSON array from output
    match = re.search(r"\[.*\]", collected_output, re.DOTALL)
    if match:
        json_text = match.group(0)
        try:
            data = json.loads(json_text)
            # Check for empty explanations
            for item in data:
                if not item.get("explanation") or not item["explanation"].strip():
                    print("⚠️ Empty explanation detected, retrying batch...")
                    return classify_batch(batch_df)  # retry
            return data
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parse failed: {e}")
            return None
    else:
        print("⚠️ No JSON found in output.")
        return None

    verses_text = "\n".join(
        [f"{row.surah}:{row.ayat} - {row.verse}" for _, row in batch_df.iterrows()]
    )

    prompt = f"""
You are a Quranic verse classifier.

Classify each verse into exactly ONE of these categories:
- Theology (beliefs about God, angels, afterlife)
- Law (rules, punishments, conduct)
- Morality/Ethics (kindness, justice, humility)
- Stories/Narratives (prophets, historical events)
- Worship/Ritual (prayer, fasting, pilgrimage)
- Other

Return the result as a VALID JSON array ONLY.
Each element must have:
"surah": int,
"ayat": int,
"category": string,
"explanation": string

Do NOT include any extra commentary, explanations, or formatting.
Here are the verses:
{verses_text}
"""

    response_stream = ollama.chat(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        stream=True
    )

    collected_output = ""
    for chunk in response_stream:
        if "message" in chunk and "content" in chunk["message"]:
            piece = chunk["message"]["content"]
            print(piece, end="", flush=True)
            collected_output += piece

    print("\n--- End of Batch ---\n")

    # Extract JSON array from the model's output
    match = re.search(r"\[.*\]", collected_output, re.DOTALL)
    if match:
        json_text = match.group(0)
        try:
            return json.loads(json_text)
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON parse failed: {e}")
            return None
    else:
        print("⚠️ No JSON found in output.")
        return None

def save_results(results):
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

def main():
    df = load_translation(TRANSLATION_FILE)
    print(f"Loaded {len(df)} ayahs from Abdullah Yusuf Ali translation.")

    already_done = 0
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            already_done = sum(1 for _ in f)
        print(f"Already processed: {already_done} ayahs.")

    for start in range(already_done, len(df), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(df))
        print(f"Processing ayahs {start+1} to {end}...")

        batch = df.iloc[start:end]
        result = classify_batch(batch)

        if result:
            save_results(result)
        else:
            print("⚠️ Skipped this batch due to parsing issues.")

if __name__ == "__main__":
    main()
