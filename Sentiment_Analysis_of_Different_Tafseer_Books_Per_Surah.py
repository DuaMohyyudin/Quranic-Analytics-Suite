
#Done  -----> output: gpt_sentiment_explained_*.csv

import os
import pandas as pd
import time
import re
from openai import OpenAI
from statistics import mode, mean
from collections import Counter

# OpenAI API setup
client = OpenAI(api_key="")  # 🔐 Replace with your key

# File paths
quran_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\quran.csv"
tafseer_files = {
    "Al_Qushairi": r"C:\Users\GenITeam\Downloads\archive\data\tafaseer\english\Al_Qushairi_Tafsir_tafseer.csv",
    "Kashani": r"C:\Users\GenITeam\Downloads\archive\data\tafaseer\english\Kashani_Tafsir_tafseer.csv",
    "Jalalayn": r"C:\Users\GenITeam\Downloads\archive\data\tafaseer\english\Tafsir_al-Jalalayn_tafseer.csv",
    "Ibn_Abbas": r"C:\Users\GenITeam\Downloads\archive\data\tafaseer\english\Tanwir_al-Miqbas_min_Tafsir_Ibn_Abbas_tafseer.csv"
}

# Load Quran Surah info
df_quran = pd.read_csv(quran_path)
surah_names = df_quran[['surah_no', 'surah_name']].drop_duplicates().sort_values('surah_no')


def chunk_text(text, size=3000):
    return [text[i:i+size] for i in range(0, len(text), size)]


def parse_gpt_response(text):
    """Extract structured data from GPT output"""
    sentiment, confidence, reason, other_emotions = "Unknown", 0.0, "", []
    try:
        sentiment_match = re.search(r"Sentiment[:\-]?\s*(Positive|Neutral|Negative)", text, re.IGNORECASE)
        confidence_match = re.search(r"Confidence[:\-]?\s*([0-9.]+)", text)
        reason_match = re.search(r"Reason[:\-]?\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        other_match = re.search(r"Other Emotions[:\-]?\s*(.+)", text, re.IGNORECASE)

        if sentiment_match:
            sentiment = sentiment_match.group(1).capitalize()
        if confidence_match:
            confidence = float(confidence_match.group(1))
        if reason_match:
            reason = reason_match.group(1).strip()
        if other_match:
            other_emotions = [x.strip() for x in other_match.group(1).split(",")]
    except Exception:
        pass

    return sentiment, confidence, reason, other_emotions


def get_sentiment_chunks(text, tafseer_name, surah_name, chunk_size=3000):
    chunks = chunk_text(text, chunk_size)
    chunk_outputs = []

    for i, chunk in enumerate(chunks):
        print(f"   📦 Analyzing chunk {i+1}/{len(chunks)}...")
        try:
            prompt = (
                f"You are an Islamic scholar and expert emotion analyst.\n\n"
                f"Analyze the following Tafseer excerpt. Return:\n"
                f"- Sentiment (Positive, Neutral, Negative)\n"
                f"- Confidence (0 to 1)\n"
                f"- Reason for this sentiment\n"
                f"- Other Emotions if present (e.g. fear, love, anger, joy, sadness, hope, etc.)\n\n"
                f"Tafseer Source: {tafseer_name}\n"
                f"Surah: {surah_name}\n\n"
                f"Content:\n{chunk}\n\n"
                f"Format your response like:\n"
                f"Sentiment: Neutral\nConfidence: 0.72\nReason: ...\nOther Emotions: joy, fear"
            )

            response = client.chat.completions.create(
                model="gpt-4o",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3
            )

            result = response.choices[0].message.content.strip()
            sentiment, confidence, reason, other_emotions = parse_gpt_response(result)
            chunk_outputs.append({
                "sentiment": sentiment,
                "confidence": confidence,
                "reason": reason,
                "other_emotions": other_emotions,
                "raw_response": result
            })

            time.sleep(1.5)

        except Exception as e:
            print(f"     ⚠️ Error: {e}")
            chunk_outputs.append({
                "sentiment": "Error",
                "confidence": 0.0,
                "reason": "",
                "other_emotions": [],
                "raw_response": "Error"
            })

    return chunk_outputs


def summarize_chunk_results(chunks):
    valid = [c for c in chunks if c["sentiment"] not in ["Error", "Unknown"]]
    if not valid:
        return "Unknown", 0.0, "", []

    sentiments = [c["sentiment"] for c in valid]
    confidences = [c["confidence"] for c in valid]
    reasons = [c["reason"] for c in valid if c["reason"]]
    all_other_emotions = sum([c["other_emotions"] for c in valid], [])

    dominant = mode(sentiments)
    avg_conf = round(mean(confidences), 3)
    merged_reasons = " ".join(reasons[:3])  # Top 3 reasons
    emotion_counts = Counter(all_other_emotions)
    common_emotions = [f"{e} ({c})" for e, c in emotion_counts.most_common()]

    return dominant, avg_conf, merged_reasons.strip(), ", ".join(common_emotions)


# Run for each Tafseer file
for tafseer_name, file_path in tafseer_files.items():
    print(f"\n📘 Processing Tafseer: {tafseer_name}")

    df_tafseer = pd.read_csv(file_path)
    df_tafseer["Tafseer"] = df_tafseer["Tafseer"].fillna("")

    df_tafseer["surah_no"] = df_quran["surah_no"]
    grouped = df_tafseer.groupby("surah_no")["Tafseer"].apply(lambda x: " ".join(x)).reset_index()
    grouped = pd.merge(grouped, surah_names, on="surah_no")

    results = []

    for _, row in grouped.iterrows():
        print(f"\n🔍 Surah {row['surah_no']} - {row['surah_name']}")
        tafseer_text = row["Tafseer"]

        chunk_outputs = get_sentiment_chunks(tafseer_text, tafseer_name, row["surah_name"])
        dominant, avg_conf, reason, extra_emotions = summarize_chunk_results(chunk_outputs)

        results.append({
            "surah_no": row["surah_no"],
            "surah_name": row["surah_name"],
            "tafseer": tafseer_name,
            "dominant_sentiment": dominant,
            "average_confidence": avg_conf,
            "explanation": reason,
            "other_visible_emotions": extra_emotions,
            "chunk_analysis": str(chunk_outputs)
        })

    df_results = pd.DataFrame(results)
    out_path = f"gpt_sentiment_explained_{tafseer_name}.csv"
    df_results.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f"\n✅ Saved detailed GPT sentiment analysis to {out_path}")
