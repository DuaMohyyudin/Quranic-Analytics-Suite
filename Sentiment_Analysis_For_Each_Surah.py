
#Done -----> output: surah_sentiment_gpt4.csv

import os
import pandas as pd
from openai import OpenAI
import time


OPENAI_API_KEY = os.getenv("")

# Initialize OpenAI client
client = OpenAI(api_key=OPENAI_API_KEY)

# Load Quran CSV file
quran_path = r"C:\Users\GenITeam\Downloads\archive\data\quran\quran.csv"
df_quran = pd.read_csv(quran_path)

# Group ayahs by Surah
surah_texts = df_quran.groupby(['surah_no', 'surah_name'])['ayah'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
surah_texts.columns = ['surah_no', 'surah_name', 'full_text']

# Function to call GPT-4o for sentiment classification
def get_sentiment(text, surah_name):
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an expert Islamic scholar and sentiment classifier. For the following Surah content, return the overall emotional sentiment as one of: Positive, Neutral, or Negative. Also include a confidence score from 0 to 1."},
                {"role": "user", "content": f"Surah Name: {surah_name}\nContent: {text}"}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"

# Apply sentiment analysis to each Surah
results = []
for _, row in surah_texts.iterrows():
    sentiment = get_sentiment(row["full_text"], row["surah_name"])
    print(f"Processed Surah {row['surah_no']} - {row['surah_name']}")
    results.append({
        "surah_no": row["surah_no"],
        "surah_name": row["surah_name"],
        "sentiment": sentiment
    })
    time.sleep(1.5)  # to avoid rate limits

# Save results
sentiment_df = pd.DataFrame(results)
sentiment_df.to_csv("surah_sentiment_gpt4.csv", index=False)
print("Sentiment analysis completed and saved to 'surah_sentiment_gpt4.csv'")
