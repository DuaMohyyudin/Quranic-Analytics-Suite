# Quranic Analytics Suite - README.txt

## 🌟 Project Overview
A comprehensive collection of 8 specialized tools for computational analysis of:
- Quranic text structure
- Translation comparisons
- Tafseer (exegesis) analysis
- Named entity recognition
- Sentiment analysis
- Word frequency studies
- Contextual similarity mapping
- Automated summarization

## 🧠 Key Value for Your Profile
Demonstrates advanced skills in:
✔ NLP for religious text analysis  
✔ Multi-model AI systems (LLMs + Traditional NLP)  
✔ Data pipeline architecture  
✔ Scholarly tool development  
✔ Arabic/English multilingual processing  
✔ Academic-grade research methodologies  

## 🏛 Architectural Diagram
[Text-Based Representation]

Data Layer (CSVs) 
  ↓ 
Processing Layer (Pandas/Numpy)  
  ↓  
Analysis Layer (Ollama/OpenAI/sklearn)  
  ↓  
Visualization Layer (Matplotlib/JSON)  
  ↓  
Output Layer (Reports/CSVs/Plots)

## 🛠 Core Technologies
1. **Natural Language Processing**
   - TF-IDF/Similarity Analysis
   - Lemmatization/Frequency Analysis
   - Named Entity Recognition

2. **AI Models**
   - OpenAI GPT-4o (Sentiment/Summarization)
   - Ollama LLama3 (Classification/NER)
   
3. **Data Processing**
   - Pandas for structured analysis
   - Regex for Arabic text normalization
   - Batch processing for large datasets

4. **Visualization**
   - Matplotlib (Word frequencies)
   - JSONL for structured outputs
   - Automated report generation

## 📂 File-Level Logic

1. quran_query_system.py
   - Flow: Keyword Search → Verse Retrieval → Tafseer Fetch → LLM Answer Generation
   - Tech: Hybrid search (lexical + semantic)

2. translation_comparison.py 
   - Flow: Load Translations → Diff Analysis → Ollama Explanation → CSV Output
   - Tech: SequenceMatcher + LLM interpretation

3. word_frequency.py
   - Flow: Lemma Extraction → Frequency Count → Top-N Visualization
   - Tech: Pandas value_counts() + Matplotlib

4. named_entity_recognition.py
   - Flow: Morphology Analysis → Entity Extraction → Ollama Classification
   - Tech: Arabic POS tagging + LLM validation

5. surah_sentiment.py
   - Flow: Surah Text → GPT-4o Analysis → Emotion Mapping
   - Tech: OpenAI's sentiment classification

6. tafseer_sentiment.py
   - Flow: Chunk Tafseer → Batch GPT Analysis → Consensus Scoring
   - Tech: Chunking + Voting Ensemble

7. quran_summarizer.py 
   - Flow: Context-Aware Chunking → GPT Summarization → Structured Output
   - Tech: Dynamic windowing + prompt engineering

8. similarity_mapper.py
   - Flow: Translation/Tafseer Alignment → Cosine Similarity → Context Scoring
   - Tech: TF-IDF Vectorization + Context Windows

## 💡 Unique Technical Contributions
1. **Multi-Perspective Analysis**
   - Simultaneous processing of 7 translations + 4 tafseers
   - Comparative metrics across scholarly sources

2. **Hybrid AI Approach**
   - Combines rule-based NLP with LLM reasoning
   - Ollama for cost-sensitive tasks
   - GPT-4 for high-value analysis

3. **Arabic Processing Innovations**
   - Diacritic-agnostic matching
   - Morphology-aware entity extraction
   - Contextual similarity weighting

## 🚀 How to Run
1. Install requirements:
pip install pandas openai ollama scikit-learn matplotlib

2. Configure:
- Set OpenAI key in environment variables
- Install Ollama (https://ollama.ai/)

3. Execute any module:
python quran_query_system.py

## 📊 Sample Outputs Included
1. quran_translation_comparison.csv
2. top_1000_quran_words.csv + Plot
3. named_entities_classified.jsonl
4. surah_sentiment_analysis.csv
5. translation_tafseer_similarity_matrix.csv

## 🌍 Potential Applications
- Islamic Studies Research
- Digital Humanities Projects
- Quranic App Development
- Theological Analysis Tools
- Arabic NLP Benchmarking

## 📜 License
MIT Open Source
