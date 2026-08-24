# Safe Local RAG System with Qdrant Vector DBMS 🧠🛡️

A secure, local Retrieval-Augmented Generation (RAG) pipeline built with Python and the Qdrant vector database. This system demonstrates intelligent document search based on semantic meaning and implements strict safety filters (Guardrails) to eliminate LLM hallucinations and secure corporate data.

## 🚀 Key Features
* **Semantic Vector Search:** Utilizes `paraphrase-multilingual-MiniLM-L12-v2` transformer model from Hugging Face to convert multi-language text queries into dense 384-dimensional embeddings.
* **In-Memory Vector DB:** Runs a lightweight local instance of `Qdrant` for fast cosine distance calculations.
* **Hallucination Prevention (Guardrails):** Implements a calibrated `THRESHOLD = 0.35` cutoff filter. Weak signal matches are intercepted, preventing the LLM from accessing unrelated documents and generating false answers.
* **Context-Driven Prompts:** Uses advanced prompt engineering to lock the LLM response strictly within the verified corporate data context.

## 🛠️ Tech Stack
* **Language:** Python 3.10+
* **Vector DB:** Qdrant (Python Client)
* **ML/Embeddings:** Sentence-Transformers (Hugging Face)
* **Mathematics:** NumPy (Vectorized matrix operations)

## 📊 How It Works (The Pipeline)
1. **Ingestion:** Secure text documents are split, embedded into 384-D vectors, and uploaded to the Qdrant collection.
2. **Retrieval:** The user query is converted into a vector. Qdrant performs a cosine similarity search to find the most relevant context.
3. **Safety Check:** If the best match `Score` falls below `0.35` (e.g., query "how are you?"), the filter blocks the document to prevent data leakage and returns a polite refusal.
4. **Generation:** If the match is valid, a dynamic f-string prompt passes the context to the simulated LLM engine for a clean human-like response.

## 💻 Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Safe-Local-RAG-System
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the pipeline:**
   ```bash
   python rag_full_system.py
   ```
