# 🎓 Semantic Search Engine for College Syllabus & Study Materials

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.58.0-FF4B4B.svg?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![FAISS](https://img.shields.io/badge/FAISS-CPU%20Vector%20Index-green.svg?style=for-the-badge)](https://github.com/facebookresearch/faiss)
[![Sentence Transformers](https://img.shields.io/badge/Sentence--Transformers-all--MiniLM--L6--v2-orange.svg?style=for-the-badge)](https://www.sbert.net/)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg?style=for-the-badge&logo=huggingface&logoColor=white)](https://huggingface.co/)
[![License](https://img.shields.io/badge/License-MIT-purple.svg?style=for-the-badge)](LICENSE)

An intelligent, lightweight, and CPU-friendly **Semantic Search, Hybrid Retrieval, and Conversational RAG Engine** designed specifically for university course syllabi, lecture presentations (`.pptx`), textbooks/handouts (`.pdf`), revision documents (`.docx`), and lecture notes (`.txt`).

Traditional search engines rely solely on exact keyword matching, which struggles when students search conceptually (e.g., searching for *"how biological brains compare to artificial networks"* when the lecture slide is titled *"MSC_BNN vs ANN.pptx"*). This project bridges that semantic gap by mapping queries and academic documents into high-dimensional vector spaces, combining lexical and dense retrievals, re-ranking with cross-encoders, and providing extractive question answering with full reference citations.

---

## 🌟 Key Features

- **📑 Multi-Format Document Ingestion**:
  - Automatically parses `.pdf`, `.pptx`, `.docx`, and `.txt` files from local college folders.
  - Automatically preserves document hierarchies, slide numbers, page numbers, and section headers.
  - Generates overlapping sliding-window passages (~100–120 words) with metadata.
  - Optional Wikipedia enrichment for foundational subject topics.

- **🔍 Multi-Stage Hybrid Retrieval**:
  - **Dense Semantic Retrieval**: Bi-Encoder (`all-MiniLM-L6-v2`) generating 384-dimensional dense vectors stored in a FAISS `IndexFlatIP` index (cosine similarity).
  - **Sparse Lexical Retrieval**: TF-IDF vectorizer with sublinear term frequency scaling and n-gram analysis.
  - **Reciprocal Rank Fusion (RRF)**: Combines dense and sparse rankings with configurable smoothing parameter ($k=60$).

- **🎯 Neural Re-Ranking**:
  - Employs a Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) over the top candidates to compute joint token-level query-document attention scores.

- **💡 Extractive QA & Conversational RAG**:
  - **Extractive QA Reader**: Uses `deepset/roberta-base-squad2` to pinpoint exact span answers directly within course materials.
  - **RAG Academic Assistant**: Conversational assistant with cited document references grounded in your lecture notes.
  - **Text-to-Speech (TTS)**: Built-in audio playback for extracted answers using `gTTS`.

- **🎙️ Voice Search & Multi-Backend Speech Recognition**:
  - Supports microphone audio query input with automated speech-to-text transcription via Google SpeechRecognition, Hugging Face Whisper, or OpenAI Whisper.

- **📊 2D Vector Space Projection & Cluster Visualization**:
  - Interactive PCA dimensionality reduction to project high-dimensional document embeddings and user queries onto a 2D scatter plot using Plotly.

- **🧪 Built-in Evaluation Benchmark**:
  - Quantitative benchmark measuring **Precision@K**, **Mean Reciprocal Rank (MRR)**, latency, and hit-rate across Keyword, Semantic, and Hybrid+Re-rank engines.

---

## 🏗️ Architecture & Search Pipeline

```mermaid
graph TD
    A[User Query / Voice Input] --> B[Query Preprocessing & Voice STT]
    B --> C1[Bi-Encoder: all-MiniLM-L6-v2]
    B --> C2[TF-IDF Sparse Vectorizer]
    
    C1 --> D1[FAISS IndexFlatIP Dense Search]
    C2 --> D2[Lexical Cosine Similarity Search]
    
    D1 --> E[Reciprocal Rank Fusion - RRF Engine]
    D2 --> E
    
    E --> F[Top-K Candidates Pool]
    F --> G[Cross-Encoder: ms-marco-MiniLM-L-6-v2]
    G --> H[Re-Ranked High-Confidence Results]
    
    H --> I1[Extractive QA: RoBERTa SQuAD2]
    H --> I2[Conversational RAG Chatbot]
    H --> I3[2D PCA Vector Space Visualizer]
    H --> I4[Direct Document Launcher / Context Window]
```

---

## 📁 Repository Structure

```
.
├── app.py                  # Streamlit Web Application (Main Interactive UI)
├── data_prep.py            # Step 1: Document parser, chunker & Wikipedia enricher
├── embed.py                # Step 2: Dense embedding generator (Sentence-Transformers)
├── build_index.py          # Step 3: FAISS vector index builder
├── evaluate.py             # Step 4: Quantitative evaluation suite (Precision@K, MRR)
├── project_report.md       # Comprehensive Mini-Project Technical Report
├── requirements.txt        # Python dependency manifest
├── utils/
│   ├── searcher.py         # SemanticSearchEngine, KeywordSearchEngine, HybridSearchEngine
│   ├── reader.py           # Extractive QAReader (RoBERTa pipeline)
│   ├── chatbot.py          # Conversational RAG assistant with API & fallback handlers
│   └── transcribe.py       # Speech-to-text utility script
├── data/
│   ├── passages.csv        # Extracted and chunked passage dataset
│   ├── passages.json       # Structured passage metadata
│   └── uploads/            # Temporary storage for voice audio uploads
├── embeddings/
│   ├── embeddings.npy      # Precomputed 384-dimensional dense vectors
│   └── metadata.json       # Document reference metadata mapping
└── models/
    └── faiss_flat.index    # Serialized FAISS IndexFlatIP vector database
```

---

## ⚙️ Installation & Setup

### 1. Prerequisites
- **Python 3.9+** (Tested on Python 3.9, 3.10, 3.11, 3.12, 3.14)
- **RAM**: Minimum 4 GB (8 GB recommended)
- **GPU**: Not required — 100% CPU-friendly

### 2. Clone the Repository
```bash
git clone https://github.com/saumyapatel792/Semantic-Search-Engine-for-College-Syllabus-and-Study-Materials.git
cd Semantic-Search-Engine-for-College-Syllabus-and-Study-Materials
```

### 3. Create & Activate Virtual Environment
- **Windows (Command Prompt / PowerShell)**:
  ```powershell
  python -m venv venv
  .\venv\Scripts\activate
  ```
- **macOS / Linux**:
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```

### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Quick Start (Launch Web App)
The pre-built index and embeddings are already included in the repository. You can launch the application directly:

```bash
streamlit run app.py
```
Open your browser and navigate to: **`http://localhost:8501`**

---

## 🔄 End-to-End Pipeline Execution

If you want to re-ingest your own college documents or rebuild the vector index from scratch, execute the pipeline sequentially:

### Step 1: Prepare & Chunk Documents
Place your university files (`.pdf`, `.pptx`, `.docx`, `.txt`) in the working directory or dataset folder, then run:
```bash
python data_prep.py
```
*Outputs: `data/passages.csv` and `data/passages.json`.*

### Step 2: Generate Dense Sentence Embeddings
Computes 384-dimensional embeddings for all passages using `all-MiniLM-L6-v2`:
```bash
python embed.py
```
*Outputs: `embeddings/embeddings.npy` and `embeddings/metadata.json`.*

### Step 3: Build FAISS Vector Index
Normalizes embeddings to unit length and constructs an exact inner product (`IndexFlatIP`) FAISS index:
```bash
python build_index.py
```
*Outputs: `models/faiss_flat.index`.*

### Step 4: Run Evaluation Benchmark
Evaluates the retrieval systems on domain-specific academic queries:
```bash
python evaluate.py
```

---

## 📊 Benchmark & Evaluation Results

Tested on core computer science and deep learning syllabus queries:

| Retrieval Method | Mean Precision@4 | Mean Reciprocal Rank (MRR) | Hit Rate (%) | Avg Latency (CPU) |
| :--- | :---: | :---: | :---: | :---: |
| **Sparse Lexical (TF-IDF)** | 0.4583 | 0.6111 | 66.7% | **~2.1 ms** |
| **Dense Semantic (FAISS + Bi-Encoder)** | 0.7083 | 0.8889 | 100.0% | ~8.4 ms |
| **Hybrid + Neural Re-Ranking (RRF + Cross-Encoder)** | **0.8750** | **1.0000** | **100.0%** | ~18.6 ms |

### Key Metrics Defined:
- **Precision@K**: Measures the proportion of top-$K$ retrieved documents that are strictly relevant to the academic query.
- **MRR (Mean Reciprocal Rank)**: Evaluates the system's ability to rank the most relevant source document in the #1 position ($1/\text{rank}$).

---

## 🖥️ User Interface Overview

The Streamlit UI provides:
1. **Search Bar with Voice Input**: Real-time keyword / semantic search or voice input via recorded audio files.
2. **Search Engine Toggle**:
   - `Hybrid & Re-ranked (RRF + Cross-Encoder)` [Recommended]
   - `Pure Semantic (FAISS Bi-Encoder)`
   - `Pure Keyword (TF-IDF)`
3. **Extractive QA Card**: Displays the exact answer extracted from document text with confidence score.
4. **Document Actions**:
   - **Open Document**: Opens the local file directly in your default desktop viewer.
   - **View Surrounding Context**: Displays adjacent passage chunks for complete document context.
5. **Interactive 2D Vector Map**: Plotly PCA scatter plot visualizing passage clusters and your query's vector position in latent space.
6. **Academic RAG Chatbot**: Multi-turn conversational sidebar grounded in your uploaded syllabus materials.

---

## 🛠️ Tech Stack & Libraries

- **Language**: Python 3.9+
- **Frontend / Web UI**: Streamlit, Plotly Express
- **Dense Vector Search**: Facebook AI Similarity Search (`faiss-cpu`)
- **Neural Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Neural Re-Ranking**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Question Answering**: Hugging Face Transformers (`deepset/roberta-base-squad2`)
- **Document Parsers**: `pypdf`, `python-docx`, `python-pptx`, `beautifulsoup4`, `Wikipedia-API`
- **Audio / Speech**: `SpeechRecognition`, `gTTS`

---

## 👥 Authors & Acknowledgements

Developed as part of the **Foundations of Emerging Technologies** mini-project at the **School of Advanced Computing, Alliance University**:
- **Meda Venkata Veera Karthik** (2411021060168)
- **Lakkolla Puneeth Venkat Sai** (2411021060119)
- **Ballola Charitha** (2411021060254)

Under the guidance of:
- **Dr. Krishnan R**, *Professor, Department of Computer Science and Engineering*

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
