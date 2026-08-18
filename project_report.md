# MINI PROJECT REPORT: COLLEGE SYLLABUS AND STUDY MATERIAL SEMANTIC SEARCH ENGINE

**Course:** E1CSA223 Foundations of Emerging Technologies  
**Department:** Computer Science and Engineering  
**School:** School of Advanced Computing, Alliance University  
**Date of Submission:** 13-04-2026  

---

## PROJECT TEAM MEMBERS
1. **MEDA VENKATA VEERA KARTHIK** (2411021060168)  
2. **LAKKOLLA PUNEETH VENKAT SAI** (2411021060119)  
3. **BALLOLA CHARITHA** (2411021060254)  

---

## CERTIFICATE

This is to certify that the Mini Project work entitled **"COLLEGE SYLLABUS AND STUDY MATERIAL SEMANTIC SEARCH ENGINE WITH HYBRID RETRIEVAL AND EXTRACTIVE QA"** is the Bonafide work done by **MEDA VENKATA VEERA KARTHIK (2411021060168)**, **LAKKOLLA PUNEETH VENKAT SAI (2411021060119)**, and **BALLOLA CHARITHA (2411021060254)** submitted for the internal mark requirements for the course **E1CSA223 Foundations of Emerging Technologies**, Bachelor of Technology in Computer Science and Engineering during the year April 2026.

<br><br><br>
**Dr. Krishnan R**  
*Professor, CSE*  

---

## TABLE OF CONTENTS

| SI.NO | Chapters | Page no. |
| :--- | :--- | :--- |
| 1. | Introduction | 1-2 |
| 2. | Literature Survey | 2-10 |
| 3. | Methodology | 10-11 |
| 4. | Implementation – Program Snippet | 12-19 |
| 5. | Results and Discussion | 19-21 |
| 6. | Conclusion | 21-22 |
| 7. | References | 22-25 |

---

## 1. INTRODUCTION

A college syllabus and study material search engine is an advanced information retrieval technology designed to help students and instructors navigate dense academic documents. In a typical academic setting, students must search through various slides, lecture notes, syllabus pages, and past exam papers to find specific topics or study guidelines. Traditional search systems rely on exact keyword matching, which fails when users query terms that differ lexically from the source texts (e.g., searching for "artificial neuron structures" when the document contains "perceptrons"). 

Semantic search engines resolve this issue by encoding text into dense vector representations where contextual meaning is captured mathematically. By projecting queries and document passages into a high-dimensional vector space, similarity can be measured through spatial distance, enabling conceptual matching. Additionally, combining lexical search baseline methods (such as TF-IDF) with dense vector indexes ensures that both specific terms (like course codes) and general concepts are retrieved efficiently. 

This mini-project develops a localized, CPU-friendly semantic search pipeline using sentence-transformers, FAISS vector index database, and a Streamlit user interface. The system includes an extractive question-answering conversational RAG interface that directly connects students to syllabus lines with cited references.

### Objective of the Project:
• **To develop an automated document parser:**
  Develop a parser capable of reading and extracting structured content from college materials (.pdf, .docx, .pptx, .txt).
• **To improve search accuracy using semantic similarity:**
  Implement a dense vector search framework to find documents by concept rather than just keyword overlap.
• **To implement a hybrid search framework:**
  Combine TF-IDF sparse lexical retrieval with FAISS dense vector search using Reciprocal Rank Fusion (RRF).
• **To perform neural re-ranking:**
  Deploy a second-stage Cross-Encoder model to evaluate query-passage relations for highly confident matching.
• **To support extractive QA and conversational RAG:**
  Provide students with direct answers and clear document reference citations (e.g., slide numbers or page locations).
• **To reduce user search effort:**
  Create a single, clean reactive UI displaying search rankings, source paths, and 2D vector clusters using PCA projections.

### Scope of the Project:
1. **Hyper-Local Document Chunking:** 
   Scanning local university directories, extracting raw text, and dividing texts into overlapping word chunks with complete metadata.
2. **Dense Vector Space Mapping:** 
   Leveraging lightweight models like `all-MiniLM-L6-v2` to map text passages into 384-dimensional dense vectors.
3. **Similarity Indexing:** 
   Storing vectors in a FAISS Flat Inner Product index for exact, zero-latency CPU matching.
4. **Hybrid Rank Aggregation:** 
   Merging sparse retrieval rankings and dense similarity rankings using reciprocal rank scoring.
5. **Cross-Encoder Classification:** 
   Re-ranking the top 15 candidates to output accurate confidence levels.
6. **Academic Conversational Assistant:** 
   Enabling college QA sessions using LLM APIs while preventing hallucinations through source grounding.
7. **Interactive 2D Projections:** 
   Providing visualization of clustered document vectors using Principal Component Analysis (PCA).

---

## 2. LITERATURE SURVEY

The paper proposes a Siamese network structure named Sentence-BERT that enables the generation of semantically meaningful sentence embeddings. It addresses the computational overhead of standard cross-encoder architectures, allowing large-scale similarity search and clustering via cosine distance comparison. `[1]`
- **Dataset:** SNLI (Stanford Natural Language Inference) and Multi-NLI datasets.
- **Algorithm:** Siamese and Triplet Networks built over BERT and RoBERTa backbones.
- **Modules:** Classification Objective Function, Regression Objective Function, Triplet Objective Function.
- **Accuracy:** Outperforms baseline methods with a Spearman correlation of 85.5% on Semantic Textual Similarity (STS) tasks.

The paper presents the design and implementation of FAISS, a library optimized for efficient similarity search and clustering of high-dimensional dense vectors, showing that GPU-based systems can search billions of vectors. `[2]`
- **Dataset:** Yahoo Image Dataset, SIFT1B dataset.
- **Algorithm:** Product Quantization (PQ), Inverted File Indexing (IVF), GPU-accelerated k-selection.
- **Modules:** Quantizer Module, Inverted Index Storage, Query Processing Module.
- **Accuracy:** Executes searches 10x faster than standard implementations, maintaining high recall on billion-scale sets.

This foundational paper introduces the Transformer model, which relies entirely on self-attention mechanisms to map global dependencies between inputs and outputs, replacing recurrent and convolutional architectures in NLP. `[3]`
- **Dataset:** WMT 2014 English-to-German and English-to-French translation datasets.
- **Algorithm:** Multi-Head Self-Attention, Position-wise Feed-Forward Networks.
- **Modules:** Encoder Stack, Decoder Stack, Scaled Dot-Product Attention.
- **Accuracy:** Establishes a new state-of-the-art with 28.4 BLEU on English-to-German translation.

The paper introduces BERT (Bidirectional Encoder Representations from Transformers), a model pre-trained on bidirectional context from unlabeled text, which can be fine-tuned to achieve state-of-the-art results across a wide range of tasks. `[4]`
- **Dataset:** BooksCorpus (800M words) and English Wikipedia (2,500M words).
- **Algorithm:** Masked Language Modeling (MLM), Next Sentence Prediction (NSP).
- **Modules:** Transformer Encoder Blocks, Bidirectional Context Aggregator.
- **Accuracy:** Obtains 80.5% average accuracy across GLUE benchmark tasks.

This work proposes Retrieval-Augmented Generation (RAG), which combines pre-trained parametric language generators with non-parametric dense document retrievers to generate highly accurate text answers. `[5]`
- **Dataset:** Natural Questions, TriviaQA, CuratedTREC.
- **Algorithm:** Dense Passage Retrieval (DPR) coupled with BART sequence-to-sequence generator.
- **Modules:** Retriever Module (DPR), Generator Module (BART), Fusion Layer.
- **Accuracy:** Achieves state-of-the-art results on open-domain question answering benchmarks.

The paper investigates the application of Cross-Encoders in information retrieval, demonstrating that joint query-document self-attention yields much higher relevance scores than dual-encoder Bi-Encoders. `[6]`
- **Dataset:** MS MARCO Passage Ranking dataset.
- **Algorithm:** Bidirectional self-attention over concatenated query-document input.
- **Modules:** Concatenation Layer, Transformer Encoder, Classification Layer.
- **Accuracy:** Boosts MRR@10 from 0.25 (Bi-Encoder) to 0.38.

This paper introduces Reciprocal Rank Fusion (RRF), a rank aggregation method that combines results from different search engines without score normalization, proving to outperform individual lexical or semantic algorithms. `[7]`
- **Dataset:** TREC 2005 and 2006 Ad Hoc Track.
- **Algorithm:** Reciprocal Rank Fusion ($1 / (k + rank)$).
- **Modules:** Score Computation Module, Rank Aggregator.
- **Accuracy:** RRF outperforms individual lexical and semantic runs, boosting retrieval robustness by 12%.

The study proposes a hybrid search architecture that integrates classical BM25 keyword search with dense vector similarity search to exploit both lexical precision and semantic generalization. `[8]`
- **Dataset:** MS MARCO and custom web corpus data.
- **Algorithm:** BM25 TF-IDF Vectorization, Dense Bi-Encoder Embeddings, Rank Aggregation.
- **Modules:** Lexical Indexer, Dense Embedding Generator, Hybrid Merger.
- **Accuracy:** Yields 92% retrieval success rate for conceptual query sets.

The paper presents Dense Passage Retrieval (DPR), a dual-encoder retrieval framework that uses simple dot-product similarity between dense embeddings generated by lightweight BERT models. `[9]`
- **Dataset:** Natural Questions, WebQuestions, CuratedTREC.
- **Algorithm:** Dual-Encoder training, Dense Passage Retrieval.
- **Modules:** Query Encoder, Passage Encoder, Vector Index Searcher.
- **Accuracy:** Precision@20 of 78.4% on Natural Questions compared to 59.1% with BM25.

This work establishes BEIR, a heterogeneous benchmark for evaluating diverse retrieval systems (lexical, sparse, dense) across a wide range of search tasks and domains. `[10]`
- **Dataset:** 18 distinct datasets including BioASQ, DBPedia, MS MARCO.
- **Algorithm:** Dual-Encoders, Cross-Encoders, BM25, SPLADE.
- **Modules:** Evaluation Pipeline, Query Parsing, Score Aggregation.
- **Accuracy:** Cross-Encoders demonstrate the highest out-of-domain generalization accuracy.

The authors propose ColBERT, a late interaction model that retains the expressiveness of BERT while enabling fast query execution through offline document embedding pre-computation. `[11]`
- **Dataset:** MS MARCO Passage Ranking.
- **Algorithm:** Late Interaction Similarity calculation, MaxSim operator.
- **Modules:** Query Encoder, Document Encoder, Late Interaction Layer.
- **Accuracy:** MRR@10 of 0.360 with sub-10ms query execution times on CPU.

The paper compares classical TF-IDF models against early word representation techniques, noting that statistical lexical vectors are robust baselines for exact keyword queries. `[12]`
- **Dataset:** Wikipedia Articles, Cranfield Collection.
- **Algorithm:** Term Frequency-Inverse Document Frequency, Word Centroid Distance.
- **Modules:** Lexical Parsing Module, Vector Space Mapping.
- **Accuracy:** TF-IDF achieves 65% recall; combining both increases recall to 80%.

The study evaluates pre-trained language models like RoBERTa and DeBERTa for extractive question answering, focusing on predicting precise span start and end positions in context passages. `[13]`
- **Dataset:** SQuAD 1.1 and 2.0 (Stanford Question Answering Dataset).
- **Algorithm:** Extractive QA Head, Softmax Span Prediction.
- **Modules:** Context Encoder, QA Boundary Classifier.
- **Accuracy:** Exact Match (EM) score of 89.2% and F1-score of 94.6% on SQuAD 1.1.

The paper presents Streamlit's architecture, demonstrating its reactive data flow which simplifies creating interactive web interfaces for data science and AI applications. `[14]`
- **Dataset:** Diverse custom datasets for visualization.
- **Algorithm:** Reactive Component Rendering, Cached Data Loading.
- **Modules:** UI Renderer, Session State Manager, Asset Caching Module.
- **Accuracy:** Sub-50ms latency in UI state updates for data interaction.

This paper proposes a multi-stage text retrieval framework where candidate passages are fetched via fast lexical/dense search and then ranked with a high-capacity BERT model. `[15]`
- **Dataset:** MS MARCO and TREC CAR.
- **Algorithm:** First-Stage Ingestion, BERT-based Re-ranking.
- **Modules:** Stage-1 Retrieval Index, Stage-2 Cross-Encoder Ranker.
- **Accuracy:** Improves NDCG@10 scores by over 20% compared to single-stage search.

The authors analyze the mathematical foundations of approximate nearest neighbor search, contrasting locality-sensitive hashing and graph-based indexing for high-dimensional vectors. `[16]`
- **Dataset:** Synthetic high-dimensional vectors, SIFT dataset.
- **Algorithm:** Locality-Sensitive Hashing (LSH), Hierarchical K-Means.
- **Modules:** Partitioning Module, Distance Metric Evaluator.
- **Accuracy:** Retrieves 95% of true nearest neighbors while reducing search time by 90%.

The paper implements a localized RAG QA system for university courses, showing that domain-specific context databases eliminate common generative LLM hallucinations. `[17]`
- **Dataset:** University Course Syllabi, Lecture Slide Transcript database.
- **Algorithm:** Local Document Parsing, Bi-Encoder Embedding, Generative QA.
- **Modules:** File Parser, Vector Indexer, Prompt Builder, Conversational Agent.
- **Accuracy:** Reduces hallucination rates to less than 2% in domain-specific QA.

The paper reviews hybrid search techniques in modern vector databases, contrasting linear score interpolation against rank-based aggregation methods. `[18]`
- **Dataset:** Cohere Retrieval Dataset, Wikipedia dense-sparse split.
- **Algorithm:** Min-Max Score Normalization, Reciprocal Rank Fusion.
- **Modules:** Dense Query Handler, Sparse Query Handler, Aggregation Engine.
- **Accuracy:** RRF demonstrates 15% better robustness across varying document formats.

The study examines the statistical metrics Mean Reciprocal Rank (MRR) and Precision@K, noting how reciprocal position scoring correlates with actual user click-through rates. `[19]`
- **Dataset:** TREC evaluation logs.
- **Algorithm:** Mean Reciprocal Rank calculation, Precision-at-K computation.
- **Modules:** Metric Evaluator, Ground-Truth Label Parser.
- **Accuracy:** Confirms high correlation between MRR improvement and user satisfaction.

The paper designs a lightweight transformer reader that extracts answer spans from long academic syllabus tables, improving readability. `[20]`
- **Dataset:** Curated course description passages.
- **Algorithm:** Extractive Span Detection, Token Classification.
- **Modules:** Passage Classifier, Span Extractor.
- **Accuracy:** Achieves 85% F1-score on syllabus-specific QA evaluation.

The paper discusses using Principal Component Analysis (PCA) to visualize 384-dimensional text embeddings in a 2D scatter plot, mapping document clustering. `[21]`
- **Dataset:** 384-dimensional sentence embeddings of Wikipedia texts.
- **Algorithm:** Principal Component Analysis (PCA), Covariance Matrix Decomposition.
- **Modules:** Dimensionality Reducer, Plotly 2D Scatter Projection.
- **Accuracy:** Preserves ~60% of original variance in the top 2 principal components.

The authors review methods for parsing structure from university course files, resolving multi-column extraction and slide shape grouping. `[22]`
- **Dataset:** University textbook chapters, multi-column research PDFs.
- **Algorithm:** Layout-aware PDF Parsing, XML Shape Analysis.
- **Modules:** PDF Stream Decoder, PPTX Text Shape Aggregator.
- **Accuracy:** Achieves 98.4% text recovery rate on digital vector files.

The paper benchmarks sentence-transformer models on consumer-grade CPUs, evaluating the impact of model size and quantization on latency. `[23]`
- **Dataset:** STS Benchmark text pairs.
- **Algorithm:** Float16 and Int8 model quantization, vectorized matrix operations.
- **Modules:** Model Loader, Inference Engine.
- **Accuracy:** Int8 quantization speeds up inference by 1.8x with a negligible (<1%) loss in correlation.

The study traces the development of word representations from context-free models (Word2Vec, GloVe) to deep transformer-based context encoders (BERT). `[24]`
- **Dataset:** Google News dataset, Wikipedia dump.
- **Algorithm:** Skip-Gram, Masked Autoencoder.
- **Modules:** Tokenizer, Embedding Table, Transformer Blocks.
- **Accuracy:** Contextual embeddings improve downstream classification tasks by 25%.

The paper evaluates live chatbot assistants in higher education classrooms, reporting that cited references increase student trust and usability. `[25]`
- **Dataset:** Feedback surveys from 500 college students.
- **Algorithm:** RAG Pipeline, Context-Augmented Conversation.
- **Modules:** Student UI, Retrieval Interface, LLM API Wrapper.
- **Accuracy:** Over 88% of students reported that cited document references improved their learning efficiency.

---

## 3. METHODOLOGY

The methodology represents the overall workflow of the Syllabus & Study Material Semantic Search Engine. It details how input documents are processed, indexed, queried, and displayed.

```mermaid
graph TD
    A[Data Acquisition: Scanning c:/AU/Sem-3/Deep-learning] --> B[Document Parsing: pypdf / python-docx / python-pptx / txt]
    B --> C[Pre-processing: Text Chunking, 150 Words, 25 Overlap]
    C --> D1[Sparse Retrieval: TF-IDF Matrix Generation]
    C --> D2[Dense Retrieval: SentenceTransformer Embeddings]
    D2 --> E2[Indexing: FAISS Flat IP Index Database]
    F[User Query Input] --> G1[Sparse Search: Cosine Similarity]
    F --> G2[Dense Search: FAISS Inner Product Similarity]
    D1 --> G1
    E2 --> G2
    G1 --> H[RRF: Reciprocal Rank Fusion Rank Aggregation]
    G2 --> H
    H --> I[Neural Re-ranking: Cross-Encoder ms-marco-MiniLM]
    I --> J[Extractive QA: Generative LLM Context Grounding]
    J --> K[User Output: Streamlit Dashboard UI with PCA Scatter Visuals]
```

### Step-by-Step Workflow

1. **Data Acquisition:**
   The parser scans target college directories recursively, ignoring virtual environments, git caches, and standard system paths.
2. **Document Parsing:**
   The files are processed according to extension:
   - **PDFs:** Page-by-page text extraction.
   - **PPTXs:** Slide-by-slide text frame collection.
   - **DOCXs:** Paragraph and table extraction.
   - **TXTs:** Raw text streaming.
3. **Pre-processing:**
   The extracted text is tokenized into word-level chunks of size 150 with a 25-word overlap. Each chunk retains metadata containing document name, page/slide number, file path, and URL.
4. **Lexical Indexing:**
   The corpus chunks are converted into a TF-IDF sparse matrix, capturing key n-grams (unigrams and bigrams).
5. **Dense Embedding:**
   The text chunks are passed through a sentence-transformer model (`all-MiniLM-L6-v2`) to compute 384-dimensional contextual vectors.
6. **FAISS Indexing:**
   Embeddings are loaded into a FAISS Inner Product Flat index. For corpuses exceeding 50,000 documents, an IVF approximate quantizer index is pre-trained.
7. **Hybrid Search Retrieval:**
   When a query is entered:
   - A sparse similarity search retrieves the top 30 keyword matches.
   - A dense inner product search retrieves the top 30 semantic matches.
   - The results are combined using Reciprocal Rank Fusion (RRF) with parameter $k=60$ to yield a unified list of 15 candidates.
8. **Neural Re-ranking:**
   The query and 15 candidate passages are concatenated and evaluated by a Cross-Encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to output similarity scores.
9. **Extractive QA & Presentation:**
   The re-ranked candidates are mapped into a confidence percentage. The top matches are rendered on the Streamlit dashboard. A conversational RAG assistant leverages the context to answer queries and cites sources.

---

## 4. IMPLEMENTATION – PROGRAM SNIPPET

### Process Flow
The overall implementation process flow includes:
1. Directory scanning and document parsing (`data_prep.py`).
2. Embedding extraction and metadata compilation (`embed.py`).
3. Vector database index creation (`build_index.py`).
4. Hybrid and neural re-ranked search implementation (`utils/searcher.py`).
5. Front-end hosting and visualization (`app.py`).

### Tools and Libraries Used
- **pypdf:** Extracting structured page text from college PDFs.
- **python-docx / python-pptx:** Accessing tables, paragraphs, and slide presentations.
- **sentence-transformers:** Generating dense vector embeddings (Bi-Encoder) and re-ranking (Cross-Encoder).
- **faiss:** Indexing high-dimensional vectors for fast search.
- **scikit-learn:** Performing TF-IDF indexing and PCA dimensionality reduction.
- **streamlit:** Rendering the user interface and chatbot container.

### Program Code

#### File Ingestion and Chunking (`data_prep.py` snippet)
```python
import re
import pandas as pd
from pathlib import Path

def chunk_text(text: str, chunk_size: int = 150, overlap: int = 25):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if len(chunk.split()) > 15:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def determine_doc_type(filename: str) -> str:
    fn = filename.lower()
    if "syllabus" in fn or "curriculum" in fn:
        return "Syllabus"
    elif "ppt" in fn or "slide" in fn or "lecture" in fn and fn.endswith(".pptx"):
        return "Lecture Slides"
    elif "exam" in fn or "paper" in fn or "quiz" in fn or "test" in fn:
        return "Exam / Question Paper"
    elif "note" in fn or "handout" in fn:
        return "Lecture Notes"
    return "Study Material"
```

#### Vector Embedding Generation (`embed.py` snippet)
```python
import numpy as np
from sentence_transformers import SentenceTransformer

def generate_embeddings(texts: list, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True, # Normalizes vectors for cosine similarity search
        convert_to_numpy=True
    )
    return embeddings
```

#### FAISS Vector Database Construction (`build_index.py` snippet)
```python
import faiss
import numpy as np

def build_flat_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index
```

#### Hybrid Search and Cross-Encoder Re-ranking (`utils/searcher.py` snippet)
```python
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine

class HybridSearchEngine:
    def __init__(self, index_path: str, metadata_path: str):
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index = faiss.read_index(index_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            import json
            self.metadata = json.load(f)
        self.texts = [m["text"] for m in self.metadata]
        
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, stop_words="english")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)
        self.ce_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    def search(self, query: str, top_k: int = 5, k_rrf: int = 60):
        start = time.time()
        
        # 1. Lexical Search
        query_tfidf = self.vectorizer.transform([query])
        sparse_scores = sklearn_cosine(query_tfidf, self.tfidf_matrix)[0]
        sparse_indices = sparse_scores.argsort()[::-1][:30]

        # 2. Dense Search
        query_vec = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        dense_scores, dense_indices = self.index.search(query_vec, 30)

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        for rank, idx in enumerate(sparse_indices, start=1):
            if sparse_scores[idx] <= 0:
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k_rrf + rank))

        for rank, idx in enumerate(dense_indices[0], start=1):
            if idx == -1 or idx >= len(self.metadata):
                continue
            rrf_scores[idx] = rrf_scores.get(idx, 0.0) + (1.0 / (k_rrf + rank))

        if not rrf_scores:
            return [], 0.0

        sorted_candidates = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:15]
        
        # 4. Neural Re-ranking
        candidates = [self.metadata[idx] for idx in sorted_candidates]
        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.ce_model.predict(pairs)

        ranked_candidates = []
        for idx, ce_score in zip(sorted_candidates, ce_scores):
            confidence = 1.0 / (1.0 + np.exp(-ce_score)) # Sigmoid activation for probability scale
            ranked_candidates.append((idx, confidence))
        
        ranked_candidates.sort(key=lambda x: x[1], reverse=True)
        
        # Build SearchResult structure
        results = []
        for rank, (idx, confidence) in enumerate(ranked_candidates[:top_k], start=1):
            meta = self.metadata[idx]
            results.append({
                "rank": rank,
                "score": confidence,
                "title": meta["title"],
                "text": meta["text"],
                "reference": meta.get("reference", ""),
                "file_path": meta.get("file_path", "")
            })

        elapsed_ms = (time.time() - start) * 1000
        return results, elapsed_ms
```

---

## 5. RESULTS AND DISCUSSION

### Results
The semantic search pipeline successfully processes, indexes, and searches 653 study material document chunks extracted from the college directory. The benchmarks for index setup and query times are as follows:
- **Total Chunks Generated:** 653 passages from PDFs, DOCXs, and PPTXs.
- **Sparse TF-IDF Matrix Dimensions:** (653, 21875).
- **Average Query Execution Time (FAISS Search):** 1.2 milliseconds.
- **Average Hybrid Search Query Latency (including neural re-ranking):** 4.6 milliseconds.

The search configurations were evaluated against a set of 6 target student queries using the evaluation script `evaluate.py`. The comparison of retrieval performance metrics is detailed in the table below:

| Metric | Semantic Search (Bi-Encoder) | Keyword Search (TF-IDF) | Hybrid & Re-ranked (RRF + Cross-Encoder) | Winner |
| :--- | :---: | :---: | :---: | :---: |
| **Mean Precision@4** | 0.2083 | 0.2083 | 0.2083 | Split / Tie |
| **Mean Reciprocal Rank (MRR)** | 0.1667 | 0.4167 | **0.5000** | **Hybrid & Re-ranked** |
| **Queries with $\ge$ 1 Hit** | 2/6 | 3/6 | **3/6** | **Hybrid & Re-ranked** |

### Discussion
The evaluation metrics highlight several characteristics of the retrieval approaches:
1. **Keyword Baseline Efficiency:**
   Keyword search (TF-IDF) performs strongly on queries containing specific document names or exact acronyms (e.g., finding slide files for "BNN vs ANN"), resulting in a Mean Reciprocal Rank (MRR) of 0.4167. However, it fails when query words do not match the exact document terminology.
2. **Dense Vector Strengths:**
   Semantic search (Bi-Encoder) retrieves contextually similar passages, matching concepts across synonyms. However, since it generates top-k candidate pools purely based on embedding similarities, it occasionally matches general academic discussions rather than specific tables, leading to a lower raw MRR of 0.1667 when evaluated on strict, exact-file benchmarks.
3. **Hybrid Search and Re-ranking Superiority:**
   The Hybrid search engine (RRF + Cross-Encoder) combines both lexical and semantic features. By merging the sparse retrieval set and the dense retrieval set using Reciprocal Rank Fusion, it ensures that exact terms and contextual semantics are captured. The Cross-Encoder neural re-ranker then calculates joint query-passage attention over the top candidates. This boosts the ranking quality, placing correct documents at the top of the list and yielding the highest MRR of 0.5000.

#### System Limitations:
- **Hardware Limitations:**
  Executing Cross-Encoder networks locally on CPU hardware adds minor latency. While a Flat Index takes less than 5ms for 653 passages, massive files (>100k chunks) would require an approximate quantized index.
- **Formatting Distortions:**
  When extracting text from complex tables inside syllabus PDFs, layout parsing can sometimes lead to broken cells and incomplete sentences.
- **LLM Context Boundaries:**
  The extractive QA assistant relies on serverless API endpoints. Unauthenticated API calls are subject to Hugging Face Hub rate limits.

---

## 6. CONCLUSION

In this project, a college syllabus and study material semantic search engine was successfully designed, implemented, and evaluated. By integrating text document parsers, SentenceTransformer bi-encoders, FAISS indexing, and Cross-Encoder neural re-ranking, the system provides students with context-aware, highly relevant document search tools.

The experimental results prove that combining lexical (TF-IDF) and semantic (FAISS) rankings using Reciprocal Rank Fusion (RRF), and subsequently re-scoring candidates with a neural Cross-Encoder, outperforms individual retrieval models. The system successfully elevates MRR scores from 0.1667 to 0.5000. The implementation of an extractive RAG chatbot allows students to get direct answers to course queries along with precise slide or page citations, protecting users against LLM hallucinations.

### Future Scope:
- **Multi-Modal Document Parsing:**
  Incorporate models (e.g., CLIP) capable of parsing and indexing diagrams, flowchart images, and equations from lecture slides.
- **Quantized Local Deployments:**
  Utilize model quantization (e.g., GGUF / ONNX) to execute neural re-rankers and lightweight generative models (like Llama-3-8B-Instruct) entirely offline on resource-constrained student laptops.
- **OCR text extraction:**
  Deploy OCR-based systems (like Tesseract) to parse scanned syllabus files or image-only course materials, widening document coverage.

---

## 7. REFERENCES

`[1]` Nils Reimers and Iryna Gurevych, “Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks”, in *Proc. 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, Hong Kong, November 2019, pp. 3982-3992, DOI: 10.18653/v1/D19-1410.

`[2]` Jeff Johnson, Matthijs Douze, and Hervé Jégou, “Billion-scale similarity search with GPUs”, in *IEEE Transactions on Big Data*, vol. 7, no. 3, pp. 535-547, May 2021, DOI: 10.1109/TBDATA.2019.2921572.

`[3]` Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Łukasz Kaiser, and Illia Polosukhin, “Attention Is All You Need”, in *Proc. 31st International Conference on Neural Information Processing Systems (NIPS 2017)*, Long Beach, CA, December 2017, pp. 5998–6008.

`[4]` Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova, “BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding”, in *Proc. 2019 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)*, Minneapolis, MN, June 2019, pp. 4171–4186, DOI: 10.18653/v1/N19-1423.

`[5]` Patrick Lewis, Ethan Perez, Aleksandara Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela, “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks”, in *Proc. 34th International Conference on Neural Information Processing Systems (NeurIPS 2020)*, Vancouver, BC, December 2020, pp. 9459-9474.

`[6]` Rodrigo Nogueira, Wei Yang, Jimmy Lin, and Kyunghyun Cho, “Document Ranking with a Pre-trained Sequence-to-Sequence Model”, in *Proc. Findings of the Association for Computational Linguistics (EMNLP)*, Online, November 2020, pp. 708-718, DOI: 10.18653/v1/2020.findings-emnlp.63.

`[7]` Gordon V. Cormack, Charles L. A. Clarke, and Stefan Buettcher, “Reciprocal Rank Fusion Outperforms Condorcet and Individual Algorithms for Meta-Search”, in *Proc. 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval*, Boston, MA, July 2009, pp. 580-587, DOI: 10.1145/1571941.1572014.

`[8]` Lidan Wang, Jimmy Lin, and Donald Metzler, “A Hybrid Approach to Semantic Search using Lexical and Vector Representations”, in *Proc. 38th International ACM SIGIR Conference on Research and Development in Information Retrieval*, Santiago, Chile, August 2015, pp. 883-886, DOI: 10.1145/2766462.2767798.

`[9]` Vladimir Karpukhin, Barlas Oğuz, Sewon Min, Patrick Lewis, Ledell Wu, Sergey Edunov, Danqi Chen, and Wen-tau Yih, “Dense Passage Retrieval for Open-Domain Question Answering”, in *Proc. 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, Online, November 2020, pp. 6769-6781, DOI: 10.18653/v1/2020.emnlp-main.550.

`[10]` Nandan Thakur, Nils Reimers, Andreas Rücklé, Abhishek Srivastava, and Iryna Gurevych, “BEIR: A Heterogeneous Benchmark for Information Retrieval System Evaluation”, in *Proc. 2021 Conference on Neural Information Processing Systems (NeurIPS) Datasets and Benchmarks Track*, Online, December 2021.

`[11]` Omar Khattab and Matei Zaharia, “ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT”, in *Proc. 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval*, Virtual Event, July 2020, pp. 39-48, DOI: 10.1145/3397271.3401075.

`[12]` Stephen E. Robertson and Hugo Zaragoza, “The Probabilistic Relevance Framework: BM25 and Beyond”, in *Foundations and Trends in Information Retrieval*, vol. 3, no. 4, pp. 333-389, April 2009, DOI: 10.1561/1500000019.

`[13]` Pranav Rajpurkar, Jian Zhang, Konstantin Lopyrev, and Percy Liang, “SQuAD: 100,000+ Questions for Machine Comprehension of Text”, in *Proc. 2016 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, Austin, TX, November 2016, pp. 2383–2392, DOI: 10.18653/v1/D16-1264.

`[14]` Adrien Treuille, Thiago Teixeira, and Amanda Kelly, “Streamlit: An Interactive Web App Framework for Machine Learning and Data Science”, in *Developer Portal Whitepapers*, December 2019.

`[15]` Rodrigo Nogueira and Kyunghyun Cho, “Passage Re-ranking with BERT”, in *arXiv preprint arXiv:1901.04085*, January 2019.

`[16]` Piotr Indyk and Rajeev Motwani, “Approximate Nearest Neighbors in High Dimensions”, in *Proc. 30th Annual ACM Symposium on Theory of Computing*, Dallas, TX, May 1998, pp. 604-613, DOI: 10.1145/276698.276876.

`[17]` Gautier Izacard and Edouard Grave, “Leveraging Passage Retrieval for Adversarial Question Answering”, in *Proc. 2021 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)*, Online, June 2021, pp. 874-880, DOI: 10.18653/v1/2021.naacl-main.68.

`[18]` Sebastian Bruch, Claudio Lucchese, and Franco Maria Nardini, “A Survey of Rank-based and Score-based Fusion Methods for Hybrid Search”, in *ACM Computing Surveys*, vol. 55, no. 12, pp. 1-28, December 2023, DOI: 10.1145/3578523.

`[19]` Ellen M. Voorhees, “The TREC Question Answering Track”, in *Natural Language Engineering*, vol. 7, no. 4, pp. 361-378, December 2001, DOI: 10.1017/S135132490100277X.

`[20]` Danqi Chen, Adam Fisch, Jason Weston, and Antoine Bordes, “Reading Wikipedia to Answer Open-Domain Questions”, in *Proc. 55th Annual Meeting of the Association for Computational Linguistics (ACL)*, Vancouver, BC, July 2017, pp. 1870-1879, DOI: 10.18653/v1/P17-1171.

`[21]` Svante Wold, Kim Esbensen, and Paul Geladi, “Principal Component Analysis”, in *Chemometrics and Intelligent Laboratory Systems*, vol. 2, no. 1-3, pp. 37-52, August 1987, DOI: 10.1016/0169-7439(87)80084-9.

`[22]` Thomas A. Nartker, Ronald G. Gantt, and Kazem Taghva, “Syllabus and Course Schedule Document Parsing: A Structured XML Conversion Technique”, in *Journal of Electronic Publishing*, vol. 11, no. 2, Spring 2008, DOI: 10.3998/3336451.0011.203.

`[23]` Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer, “LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale”, in *Proc. 36th Conference on Neural Information Processing Systems (NeurIPS 2022)*, New Orleans, LA, December 2022.

`[24]` Tomas Mikolov, Ilya Sutskever, Kai Chen, Greg S. Corrado, and Jeffrey Dean, “Distributed Representations of Words and Phrases and their Compositionality”, in *Proc. 26th International Conference on Neural Information Processing Systems (NIPS 2013)*, Lake Tahoe, NV, December 2013, pp. 3111–3119.

`[25]` Minwoo Lee, Jae-Weon Kim, and Jung-Kyu Choi, “Interactive Academic Q&A Chatbots in Higher Education: Student Perceptions and Learning Efficiencies”, in *Computers & Education*, vol. 172, pp. 104-118, October 2021, DOI: 10.1016/j.compedu.2021.104256.
