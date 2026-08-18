"""
app.py — Streamlit UI for College Syllabus & Study Material Search Engine
Provides extractive QA, RRF hybrid retrieval, and Plotly 2D vector space cluster projections.
Run: streamlit run app.py
"""

import os
import sys
import re
import time
import json
import requests
import numpy as np
import pandas as pd
import streamlit as st
import wikipediaapi
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import PCA
import plotly.express as px
from collections import Counter
import platform
import subprocess

def open_local_file(file_path: str):
    if not file_path:
        st.toast("[Warning] No file path available for this document.")
        return
    path = Path(file_path)
    if not path.exists():
        st.toast(f"[Error] File does not exist: {file_path}")
        return
    try:
        system = platform.system()
        if system == "Windows":
            os.startfile(str(path.resolve()))
        elif system == "Darwin":  # macOS
            subprocess.run(["open", str(path.resolve())], check=True)
        else:  # Linux
            subprocess.run(["xdg-open", str(path.resolve())], check=True)
        st.toast(f"[Success] Opened: {path.name}")
    except Exception as e:
        st.toast(f"[Error] Failed to open file: {e}")

def render_result_card(r, rank: int, key_suffix: str = ""):
    badge_class = "badge-material"
    if r.doc_type == "Syllabus":
        badge_class = "badge-syllabus"
    elif r.doc_type == "Lecture Slides":
        badge_class = "badge-slides"
    elif r.doc_type == "Exam / Question Paper":
        badge_class = "badge-exam"
    elif r.doc_type == "Lecture Notes":
        badge_class = "badge-notes"
    elif r.doc_type == "Wikipedia Fallback" or r.doc_type == "Wikipedia Supplement":
        badge_class = "badge-fallback"

    st.markdown(
        f"""
        <div class="stCard">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <span class="badge {badge_class}">{r.doc_type}</span>
                <small style="color:#888;">{r.reference}</small>
            </div>
            <h4 style="margin:5px 0 10px 0; color:#ffffff;">{r.title}</h4>
            <p style="font-style:italic; color:#cccccc; font-size:0.95rem;">"{r.text}"</p>
        """,
        unsafe_allow_html=True
    )
    
    # Render direct folder click / reference button
    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        if r.url:
            if r.doc_type in ["Wikipedia Fallback", "Wikipedia Supplement"] or r.url.startswith("http"):
                st.link_button(" View Source Document", r.url, key=f"btn_link_{r.passage_id}_{rank}_{key_suffix}", use_container_width=True)
            else:
                if st.button(" Open Document", key=f"open_doc_{r.passage_id}_{rank}_{key_suffix}", use_container_width=True):
                    open_local_file(r.file_path)
    with col_btn2:
        if show_scores:
            st.progress(
                min(float(r.score), 1.0),
                text=f"Re-rank Confidence: {r.score:.4f}"
            )
    st.markdown("</div>", unsafe_allow_html=True)

    # Surrounding context viewer
    if r.doc_type not in ["Wikipedia Fallback", "Wikipedia Supplement"]:
        with st.expander(" View Surrounding Context", expanded=False):
            context_chunks = hybrid_engine.get_surrounding_context(r.passage_id, window_size=2)
            for chunk in context_chunks:
                if chunk["is_target"]:
                    st.markdown(f"** {chunk['reference']}:** {chunk['text']}")
                else:
                    st.markdown(f" *{chunk['reference']}:* {chunk['text']}")

sys.path.insert(0, str(Path(__file__).parent))
from utils.searcher import SemanticSearchEngine, KeywordSearchEngine, HybridSearchEngine, SearchResult
from utils.reader import QAReader

# ── Config ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="College Syllabus & Study Material Semantic Search",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for a Sleek, Modern, Academic Dark Theme
st.markdown("""
<style>
    /* Dark glassmorphic blocks */
    .stCard {
        border-radius: 10px;
        padding: 20px;
        background-color: #1e222b;
        border: 1px solid #2d3139;
        margin-bottom: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.2s, border-color 0.2s;
    }
    .stCard:hover {
        transform: translateY(-2px);
        border-color: #4b6ef5;
    }
    
    /* Custom Badge elements */
    .badge {
        padding: 4px 10px;
        border-radius: 5px;
        font-weight: bold;
        font-size: 0.8rem;
        color: white;
        display: inline-block;
        margin-bottom: 8px;
    }
    .badge-syllabus { background-color: #0d6efd; }
    .badge-slides { background-color: #fd7e14; }
    .badge-exam { background-color: #dc3545; }
    .badge-notes { background-color: #198754; }
    .badge-material { background-color: #6f42c1; }
    .badge-fallback { background-color: #6c757d; }
    
    /* Metric Card Customizations */
    [data-testid="stMetricValue"] {
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: bold;
        color: #4b6ef5;
    }
</style>
""", unsafe_allow_html=True)

INDEX_PATH = "models/faiss_flat.index"
METADATA_PATH = "embeddings/metadata.json"
EMBEDDINGS_PATH = "embeddings/embeddings.npy"

# ── Load engines (cached resource for one-time loading) ──────────────────────
@st.cache_resource(show_spinner="Loading Hybrid search engine & re-ranker...")
def load_search_engines():
    try:
        semantic = SemanticSearchEngine(INDEX_PATH, METADATA_PATH)
        keyword = KeywordSearchEngine(METADATA_PATH)
        hybrid = HybridSearchEngine(INDEX_PATH, METADATA_PATH)
        return semantic, keyword, hybrid
    except Exception as e:
        st.error(f"Failed to load search indexes: {e}. Please run data_prep.py, embed.py, and build_index.py first.")
        st.stop()

@st.cache_resource(show_spinner="Loading QA Reader model (may take a moment)...")
def load_qa_reader():
    return QAReader()


# ── Wikipedia Fallback Helpers ──────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'\[\d+\]', '', text)
    text = re.sub(r'={2,}.*?={2,}', '', text)
    return text.strip()

def chunk_text(text: str, chunk_size: int = 150, overlap: int = 20):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if len(chunk.split()) > 10:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def search_wikipedia_title(query: str):
    url = "https://en.wikipedia.org/w/api.php"
    params = {"action": "query", "list": "search", "srsearch": query, "format": "json"}
    headers = {"User-Agent": "CollegeSearchProject/1.0 (educational project)"}
    try:
        response = requests.get(url, params=params, headers=headers)
        if response.status_code == 200:
            search_results = response.json().get("query", {}).get("search", [])
            if search_results:
                return search_results[0]["title"]
    except:
        pass
    return None

def fetch_wikipedia_fallback(query: str, semantic_engine, top_k: int = 5):
    wiki = wikipediaapi.Wikipedia(
        language='en',
        user_agent='CollegeSearchProject/1.0 (educational project)'
    )
    page = wiki.page(query)
    title = query
    if page.exists():
        title = page.title
    else:
        title = search_wikipedia_title(query)
        if title:
            page = wiki.page(title)
            
    if not page or not page.exists():
        return [], 0.0
        
    start_time = time.time()
    
    raw_text = clean_text(page.text)
    chunks = chunk_text(raw_text)
    if not chunks:
        return [], 0.0
        
    query_vec = semantic_engine.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
    chunk_vecs = semantic_engine.model.encode(chunks, normalize_embeddings=True, convert_to_numpy=True)
    
    similarities = cosine_similarity(query_vec, chunk_vecs)[0]
    top_indices = np.argsort(similarities)[::-1][:top_k]
    
    results = []
    for rank, idx in enumerate(top_indices, start=1):
        score = float(similarities[idx])
        results.append(SearchResult(
            rank=rank,
            score=score,
            title=title,
            text=chunks[idx],
            url=page.fullurl,
            passage_id=idx,
            doc_type="Wikipedia Fallback",
            reference=f"Section {idx+1}",
            file_path=""
        ))
        
    elapsed_ms = (time.time() - start_time) * 1000
    return results, elapsed_ms


def transcribe_audio_query(audio_bytes: bytes, filename: str, mime_type: str, openai_key: str = "", hf_token: str = "") -> str:
    # 1. Save audio bytes to a temp file in a safe workspace directory
    temp_dir = Path("data/uploads")
    temp_dir.mkdir(exist_ok=True)
    
    # Preserve suffix to determine mime type in transcription script
    suffix = Path(filename).suffix or ".wav"
    temp_file = temp_dir / f"temp_voice{suffix}"
    
    with open(temp_file, "wb") as f:
        f.write(audio_bytes)
        
    try:
        # 2. Spawn standalone python process to run transcription
        python_exe = sys.executable or str(Path("venv/Scripts/python.exe").resolve())
        script_path = str(Path("utils/transcribe.py").resolve())
        
        # Pass keys or "None" if empty to preserve argument positions
        okey = openai_key.strip() if openai_key else "None"
        htoken = hf_token.strip() if hf_token else "None"
        
        result = subprocess.run(
            [python_exe, script_path, str(temp_file.resolve()), okey, htoken],
            capture_output=True,
            text=True,
            timeout=40
        )
        
        # 3. Clean up the temp file
        if temp_file.exists():
            temp_file.unlink()
            
        if result.returncode == 0:
            return result.stdout.strip()
        else:
            raise Exception(result.stdout.strip() or result.stderr.strip() or "Subprocess failed with unknown error")
    except Exception as e:
        if temp_file.exists():
            temp_file.unlink()
        raise e


def text_to_speech(text: str) -> bytes:
    from gtts import gTTS
    import io
    # Clean citations and markup
    clean_text = re.sub(r'\[[^\]]+\]', '', text)
    clean_text = clean_text.replace('*', '').replace('_', '').strip()
    
    tts = gTTS(text=clean_text, lang='en', tld='com')
    fp = io.BytesIO()
    tts.write_to_fp(fp)
    fp.seek(0)
    return fp.read()


# ── Load engines (cached resource for one-time loading) ──────────────────────
semantic_engine, keyword_engine, hybrid_engine = load_search_engines()
qa_reader = load_qa_reader()


# Initialize Chatbot session state
from utils.chatbot import CurriculumChatbot
if "chatbot" not in st.session_state:
    st.session_state["chatbot"] = CurriculumChatbot(hybrid_engine)
chatbot = st.session_state["chatbot"]

# ── Sidebar Settings ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("##  Settings & Controls")
    
    top_k = st.slider("Number of search results (Top-K)", min_value=1, max_value=10, value=4)
    score_threshold = st.slider("Re-rank Confidence Cutoff", min_value=0.0, max_value=1.0, value=0.10, step=0.05, help="Filter out low-relevance results.")
    show_scores = st.checkbox("Show confidence/similarity scores", value=True)
    enable_fallback = st.checkbox("Enable Wikipedia Fallback", value=True, help="If query doesn't match college documents, search Wikipedia.")
    enable_wiki_supplement = st.checkbox("Fetch Wikipedia alongside local files", value=True, help="Retrieve and show matching Wikipedia pages side-by-side with your local slides and documents.")
    enable_tts = st.checkbox("🔊 Enable Voice Responses (TTS)", value=False, help="Automatically read answers out loud using text-to-speech.")
    
    st.divider()
    st.subheader(" Catalog Filters")
    categories = ["Syllabus", "Lecture Slides", "Exam / Question Paper", "Lecture Notes", "Study Material"]
    selected_doc_types = st.multiselect("Active Document Types", options=categories, default=categories)
    
    st.divider()
    st.subheader(" Ingest New Curriculum File")
    uploaded_file = st.file_uploader(
        "Upload a syllabus, handout, notes, or slides:",
        type=["pdf", "docx", "pptx", "txt"],
        help="Upload new study materials to parse and embed them in real-time."
    )
    
    if uploaded_file is not None:
        processed_uploads = st.session_state.get("processed_uploads", set())
        if uploaded_file.name not in processed_uploads:
            with st.spinner(f"Ingesting & embedding {uploaded_file.name}..."):
                # Save uploaded file
                upload_dir = Path("data/uploads")
                upload_dir.mkdir(exist_ok=True)
                filepath = upload_dir / uploaded_file.name
                with open(filepath, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # Import parser functions from data_prep
                try:
                    from data_prep import (
                        extract_pdf_text,
                        extract_docx_text,
                        extract_pptx_text,
                        extract_txt_text,
                        chunk_text,
                        determine_doc_type
                    )
                    suffix = filepath.suffix.lower()
                    doc_type = determine_doc_type(filepath.name)
                    
                    pages_data = []
                    if suffix == ".pdf":
                        pages_data = extract_pdf_text(filepath)
                    elif suffix == ".pptx":
                        pages_data = extract_pptx_text(filepath)
                    elif suffix == ".docx":
                        pages_data = extract_docx_text(filepath)
                    elif suffix == ".txt":
                        pages_data = extract_txt_text(filepath)
                        
                    if pages_data:
                        new_passages = []
                        start_id = len(hybrid_engine.metadata)
                        
                        for page_num, text in pages_data:
                            chunks = chunk_text(text)
                            ref_label = f"Page {page_num}" if suffix != ".pptx" else f"Slide {page_num}"
                            for chunk in chunks:
                                new_passages.append({
                                    'id': start_id,
                                    'title': filepath.name,
                                    'url': filepath.resolve().as_uri(),
                                    'text': chunk,
                                    'doc_type': doc_type,
                                    'reference': ref_label,
                                    'file_path': str(filepath.resolve())
                                })
                                start_id += 1
                        
                        if new_passages:
                            # Generate embeddings for the new passages using the same model
                            new_texts = [p["text"] for p in new_passages]
                            new_embs = hybrid_engine.model.encode(
                                new_texts,
                                normalize_embeddings=True,
                                convert_to_numpy=True
                            ).astype("float32")
                            
                            # Append to existing embeddings.npy
                            if Path(EMBEDDINGS_PATH).exists():
                                existing_embs = np.load(EMBEDDINGS_PATH).astype("float32")
                                combined_embs = np.vstack([existing_embs, new_embs])
                            else:
                                combined_embs = new_embs
                            np.save(EMBEDDINGS_PATH, combined_embs)
                            
                            # Add to active FAISS index and save
                            hybrid_engine.index.add(new_embs)
                            import faiss
                            faiss.write_index(hybrid_engine.index, INDEX_PATH)
                            
                            # Append metadata and save
                            hybrid_engine.metadata.extend(new_passages)
                            with open(METADATA_PATH, "w", encoding="utf-8") as f:
                                json.dump(hybrid_engine.metadata, f, indent=2)
                                
                            processed_uploads.add(uploaded_file.name)
                            st.session_state["processed_uploads"] = processed_uploads
                            st.toast(f"Successfully indexed {len(new_passages)} passages from {uploaded_file.name}!")
                            
                            # Clear resources cache so everything is reloaded from updated files
                            st.cache_resource.clear()
                            st.rerun()
                        else:
                            st.error("Could not extract any chunks from the document.")
                    else:
                        st.error("Failed to parse the file or no text was extracted.")
                except Exception as e:
                    st.error(f"Error parsing file: {e}")

    st.divider()
    st.subheader(" Chatbot API Settings")
    openai_key = st.text_input("OpenAI API Key (Optional)", type="password", help="Enables GPT-4o-mini RAG")
    hf_token = st.text_input("Hugging Face Token (Required for voice search)", type="password", help="Required for serverless voice transcription if no OpenAI key is used.")
    hf_model = st.selectbox(
        "HF Chat Model",
        ["HuggingFaceH4/zephyr-7b-beta", "mistralai/Mistral-7B-Instruct-v0.2", "meta-llama/Meta-Llama-3-8B-Instruct"],
        index=0
    )
    if st.button("Clear Chat History", use_container_width=True):
        chatbot.clear_history()
        st.toast("Chat history cleared!")

    st.divider()
    st.markdown("###  Recommended Syllabus Queries")
    example_queries = [
        "What is the difference between BNN and ANN?",
        "Explain deep learning syllabus coverage topics",
        "Grading policy or assessment parameters",
        "Explain backpropagation algorithm",
        "Explain what is a perceptron"
    ]
    for eq in example_queries:
        if st.button(eq, use_container_width=True):
            st.session_state["search_input"] = eq
            st.rerun()

    st.divider()
    st.markdown("###  System Stack")
    st.code("sentence-transformers\nFAISS (Dense Index)\nTF-IDF (Sparse Index)\nCross-Encoder Re-ranker\nExtractive TinyRoBERTa QA\nPlotly Visualizer", language="text")


# ── Main Header ──────────────────────────────────────────────────────────────
st.title(" College Syllabus & Study Material Semantic Search Engine")
st.caption("A Two-Stage Hybrid (Dense + Sparse) Retrieval Engine with Neural Re-ranking, Extractive QA, and High-Dimensional Cluster Visualizations.")

# Voice Search Audio Input
audio_file = st.audio_input("Search using voice input:")
if audio_file:
    audio_bytes = audio_file.read()
    audio_hash = hash(audio_bytes)
    if st.session_state.get("last_audio_hash") != audio_hash:
        st.session_state["last_audio_hash"] = audio_hash
        with st.spinner("Transcribing speech..."):
            try:
                transcribed_text = transcribe_audio_query(
                    audio_bytes,
                    audio_file.name,
                    audio_file.type,
                    openai_key=openai_key,
                    hf_token=hf_token
                )
                if transcribed_text.strip():
                    st.session_state["search_input"] = transcribed_text.strip()
                    st.toast("Success Audio transcribed successfully!")
                    st.rerun()
                else:
                    st.warning("Audio transcribed to empty text. Try speaking clearly.")
            except Exception as e:
                st.error(f"Speech transcription failed: {e}")

# Main query input bar
query = st.text_input(
    "Search your syllabus, slides, previous papers, and notes:",
    value=st.session_state.get("search_input", ""),
    placeholder="e.g. 'What is the syllabus of unit 3?' or 'ANN architecture'",
    key="search_input"
)

# Execute search retrieval if query exists
hy_results = []
sem_results = []
kw_results = []
wiki_results = []
hy_time = 0.0
sem_time = 0.0
kw_time = 0.0
wiki_time = 0.0
is_fallback = False
qa_ans = None

if query:
    with st.spinner("Executing retrieval pipeline..."):
        # Run three engines for comparison
        sem_results, sem_time = semantic_engine.search(query, top_k=top_k * 2)
        kw_results, kw_time = keyword_engine.search(query, top_k=top_k * 2)
        hy_results, hy_time = hybrid_engine.search(query, top_k=top_k * 3)

        # Filter hybrid results based on category filters and confidence cutoff
        hy_results = [
            r for r in hy_results 
            if r.doc_type in selected_doc_types and r.score >= score_threshold
        ][:top_k]

    # Fetch Wikipedia alongside if enabled
    if enable_wiki_supplement:
        with st.spinner("Searching Wikipedia for supplemental context..."):
            wiki_results, wiki_time = fetch_wikipedia_fallback(query, semantic_engine, top_k=top_k)

    # Handle Wikipedia Fallback (only if not supplement, and local results are empty or poor)
    if not enable_wiki_supplement and enable_fallback and (not hy_results or hy_results[0].score < 0.22):
        with st.spinner("Checking Wikipedia for general academic context fallback..."):
            fallback_res, fallback_time = fetch_wikipedia_fallback(query, semantic_engine, top_k=top_k)
            if fallback_res:
                hy_results = fallback_res
                hy_time = fallback_time
                is_fallback = True

    # Extractive QA Reader
    if hy_results and not is_fallback:
        with st.spinner("Extracting direct answer span..."):
            # Concatenate top 2 chunks to read
            context = " ".join([r.text for r in hy_results[:2]])
            qa_ans = qa_reader.answer_question(query, context)

# ── 4 Tab Layout ──────────────────────────────────────────────────────────
tab_search, tab_chat, tab_analytics, tab_logs = st.tabs([
    " Course Search",
    " Conversational RAG Chatbot",
    " Curriculum Analytics",
    " Retrieval Engine Logs"
])

# --- Tab 1: Course Search Results ---
with tab_search:
    if not query:
        st.info("Enter a search query above or click a recommended query in the sidebar to search curriculum materials.")
    else:
        # Metrics Display
        col1, col2, col3 = st.columns(3)
        col1.metric("Retrieved Chunks", len(hy_results))
        col2.metric("Pipeline Time", f"{hy_time:.0f} ms")
        if is_fallback:
            col3.metric("Search Source", "Wikipedia Fallback")
        else:
            col3.metric("Search Source", "Local Curriculum")

        st.divider()

        # QA Reader Highlight Block
        if qa_ans and qa_ans["answer"]:
            st.markdown(
                f"""
                <div style="background-color:#1c3d2e; border:1px solid #198754; border-radius:10px; padding:20px; margin-bottom:25px;">
                    <h4 style="color:#2ca02c; margin-top:0;"> Dynamic Extractive Answer</h4>
                    <p style="font-size:1.15rem; color:#f8f9fa;">"{qa_ans['answer']}"</p>
                    <small style="color:rgba(255,255,255,0.6);">Confidence: {qa_ans['score']:.1%}</small>
                </div>
                """,
                unsafe_allow_html=True
            )
            if enable_tts:
                with st.spinner("Generating audio answer..."):
                    try:
                        audio_bytes = text_to_speech(qa_ans["answer"])
                        st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                    except Exception as e:
                        st.warning(f"Could not generate speech: {e}")

        if enable_wiki_supplement and wiki_results and not is_fallback:
            col_search_left, col_search_right = st.columns([1, 1])
            
            with col_search_left:
                st.markdown("###  Local Curriculum Materials")
                if not hy_results:
                    st.info("No local matches found matching your filters/confidence threshold.")
                else:
                    for r in hy_results:
                        render_result_card(r, rank=r.rank, key_suffix="local")
                        
            with col_search_right:
                st.markdown("###  Wikipedia Supplemental Articles")
                for r in wiki_results:
                    render_result_card(r, rank=r.rank, key_suffix="wiki")
        else:
            if is_fallback:
                st.info(
                    f" **Wikipedia Fallback Active**: We found no relevant topics in your local syllabus/study materials. "
                    f"Felled back to Wikipedia articles for **'{hy_results[0].title}'**."
                )
            
            if not hy_results:
                st.warning("No matches found matching your filters/confidence threshold.")
            else:
                for r in hy_results:
                    render_result_card(r, rank=r.rank, key_suffix="single")

# --- Tab 2: Conversational Chatbot ---
with tab_chat:
    st.subheader(" Conversational Curriculum AI (RAG)")
    st.caption("Ask questions about the course and get conversational answers generated from retrieved documents.")

    # Display existing chat messages
    for msg in chatbot.history:
        role = "user" if msg["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.write(msg["content"])
            
    # Get user input
    chat_query = st.chat_input("Ask me anything about your course materials...")
    if chat_query:
        with st.chat_message("user"):
            st.write(chat_query)
            
        with st.chat_message("assistant"):
            with st.spinner("Retrieving sources & generating answer..."):
                response, sources = chatbot.generate_response(
                    query=chat_query,
                    openai_key=openai_key,
                    hf_token=hf_token,
                    model_name=hf_model
                )
                st.write(response)
                
                if enable_tts:
                    with st.spinner("Generating voice response..."):
                        try:
                            audio_bytes = text_to_speech(response)
                            st.audio(audio_bytes, format="audio/mp3", autoplay=True)
                        except Exception as e:
                            st.warning(f"Could not generate speech: {e}")
                
                if sources:
                    with st.expander(" View Retrieved Sources for this response"):
                        for idx, s in enumerate(sources, start=1):
                            st.markdown(f"**Source #{idx}: {s['title']} ({s['reference']})** (Confidence: {s['score']:.4f})")
                            st.markdown(f"> *\"{s['text']}\"*")
                            if s.get("url"):
                                if s.get("doc_type") == "Wikipedia Fallback" or s["url"].startswith("http"):
                                    st.link_button(" View Source Document", s["url"], key=f"chat_link_{idx}", use_container_width=False)
                                else:
                                    if st.button(" Open Document", key=f"chat_open_{idx}", use_container_width=False):
                                        open_local_file(s["file_path"])
        st.rerun()



# --- Tab 4: Curriculum Analytics ---
with tab_analytics:
    st.subheader(" Curriculum Analytics & Metadata Dashboard")
    
    # 1. Metric stats
    total_docs = len(set([m["title"] for m in hybrid_engine.metadata]))
    total_chunks = len(hybrid_engine.metadata)
    total_words = sum([len(m["text"].split()) for m in hybrid_engine.metadata])

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric("Total Indexed Files", total_docs)
    m_col2.metric("Total Extracted Passages", total_chunks)
    m_col3.metric("Total Word Count", f"{total_words:,}")

    st.divider()

    col_c1, col_c2 = st.columns(2)

    with col_c1:
        st.markdown("###  Document Types Distribution")
        doc_types = [m.get("doc_type", "Study Material") for m in hybrid_engine.metadata]
        df_types = pd.DataFrame(doc_types, columns=["doc_type"])
        fig_pie = px.pie(
            df_types, 
            names="doc_type", 
            hole=0.4,
            color_discrete_sequence=px.colors.qualitative.Pastel
        )
        fig_pie.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            margin=dict(l=10, r=10, t=10, b=10)
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_c2:
        st.markdown("###  Top Files by Number of Passages")
        file_titles = [m["title"] for m in hybrid_engine.metadata]
        df_files = pd.DataFrame(file_titles, columns=["File Title"]).value_counts().reset_index(name="Passage Count")
        fig_bar = px.bar(
            df_files.head(10), 
            x="Passage Count", 
            y="File Title", 
            orientation="h",
            color="Passage Count",
            color_continuous_scale="Viridis"
        )
        fig_bar.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#ffffff",
            margin=dict(l=10, r=10, t=10, b=10),
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.divider()
    st.markdown("###  Top Academic Keywords (Excluding Stopwords)")
    # Generate word counts
    STOPWORDS = set([
        "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with", "by", 
        "about", "against", "between", "into", "through", "during", "before", "after", 
        "above", "below", "of", "to", "up", "off", "down", "in", "out", "on", "over", 
        "under", "again", "further", "then", "once", "here", "there", "when", "where", 
        "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", 
        "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", 
        "very", "s", "t", "can", "will", "just", "don", "should", "now", "using", 
        "use", "used", "also", "each", "from", "this", "that", "these", "those", "is", 
        "are", "was", "were", "be", "been", "being", "have", "has", "had", "having", 
        "do", "does", "did", "doing", "can", "could", "should", "would", "must"
    ])

    all_words = []
    for meta in hybrid_engine.metadata:
        words = re.findall(r'\b[a-zA-Z]{4,}\b', meta["text"].lower())
        all_words.extend([w for w in words if w not in STOPWORDS])
        
    word_counts = Counter(all_words).most_common(25)
    df_words = pd.DataFrame(word_counts, columns=["Keyword", "Frequency"])

    fig_words = px.bar(
        df_words, 
        x="Keyword", 
        y="Frequency", 
        color="Frequency",
        color_continuous_scale="Purples"
    )
    fig_words.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="#ffffff",
        margin=dict(l=10, r=10, t=10, b=10)
    )
    st.plotly_chart(fig_words, use_container_width=True)

# --- Tab 5: Engine Comparison Logs ---
with tab_logs:
    if not query:
        st.info("Enter a search query above to view side-by-side engine retrieval logs.")
    else:
        st.subheader("How Dense, Sparse, and Re-ranked retrievers differed:")
        col_left, col_mid, col_right = st.columns(3)
        
        with col_left:
            st.markdown("###  Semantic Search (Bi-Encoder)")
            st.caption(f"Speed: {sem_time:.1f} ms  Model: `all-MiniLM-L6-v2`")
            for r in sem_results[:top_k]:
                st.markdown(f"**#{r.rank}** [{r.doc_type}] **{r.title}** ({r.reference})")
                st.markdown(f"Score: `{r.score:.4f}`  *{r.text[:100]}...*")
                st.divider()
                
        with col_mid:
            st.markdown("###  Keyword Search (TF-IDF)")
            st.caption(f"Speed: {kw_time:.1f} ms  Baseline n-grams")
            if not kw_results:
                st.warning("No keyword matches (exact lexical terms missing).")
            for r in kw_results[:top_k]:
                st.markdown(f"**#{r.rank}** [{r.doc_type}] **{r.title}** ({r.reference})")
                st.markdown(f"Score: `{r.score:.4f}`  *{r.text[:100]}...*")
                st.divider()

        with col_right:
            st.markdown("###  Hybrid RRF + Re-Ranked")
            st.caption(f"Speed: {hy_time:.1f} ms  Combined and Re-ranked")
            for r in hy_results[:top_k]:
                st.markdown(f"**#{r.rank}** [{r.doc_type}] **{r.title}** ({r.reference})")
                st.markdown(f"Score: `{r.score:.4f}`  *{r.text[:100]}...*")
                st.divider()
