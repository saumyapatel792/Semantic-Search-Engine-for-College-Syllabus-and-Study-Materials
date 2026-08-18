"""
data_prep.py — Hyper-Local Document Parser
Scans the Deep Learning folder for Syllabus, PPTs, Slides, Notes, and Exam papers.
Parses PDFs, PPTXs, DOCXs, and TXTs, and chunks them with metadata.
Run: python data_prep.py
"""

import os
import re
import json
import pandas as pd
from pathlib import Path
from tqdm import tqdm

# Target directories to scan for study materials
SCAN_PATHS = [
    r"c:\AU\Sem-3\Deep-learning",
    r"c:\AU\Sem-3\Deep-learning\files (1)\data"
]

CHUNK_SIZE = 150      # Words per chunk
CHUNK_OVERLAP = 25    # Word overlap between chunks to preserve context


def clean_text(text: str) -> str:
    """Remove excessive whitespace and cleaning marks."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        if len(chunk.split()) > 15:   # Skip very short trailing chunks
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def extract_pdf_text(filepath: Path):
    """Extract text page by page from PDF files using pypdf."""
    import pypdf
    pages = []
    try:
        reader = pypdf.PdfReader(filepath)
        for idx, page in enumerate(reader.pages):
            text = page.extract_text()
            if text:
                cleaned = clean_text(text)
                if len(cleaned.strip()) > 10:
                    pages.append((idx + 1, cleaned))
    except Exception as e:
        print(f"  [ERROR] Parsing PDF '{filepath.name}': {e}")
    return pages


def extract_docx_text(filepath: Path):
    """Extract text from Word document paragraphs and tables using python-docx."""
    import docx
    try:
        doc = docx.Document(filepath)
        full_text = []
        # Paragraph text
        for para in doc.paragraphs:
            if para.text.strip():
                full_text.append(para.text.strip())
        # Table text
        for table in doc.tables:
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    full_text.append(" | ".join(row_text))
        
        combined = clean_text("\n".join(full_text))
        if combined:
            return [(1, combined)]
    except Exception as e:
        print(f"  [ERROR] Parsing Word document '{filepath.name}': {e}")
    return []


def extract_pptx_text(filepath: Path):
    """Extract text slide by slide from PowerPoint slides using python-pptx."""
    import pptx
    slides = []
    try:
        prs = pptx.Presentation(filepath)
        for idx, slide in enumerate(prs.slides):
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text.strip())
            
            combined = clean_text("\n".join(slide_text))
            if combined and len(combined) > 10:
                slides.append((idx + 1, combined))
    except Exception as e:
        print(f"  [ERROR] Parsing PowerPoint slides '{filepath.name}': {e}")
    return slides


def extract_txt_text(filepath: Path):
    """Extract text from plain text files."""
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().strip()
            if text:
                return [(1, clean_text(text))]
    except Exception as e:
        print(f"  [ERROR] Parsing text file '{filepath.name}': {e}")
    return []


def determine_doc_type(filename: str) -> str:
    """Classify the type of college document based on file name patterns."""
    fn = filename.lower()
    if "syllabus" in fn or "curriculum" in fn:
        return "Syllabus"
    elif "ppt" in fn or "slide" in fn or "lecture" in fn and fn.endswith(".pptx"):
        return "Lecture Slides"
    elif "exam" in fn or "paper" in fn or "quiz" in fn or "test" in fn or "midterm" in fn:
        return "Exam / Question Paper"
    elif "note" in fn or "handout" in fn or "class" in fn:
        return "Lecture Notes"
    else:
        return "Study Material"


def scan_directories(search_paths: list) -> list:
    """Scan search directories recursively for PDFs, PPTXs, DOCXs, and TXTs, avoiding virtual environments and caches."""
    all_files = []
    extensions = {".pdf", ".docx", ".pptx", ".txt"}
    seen_files = set()
    
    skip_dirs = {"venv", ".git", ".gemini", "models", "embeddings", "node_modules", "__pycache__", ".ipynb_checkpoints"}
    
    for path_str in search_paths:
        path = Path(path_str)
        if not path.exists():
            continue
        
        if path.is_file():
            if path.suffix.lower() in extensions:
                file_id = (path.name, path.stat().st_size)
                if file_id not in seen_files:
                    seen_files.add(file_id)
                    all_files.append(path)
            continue
            
        for root, dirs, files in os.walk(path):
            # Prune directory search in-place
            dirs[:] = [d for d in dirs if d not in skip_dirs and not d.startswith(".")]
            
            for file in files:
                filepath = Path(root) / file
                if filepath.suffix.lower() in extensions:
                    file_id = (filepath.name, filepath.stat().st_size)
                    if file_id not in seen_files:
                        seen_files.add(file_id)
                        all_files.append(filepath)
    return all_files


def main():
    output_dir = Path("data")
    output_dir.mkdir(exist_ok=True)

    files_to_parse = scan_directories(SCAN_PATHS)
    print(f"Found {len(files_to_parse)} college study files to index:")
    for f in files_to_parse:
        print(f"  • {f.name} ({f.suffix.upper()})")

    all_passages = []
    passage_id = 0

    print("\nParsing documents...")
    for filepath in tqdm(files_to_parse):
        suffix = filepath.suffix.lower()
        doc_type = determine_doc_type(filepath.name)
        
        # Extract content as list of (page_or_slide_num, text)
        if suffix == ".pdf":
            pages_data = extract_pdf_text(filepath)
        elif suffix == ".pptx":
            pages_data = extract_pptx_text(filepath)
        elif suffix == ".docx":
            pages_data = extract_docx_text(filepath)
        elif suffix == ".txt":
            pages_data = extract_txt_text(filepath)
        else:
            continue
            
        # Chunk text from each page/slide
        for page_num, text in pages_data:
            chunks = chunk_text(text)
            
            ref_label = f"Page {page_num}" if suffix != ".pptx" else f"Slide {page_num}"
            
            for chunk in chunks:
                all_passages.append({
                    'id': passage_id,
                    'title': filepath.name,
                    'url': filepath.as_uri(),  # Local file link for opening in browser/system
                    'text': chunk,
                    'doc_type': doc_type,
                    'reference': ref_label,
                    'file_path': str(filepath.resolve())
                })
                passage_id += 1

    if not all_passages:
        print("\n[WARNING] No text could be extracted from any files. Check that files are not corrupt or scanned images without text.")
        return

    df = pd.DataFrame(all_passages)
    df.to_csv(output_dir / "passages.csv", index=False)

    with open(output_dir / "passages.json", "w", encoding="utf-8") as f:
        json.dump(all_passages, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Extracted {len(all_passages)} passages from {df['title'].nunique()} documents.")
    print(f"Output files: data/passages.csv and data/passages.json")
    print(f"Average chunk length: {df['text'].str.split().str.len().mean():.1f} words")


if __name__ == "__main__":
    main()
