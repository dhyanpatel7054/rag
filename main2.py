import streamlit as st
st.set_page_config(page_title="Document Manager", layout="wide")
import os
import time
import hashlib
from tempfile import NamedTemporaryFile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional

# IO / OCR / parsing
import fitz  # PyMuPDF
from PIL import Image
import openpyxl
from pptx import Presentation

# LangChain
from langchain.schema import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader, PyMuPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain.chains.retrieval import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Qdrant
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

# LLM
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

# Utilities
from langdetect import detect
from loguru import logger
from tenacity import retry, stop_after_attempt, wait_exponential
from dotenv import load_dotenv
from io import BytesIO

from langchain.chains.summarize import load_summarize_chain

# Optional OCR
try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
    _paddle_ocr = PaddleOCR(use_angle_cls=True, lang="en")
except Exception as e:
    logger.warning("PaddleOCR not available; will fallback to pytesseract for OCR.")
    PADDLE_AVAILABLE = False
    import pytesseract

load_dotenv()

# ---------------------------
# Configuration
# ---------------------------
QDRANT_URL = os.getenv("QDRANT_API_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME", "documents")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
MIN_CHUNK_LENGTH = int(os.getenv("MIN_CHUNK_LENGTH", "30"))
SCANNER_PAGE_DPI = int(os.getenv("SCANNER_PAGE_DPI", "200"))
API_KEY = os.getenv("API_KEY")

genai.configure(api_key=API_KEY)
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/embedding-001",
    google_api_key=API_KEY
)

# ---------------------------
# Advanced Ingestion Pipeline (from your provided code)
# ---------------------------
def compute_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def safe_write_temp(uploaded_file) -> str:
    suffix = os.path.splitext(uploaded_file.name)[1] or ""
    with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name

def detect_language(text: str) -> Optional[str]:
    try:
        return detect(text)
    except Exception:
        return None

def llm_extract_keywords_stub(text: str) -> List[str]:
    words = [w.lower().strip(".,;:()[]{}") for w in text.split()]
    freq = {}
    for w in words:
        if len(w) > 4:
            freq[w] = freq.get(w, 0) + 1
    top = sorted(freq.items(), key=lambda x: -x[1])[:8]
    return [k for k, _ in top]

@st.cache_resource
def get_qdrant_client() -> QdrantClient:
    if not QDRANT_URL:
        raise RuntimeError("Missing QDRANT_API_URL")
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
def upsert_points(client: QdrantClient, collection_name: str, points: List[qmodels.PointStruct]):
    client.upsert(collection_name=collection_name, points=points)

def fetch_existing_chunk_hashes(client: QdrantClient, collection_name: str, limit: int = 100000) -> set:
    try:
        scroll_res = client.scroll(collection_name=collection_name, with_payload=True, limit=limit)
        hashes = set()
        for p in scroll_res:
            payload = p.payload or {}
            ch = payload.get("chunk_hash")
            if ch:
                hashes.add(ch)
        return hashes
    except Exception as e:
        logger.exception("Failed to fetch existing hashes")
        return set()

class BaseLoader:
    def load(self, file_path: str) -> List[Document]:
        raise NotImplementedError

class TxtLoader(BaseLoader):
    def load(self, file_path: str) -> List[Document]:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        docs = [Document(page_content=raw, metadata={})]
        return splitter.split_documents(docs)

class PdfLoader(BaseLoader):
    def load(self, file_path: str) -> List[Document]:
        try:
            loader = fitz.open(file_path)
            docs = []
            for pno in range(len(loader)):
                page = loader.load_page(pno)
                text = page.get_text("text")
                if text and text.strip():
                    docs.append(Document(page_content=text, metadata={"page": pno + 1}))
            if docs:
                return splitter.split_documents(docs)
            return self._ocr_pdf(file_path)
        except Exception as e:
            logger.warning(f"PyMuPDF extraction failed: {e}")
            return self._ocr_pdf(file_path)

    def _ocr_pdf(self, file_path: str) -> List[Document]:
        docs = []
        pdf = fitz.open(file_path)
        for idx in range(len(pdf)):
            page = pdf.load_page(idx)
            pix = page.get_pixmap(dpi=SCANNER_PAGE_DPI)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = ocr_image_to_text(img)
            if text and text.strip():
                docs.append(Document(page_content=text, metadata={"page": idx + 1}))
        return splitter.split_documents(docs)

class PptLoader(BaseLoader):
    def load(self, file_path: str) -> List[Document]:
        prs = Presentation(file_path)
        docs = []
        for i, slide in enumerate(prs.slides, start=1):
            slide_text = []
            for shape in slide.shapes:
                if hasattr(shape, "text") and shape.text and shape.text.strip():
                    slide_text.append(shape.text)
            if slide_text:
                docs.append(Document(page_content="\n".join(slide_text), metadata={"slide_no": i}))
        return splitter.split_documents(docs)

class ExcelLoader(BaseLoader):
    def load(self, file_path: str) -> List[Document]:
        wb = openpyxl.load_workbook(file_path, read_only=True)
        docs = []
        for sheet in wb.worksheets:
            rows = []
            for row in sheet.iter_rows(values_only=True):
                rows.append("\t".join(str(c) if c is not None else "" for c in row))
            content = "\n".join(rows)
            docs.append(Document(page_content=content, metadata={"sheet": sheet.title, "row_count": len(rows)}))
        return splitter.split_documents(docs)

class ImageLoader(BaseLoader):
    def load(self, file_path: str) -> List[Document]:
        img = Image.open(file_path)
        text = ocr_image_to_text(img)
        if text and text.strip():
            return splitter.split_documents([Document(page_content=text, metadata={})])
        return []

def ocr_image_to_text(img: Image.Image) -> str:
    if PADDLE_AVAILABLE:
        try:
            res = _paddle_ocr.ocr(img, cls=True)
            lines = []
            for page in res:
                for line in page:
                    lines.append(line[-1][0])
            return "\n".join(lines)
        except Exception as e:
            logger.warning(f"PaddleOCR failed: {e}")
    try:
        import pytesseract
        return pytesseract.image_to_string(img)
    except Exception as e:
        logger.exception("Both OCR methods failed")
        return ""

def loader_for_extension(ext: str) -> BaseLoader:
    ext = ext.lower()
    if ext in [".pdf"]:
        return PdfLoader()
    if ext in [".pptx", ".ppt"]:
        return PptLoader()
    if ext in [".xlsx", ".xls"]:
        return ExcelLoader()
    if ext in [".txt"]:
        return TxtLoader()
    if ext in [".png", ".jpg", ".jpeg", ".bmp", ".tiff"]:
        return ImageLoader()
    return TxtLoader()

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", ".", "!", "?", " "]
)

def prepare_point_from_doc(doc: Document, file_level_hash: str, uploader: Optional[str] = None) -> Optional[qmodels.PointStruct]:
    text = doc.page_content.strip()
    if len(text) < MIN_CHUNK_LENGTH:
        return None
    chunk_hash = compute_sha256(text)
    lang = detect_language(text)
    keywords = llm_extract_keywords_stub(text)

    payload = dict(doc.metadata or {})
    payload.update({
        "file_hash": file_level_hash,
        "chunk_hash": chunk_hash,
        "language": lang,
        "keywords": keywords,
        "uploader": uploader,
        "ingested_at": int(time.time()),
        "text_excerpt": text[:300]
    })
    return qmodels.PointStruct(
        id=None,
        vector=None,
        payload=payload
    )

def _flush_docs_to_qdrant(docs_and_hashes, client: QdrantClient, collection_name: str, uploader: Optional[str]):
    try:
        from langchain_qdrant import QdrantVectorStore
    except Exception as e:
        logger.exception("LangChain QdrantVectorStore not available.")
        raise

    vector_store = QdrantVectorStore(client=client, collection_name=collection_name, embedding=embedding_model)
    documents = []
    for doc, ch in docs_and_hashes:
        if doc.metadata is None:
            doc.metadata = {}
        doc.metadata["chunk_hash"] = ch
        documents.append(doc)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    def safe_add(docs_batch):
        vector_store.add_documents(docs_batch)
    
    try:
        safe_add(documents)
        logger.info(f"Inserted batch of {len(documents)} documents")
    except Exception as e:
        logger.exception("Failed to insert documents batch")

def process_files_and_index(streamlit_files, client: Optional[QdrantClient]=None, collection_name: str = INDEX_NAME, show_progress=True, uploader: Optional[str]=None):
    if client is None:
        client = get_qdrant_client()

    existing_hashes = fetch_existing_chunk_hashes(client, collection_name)
    tmp_paths = []
    
    try:
        for f in streamlit_files:
            tmp = safe_write_temp(f)
            tmp_paths.append((f, tmp))

        docs_to_insert = []
        inserted_hashes = set()
        total_files = len(tmp_paths)
        
        if show_progress:
            pbar = st.progress(0)
            text_status = st.empty()
        
        processed_files = 0

        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {}
            for f, path in tmp_paths:
                ext = os.path.splitext(path)[1].lower()
                loader = loader_for_extension(ext)
                futures[ex.submit(loader.load, path)] = (f, path)

            for fut in as_completed(futures):
                f, path = futures[fut]
                try:
                    docs: List[Document] = fut.result()
                    file_level_h = file_hash(path)
                    for doc in docs:
                        text = doc.page_content.strip()
                        if len(text) < MIN_CHUNK_LENGTH:
                            continue
                        ch = compute_sha256(text)
                        if ch in existing_hashes or ch in inserted_hashes:
                            continue
                        doc.metadata = doc.metadata or {}
                        doc.metadata.update({"file_hash": file_level_h, "file_name": os.path.basename(path)})
                        docs_to_insert.append((doc, ch))
                        inserted_hashes.add(ch)
                    processed_files += 1
                    if show_progress and 'pbar' in locals():
                        pbar.progress(int(processed_files / total_files * 100))
                        text_status.text(f"Processed {processed_files}/{total_files}: {os.path.basename(path)}")
                except Exception as e:
                    logger.exception(f"Loader failed for file {path}: {e}")

                if len(docs_to_insert) >= BATCH_SIZE:
                    _flush_docs_to_qdrant(docs_to_insert, client, collection_name, uploader)
                    docs_to_insert = []

        if docs_to_insert:
            _flush_docs_to_qdrant(docs_to_insert, client, collection_name, uploader)

        return {"status": "ok", "inserted": len(inserted_hashes)}
    finally:
        for _, p in tmp_paths:
            try:
                os.remove(p)
            except Exception:
                pass

# ---------------------------
# Search Functionality (fixed)
# ---------------------------
@st.cache_resource
def load_llm_and_retriever():
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=API_KEY,
        convert_system_message_to_human=True,
        streaming=False
    )

    prompt_template = """
You are a dictionary lookup assistant. Your task is to return the definition(s) 
for the given term from the provided dictionary context.

**Matching Rules**:
1. Search terms case-insensitively.
2. If the queried term exists exactly in the context → return it directly.
3. If the exact term is not found, return the closest related term from the context 
   (e.g., if the user asks "firearms policy" but only "firearms guideline" exists, return that).
4. When returning a closest match, clearly mark it with "(closest match)" in the output.

**Formatting Rules**:
1. Format each entry exactly as: "<term>" — <definition> (p.page_numbers)
2. Always include the full definition text, not just page numbers.
3. If multiple definitions exist, separate them with semicolons.
4. Merge duplicate page numbers; sort them in ascending order.
5. If page numbers are consecutive, combine them into a single range (e.g., 12-14).
6. Do not invent definitions or synonyms not present in the context.

**Failure Rule**:
- If neither the exact term nor a reasonable closest match is found in the context, respond exactly:
  "Sorry, this is not in my knowledge."

**Question**:
{input}

**Context**:
{context}

**Page Numbers**: {page_no}
**Slide Numbers**: {slide_no}
"""

    Prompt = ChatPromptTemplate.from_template(prompt_template)
    combine_docs_chain = create_stuff_documents_chain(llm, Prompt)

    vector_store = QdrantVectorStore(
        client=get_qdrant_client(),
        collection_name=INDEX_NAME,
        embedding=embedding_model
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",   # Maximal Marginal Relevance
        search_kwargs={
            "k": 15,         # broader recall
            "lambda_mult": 0.7  # balance diversity & relevance
        }
    )
    retrieval_chain = create_retrieval_chain(
        combine_docs_chain=combine_docs_chain,
        retriever=retriever,
    )
    return llm, retriever, retrieval_chain

def get_dynamic_k(query: str) -> int:
    if len(query.split()) < 3:  # very short queries
        return 20
    elif len(query.split()) < 10:
        return 15
    return 10

def search_in_document():
    query = st.text_input("Enter your question")
    if not query:
        return
    
    with st.spinner("Searching for answer..."):
        try:
            llm, retriever, retrieval_chain = load_llm_and_retriever()
            
            # dynamic k
            k_value = get_dynamic_k(query)
            retriever.search_kwargs["k"] = k_value
            
            # retrieve
            retrieved_docs = retriever.get_relevant_documents(query)
            
            # collect metadata
            page_nos = [str(doc.metadata.get("page", "")) for doc in retrieved_docs if doc.metadata.get("page")]
            slide_nos = [str(doc.metadata.get("slide_no", "")) for doc in retrieved_docs if doc.metadata.get("slide_no")]
            
            result = retrieval_chain.invoke({
                "input": query,
                "page_no": ", ".join(page_nos),
                "slide_no": ", ".join(slide_nos),
            })
            
            st.markdown(f"**Answer:** {result['answer']}")
            
            # show sources
            st.markdown("**Sources:**")
            for doc in retrieved_docs:
                st.markdown(f"- {doc.metadata.get('file_name', 'Unknown')} (p.{doc.metadata.get('page', '-')})")
                
        except Exception as e:
            st.error(f"Error during search: {str(e)}")

# ---------------------------
# Main App
# ---------------------------
def main():
    st.title("Document Upload & Search")
    tab1, tab2 = st.tabs(["Upload Document", "Search in Documents"])

    with tab1:
        st.header("Upload Your Document")
        uploaded_files = st.file_uploader("Choose files", type=["txt", "pdf", "ppt", "pptx", "xls", "xlsx", "jpg", "jpeg", "png"], accept_multiple_files=True)
        
        if st.button("Process & Index"):
            if not uploaded_files:
                st.warning("Please upload at least one file.")
            else:
                client = get_qdrant_client()
                res = process_files_and_index(uploaded_files, client=client, collection_name=INDEX_NAME, show_progress=True, uploader="streamlit_user")
                st.success(f"Done. Inserted {res.get('inserted',0)} new chunks.")

    with tab2:
        st.header("Ask a Question")
        search_in_document()

if __name__ == "__main__":
    main()