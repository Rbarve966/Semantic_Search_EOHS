"""
gdocs_app.py — Streamlit UI for the EOHS Semantic Search Engine.
 
This module is the final stage of the pipeline. It loads preprocessed
data (chunked text, embeddings, page-image index) from disk, connects
to Google Drive for document downloads, and presents an interactive
search interface to the user.
 
Typical usage:
    streamlit run gdocs_app.py
"""
import streamlit as st
import pickle
import numpy as np
import os
import io
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials
from google.auth.transport.requests import Request
from googleapiclient.http import MediaIoBaseDownload

# ── Load Data ─────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_data(show_spinner=False)
def load_data():
    """Load and cache all preprocessed search data from disk.
 
    Reads three artefacts produced by the Jupyter notebook pipeline:
    - ``gdocs_chunked_data.pkl``: list of chunk dicts with text and metadata.
    - ``gdocs_embeddings.npy``: NumPy array of shape (n_chunks, 384).
    - ``gdocs_index.pkl``: dict mapping (file_name, page_number) → image path.
 
    Returns:
        tuple:
            - chunked_data (list[dict]): Chunk records with ``text`` and
              ``metadata`` keys (``file_name``, ``file_id``, ``page_number``).
            - embeddings (numpy.ndarray): Float32 array of shape (n_chunks, 384).
            - gdocs_index (dict): Lookup table from (str, int) tuples to PNG paths.
 
    Raises:
        FileNotFoundError: If any of the three expected files are missing.
    """
    with open("gdocs_chunked_data.pkl", "rb") as f:
        chunked_data = pickle.load(f)
    embeddings = np.load("gdocs_embeddings.npy")
    with open("gdocs_index.pkl", "rb") as f:
        gdocs_index = pickle.load(f)
    return chunked_data, embeddings, gdocs_index

@st.cache_resource(show_spinner=False)
def load_drive_service():
    """Authenticate with Google Drive and return an authorised service client.
 
    Reads a base64-encoded, pickled OAuth2 token from Streamlit secrets
    (``st.secrets["google"]["token"]``), refreshes it if expired, and
    builds a Google Drive API v3 service object.
 
    Returns:
        googleapiclient.discovery.Resource: An authorised Drive v3 service
        object that can be used to list, export, and download files.
 
    Raises:
        KeyError: If ``st.secrets["google"]["token"]`` is not configured.
        google.auth.exceptions.RefreshError: If the token cannot be refreshed.
    """
    import base64
    import pickle
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build
    
    # Load from Streamlit secrets
    token_b64 = st.secrets["google"]["token"]
    token_bytes = base64.b64decode(token_b64)
    creds = pickle.loads(token_bytes)
    
    # Refresh if expired
    if creds and creds.expired and creds.refresh_token:
        creds.refresh(Request())
    
    service = build(
        'drive', 
        'v3', 
        credentials=creds,
        cache_discovery=False  # 👈 prevents GCE metadata lookup
    )
    return service

# Add these lines before the UI section
model = load_model()
chunked_data, embeddings, gdocs_index = load_data()
service = load_drive_service()
# ── Search Functions ───────────────────────────────────────────────────────────

def semantic_search(query, chunked_data, embeddings, model, top_k=5):
    """Return the top-k chunks most semantically similar to the query.
 
    Encodes the query into a 384-dimensional vector and computes cosine
    similarity against all pre-computed chunk embeddings. Deduplicates
    results so that at most one chunk per (file_name, page_number) pair
    is returned.
 
    Args:
        query (str): The user's natural-language search query.
        chunked_data (list[dict]): Chunk records as returned by ``load_data()``.
        embeddings (numpy.ndarray): Array of shape (n_chunks, 384) containing
            pre-computed chunk embeddings.
        model (SentenceTransformer): The loaded embedding model used to encode
            the query.
        top_k (int, optional): Maximum number of results to return.
            Defaults to 5.
 
    Returns:
        list[dict]: Up to ``top_k`` result dicts, each containing:
            - ``score`` (float): Cosine similarity score, rounded to 4 d.p.
            - ``text`` (str): Raw chunk text.
            - ``metadata`` (dict): ``file_name``, ``file_id``, ``page_number``.
            - ``match_type`` (str): Always ``'Semantic Match'``.
    """
    query_embedding = model.encode([query])
    scores = cosine_similarity(query_embedding, embeddings)[0]
    top_indices = scores.argsort()[-top_k:][::-1]
    
    results = []
    seen_pages = set()
    for i in top_indices:
        meta = chunked_data[i]['metadata']
        key = (meta['file_name'], meta['page_number'])
        if key in seen_pages:
            continue
        seen_pages.add(key)
        results.append({
            'score': round(float(scores[i]), 4),
            'text': chunked_data[i]['text'],
            'metadata': meta,
            'match_type': 'Semantic Match'
        })
    return results[:top_k]

def smart_search(query, chunked_data, embeddings, model, top_k=5):
    """Run a hybrid search: exact phrase → semantic + keyword boost.
 
    Executes the following strategy in order:
 
    1. **Exact phrase match** — scans all chunks for the full query string
       (case-insensitive). Returns immediately if any matches are found.
    2. **Semantic search** — encodes the query and retrieves top-k results
       by cosine similarity via :func:`semantic_search`.
    3. **Keyword boost** — increments the score of semantic results that
       also contain individual query keywords (excluding common stop words)
       by ``0.1`` per matched keyword, then re-sorts by descending score.
 
    Args:
        query (str): The user's natural-language search query.
        chunked_data (list[dict]): Chunk records as returned by ``load_data()``.
        embeddings (numpy.ndarray): Array of shape (n_chunks, 384).
        model (SentenceTransformer): The loaded embedding model.
        top_k (int, optional): Maximum number of results to return.
            Defaults to 5.
 
    Returns:
        list[dict]: Up to ``top_k`` result dicts, each containing:
            - ``score`` (float): Similarity score (boosted where applicable).
            - ``text`` (str): Raw chunk text.
            - ``metadata`` (dict): ``file_name``, ``file_id``, ``page_number``.
            - ``match_type`` (str): One of ``'Exact Match'``,
              ``'Semantic Match'``, or ``'Keyword + Semantic Match'``.
    """
    query_lower = query.lower().strip()
    stop_words = {"of", "the", "a", "an", "and", "or", "is", "in", "to", "for", "with", "on", "at"}
    query_keywords = [w for w in query_lower.split() if w not in stop_words]

    # Step 1 — Exact phrase match
    phrase_results = {}
    for chunk in chunked_data:
        if query_lower in chunk['text'].lower():
            key = (chunk['metadata']['file_name'], chunk['metadata']['page_number'])
            if key not in phrase_results:
                phrase_results[key] = {
                    'score': 1.0,
                    'text': chunk['text'],
                    'metadata': chunk['metadata'],
                    'match_type': 'Exact Match'
                }
    if phrase_results:
        return list(phrase_results.values())[:top_k]

    # Step 2 — Get semantic results
    semantic_results = semantic_search(query, chunked_data, embeddings, model, top_k)
    
    # Step 3 — Boost semantic results that also have keyword matches
    for result in semantic_results:
        text_lower = result['text'].lower()
        matches = sum(1 for kw in query_keywords if kw in text_lower)
        if matches > 0:
            result['score'] += 0.1 * matches  # boost score
            result['match_type'] = 'Keyword + Semantic Match'
    
    # Sort by boosted score
    semantic_results.sort(key=lambda x: x['score'], reverse=True)
    return semantic_results[:top_k]
 
# ── Download Function ──────────────────────────────────────────────────────────

def download_doc(service, file_id, file_name):
    """Export a Google Doc as a .docx file and return its raw bytes.
 
    Uses the Google Drive ``files.export`` API to convert the specified
    Google Doc to the Office Open XML (.docx) format and streams the
    content into an in-memory buffer.
 
    Args:
        service (googleapiclient.discovery.Resource): An authorised Drive v3
            service object, as returned by :func:`load_drive_service`.
        file_id (str): The Google Drive file ID of the document to export.
        file_name (str): The display name of the file, used only for error
            messages shown in the UI.
 
    Returns:
        bytes or None: The raw .docx bytes if the export succeeds, or
        ``None`` if an exception is raised (an error message is also
        displayed in the Streamlit UI via ``st.error``).
    """
    try:
        request = service.files().export_media(
            fileId=file_id,
            mimeType='application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        )
        doc_content = io.BytesIO()
        downloader = MediaIoBaseDownload(doc_content, request)
        done = False
        while not done:
            status, done = downloader.next_chunk()
        return doc_content.getvalue()
    except Exception as e:
        st.error(f"Download failed: {e}")
        return None

# ── UI ─────────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="EOHS Document Search", layout="wide")
st.title("📄 EOHS Document Search")

query = st.text_input("🔍 Enter your search", placeholder="e.g. fire safety procedure")

if query:
    results = smart_search(query, chunked_data, embeddings, model, top_k=5)

    if not results:
        st.warning("No results found. Try different keywords.")
    else:
        st.subheader(f"{len(results)} result(s) found")

        for rank, result in enumerate(results, 1):
            meta = result['metadata']
            file_name = meta['file_name']
            page_num = meta['page_number']
            file_id = meta['file_id']
            match_type = result.get('match_type', '')
            score = result.get('score', 0)

            with st.expander(
                f"#{rank} · {file_name} — Page {page_num} ({match_type})",
                expanded=(rank == 1)
            ):
                col1, col2 = st.columns([3, 1])

                with col1:
                    st.caption(f"File: **{file_name}** | Page: **{page_num}** | Score: **{score}**")

                with col2:
                    # Download button
                    doc_bytes = download_doc(service, file_id, file_name)
                    if doc_bytes:
                        st.download_button(
                            label="⬇ Download Doc",
                            data=doc_bytes,
                            file_name=f"{file_name}.docx",
                            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                            key=f"dl_{rank}"
                        )

                st.markdown("**Matched text:**")
                st.code(result['text'][:500], language=None)

                st.markdown("**Page preview:**")
                img_key = (file_name, page_num)
                img_path = gdocs_index.get(img_key)

                if img_path and os.path.exists(img_path):
                    st.image(img_path, use_container_width=True)
                else:
                    st.info(f"Screenshot not available for page {page_num}")
