"""
rag_pipeline.py
================
Turns a large file (or folder of files) into a small, relevant context you
can safely feed an LLM, instead of dumping the whole document into the
prompt.

Pipeline:
    file(s) --[universal_file_reader]--> raw text
            --[chunk_text]--------------> chunks
            --[Embedder]-----------------> vectors
            --[VectorStore]--------------> searchable index
            --[query]--------------------> top-k relevant chunks
            --[summarize_chunks] (optional) --> compressed context

Two embedding backends are supported out of the box:
    - "tfidf"                 : zero external downloads, pure scikit-learn.
                                 Good default, works fully offline.
    - "sentence-transformers" : much better semantic search quality, but
                                 downloads a small model on first use
                                 (needs internet + `pip install sentence-transformers`).

Install:
    pip install scikit-learn numpy
    # optional, for better embeddings:
    pip install sentence-transformers

Basic usage:

    from rag_pipeline import build_index, query, summarize_chunks

    store = build_index("my_dataset")              # file or folder path
    results = query(store, "what was Q3 revenue?", top_k=5)

    for score, chunk, source in results:
        print(source, score, chunk[:100])

    context = summarize_chunks([c for _, c, _ in results])
    # `context` is now small enough to safely pass to an LLM prompt
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

from universal_file_reader import read_file, read_folder


# --------------------------------------------------------------------------
# 1. Chunking
# --------------------------------------------------------------------------

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 30) -> List[str]:
    """
    Split text into overlapping word-based chunks.

    Args:
        text: the full text to split.
        chunk_size: approx number of words per chunk.
        overlap: number of words repeated between consecutive chunks,
                 so context isn't lost at chunk boundaries.
    """
    words = text.split()
    if not words:
        return []

    chunks = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))
        if start + chunk_size >= len(words):
            break
    return chunks


# --------------------------------------------------------------------------
# 2. Embedding backends
# --------------------------------------------------------------------------

class Embedder:
    """Pluggable embedder. Defaults to TF-IDF (offline, no downloads)."""

    def __init__(self, backend: str = "tfidf"):
        self.backend = backend
        self._model = None
        self._vectorizer = None

        if backend == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._vectorizer = TfidfVectorizer(stop_words="english")
        elif backend == "sentence-transformers":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
        else:
            raise ValueError(f"Unknown embedding backend: {backend}")

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit on a corpus and return embeddings (used when building the index)."""
        if self.backend == "tfidf":
            matrix = self._vectorizer.fit_transform(texts)
            return matrix.toarray()
        else:
            return self._model.encode(texts, normalize_embeddings=True)

    def transform(self, texts: List[str]) -> np.ndarray:
        """Embed new text (e.g. a query) using an already-fitted model."""
        if self.backend == "tfidf":
            matrix = self._vectorizer.transform(texts)
            return matrix.toarray()
        else:
            return self._model.encode(texts, normalize_embeddings=True)


# --------------------------------------------------------------------------
# 3. Vector store
# --------------------------------------------------------------------------

@dataclass
class VectorStore:
    embedder: Embedder
    vectors: np.ndarray = field(default_factory=lambda: np.array([]))
    chunks: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)

    def search(self, query_text: str, top_k: int = 5) -> List[Tuple[float, str, str]]:
        """Return the top_k (score, chunk, source) most relevant to query_text."""
        if len(self.chunks) == 0:
            return []

        query_vec = self.embedder.transform([query_text])[0]

        # cosine similarity
        norms = np.linalg.norm(self.vectors, axis=1) * np.linalg.norm(query_vec)
        norms[norms == 0] = 1e-10
        scores = (self.vectors @ query_vec) / norms

        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(float(scores[i]), self.chunks[i], self.sources[i]) for i in top_idx]

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "VectorStore":
        with open(path, "rb") as f:
            return pickle.load(f)


# --------------------------------------------------------------------------
# 4. Build index (the full "read -> chunk -> embed -> store" step)
# --------------------------------------------------------------------------

def build_index(
    path: str,
    chunk_size: int = 200,
    overlap: int = 30,
    backend: str = "tfidf",
) -> VectorStore:
    """
    Build a searchable vector index from a single file or a folder of files.

    Args:
        path: path to a file or a folder (folder is read recursively).
        chunk_size / overlap: passed to chunk_text().
        backend: "tfidf" (default, offline) or "sentence-transformers".
    """
    if Path(path).is_dir():
        file_texts = read_folder(path)
    else:
        file_texts = {path: read_file(path)}

    all_chunks: List[str] = []
    all_sources: List[str] = []

    for source, text in file_texts.items():
        for chunk in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
            all_chunks.append(chunk)
            all_sources.append(source)

    if not all_chunks:
        raise ValueError(f"No readable text found at: {path}")

    embedder = Embedder(backend=backend)
    vectors = embedder.fit_transform(all_chunks)

    return VectorStore(embedder=embedder, vectors=vectors, chunks=all_chunks, sources=all_sources)


# --------------------------------------------------------------------------
# 5. Query
# --------------------------------------------------------------------------

def query(store: VectorStore, query_text: str, top_k: int = 5) -> List[Tuple[float, str, str]]:
    """Retrieve the top_k most relevant chunks for query_text from the store."""
    return store.search(query_text, top_k=top_k)


# --------------------------------------------------------------------------
# 6. Summarization / compression of retrieved chunks
# --------------------------------------------------------------------------

def summarize_chunks(
    chunks: List[str],
    max_words: Optional[int] = None,
    llm_summarize_fn=None,
) -> str:
    """
    Compress a list of retrieved chunks into a single context string.

    Args:
        chunks: the chunks to compress (e.g. from `query()`).
        max_words: if set, truncate the joined result to this many words
                   (cheap, no-LLM compression).
        llm_summarize_fn: optional callable(text: str) -> str. Pass in a
                   function that calls an LLM (e.g. the Claude API) to get
                   real abstractive summarization instead of plain
                   concatenation/truncation. Example:

                       def summarize_with_claude(text):
                           resp = client.messages.create(
                               model="claude-sonnet-4-6",
                               max_tokens=500,
                               messages=[{
                                   "role": "user",
                                   "content": f"Summarize concisely:\\n\\n{text}"
                               }],
                           )
                           return resp.content[0].text

                       summarize_chunks(chunks, llm_summarize_fn=summarize_with_claude)
    """
    joined = "\n\n".join(chunks)

    if llm_summarize_fn is not None:
        return llm_summarize_fn(joined)

    if max_words is not None:
        words = joined.split()
        if len(words) > max_words:
            joined = " ".join(words[:max_words]) + " ..."

    return joined


# --------------------------------------------------------------------------
# 7. End-to-end convenience function
# --------------------------------------------------------------------------

def get_relevant_context(
    path: str,
    question: str,
    top_k: int = 5,
    chunk_size: int = 200,
    overlap: int = 30,
    backend: str = "tfidf",
    max_words: Optional[int] = None,
    llm_summarize_fn=None,
) -> str:
    """
    One-call pipeline: file/folder + question -> small distilled context.

    Equivalent to: build_index -> query -> summarize_chunks
    """
    store = build_index(path, chunk_size=chunk_size, overlap=overlap, backend=backend)
    results = query(store, question, top_k=top_k)
    relevant_chunks = [chunk for _, chunk, _ in results]
    return summarize_chunks(relevant_chunks, max_words=max_words, llm_summarize_fn=llm_summarize_fn)


# --------------------------------------------------------------------------
# CLI usage: python rag_pipeline.py <file_or_folder> "<question>"
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 3:
        print('Usage: python rag_pipeline.py <file_or_folder> "<question>"')
        sys.exit(1)

    target, question = sys.argv[1], sys.argv[2]
    store = build_index(target)
    results = query(store, question, top_k=5)

    print(f"\nTop matches for: {question!r}\n")
    for score, chunk, source in results:
        print(f"[{score:.3f}] ({source})\n{chunk}\n")
