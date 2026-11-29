"""RAG knowledge base for the NexusDesk demo.

Chunks every Markdown document in docs/ and retrieves the most relevant
chunks for a query. With a Google API key it uses Gemini text embeddings;
without one it falls back to a local hashed bag-of-words vectoriser so the
app still runs end to end (clearly labelled in the UI).
"""

import glob
import hashlib
import math
import os
import re

DOCS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs")

# Current Google embedding model (per ai.google.dev/gemini-api/docs/embeddings and
# .../docs/deprecations: text-embedding-004 shut down 2026-01-14; gemini-embedding-2
# released 2026-04-22 with no shutdown announced). Override with GEMINI_EMBED_MODEL.
EMBED_MODEL = os.environ.get("GEMINI_EMBED_MODEL", "gemini-embedding-2")


def load_chunks():
    """Split each doc into one chunk per '## ' section (title joins the first)."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*.md"))):
        doc_name = os.path.basename(path)
        text = open(path, "r", encoding="utf-8").read()
        parts = re.split(r"(?m)^(?=## )", text)
        for part in parts:
            part = part.strip()
            if part:
                chunks.append({"doc": doc_name, "text": part})
    return chunks


def _tokenise(text):
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in toks]


def _hash_embed(text, idf=None, dims=1024):
    vec = [0.0] * dims
    for tok in _tokenise(text):
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16)
        weight = idf.get(tok, 1.0) if idf else 1.0
        vec[h % dims] += weight
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def _format_for_embedding(text, kind):
    """gemini-embedding-2 takes task instructions as prefixes instead of task_type."""
    if EMBED_MODEL.startswith("gemini-embedding-2"):
        if kind == "query":
            return f"task: search result | query: {text}"
        return f"title: none | text: {text}"
    return text


def _gemini_embed(texts, api_key, kind="document"):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    config = None
    if not EMBED_MODEL.startswith("gemini-embedding-2"):
        task_type = "RETRIEVAL_QUERY" if kind == "query" else "RETRIEVAL_DOCUMENT"
        config = types.EmbedContentConfig(task_type=task_type)
    vectors = []
    for text in texts:  # one call per text: batch lists can return a single embedding
        resp = client.models.embed_content(
            model=EMBED_MODEL, contents=_format_for_embedding(text, kind), config=config)
        vectors.append(list(resp.embeddings[0].values))
    return vectors


def _cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / (
        (math.sqrt(sum(x * x for x in a)) or 1.0) * (math.sqrt(sum(y * y for y in b)) or 1.0)
    )


class KnowledgeBase:
    def __init__(self, api_key=None):
        self.chunks = load_chunks()
        self.embedder = "local-hashing"
        self.vectors = None
        self.embed_error = None
        # idf over chunks makes the local fallback rank distinctive terms higher
        n = len(self.chunks)
        df = {}
        for c in self.chunks:
            for tok in set(_tokenise(c["text"])):
                df[tok] = df.get(tok, 0) + 1
        self.idf = {tok: 1.0 + math.log((n + 1) / (count + 1)) for tok, count in df.items()}
        if api_key:
            try:
                self.vectors = _gemini_embed([c["text"] for c in self.chunks], api_key)
                self.embedder = f"gemini {EMBED_MODEL}"
            except Exception as exc:
                self.vectors = None
                self.embed_error = str(exc)[:200]
        if self.vectors is None:
            self.vectors = [_hash_embed(c["text"], self.idf) for c in self.chunks]

    def retrieve(self, query, k=3, api_key=None):
        if self.embedder.startswith("gemini") and api_key:
            qv = _gemini_embed([query], api_key, kind="query")[0]
        else:
            qv = _hash_embed(query, self.idf)
        scored = [(_cosine(qv, v), c) for v, c in zip(self.vectors, self.chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"doc": c["doc"], "text": c["text"], "score": round(s, 3)} for s, c in scored[:k]]
