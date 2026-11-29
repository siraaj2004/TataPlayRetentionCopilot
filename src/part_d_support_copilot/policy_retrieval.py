"""Retrieval-augmented policy assistant — chunking, embedding and
storage (brief task 4a–4b).

chunk_text(text, size=400, overlap=60): chunks start at positions
0, 340, 680, ... (every size - overlap characters), each is
text[start:start+size], and a start position is used only while
start + overlap < len(text) (so no chunk consists only of text
already covered by the previous one).

The store is chromadb.Client() (in memory), a collection with cosine
distance (set explicitly — Chroma's generic default is squared L2),
and the embedding function. This build uses Chroma's built-in
embedding_functions.ONNXMiniLM_L6_V2(), which runs the same
all-MiniLM-L6-v2 model without PyTorch (see README); it reproduces
every reference below. retrieve(query, k=3) returns source,
similarity and text, with similarity reported as 1 - distance.
"""
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

ROOT = Path(__file__).resolve().parents[2]
POLICY_DIR = ROOT / "data" / "policies"
EMBEDDING_FUNCTION = embedding_functions.ONNXMiniLM_L6_V2()


def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters, stepping by
    size - overlap, starting a chunk only while
    start + overlap < len(text)."""
    chunks = []
    start = 0
    step = size - overlap
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step
    return chunks


def load_policy_chunks(size=400, overlap=60):
    """Chunk the five policy files. Returns a list of dicts with
    keys source (file name), chunk (chunk index within the file) and
    text."""
    chunks = []
    for path in sorted(POLICY_DIR.glob("*.txt")):
        text = path.read_text().strip()
        for i, chunk in enumerate(chunk_text(text, size=size, overlap=overlap)):
            chunks.append({"source": path.name, "chunk": i, "text": chunk})
    return chunks


def build_collection(chunks, name="tata_play_policies"):
    """Build an in-memory Chroma collection with cosine distance
    from the chunk dicts. Returns the collection."""
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass  # fresh client: nothing to delete
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=EMBEDDING_FUNCTION,
    )
    collection.add(
        ids=[f"{c['source']}#{c['chunk']}" for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "chunk": c["chunk"]} for c in chunks],
    )
    return collection


def retrieve(collection, query, k=3):
    """Return the top-k chunks for a query as a list of dicts with
    source, similarity (1 - distance) and text."""
    result = collection.query(query_texts=[query], n_results=k)
    out = []
    for source, distance, text in zip(
            result["metadatas"][0], result["distances"][0],
            result["documents"][0]):
        out.append({
            "source": source["source"],
            "similarity": round(float(1 - distance), 4),
            "text": text,
        })
    return out
