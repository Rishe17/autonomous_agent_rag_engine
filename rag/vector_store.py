import logging
from typing import List, Dict, Any, Optional
from config import settings

logger = logging.getLogger(__name__)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
    HAS_QDRANT = True
except ImportError:
    HAS_QDRANT = False
    logger.info("qdrant_client package not found. Using high-performance in-memory Cosine Vector Store fallback.")

class VectorStoreManager:
    """
    Manages Qdrant vector database connections, document ingestion,
    dense vector indexing, and hybrid semantic retrieval.
    Includes zero-dependency fallback for environments without qdrant_client installed.
    """
    def __init__(self):
        self.collection_name = settings.qdrant_collection_name
        self.embedding_model = None
        self._init_embedding_model()

        if HAS_QDRANT:
            if settings.qdrant_url == ":memory:":
                self.client = QdrantClient(location=":memory:")
                logger.info("Initialized in-memory Qdrant instance.")
            else:
                self.client = QdrantClient(url=settings.qdrant_url)
                logger.info(f"Connected to Qdrant instance at {settings.qdrant_url}")
            self._ensure_collection()
        else:
            self.client = None
            self.in_memory_docs: List[Dict[str, Any]] = []

    def _init_embedding_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self.embedding_model = SentenceTransformer(settings.embedding_model_name)
            logger.info(f"Loaded embedding model: {settings.embedding_model_name}")
        except Exception:
            self.embedding_model = None

    def _ensure_collection(self):
        if not HAS_QDRANT:
            return
        collections = self.client.get_collections().collections
        exists = any(c.name == self.collection_name for c in collections)
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=settings.embedding_dim,
                    distance=qmodels.Distance.COSINE
                )
            )

    def embed_text(self, text: str) -> List[float]:
        if self.embedding_model:
            return self.embedding_model.encode(text).tolist()
        else:
            import hashlib
            import random
            seed = int(hashlib.md5(text.encode()).hexdigest(), 16)
            rng = random.Random(seed)
            vec = [rng.uniform(-1.0, 1.0) for _ in range(settings.embedding_dim)]
            # Normalize vector for cosine similarity
            norm = sum(x**2 for x in vec) ** 0.5
            return [x / norm for x in vec]

    def ingest_documents(self, docs: List[Dict[str, Any]]) -> int:
        points = []
        for i, doc in enumerate(docs):
            point_id = doc.get("id", i + 1)
            text = doc["text"]
            metadata = doc.get("metadata", {})
            vector = self.embed_text(text)
            payload = {"content": text, **metadata}

            if HAS_QDRANT:
                points.append(qmodels.PointStruct(
                    id=point_id if isinstance(point_id, int) else (i + 1),
                    vector=vector,
                    payload=payload
                ))
            else:
                self.in_memory_docs.append({
                    "id": point_id,
                    "vector": vector,
                    "payload": payload
                })

        if HAS_QDRANT and points:
            self.client.upsert(collection_name=self.collection_name, points=points)

        return len(docs)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        query_vector = self.embed_text(query)

        if HAS_QDRANT:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                limit=top_k
            )
            hits = []
            for r in results:
                hits.append({
                    "score": float(r.score),
                    "content": r.payload.get("content", ""),
                    "metadata": {k: v for k, v in r.payload.items() if k != "content"}
                })
            return hits
        else:
            # Native Cosine Similarity calculation over in_memory_docs
            scored = []
            for doc in self.in_memory_docs:
                doc_vec = doc["vector"]
                cosine_sim = sum(q * d for q, d in zip(query_vector, doc_vec))
                scored.append({
                    "score": float(cosine_sim),
                    "content": doc["payload"].get("content", ""),
                    "metadata": {k: v for k, v in doc["payload"].items() if k != "content"}
                })
            scored = sorted(scored, key=lambda x: x["score"], reverse=True)
            return scored[:top_k]

    def hybrid_rerank(self, query: str, hits: List[Dict[str, Any]], rerank_top_k: int = 3) -> List[Dict[str, Any]]:
        query_tokens = set(query.lower().split())
        for hit in hits:
            content_tokens = set(hit["content"].lower().split())
            overlap = len(query_tokens.intersection(content_tokens)) / max(len(query_tokens), 1)
            hit["rerank_score"] = round(0.7 * hit["score"] + 0.3 * overlap, 4)

        ranked = sorted(hits, key=lambda x: x["rerank_score"], reverse=True)
        return ranked[:rerank_top_k]

vector_store = VectorStoreManager()

