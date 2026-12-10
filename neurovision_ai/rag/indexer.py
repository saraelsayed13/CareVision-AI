"""Qdrant persistent vector index + Parent/Child store builder (supports E5 & BGE-M3)."""
from __future__ import annotations

import json
import time

from rag.chunking import build_all_chunks
from rag.config import RAGConfig


def format_passage_for_embedder(text: str, model_name: str) -> str:
    """Apply model-specific passage formatting (required for E5 models; raw for BGE-M3/BGE)."""
    if "e5" in model_name.lower():
        return f"passage: {text}"
    return text


def format_query_for_embedder(query: str, model_name: str) -> str:
    """Apply model-specific query formatting (required for E5 models)."""
    low = model_name.lower()
    if "e5" in low:
        return f"query: {query}"
    return query


def build_rag_index(cfg: RAGConfig | None = None, embed_to_qdrant: bool = True) -> dict:
    """Build Parent-Child JSON stores and persistent local Qdrant collection."""
    cfg = cfg or RAGConfig()
    cfg.store_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    all_parents, all_children = build_all_chunks(cfg)

    (cfg.store_dir / "parent_store.json").write_text(json.dumps(all_parents, ensure_ascii=False), encoding="utf-8")
    (cfg.store_dir / "child_store.json").write_text(json.dumps(all_children, ensure_ascii=False), encoding="utf-8")

    neuro_p = sum(1 for p in all_parents.values() if p["kb"] == "neuro")
    gen_p = sum(1 for p in all_parents.values() if p["kb"] == "general")
    neuro_c = sum(1 for c in all_children if c["kb"] == "neuro")
    gen_c = sum(1 for c in all_children if c["kb"] == "general")

    stats = {
        "embed_model": cfg.embed_model,
        "reranker_model": cfg.reranker_model,
        "neuro_parents": neuro_p,
        "neuro_children": neuro_c,
        "general_parents": gen_p,
        "general_children": gen_c,
        "total_parents": len(all_parents),
        "total_children": len(all_children),
        "qdrant_indexed": False,
        "chunk_seconds": round(time.time() - t0, 2),
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    if not embed_to_qdrant:
        (cfg.store_dir / "index_meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        return stats

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    t1 = time.time()
    model = SentenceTransformer(cfg.embed_model)
    dim = model.get_sentence_embedding_dimension()

    passages = [format_passage_for_embedder(c["text"], cfg.embed_model) for c in all_children]
    vectors = model.encode(
        passages,
        batch_size=cfg.embed_batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    client = QdrantClient(path=str(cfg.qdrant_dir))
    if client.collection_exists(cfg.qdrant_collection):
        client.delete_collection(cfg.qdrant_collection)
    client.create_collection(
        collection_name=cfg.qdrant_collection,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    # Upsert in large batches so Qdrant local mode avoids O(N^2) SQLite rewrites
    upsert_batch = 10_000
    for start in range(0, len(all_children), upsert_batch):
        end = min(start + upsert_batch, len(all_children))
        points = [
            PointStruct(
                id=all_children[i]["child_id"],
                vector=vectors[i].tolist(),
                payload={
                    "parent_id": all_children[i]["parent_id"],
                    "kb": all_children[i]["kb"],
                    "topic": all_children[i]["topic"],
                    "section": all_children[i]["section"],
                    "source": all_children[i]["source"],
                    "url": all_children[i]["url"],
                    "doc_type": all_children[i]["doc_type"],
                    "license": all_children[i]["license"],
                    "retrieved_utc": all_children[i]["retrieved_utc"],
                },
            )
            for i in range(start, end)
        ]
        client.upsert(collection_name=cfg.qdrant_collection, points=points)
    client.close()

    stats["qdrant_indexed"] = True
    stats["vector_dim"] = dim
    stats["embed_seconds"] = round(time.time() - t1, 2)
    (cfg.store_dir / "index_meta.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
