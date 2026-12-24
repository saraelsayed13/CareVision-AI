"""Hybrid Medical Retriever: Qdrant Dense + BM25 Keyword + RRF + Cross-Encoder Reranker + Parent Expansion."""
from __future__ import annotations

import json
import math
import re
from array import array
from collections import Counter, defaultdict
import gc

from rag.config import RAGConfig
from rag.indexer import format_query_for_embedder

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*[a-z0-9]|[a-z0-9]|[\u0600-\u06FF]+", flags=re.I)

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "on", "at", "for", "with", "by", "from", "as", "or", "and", "it", "its", "this", "that",
    "these", "those", "i", "my", "me", "you", "your", "we", "our", "they", "their", "can",
    "do", "does", "did", "have", "has", "had", "what", "when", "where", "who", "how", "why",
    "about", "into", "if", "so", "than", "then", "too", "very", "just", "should", "could",
}


def tokenize_medical(text: str) -> list[str]:
    """Tokenize preserving medical acronyms & codes like HbA1c, B12, TSH, CBC, CT, MRI."""
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class FastMedicalBM25:
    """Memory-compact, dependency-free BM25Okapi over child chunks with KB filtering."""

    def __init__(self, children: list[dict], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(children)

        self.doc_len = array("H")
        self.doc_kbs: list[str] = []
        postings_doc: dict[str, array] = {}
        postings_tf: dict[str, array] = {}

        for idx, ch in enumerate(children):
            self.doc_kbs.append(ch["kb"])
            toks = tokenize_medical(ch["text"])
            self.doc_len.append(min(len(toks), 65535))
            tf = Counter(toks)
            for term, freq in tf.items():
                d_arr = postings_doc.get(term)
                if d_arr is None:
                    d_arr = array("I")
                    t_arr = array("H")
                    postings_doc[term] = d_arr
                    postings_tf[term] = t_arr
                else:
                    t_arr = postings_tf[term]
                d_arr.append(idx)
                t_arr.append(min(freq, 65535))

        self.postings_doc = postings_doc
        self.postings_tf = postings_tf
        self.avgdl = sum(self.doc_len) / max(self.n_docs, 1)
        self.idf = {
            term: math.log((self.n_docs - len(d_arr) + 0.5) / (len(d_arr) + 0.5) + 1.0)
            for term, d_arr in postings_doc.items()
        }

    def search(self, query: str, allowed_kbs: set[str], top_k: int = 25) -> list[tuple[int, float]]:
        q_terms = tokenize_medical(query)
        if not q_terms:
            return []

        scores: dict[int, float] = defaultdict(float)
        doc_kbs = self.doc_kbs
        doc_len = self.doc_len
        k1 = self.k1
        b = self.b
        avgdl = max(self.avgdl, 1.0)
        for term in set(q_terms):
            d_arr = self.postings_doc.get(term)
            if d_arr is None:
                continue
            t_arr = self.postings_tf[term]
            idf = self.idf[term]
            for doc_idx, tf in zip(d_arr, t_arr):
                if doc_kbs[doc_idx] not in allowed_kbs:
                    continue
                dl = doc_len[doc_idx]
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_idx] += idf * (tf * (k1 + 1.0) / denom)

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return ranked


class HybridMedicalRetriever:
    """
    Supports 4 retrieval modes for ablation testing and production use:
      - 'bm25'          : BM25 keyword retrieval only
      - 'dense'         : Qdrant semantic vector retrieval only
      - 'hybrid'        : Qdrant Dense + BM25 fused via Reciprocal Rank Fusion (RRF)
      - 'hybrid_rerank' : Hybrid (RRF) + Cross-Encoder Reranker + Parent Expansion (default)
    """

    def __init__(self, cfg: RAGConfig, enable_dense: bool = True, enable_reranker: bool = True):
        self.cfg = cfg
        self.parents: dict[str, dict] = json.loads((cfg.store_dir / "parent_store.json").read_text(encoding="utf-8"))
        raw_children: list[dict] = json.loads((cfg.store_dir / "child_store.json").read_text(encoding="utf-8"))

        self.bm25 = FastMedicalBM25(raw_children)
        self.child_id_to_idx = {c["child_id"]: i for i, c in enumerate(raw_children)} if enable_dense else {}

        if enable_reranker:
            self.children = raw_children
        else:
            # Drop duplicated child text in low-memory / no-reranker mode (~60 MB RAM saved)
            self.children = [
                {
                    "kb": c["kb"],
                    "parent_id": c["parent_id"],
                    "doc_type": c.get("doc_type", "official_medical_doc"),
                }
                for c in raw_children
            ]
            del raw_children
            gc.collect()

        # Lazy-loaded dense & reranker models (gracefully disabled if packages/index not built yet)
        self._enable_dense = enable_dense
        self._enable_reranker = enable_reranker
        self._embedder = None
        self._qdrant = None
        self._reranker = None

    @property
    def dense_available(self) -> bool:
        if not self._enable_dense or not self.cfg.qdrant_dir.exists():
            return False
        if self._qdrant is not None:
            return True
        try:
            from qdrant_client import QdrantClient
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.cfg.embed_model)
            self._qdrant = QdrantClient(path=str(self.cfg.qdrant_dir))
            return self._qdrant.collection_exists(self.cfg.qdrant_collection)
        except Exception:
            return False

    @property
    def reranker_available(self) -> bool:
        if not self._enable_reranker:
            return False
        if self._reranker is not None:
            return True
        try:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.cfg.reranker_model)
            return True
        except Exception:
            return False

    def _search_dense(self, query: str, allowed_kbs: set[str], top_k: int) -> list[tuple[int, float]]:
        if not self.dense_available:
            return []
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        q_vec = self._embedder.encode(
            format_query_for_embedder(query, self.cfg.embed_model),
            normalize_embeddings=True,
        ).tolist()

        q_filter = Filter(
            must=[FieldCondition(key="kb", match=MatchAny(any=sorted(allowed_kbs)))]
        )
        res = self._qdrant.query_points(
            collection_name=self.cfg.qdrant_collection,
            query=q_vec,
            query_filter=q_filter,
            limit=top_k,
        )
        hits: list[tuple[int, float]] = []
        for pt in res.points:
            idx = self.child_id_to_idx.get(str(pt.id))
            if idx is not None:
                hits.append((idx, float(pt.score)))
        return hits

    def retrieve(
        self,
        search_query: str,
        allowed_kbs: set[str],
        mode: str = "hybrid_rerank",
        top_k_parents: int | None = None,
        rerank_query: str | None = None,
    ) -> list[dict]:
        """
        Retrieve top-K unique full Parent sections with scores and provenance metadata.
        `rerank_query` can be the original user query (English or Arabic) while `search_query`
        includes translated English medical terms for high BM25 + dense recall.
        """
        top_k_parents = top_k_parents or self.cfg.final_parent_top_k
        rerank_q = rerank_query or search_query

        # 1. Gather candidate child chunks according to requested mode
        bm25_hits = self.bm25.search(search_query, allowed_kbs, self.cfg.bm25_top_k) if mode in ("bm25", "hybrid", "hybrid_rerank") else []
        dense_hits = self._search_dense(search_query, allowed_kbs, self.cfg.dense_top_k) if mode in ("dense", "hybrid", "hybrid_rerank") else []

        # Fallback cleanly to BM25 if Qdrant dense index is unavailable
        if mode in ("dense", "hybrid", "hybrid_rerank") and not dense_hits:
            if not bm25_hits:
                bm25_hits = self.bm25.search(search_query, allowed_kbs, self.cfg.bm25_top_k)

        # 2. Fuse rankings via Reciprocal Rank Fusion (RRF) + gentle official-source boost
        fused_scores: dict[int, float] = defaultdict(float)
        raw_bm25_map = dict(bm25_hits)
        raw_dense_map = dict(dense_hits)

        for rank, (idx, _) in enumerate(dense_hits, start=1):
            fused_scores[idx] += 1.0 / (self.cfg.rrf_k + rank)
        for rank, (idx, _) in enumerate(bm25_hits, start=1):
            fused_scores[idx] += 1.0 / (self.cfg.rrf_k + rank)

        for idx in list(fused_scores.keys()):
            doc_type = self.children[idx].get("doc_type", "official_medical_doc")
            fused_scores[idx] *= self.cfg.source_tier_weights.get(doc_type, 1.0)

        candidate_indices = [
            idx for idx, _ in sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[: self.cfg.rerank_candidates]
        ]
        if not candidate_indices:
            return []

        # 3. Optional Cross-Encoder Reranking on the shortlist
        reranker_used = False
        if mode == "hybrid_rerank" and self.reranker_available:
            pairs = [(rerank_q, self.children[idx]["text"]) for idx in candidate_indices]
            ce_scores = self._reranker.predict(pairs)
            scored_children = []
            for idx, ce in zip(candidate_indices, ce_scores):
                doc_type = self.children[idx].get("doc_type", "official_medical_doc")
                # Small additive tie-breaker (+0.15) for curated live official pages over MedQuAD
                bonus = 0.15 if doc_type in ("official_medical_doc", "system_guide") else 0.0
                scored_children.append((idx, float(ce) + bonus, float(ce)))
            scored_children.sort(key=lambda t: t[1], reverse=True)
            reranker_used = True
        else:
            scored_children = [
                (idx, fused_scores[idx], raw_bm25_map.get(idx, raw_dense_map.get(idx, 0.0)))
                for idx in candidate_indices
            ]

        # 4. Parent Expansion (deduplicate by parent_id + enforce topic diversity so no single doc crowds out others)
        results: list[dict] = []
        seen_parents: set[str] = set()
        topic_counts: dict[str, int] = defaultdict(int)
        max_per_topic = 2
        for idx, final_score, raw_score in scored_children:
            ch = self.children[idx]
            pid = ch["parent_id"]
            if pid in seen_parents:
                continue
            parent = self.parents[pid]
            topic_key = parent.get("topic", "").strip().lower()
            if topic_counts[topic_key] >= max_per_topic:
                continue
            seen_parents.add(pid)
            topic_counts[topic_key] += 1
            results.append({
                **parent,
                "matched_child_text": ch.get("text") or parent.get("text", "")[:320],
                "score": round(float(final_score), 4),
                "raw_score": round(float(raw_score), 4),
                "reranker_used": reranker_used,
                "bm25_score": round(float(raw_bm25_map.get(idx, 0.0)), 4),
                "dense_score": round(float(raw_dense_map.get(idx, 0.0)), 4),
            })
            if len(results) >= top_k_parents:
                break
        return results

    def close(self) -> None:
        if self._qdrant is not None:
            self._qdrant.close()
            self._qdrant = None
