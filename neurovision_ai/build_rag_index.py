"""CLI entrypoint to build the Parent-Child + Qdrant Hybrid Medical RAG index."""
from __future__ import annotations

import argparse
import json

from rag.config import RAGConfig
from rag.indexer import build_rag_index


def main():
    parser = argparse.ArgumentParser(description="Build NeuroVision AI Parent-Child + Qdrant RAG Index")
    parser.add_argument("--chunks-only", action="store_true", help="Build Parent/Child JSON stores only (skip Qdrant embedding)")
    parser.add_argument("--embed-model", type=str, default=None, help="Override embed model (e.g. intfloat/multilingual-e5-small or BAAI/bge-m3)")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    cfg = RAGConfig(embed_batch_size=args.batch_size)
    if args.embed_model:
        cfg.embed_model = args.embed_model

    stats = build_rag_index(cfg, embed_to_qdrant=not args.chunks_only)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
