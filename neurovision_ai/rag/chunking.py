"""Header-aware Parent-Child Markdown chunker with rich medical provenance metadata."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from rag.config import RAGConfig


def split_text_clean(text: str, max_chars: int, overlap: int = 0) -> list[str]:
    """Split text cleanly on sentence/paragraph boundaries without breaking words."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    units = re.split(r"(?<=[.!?])\s+|\n+", text)
    chunks: list[str] = []
    cur = ""
    for u in units:
        u = u.strip()
        if not u:
            continue
        if len(cur) + len(u) + 1 <= max_chars:
            cur = f"{cur} {u}".strip() if cur else u
        else:
            if cur:
                chunks.append(cur)
                tail = cur[-overlap:].strip() if overlap > 0 else ""
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1]
                cur = f"{tail} {u}".strip() if tail else u
            else:
                step = max(max_chars - overlap, 100)
                for start in range(0, len(u), step):
                    part = u[start : start + max_chars].strip()
                    if part:
                        chunks.append(part)
                cur = ""
    if cur:
        chunks.append(cur)
    return chunks


def _infer_doc_type_and_license(source: str, url: str) -> tuple[str, str]:
    s_low = source.lower()
    if "system documentation" in s_low or "neurovision" in s_low:
        return "system_guide", "Internal Project Documentation"
    if "medquad" in s_low:
        return "medquad_qa", "NIH MedQuAD (CC BY 4.0 / Public Research)"
    if "nhs" in s_low:
        return "official_medical_doc", "Open Government Licence v3.0 (NHS)"
    if "who" in s_low:
        return "official_medical_doc", "WHO Public Health Fact Sheet"
    if "medlineplus" in s_low or "ninds" in s_low or "nci" in s_low or "nih" in s_low:
        return "official_medical_doc", "US Government Public Domain (NIH)"
    if "radiologyinfo" in s_low or "rsna" in s_low:
        return "official_medical_doc", "RSNA / ACR Patient Information"
    return "official_medical_doc", "Public Medical Reference"


def _load_retrieved_dates(manifest_path: Path) -> dict[str, str]:
    """Map official URL -> retrieved_utc from sources_manifest.json."""
    if not manifest_path.exists():
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    url_to_date = {r["url"]: r.get("retrieved_utc", "") for r in data.get("sources", []) if r.get("url")}
    url_to_date["https://github.com/abachaa/MedQuAD"] = data.get("updated_utc", "")
    return url_to_date


def chunk_markdown_kb(
    md_path: Path,
    kb_name: str,
    cfg: RAGConfig,
    url_to_date: dict[str, str] | None = None,
) -> tuple[dict[str, dict], list[dict]]:
    """
    Parse a header-structured Markdown KB (`# Topic`, `## Section`, `### Subsection`)
    into Parent sections (for full LLM context) and Child sub-chunks (for sharp vector + BM25 search).
    """
    url_to_date = url_to_date or {}
    lines = md_path.read_text(encoding="utf-8").splitlines()

    parents: dict[str, dict] = {}
    children: list[dict] = []

    cur_topic = ""
    cur_section = "Overview"
    cur_source = "Official Medical Source"
    cur_url = ""
    cur_buf: list[str] = []

    def flush_section():
        nonlocal cur_buf
        body = "\n".join(cur_buf).strip()
        cur_buf = []
        if not cur_topic or len(body) < 40:
            return

        doc_type, license_info = _infer_doc_type_and_license(cur_source, cur_url)
        retrieved_utc = url_to_date.get(cur_url, "")
        parent_parts = split_text_clean(body, max_chars=cfg.max_parent_chars, overlap=cfg.parent_overlap_chars)

        for p_body in parent_parts:
            pid = f"{kb_name}_{len(parents):06d}"
            ctx_prefix = f"[{cur_topic}" + (f" > {cur_section}]" if cur_section and cur_section != "Overview" else "]")

            meta = {
                "parent_id": pid,
                "kb": kb_name,
                "title": cur_topic,
                "topic": cur_topic,
                "section": cur_section,
                "source": cur_source,
                "url": cur_url,
                "doc_type": doc_type,
                "license": license_info,
                "retrieved_utc": retrieved_utc,
            }
            parents[pid] = {**meta, "text": f"{ctx_prefix}\n{p_body}"}

            # Official multi-section medical docs use fine-grained Parent-Child sub-chunks;
            # short MedQuAD Q&A pairs stay as 1 clean focused child per Q&A (keeps Qdrant local mode < 20k points & fast!)
            if doc_type == "medquad_qa":
                child_parts = [p_body[:700]]
            else:
                child_parts = split_text_clean(p_body, max_chars=cfg.child_chunk_chars, overlap=cfg.child_overlap_chars)
            for c_idx, c_body in enumerate(child_parts):
                cid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{pid}_{c_idx}"))
                children.append({
                    **meta,
                    "child_id": cid,
                    "text": f"{ctx_prefix} {c_body}",
                })

    for raw_ln in lines:
        ln = raw_ln.strip()
        if ln.startswith("# "):
            flush_section()
            cur_topic = ln[2:].strip()
            cur_section = "Overview"
            cur_source = "Official Medical Source"
            cur_url = ""
        elif ln.startswith("Source:") and not cur_buf:
            meta_str = ln[len("Source:"):].strip()
            if "|" in meta_str:
                s_part, u_part = meta_str.split("|", 1)
                cur_source, cur_url = s_part.strip(), u_part.strip()
            else:
                cur_source, cur_url = meta_str, ""
        elif ln.startswith("## "):
            flush_section()
            cur_section = ln[3:].strip()
        elif ln.startswith("### "):
            cur_buf.append(f"**{ln[4:].strip()}:**")
        elif ln:
            cur_buf.append(ln)
    flush_section()

    return parents, children


def build_all_chunks(cfg: RAGConfig) -> tuple[dict[str, dict], list[dict]]:
    """Chunk both Neuro and General Markdown KBs preserving complete provenance metadata."""
    url_to_date = _load_retrieved_dates(cfg.manifest_path)
    p_neuro, c_neuro = chunk_markdown_kb(cfg.neuro_md, "neuro", cfg, url_to_date)
    p_gen, c_gen = chunk_markdown_kb(cfg.general_md, "general", cfg, url_to_date)
    return {**p_neuro, **p_gen}, (c_neuro + c_gen)
