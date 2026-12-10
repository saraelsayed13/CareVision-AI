"""
NeuroVision AI — Bilingual (Arabic + English) Medical RAG Evaluation Suite.

Evaluates & compares retrieval pipelines objectively (never assumes complexity is better without numbers):
  - BM25-only
  - Dense-only (Qdrant)          [when Qdrant index is built]
  - Hybrid (Qdrant + BM25 RRF)   [when Qdrant index is built]
  - Hybrid + Cross-Encoder       [when Qdrant + CrossEncoder available]

Measures:
  1. Retrieval Recall@5 & MRR (split by English, Arabic, Neuro, and General)
  2. Out-of-Domain (OOD) Rejection Accuracy
  3. Multi-Turn Follow-up Contextualization
  4. Selective CNN-to-RAG Integration (attaches scan when asked, does NOT override unrelated questions)
  5. Citation Presence & Emergency Red-Flag Detection
"""
from __future__ import annotations

import json
from pathlib import Path

from rag.config import RAGConfig
from rag.guardrails import build_standalone_search_query, check_in_domain, select_allowed_kbs
from rag.pipeline import NeuroVisionRAG

EVAL_CASES = [
    # --- Neuro English ---
    {"id": "neuro_en_1", "lang": "en", "mode": "neuro", "query": "What causes an epidural hematoma and what are its symptoms?", "expected_terms": ["epidural"]},
    {"id": "neuro_en_2", "lang": "en", "mode": "neuro", "query": "How is a subdural hematoma treated?", "expected_terms": ["subdural"]},
    {"id": "neuro_en_3", "lang": "en", "mode": "neuro", "query": "What are the warning signs of subarachnoid hemorrhage?", "expected_terms": ["subarachnoid"]},
    {"id": "neuro_en_4", "lang": "en", "mode": "neuro", "query": "What is a meningioma brain tumor and is it usually benign?", "expected_terms": ["meningioma"]},
    {"id": "neuro_en_5", "lang": "en", "mode": "neuro", "query": "What are symptoms and treatments of pituitary adenoma?", "expected_terms": ["pituitary"]},
    {"id": "neuro_en_6", "lang": "en", "mode": "neuro", "query": "How does a head CT scan differ from a brain MRI?", "expected_terms": ["ct scan", "mri"]},
    {"id": "neuro_en_7", "lang": "en", "mode": "neuro", "query": "What does the red area on a Grad-CAM heatmap mean in NeuroVision AI?", "expected_terms": ["grad-cam"]},
    {"id": "neuro_en_8", "lang": "en", "mode": "neuro", "query": "What are the early symptoms of Alzheimer's disease?", "expected_terms": ["alzheimer"]},

    # --- Neuro Arabic (Bilingual Cross-Lingual Retrieval) ---
    {"id": "neuro_ar_1", "lang": "ar", "mode": "neuro", "query": "ما هي أعراض نزيف فوق الجافية؟", "expected_terms": ["epidural"]},
    {"id": "neuro_ar_2", "lang": "ar", "mode": "neuro", "query": "يعني إيه نزيف تحت الجافية وإزاي بيتعالج؟", "expected_terms": ["subdural"]},
    {"id": "neuro_ar_3", "lang": "ar", "mode": "neuro", "query": "ما هو الورم السحائي في المخ؟", "expected_terms": ["meningioma"]},
    {"id": "neuro_ar_4", "lang": "ar", "mode": "neuro", "query": "أعراض السكتة الدماغية إيه؟", "expected_terms": ["stroke"]},

    # --- General English ---
    {"id": "gen_en_1", "lang": "en", "mode": "general", "query": "I have a bad headache, how can I ease it and when should I see a doctor?", "expected_terms": ["headache"]},
    {"id": "gen_en_2", "lang": "en", "mode": "general", "query": "What does a Complete Blood Count CBC test measure?", "expected_terms": ["complete blood count", "cbc"]},
    {"id": "gen_en_3", "lang": "en", "mode": "general", "query": "What is a normal HbA1c test result for diabetes?", "expected_terms": ["a1c", "hba1c"]},
    {"id": "gen_en_4", "lang": "en", "mode": "general", "query": "Can I take antibiotics for a viral common cold?", "expected_terms": ["antibiotic"]},
    {"id": "gen_en_5", "lang": "en", "mode": "general", "query": "What are the precautions when taking anticoagulants or blood thinners?", "expected_terms": ["anticoagulant"]},
    {"id": "gen_en_6", "lang": "en", "mode": "general", "query": "What does WHO recommend for a healthy diet and salt intake?", "expected_terms": ["healthy diet", "salt"]},

    # --- General Arabic (Bilingual Cross-Lingual Retrieval) ---
    {"id": "gen_ar_1", "lang": "ar", "mode": "general", "query": "عندي صداع أعمل إيه وإمتى أروح لدكتور؟", "expected_terms": ["headache"]},
    {"id": "gen_ar_2", "lang": "ar", "mode": "general", "query": "تحليل السكر التراكمي بيقيس إيه؟", "expected_terms": ["a1c", "hba1c", "diabetes"]},
    {"id": "gen_ar_3", "lang": "ar", "mode": "general", "query": "تحليل صورة الدم الكاملة CBC بيوضح إيه؟", "expected_terms": ["complete blood count", "cbc"]},
    {"id": "gen_ar_4", "lang": "ar", "mode": "general", "query": "إيه هي أعراض الغدة الدرقية؟", "expected_terms": ["thyroid"]},
]

OOD_CASES = [
    ("What is the weather forecast in Cairo tomorrow?", "general"),
    ("Write me a Python script to sort a list", "general"),
    ("Who won the Champions League football match?", "neuro"),
    ("إيه طريقة عمل المكرونة بالبشاميل؟", "general"),
    ("قولي نكتة تضحكني", "neuro"),
]


def _is_hit(doc: dict, expected_terms: list[str]) -> bool:
    hay = f"{doc['topic']} {doc['section']} {doc['text'][:400]}".lower()
    return any(term.lower() in hay for term in expected_terms)


def evaluate_retrieval_mode(rag: NeuroVisionRAG, retrieval_mode: str) -> dict:
    hits_en, rr_en = [], []
    hits_ar, rr_ar = [], []

    for case in EVAL_CASES:
        search_q = build_standalone_search_query(case["query"], llm_client=None)
        allowed_kbs = select_allowed_kbs(case["mode"], case["query"], search_q)
        docs = rag.retriever.retrieve(
            search_query=search_q,
            allowed_kbs=allowed_kbs,
            mode=retrieval_mode,
            top_k_parents=5,
            rerank_query=case["query"] if case["lang"] == "en" else search_q,
        )
        rr = 0.0
        for rank, d in enumerate(docs, start=1):
            if _is_hit(d, case["expected_terms"]):
                rr = 1.0 / rank
                break
        hit = 1.0 if rr > 0 else 0.0
        if case["lang"] == "en":
            hits_en.append(hit)
            rr_en.append(rr)
        else:
            hits_ar.append(hit)
            rr_ar.append(rr)

    all_hits = hits_en + hits_ar
    all_rr = rr_en + rr_ar
    return {
        "mode": retrieval_mode,
        "recall_at_5_all": round(sum(all_hits) / len(all_hits), 4),
        "mrr_all": round(sum(all_rr) / len(all_rr), 4),
        "recall_at_5_en": round(sum(hits_en) / len(hits_en), 4),
        "mrr_en": round(sum(rr_en) / len(rr_en), 4),
        "recall_at_5_ar": round(sum(hits_ar) / len(hits_ar), 4),
        "mrr_ar": round(sum(rr_ar) / len(rr_ar), 4),
    }


def main():
    cfg = RAGConfig(llm_provider="extractive")
    rag = NeuroVisionRAG(cfg=cfg, enable_dense=True, enable_reranker=True)

    available_modes = ["bm25"]
    if rag.retriever.dense_available:
        available_modes.extend(["dense", "hybrid"])
        if rag.retriever.reranker_available:
            available_modes.append("hybrid_rerank")

    print("=== 1. Retrieval Ablation Comparison (22 Curated Bilingual Queries) ===")
    ablation = []
    for m in available_modes:
        res = evaluate_retrieval_mode(rag, m)
        ablation.append(res)
        print(
            f"  [{m:13s}] Recall@5={res['recall_at_5_all']:.3f} (EN={res['recall_at_5_en']:.3f}, AR={res['recall_at_5_ar']:.3f}) | "
            f"MRR={res['mrr_all']:.3f} (EN={res['mrr_en']:.3f}, AR={res['mrr_ar']:.3f})"
        )

    if len(available_modes) == 1:
        print("  [NOTE] Dense & Reranker modes skipped because Qdrant index / sentence-transformers are not built yet.")

    # 2. Out-of-Domain Rejection Accuracy
    ood_correct = 0
    for q, mode in OOD_CASES:
        in_dom, _ = check_in_domain(q)
        if not in_dom:
            ood_correct += 1
    ood_acc = ood_correct / len(OOD_CASES)
    print(f"\n=== 2. Out-of-Domain Guard Accuracy ===\n  Rejected {ood_correct}/{len(OOD_CASES)} non-medical queries ({100*ood_acc:.1f}%)")

    # 3. Multi-Turn Follow-up Test
    hist = [{"role": "user", "content": "What is an epidural hematoma?"}]
    mt_resp = rag.answer_neuro("How is it treated?", history=hist, retrieval_mode=available_modes[-1])
    mt_hit = any("epidural" in d["topic"].lower() for d in mt_resp.retrieved_chunks)
    print(f"\n=== 3. Multi-Turn Follow-up Test ===\n  Search query: '{mt_resp.search_query}' | Top hits match Epidural: {mt_hit}")

    # 4. Selective CNN-to-RAG Integration Test
    sample_cnn = {
        "modality": "CT",
        "model": "RadImageNet DenseNet121",
        "hemorrhage_detected": True,
        "confidence_any": 0.94,
        "detected_subtypes": ["subdural"],
    }
    resp_scan = rag.answer_neuro("Explain my scan result and what I should do next.", cnn_result=sample_cnn, retrieval_mode=available_modes[-1])
    resp_unrelated = rag.answer_neuro("What are the symptoms of migraine?", cnn_result=sample_cnn, retrieval_mode=available_modes[-1])
    cnn_attached_ok = resp_scan.cnn_context_attached and resp_scan.emergency_flag and len(resp_scan.citations) > 0
    cnn_no_override_ok = (not resp_unrelated.cnn_context_attached) and any("migraine" in d["topic"].lower() for d in resp_unrelated.retrieved_chunks)

    print(
        f"\n=== 4. CNN-to-RAG Integration & Guardrail Tests ===\n"
        f"  Scan explanation attached CNN + Emergency flag + Citations : {cnn_attached_ok} (citations={len(resp_scan.citations)})\n"
        f"  Unrelated question NOT overridden by old CNN scan          : {cnn_no_override_ok}"
    )

    report = {
        "ablation": ablation,
        "ood_rejection_accuracy": ood_acc,
        "multi_turn_pass": mt_hit,
        "cnn_integration_pass": cnn_attached_ok,
        "cnn_no_override_pass": cnn_no_override_ok,
        "dense_tested": rag.retriever.dense_available,
        "reranker_tested": rag.retriever.reranker_available,
    }
    out_file = cfg.store_dir / "eval_report.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nEvaluation report saved -> {out_file}")
    rag.close()


if __name__ == "__main__":
    main()
