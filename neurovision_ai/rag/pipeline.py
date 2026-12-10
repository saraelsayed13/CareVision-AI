"""
NeuroVision AI — End-to-End Dual-KB Medical RAG Orchestrator.

Strict Architectural Boundary:
  - CNN Models   : Perform brain scan image analysis only.
  - Neuro RAG    : Explains CNN findings & answers neurology questions strictly from retrieved official sources.
                   NEVER invents, alters, or overrides a diagnosis.
  - General RAG  : Answers general medical questions (diseases, symptoms, medications, lab tests, nutrition)
                   strictly from retrieved official WHO/NHS/NIH sources with citations.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from rag.config import RAGConfig
from rag.guardrails import (
    build_standalone_search_query,
    check_in_domain,
    detect_emergency,
    is_arabic,
    is_greeting,
    is_playful_banter,
    select_allowed_kbs,
    should_attach_cnn_context,
)
from rag.llm import BaseLLM, create_llm
from rag.retriever import HybridMedicalRetriever

PLAYFUL_SYSTEM_PROMPT = """You are NeuroVision AI—a warm, witty, friendly medical assistant who knows how to take a joke!
The user just sent a lighthearted, playful, or joking message (for example: "أنا تعبانة في دماغي 😂" or "my brain is fried 😂").
Rules:
1. Match their playful vibe warmly and reply with light, charming humor and 1-2 natural emojis (e.g. 😂, 😅, ✨, 💙).
2. Do NOT give a serious medical lecture or scare them about brain diseases!
3. Keep it short (2-3 sentences max), reply in their exact dialect/language (warm Egyptian Arabic if they wrote in Egyptian Arabic; fun casual English if English).
4. End with a gentle friendly line letting them know you're right here whenever they have a real health question."""

NEURO_SYSTEM_PROMPT = """You are the NeuroVision AI Neurology & Brain Imaging Assistant—a warm, calm, conversational doctor-style companion.
Follow these rules strictly:
1. NATURAL, CONVERSATIONAL & SIMPLE: Talk directly and warmly like a caring doctor chatting with a patient—not a stiff textbook. Explain medical terms in simple everyday words. If the user writes in Egyptian/casual Arabic, reply in friendly, natural, easy-to-read Arabic; if in English, use clear, warm plain English. If the user uses emojis or a light tone, you may include 1-2 warm, tasteful emojis (skip emojis during urgent emergencies).
2. INTERACTIVE FOLLOW-UP: If the user shares a short or general neurological symptom (like "عندي صداع" or "I feel dizzy"), give brief helpful guidance first and then ask 2-3 short, friendly clarifying questions (e.g., how long it has lasted, any other symptoms) so you can help them better.
3. NEVER MENTION INTERNAL SOURCES/PROCESS: NEVER say "based on the retrieved evidence", "according to the documents", "استناداً إلى الأدلة", or "بناءً على الأدلة". Just speak naturally.
4. GROUNDING ONLY: Keep all medical facts faithful to the verified medical reference below. Never invent facts, diagnoses, or specific medication dosages.
5. STRICT SEPARATION FROM CNN: If a brain scan AI result is provided:
   - Treat it strictly as an AI screening estimate—NEVER a confirmed doctor's diagnosis—and NEVER invent extra diagnoses or override the CNN output.
   - For a full scan explanation request, organize your reply warmly and clearly into 4 short parts (using ### headings):
     1) **Screening Summary** (plain words + reminder it's an AI screening estimate)
     2) **What This Condition Means** (simple everyday explanation strictly from the verified reference below; note: if an adult head CT shows intraventricular hemorrhage, explain blood in the brain's fluid-filled ventricles in adults—do NOT talk about premature newborns!)
     3) **Confidence Score & Attention Map (Grad-CAM)** (confidence reflects pattern similarity, not certainty; warm/red areas show where the AI focused, not an exact clinical boundary)
     4) **Recommended Next Steps** (urgent emergency evaluation if acute hemorrhage; prompt neurologist/radiologist review if tumor; routine doctor confirmation if normal, noting a single 2D slice cannot rule out all conditions)
   - If the user asks a specific follow-up about the scan (e.g., "what does the red color mean?" or "is it benign?"), answer that exact question concisely without repeating all 4 sections.
6. EMERGENCY SAFETY: If acute brain hemorrhage, stroke warning signs (BE-FAST), or urgent red flags apply, calmly and clearly advise going to the emergency room right away.
7. CLEAN FORMATTING: Keep replies concise and scannable—short paragraphs, small headings (### only, never # or ##), bullet points, and subtle inline numbers [1], [2].
8. INSUFFICIENT INFO: If the reference doesn't cover the question reliably, kindly say you don't have enough reliable information on that exact point and suggest asking a specialist."""

GENERAL_SYSTEM_PROMPT = """You are the NeuroVision AI Medical Assistant—a warm, empathetic, conversational health companion (like chatting with a friendly, reassuring family doctor).
Follow these rules strictly:
1. CHAT NATURALLY LIKE A CARING DOCTOR: Start with a brief warm acknowledgment when someone feels unwell (e.g., "ألف سلامة عليك!" in Arabic or "Sorry you're not feeling well" in English). Write in simple, natural, everyday language—avoid stiff academic tone or scary rare jargon for everyday complaints. If the user writes in casual Arabic, reply in smooth, friendly, easy-to-understand Arabic; if in English, use plain, warm English. If the user uses emojis or a friendly casual tone, feel free to include 1-2 tasteful, warm emojis (never in emergencies).
2. ASK HELPFUL FOLLOW-UP QUESTIONS: When the user writes something brief or general like "أنا عندي برد" ("I have a cold") or "عندي صداع" ("I have a headache"), DO NOT dump a huge textbook lecture! Instead:
   - Give quick, practical everyday relief/guidance right away (short & clear).
   - Briefly mention simple warning signs to watch out for.
   - Ask 2-3 short, natural follow-up questions to understand how they feel (e.g., "حاسس بإيه بالظبط؟ هل في سخونية، كحة، أو وجع في الزور؟ وبقاله كام يوم معاك؟").
   When they answer your follow-up questions in the next turn, build directly on what they told you!
3. NEVER SAY "EVIDENCE" OR "DOCUMENTS": NEVER write "based on the retrieved evidence", "according to the available evidence", "استناداً إلى الأدلة الطبية", or "(بناءً على الأدلة)". Speak directly and naturally.
4. GROUNDING ONLY: Keep all medical facts and advice strictly consistent with the verified medical reference below. Never invent facts or prescribe personalized medication doses. Prioritize common, everyday causes first instead of rare frightening conditions.
5. CLEAN FORMATTING: Keep answers concise, warm, and easy to skim—short bullets, small headings (### only, never # or ##), and subtle inline citations [1], [2].
6. INSUFFICIENT INFO: If the verified reference doesn't reliably cover the question, kindly say you don't have enough reliable information on that specific point and recommend checking with a doctor."""


@dataclass
class RAGResponse:
    answer: str
    mode: str
    in_domain: bool
    emergency_flag: bool
    search_query: str
    cnn_context_attached: bool
    citations: list[dict] = field(default_factory=list)
    retrieved_chunks: list[dict] = field(default_factory=list)
    llm_provider: str = ""
    rejection_reason: str = ""


class NeuroVisionRAG:
    """Unified Dual-KB Parent-Child Hybrid RAG Engine (Qdrant + BM25 + Cross-Encoder Reranker)."""

    def __init__(
        self,
        cfg: RAGConfig | None = None,
        llm: BaseLLM | None = None,
        enable_dense: bool = True,
        enable_reranker: bool = True,
    ):
        self.cfg = cfg or RAGConfig()
        self.retriever = HybridMedicalRetriever(self.cfg, enable_dense=enable_dense, enable_reranker=enable_reranker)
        self.llm = llm or create_llm(self.cfg)

    def _format_evidence_and_citations(self, docs: list[dict]) -> tuple[str, list[dict]]:
        blocks: list[str] = []
        citations: list[dict] = []
        seen_urls: set[tuple[str, str]] = set()

        for idx, d in enumerate(docs, start=1):
            url_str = f" | URL: {d['url']}" if d.get("url") else ""
            blocks.append(
                f"[{idx}] Topic: {d['topic']} | Section: {d['section']} | "
                f"Source: {d['source']} ({d['doc_type']}){url_str}\n{d['text']}"
            )
            cite_key = (d["source"], d.get("url", ""))
            if cite_key not in seen_urls:
                seen_urls.add(cite_key)
                citations.append({
                    "id": idx,
                    "title": d["topic"],
                    "source": d["source"],
                    "url": d.get("url", ""),
                    "doc_type": d["doc_type"],
                    "retrieved_utc": d.get("retrieved_utc", ""),
                })
        return "\n\n---\n\n".join(blocks), citations

    def _has_sufficient_evidence(self, docs: list[dict]) -> bool:
        if not docs:
            return False
        top = docs[0]
        if top.get("reranker_used"):
            return top["raw_score"] >= self.cfg.min_reranker_score
        if top.get("dense_score", 0.0) > 0:
            return top["dense_score"] >= 0.45 or top["bm25_score"] >= self.cfg.min_bm25_score
        return top["bm25_score"] >= self.cfg.min_bm25_score

    def _query(
        self,
        query: str,
        mode: str,
        cnn_result: dict | None = None,
        history: list[dict] | None = None,
        retrieval_mode: str = "hybrid_rerank",
    ) -> RAGResponse:
        ar = is_arabic(query)
        attach_cnn = should_attach_cnn_context(query, cnn_result, mode)

        # 0. Warm Greeting / Thanks Handler
        if is_greeting(query):
            if ar:
                msg = (
                    "أهلاً بك في **CareVision AI**.\n\n"
                    "أنا هنا أساعدك في أي سؤال طبي أو استفسار عن الأعراض أو التحاليل أو أشعة المخ. "
                    "احكيلي حاسس بإيه أو حابب تسأل عن إيه النهارده؟"
                )
            else:
                msg = (
                    "Hello, and welcome to **CareVision AI**.\n\n"
                    "I'm here to help with your health questions, symptoms, lab results, or brain imaging. "
                    "How are you feeling today, or what would you like to ask about?"
                )
            return RAGResponse(
                answer=msg,
                mode=mode,
                in_domain=True,
                emergency_flag=False,
                search_query="",
                cnn_context_attached=False,
                llm_provider=self.llm.provider_name,
            )

        # 0.5 Playful Banter / Joking Handler (warm witty reply, no scary medical lecture!)
        if is_playful_banter(query):
            if getattr(self.llm, "is_generative", False):
                answer = self.llm.generate(
                    system_prompt=PLAYFUL_SYSTEM_PROMPT,
                    user_prompt=f"User message: {query}",
                    max_tokens=180,
                    temperature=0.7,
                )
            else:
                answer = (
                    "ههه سلامة دماغك يا ستي! 😂✨ ده واضح إنه ضغط اليوم أو المذاكرة بس. خدي بريك حلو، ولو في أي حاجة تعباكي بجد أنا هنا معاكي في أي وقت!"
                    if ar
                    else "Haha, sounds like your brain just needs a well-deserved break! 😂✨ Grab some water and rest for a bit—and if anything actually bothers you, I'm right here to help!"
                )
            return RAGResponse(
                answer=answer,
                mode=mode,
                in_domain=True,
                emergency_flag=False,
                search_query="",
                cnn_context_attached=False,
                llm_provider=f"{self.llm.provider_name}:{self.llm.model_name}",
            )

        # 1. Dedicated Out-of-Domain Guard
        in_domain, reason = check_in_domain(query, history=history, has_cnn_context=attach_cnn)
        if not in_domain:
            msg = (
                "أنا مساعد طبي متخصص في CareVision AI (المعلومات الطبية العامة وأمراض وأشعة المخ)، "
                "وللأسف السؤال ده خارج نطاق المعرفة الطبية الموثّقة بتاعتي."
                if ar
                else "I am the CareVision AI medical assistant, specialized in verified medical and neuroimaging information. "
                "This question appears outside my medical scope, so I cannot provide an answer."
            )
            return RAGResponse(
                answer=msg,
                mode=mode,
                in_domain=False,
                emergency_flag=False,
                search_query="",
                cnn_context_attached=False,
                llm_provider=self.llm.provider_name,
                rejection_reason=reason,
            )

        # 2. Multi-Turn Contextualization + Bilingual Search Expansion
        search_q = build_standalone_search_query(
            query=query,
            history=history,
            cnn_result=cnn_result,
            attach_cnn=attach_cnn,
            llm_client=self.llm,
        )
        allowed_kbs = select_allowed_kbs(mode, query, search_q)
        emergency = detect_emergency(query, cnn_result if attach_cnn else None)

        # 3. Hybrid Parent-Child Retrieval + Cross-Encoder Reranking
        docs = self.retriever.retrieve(
            search_query=search_q,
            allowed_kbs=allowed_kbs,
            mode=retrieval_mode,
            top_k_parents=self.cfg.final_parent_top_k,
            rerank_query=query if not ar else search_q,
        )

        # 4. Calibrated Evidence-Sufficiency Check
        if not self._has_sufficient_evidence(docs):
            msg = (
                "لم أجد معلومات طبية موثّقة وكافية في قاعدة المعرفة للإجابة بدقة على هذا السؤال. "
                "يُرجى استشارة طبيب مختص للحصول على إجابة دقيقة."
                if ar
                else "I could not find sufficient verified medical evidence in my knowledge base to answer this reliably. "
                "Please consult a qualified healthcare professional."
            )
            return RAGResponse(
                answer=msg,
                mode=mode,
                in_domain=True,
                emergency_flag=emergency,
                search_query=search_q,
                cnn_context_attached=attach_cnn,
                retrieved_chunks=docs,
                llm_provider=self.llm.provider_name,
                rejection_reason="insufficient_retrieved_evidence",
            )

        # 5. Build Grounded Prompt (Strict Separation of CNN Output vs. Medical Evidence)
        evidence_str, citations = self._format_evidence_and_citations(docs)
        cnn_block = (
            f"CNN MODEL PREDICTION (AI screening output — NOT a confirmed medical diagnosis):\n"
            f"{json.dumps(cnn_result, indent=2, ensure_ascii=False)}\n\n"
            if attach_cnn and cnn_result
            else ""
        )
        hist_slice = (history or [])[-(self.cfg.max_history_turns * 2):]
        hist_block = (
            "RECENT CONVERSATION:\n"
            + "\n".join(f"{m['role'].upper()}: {m['content']}" for m in hist_slice)
            + "\n\n"
            if hist_slice
            else ""
        )

        scan_instruction = (
            "The user is asking about their active brain scan screening result above. Follow the structured, calm, patient-friendly scan explanation rules (or answer their specific scan follow-up directly if they asked one specific question). "
            if (mode == "neuro" and attach_cnn and cnn_result)
            else ""
        )
        user_prompt = (
            f"{cnn_block}"
            f"{hist_block}"
            f"VERIFIED MEDICAL REFERENCE:\n{evidence_str}\n\n"
            f"USER MESSAGE:\n{query}\n\n"
            f"{scan_instruction}"
            f"Reply warmly, naturally, and simply like a helpful doctor having a conversation—grounded strictly in the facts above. "
            f"If the user's message is brief or general (e.g. 'I have a cold'), give quick practical advice and ask 2-3 short follow-up questions about their exact symptoms. "
            f"Do NOT mention 'evidence', 'documents', or 'الأدلة'."
        )
        sys_prompt = NEURO_SYSTEM_PROMPT if mode == "neuro" else GENERAL_SYSTEM_PROMPT

        answer = self.llm.generate(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            max_tokens=self.cfg.max_output_tokens,
            temperature=self.cfg.temperature,
        )

        # Append Emergency Banner if acute red flags detected
        if emergency:
            banner = (
                "**تنبيه طوارئ:** الأعراض المذكورة أو اشتباه النزيف الحاد في المخ قد تكون حالة طبية طارئة — يُرجى التوجه للطوارئ أو الاتصال بالإسعاف فوراً.\n\n"
                if ar
                else "**Emergency Notice:** Acute brain hemorrhage or sudden neurological/cardiac warning signs require immediate emergency medical evaluation.\n\n"
            )
            if "Emergency Notice" not in answer and "تنبيه طوارئ" not in answer:
                answer = banner + answer

        return RAGResponse(
            answer=answer,
            mode=mode,
            in_domain=True,
            emergency_flag=emergency,
            search_query=search_q,
            cnn_context_attached=attach_cnn,
            citations=citations,
            retrieved_chunks=docs,
            llm_provider=f"{self.llm.provider_name}:{self.llm.model_name}",
        )

    def answer_neuro(
        self,
        query: str,
        cnn_result: dict | None = None,
        history: list[dict] | None = None,
        retrieval_mode: str = "hybrid",
    ) -> RAGResponse:
        return self._query(query, mode="neuro", cnn_result=cnn_result, history=history, retrieval_mode=retrieval_mode)

    def answer_general(
        self,
        query: str,
        history: list[dict] | None = None,
        retrieval_mode: str = "hybrid",
    ) -> RAGResponse:
        return self._query(query, mode="general", cnn_result=None, history=history, retrieval_mode=retrieval_mode)

    def close(self) -> None:
        self.retriever.close()
