"""
Medical Safety Guardrails for NeuroVision AI:
  1. Dedicated Out-of-Domain (OOD) Guard (bilingual Arabic + English; independent of reranker alone)
  2. Multi-Turn Query Contextualization + Arabic->English Medical Search Expansion
  3. Selective CNN Context Attachment (never lets old scans override unrelated questions)
  4. Emergency Red-Flag Detector (bilingual Arabic + English)
"""
from __future__ import annotations

import re

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")

# Clear non-medical topics rejected immediately before retrieval
OOD_PATTERNS = re.compile(
    r"\b("
    r"weather|forecast|temperature outside|football|soccer|champions league|messi|ronaldo|"
    r"movie|netflix|song|lyrics|bitcoin|crypto|stock price|python code|javascript|html|css|"
    r"sql query|recipe|cake recipe|cook pasta|president|election|capital of|math homework|"
    r"solve equation|joke|poem|horoscope|translate this story|travel hotel|flight ticket"
    r")\b|"
    r"(الطقس|الجو النهارده|مباراة|كرة القدم|الدوري|فيلم|مسلسل|أغنية|أغاني|بيتكوين|البورصة|"
    r"كود بايثون|برمجة|وصفة كيك|طريقة عمل المكرونة|الانتخابات|عاصمة|نكتة|شعر|حجز طيران|فندق)",
    flags=re.I,
)

# Medical / health domain cues (English & Arabic)
MEDICAL_CUES = re.compile(
    r"\b("
    r"pain|ache|headache|migraine|fever|cough|cold|flu|sore throat|dizzy|dizziness|vertigo|"
    r"nausea|vomit|diarrh|constipat|fatigue|tired|insomnia|sleep|rash|allergy|asthma|copd|"
    r"diabetes|glucose|sugar|hba1c|a1c|hypertension|blood pressure|cholesterol|ldl|hdl|"
    r"thyroid|tsh|anemia|anaemia|iron|ferritin|vitamin|b12|cbc|blood test|lab|urinalysis|"
    r"creatinine|kidney|liver|alt|ast|crp|heart|chest|breath|infection|uti|pneumonia|gerd|"
    r"reflux|stomach|back pain|dehydrat|diet|nutrition|exercise|weight|obesity|"
    r"medicine|medication|drug|pill|tablet|antibiotic|paracetamol|acetaminophen|ibuprofen|"
    r"nsaid|aspirin|metformin|insulin|statin|anticoagulant|blood thinner|warfarin|dose|side effect|"
    r"brain|neuro|head|skull|ct|mri|scan|dicom|radiolog|grad-?cam|confidence|model|result|report|"
    r"hemorrhage|haemorrhage|bleed|hematoma|haematoma|epidural|subdural|subarachnoid|"
    r"intraparenchymal|intracerebral|intraventricular|aneurysm|stroke|ischemic|tumor|tumour|"
    r"glioma|glioblastoma|meningioma|pituitary|alzheimer|dementia|epilepsy|seizure|concussion|"
    r"meningitis|hydrocephalus|symptom|cause|treat|diagnos|prevent|doctor|hospital|emergency|surgery|"
    r"normal|abnormal|high|low|risk|patient|disease|condition|syndrome|cancer|health|medical"
    r")\b|"
    r"(صداع|نصفي|نزيف|مخ|دماغ|ورم|أورام|جلطة|سكتة|زهايمر|خرف|صرع|تشنج|شعة|أشعة|مقطعية|رنين|"
    r"فحص|تحليل|تحاليل|صورة دم|سكر|تراكمي|ضغط|كوليسترول|غدة|درقية|أنيميا|فقر دم|حديد|فيتامين|"
    r"كبد|كلى|قلب|صدر|نفس|تنفس|كحة|برد|انفلونزا|إنفلونزا|رشح|زكام|عطس|حرارة|سخونية|سخن|حمى|حلق|زور|"
    r"بطن|معدة|مغص|إسهال|اسهال|قيء|ترجيع|غممان|غثيان|إمساك|امساك|ظهر|ضهر|رقبة|مفاصل|عظم|عضلات|"
    r"حساسية|طفح|حكة|هرش|أرق|نوم|جفاف|دوخة|دوار|دايخ|إرهاق|تعب|تعبان|تعبانة|همدان|تكسير|وجع|بيوجعني|بتوجعني|"
    r"دواء|أدوية|علاج|مضاد حيوي|مسكن|باراسيتامول|بنادول|إيبوبروفين|بروفين|سيولة|أعراض|أسباب|وقاية|"
    r"تغذية|طعام|أكل|رجيم|دايت|وزن|صحة|طبي|دكتور|طوارئ|تقرير|نتيجة|مريض|التهاب|خفقان|نهجان|"
    r"الجافية|العنكبوتية|البطين|نسيج المخ|النخامية|دبقي|سحائي)",
    flags=re.I,
)

GREETING_RE = re.compile(
    r"^\s*(h+i+|h+e+l+o+|h+e+y+|y+o+|good morning|good afternoon|good evening|how are you|salam|marhaba|"
    r"thanks|thank you|thx|ok+|okay|"
    r"أهلا+|اهلا+|أهلاً+|اهلاً+|هلا+|مرحبا+|مرحباً+|ها+ي+|هالو+|السلام عليكم|ازيك+|إزيك+|عامل ايه|عامله ايه|"
    r"مساء الخير|صباح الخير|شكرا+|شكراً+|تمام+|ماشي+)[!؟?.,\s\U0001F300-\U0001FAFF\u2600-\u27BF]*$",
    flags=re.I,
)

PLAYFUL_EMOJI_RE = re.compile(r"[😂🤣😹😜🤪🙃😏🤭💀😆😅]")
PLAYFUL_PHRASE_RE = re.compile(
    r"(تعبان[ةه]?\s+في\s+دماغ|دماغي\s+(باظت|ضربت|فصلت|ساحت|هتنفجر|طارت|راحت)|"
    r"مخي\s+(باظ|ضرب|فصل|ساح|وقف|طار|اتلحس)|مجنون[ةه]?|هتجنن|لسعت|مخى\s+(فصل|ضرب|باظ)|"
    r"ههه+|خ{3,}|"
    r"\b(brain\s+(is\s+)?(fried|broken|dead|melted|not\s+braining)|losing\s+my\s+mind|going\s+crazy|lol|lmao|haha+)\b)",
    flags=re.I,
)

# Built-in Arabic -> English clinical search expansion (ensures BM25 + Dense both excel on Arabic queries!)
ARABIC_MEDICAL_GLOSSARY = {
    "نزيف فوق الجافية": "epidural hematoma hemorrhage",
    "نزيف تحت الجافية": "subdural hematoma hemorrhage",
    "نزيف تحت العنكبوتية": "subarachnoid hemorrhage aneurysm",
    "نزيف داخل نسيج المخ": "intraparenchymal intracerebral hemorrhagic stroke",
    "نزيف داخل البطين": "intraventricular hemorrhage hydrocephalus",
    "نزيف المخ": "intracranial hemorrhage brain bleed stroke",
    "نزيف": "hemorrhage bleeding hematoma",
    "ورم دبقي": "glioma glioblastoma malignant brain tumor",
    "ورم سحائي": "meningioma benign brain tumor",
    "الغدة النخامية": "pituitary adenoma tumor",
    "ورم في المخ": "brain tumor glioma meningioma pituitary",
    "أورام المخ": "brain tumors glioma meningioma pituitary",
    "سكتة دماغية": "stroke ischemic hemorrhagic",
    "جلطة": "ischemic stroke blood clot",
    "زهايمر": "alzheimer disease dementia",
    "الزهايمر": "alzheimer disease dementia",
    "صرع": "epilepsy seizures",
    "تشنجات": "seizures epilepsy",
    "أشعة مقطعية": "head ct scan hounsfield",
    "رنين مغناطيسي": "brain mri scan",
    "صداع نصفي": "migraine headache",
    "صداع": "headaches migraine",
    "دوخة": "dizziness vertigo",
    "سخونية": "fever adults",
    "حرارة": "fever temperature",
    "برد": "common cold flu runny nose",
    "رشح": "common cold runny nose allergies",
    "زكام": "common cold nasal congestion",
    "تكسير": "flu common cold body aches fatigue",
    "مغص": "stomach ache diarrhoea constipation",
    "بطن": "stomach ache diarrhoea vomiting",
    "ترجيع": "vomiting nausea dehydration",
    "غثيان": "nausea vomiting",
    "ضهر": "back pain",
    "كحة": "cough pneumonia",
    "زور": "sore throat",
    "صدر": "chest pain heart",
    "ضيق تنفس": "shortness of breath asthma",
    "إسهال": "diarrhoea vomiting dehydration",
    "إمساك": "constipation",
    "ظهر": "back pain",
    "حساسية": "allergies antihistamines",
    "أرق": "insomnia sleep",
    "جفاف": "dehydration",
    "السكر التراكمي": "hemoglobin a1c hba1c diabetes",
    "تراكمي": "hba1c diabetes",
    "السكر": "diabetes blood glucose",
    "الضغط": "hypertension blood pressure",
    "كوليسترول": "cholesterol lipid levels statins",
    "صورة دم": "complete blood count cbc hemoglobin",
    "تحليل دم": "complete blood count cbc lab test",
    "غدة درقية": "thyroid tsh hypothyroidism hyperthyroidism",
    "أنيميا": "anaemia iron ferritin hemoglobin",
    "فيتامين د": "vitamin d test deficiency",
    "فيتامين ب12": "vitamin b12 level deficiency",
    "كلى": "creatinine kidney function test",
    "كبد": "liver function tests alt ast",
    "مضاد حيوي": "antibiotics antimicrobial resistance",
    "مسكن": "pain relievers paracetamol ibuprofen nsaids",
    "أدوية السيولة": "anticoagulants blood thinners bleeding",
    "تغذية": "healthy diet nutrition who",
    "أعراض": "symptoms warning signs",
    "علاج": "treatment management",
    "أسباب": "causes risk factors",
    "تقرير": "scan result grad-cam confidence interpreting ai scan results",
    "نتيجة": "scan result prediction confidence interpreting ai scan results",
    "خريطة": "grad-cam heatmap attention regions interpreting ai scan results",
    "جراد كام": "grad-cam heatmap attention regions interpreting ai scan results",
    "نسبة الثقة": "confidence score interpreting ai scan results",
    "ثقة": "confidence score interpreting ai scan results",
}

# English neuro/imaging synonym expansion (maps RSNA / MRI class names to official NIH/NHS/RSNA terms)
ENGLISH_NEURO_SYNONYMS = {
    "intraparenchymal": "intracerebral hemorrhagic stroke brain hemorrhage",
    "intraventricular": "intraventricular hemorrhage hemorrhagic stroke ventricles hydrocephalus",
    "epidural": "epidural hematoma head ct hemorrhage",
    "subdural": "subdural hematoma head ct hemorrhage",
    "subarachnoid": "subarachnoid hemorrhage brain aneurysm",
    "glioma": "glioma glioblastoma malignant brain tumor",
    "meningioma": "meningioma benign brain tumor",
    "pituitary": "pituitary adenoma tumor",
    "no tumor": "brain mri interpreting ai scan results confidence grad-cam",
    "normal head ct": "head ct scan interpreting ai scan results confidence grad-cam",
}

SCAN_ATTACHMENT_CUES = re.compile(
    r"\b(scan|result|results|finding|findings|report|model|prediction|predict|grad-?cam|heatmap|"
    r"heat map|red area|warm color|colors|confidence|percentage|probability|explain|my ct|my mri|"
    r"this scan|the scan|benign|malignant|curable|serious|dangerous|next step|which doctor|neurosurgeon)\b|"
    r"(أشعتي|الأشعة|النتيجة|نتيجتي|التقرير|الفحص|الموديل|خريطة|الأحمر|اللون|نسبة|ثقة|"
    r"اشرح|معناها|يعني إيه|حميد|خبيث|خطير|جراحة|عملية|دكتور إيه|أروح لمين|أعمل إيه|الخطوة الجاية|علاجه|علاجها)",
    flags=re.I,
)

UNRELATED_NEURO_TOPICS = {
    "alzheimer": ("alzheimer", "dementia", "زهايمر", "خرف"),
    "epilepsy": ("epilepsy", "seizure", "صرع", "تشنج"),
    "migraine": ("migraine", "صداع نصفي"),
    "meningitis": ("meningitis", "التهاب سحائي"),
    "concussion": ("concussion", "ارتجاج"),
}

FOLLOWUP_CUES = re.compile(
    r"\b(it|this|that|they|them|these|those|its|above|result|scan|finding|my scan|what next|is it dangerous|how serious|how is it treated)\b|"
    r"(ده|دي|دول|النتيجة|الأشعة|الصورة|خطير|علاجه|علاجها|أعمل إيه|الخطوة الجاية|يعني إيه)",
    flags=re.I,
)

NEURO_CROSSOVER_CUES = re.compile(
    r"\b(headache|migraine|brain|stroke|seizure|epilepsy|alzheimer|dementia|tumor|tumour|hemorrhage|bleed|concussion|ct|mri|aneurysm|meningitis)\b|"
    r"(صداع|مخ|دماغ|نزيف|ورم|جلطة|سكتة|زهايمر|صرع|تشنج|مقطعية|رنين)",
    flags=re.I,
)

# Strictly active acute emergency symptoms (NOT generic educational disease comparisons)
EMERGENCY_RED_FLAGS = re.compile(
    r"\b(thunderclap|worst headache|sudden weakness|sudden numbness|face droop|slurred speech|cannot speak|"
    r"chest pain|crushing chest|cannot breathe|turning blue|unconscious|passed out|"
    r"seizure lasting|anaphylaxis|swollen tongue|vomiting blood|coughing blood)\b|"
    r"(ألم شديد في الصدر|مش قادر أتنفس|فقدان وعي|أغمى علي|تلعثم|شلل مفاجئ|ضعف مفاجئ|أشد صداع|صداع مفاجئ شديد|قيء دم|تشنج مستمر)",
    flags=re.I,
)


def is_arabic(text: str) -> bool:
    return bool(ARABIC_CHAR_RE.search(text))


def is_greeting(text: str) -> bool:
    return bool(GREETING_RE.match(text or ""))


def greeting_reply(text: str) -> str:
    """Single source of truth for bilingual CareVision AI greeting responses."""
    if is_arabic(text or ""):
        return (
            "أهلاً بك في **CareVision AI**.\n\n"
            "أنا هنا أساعدك في أي سؤال طبي أو استفسار عن الأعراض أو التحاليل أو أشعة المخ. "
            "احكيلي حاسس بإيه أو حابب تسأل عن إيه النهارده؟"
        )
    return (
        "Hello! Welcome to **CareVision AI**.\n\n"
        "I'm here to help with your health questions, symptoms, lab results, or brain imaging. "
        "How are you feeling today, or what would you like to ask about?"
    )


def is_playful_banter(text: str) -> bool:
    """Detect lighthearted joking/teasing (e.g., 'انا تعبانه في دماغي 😂') with zero emergency signs."""
    q = (text or "").strip()
    if not q or EMERGENCY_RED_FLAGS.search(q) or OOD_PATTERNS.search(q):
        return False
    has_laugh_emoji = bool(PLAYFUL_EMOJI_RE.search(q))
    has_playful_phrase = bool(PLAYFUL_PHRASE_RE.search(q))
    if has_playful_phrase:
        return True
    # Short message with laughing emoji and no serious clinical inquiry
    if has_laugh_emoji and len(q.split()) <= 10:
        return True
    return False


def check_in_domain(query: str, history: list[dict] | None = None, has_cnn_context: bool = False) -> tuple[bool, str]:
    """
    Dedicated Out-of-Domain Guard (independent of reranker score alone).
    Returns (is_medical, reason).
    """
    q = query.strip()
    if len(q) < 2:
        return False, "empty_query"
    if OOD_PATTERNS.search(q) and not MEDICAL_CUES.search(q):
        return False, "explicit_non_medical_topic"
    if MEDICAL_CUES.search(q):
        return True, "medical_cue_matched"
    # Allow natural conversational replies inside an active medical consultation
    # (e.g., answering follow-up questions like "yes, for 2 days, no fever")
    if (history or has_cnn_context) and (FOLLOWUP_CUES.search(q) or len(q.split()) <= 18):
        return True, "medical_followup"
    return False, "no_medical_domain_signal"


def detect_emergency(query: str, cnn_result: dict | None = None) -> bool:
    if EMERGENCY_RED_FLAGS.search(query):
        return True
    if cnn_result and cnn_result.get("hemorrhage_detected"):
        return True
    return False


def _normalize_arabic(text: str) -> str:
    """Normalize Arabic definite article 'ال' and alef/ta-marbuta variants for robust glossary matching."""
    t = re.sub(r"[أإآ]", "ا", text)
    t = re.sub(r"(?:^|\s)ال", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def expand_arabic_to_english_terms(query: str) -> str:
    """Append English clinical terms for Arabic queries so BM25 & Dense both achieve high recall."""
    if not is_arabic(query):
        return query
    norm_q = _normalize_arabic(query)
    extras: list[str] = []
    for ar_term, en_term in ARABIC_MEDICAL_GLOSSARY.items():
        if ar_term in query or _normalize_arabic(ar_term) in norm_q:
            extras.append(en_term)
    if extras:
        return f"{query} {' '.join(dict.fromkeys(extras))}"
    return query


def expand_neuro_synonyms(text: str) -> str:
    """Append clinical synonyms for RSNA hemorrhage subtypes & MRI tumor classes."""
    low = (text or "").lower()
    extras = [syn for key, syn in ENGLISH_NEURO_SYNONYMS.items() if key in low]
    if extras:
        return f"{text} {' '.join(dict.fromkeys(extras))}"
    return text


def should_attach_cnn_context(query: str, cnn_result: dict | None, mode: str) -> bool:
    """
    Attach active CNN scan result ONLY in Neuro mode AND when the user refers to
    the scan/result/detected condition—never letting an old scan override an unrelated neurology topic.
    """
    if mode != "neuro" or not cnn_result:
        return False
    q_low = (query or "").lower()
    cond = str(cnn_result.get("condition", "")).lower()
    detected = [str(s).lower() for s in cnn_result.get("detected_subtypes", [])]

    explicit_scan_ref = bool(
        re.search(
            r"\b(my scan|this scan|the scan|my result|the result|my report|grad-?cam|heatmap|confidence)\b|"
            r"(أشعتي|الأشعة دي|النتيجة دي|نتيجتي|التقرير ده|خريطة|نسبة الثقة)",
            q_low,
            flags=re.I,
        )
    )
    if explicit_scan_ref:
        return True

    # If user explicitly asks about an unrelated neurology disease (e.g., Alzheimer's/epilepsy), do NOT attach scan
    for _topic, keywords in UNRELATED_NEURO_TOPICS.items():
        if any(k in q_low for k in keywords) and not any(k in cond for k in keywords):
            return False

    if SCAN_ATTACHMENT_CUES.search(q_low) or FOLLOWUP_CUES.search(q_low):
        return True
    if cond and any(tok in q_low for tok in cond.split() if len(tok) > 3):
        return True
    if any(sub in q_low for sub in detected):
        return True
    return False


def build_standalone_search_query(
    query: str,
    history: list[dict] | None = None,
    cnn_result: dict | None = None,
    attach_cnn: bool = False,
    llm_client=None,
) -> str:
    """
    Produce an enriched standalone English-friendly search query while preserving all
    details of the user's original question (never discarding user intent).
    """
    base_q = expand_neuro_synonyms(expand_arabic_to_english_terms(query.strip()))

    # Include prior user topic ONLY if this is a follow-up referencing previous context
    context_bits: list[str] = []
    if history and FOLLOWUP_CUES.search(query) and not MEDICAL_CUES.search(query):
        last_user = next((m["content"] for m in reversed(history) if m.get("role") == "user"), "")
        if last_user:
            context_bits.append(expand_neuro_synonyms(expand_arabic_to_english_terms(last_user)))

    if attach_cnn and cnn_result:
        mod = cnn_result.get("modality", "")
        cond = cnn_result.get("condition", "")
        subs = " ".join(cnn_result.get("detected_subtypes", []))
        cnn_terms = expand_neuro_synonyms(f"{mod} {cond} {subs}".strip())
        context_bits.append(f"{cnn_terms} grad-cam confidence score interpreting ai scan results")

    # If LLM is available AND query is Arabic or an ambiguous follow-up, ask for a crisp English search query
    if llm_client is not None and getattr(llm_client, "is_generative", False) and (is_arabic(query) or (history and FOLLOWUP_CUES.search(query))):
        try:
            hist_txt = "\n".join(f"{m['role']}: {m['content']}" for m in (history or [])[-4:])
            cnn_txt = f"Active scan prediction: {cnn_result}" if (attach_cnn and cnn_result) else "None"
            prompt = (
                "Rewrite the user's medical question into a concise, standalone ENGLISH medical search query "
                "(keywords + condition name, max 20 words) for searching NIH/NHS/WHO medical documents. "
                "Preserve every medical detail from the current question. Output ONLY the search query.\n\n"
                f"Recent conversation:\n{hist_txt or 'None'}\n\n"
                f"{cnn_txt}\n\n"
                f"Current user question: {query}"
            )
            rewritten = llm_client.generate(
                system_prompt="You are a medical search query reformulator. Output only the English search query.",
                user_prompt=prompt,
                max_tokens=60,
                temperature=0.0,
            ).strip()
            if rewritten and len(rewritten) < 220:
                return f"{rewritten} {' '.join(context_bits)}".strip()
        except Exception:
            pass

    return f"{base_q} {' '.join(context_bits)}".strip()


def select_allowed_kbs(mode: str, query: str, search_query: str) -> set[str]:
    """
    Apply KB metadata filters cleanly:
      - Neuro mode   : strictly {'neuro'} (specialized brain & neuroimaging focus)
      - General mode : {'general'} normally, or {'general', 'neuro'} when user asks about headaches/neurology
    """
    if mode == "neuro":
        return {"neuro"}
    if NEURO_CROSSOVER_CUES.search(query) or NEURO_CROSSOVER_CUES.search(search_query):
        return {"general", "neuro"}
    return {"general"}
