"""
CareVision AI - Frame-Based Multi-Frame Clinical Dialogue Manager.

Implements a frame-based (slot-filling) task dialogue layer integrated alongside
CareVision AI's Hybrid Medical RAG in both English and Arabic:

  - `appointment_booking`: Doctor / clinic scheduling (specialty, city, day, time, visit_type)
  - `symptom_triage`: Structured clinical symptom intake (symptom, duration, severity, age_group, red_flags)

Supports multi-slot extraction in a single turn, context-aware short answers via
`expecting`, time constraints (`after`/`before`/`at` -> `HH:MM`), and persistent
per-frame state when switching between booking and triage mid-conversation.
"""
from __future__ import annotations

import copy
import re
from typing import Any

# --------------------------------------------------------------------------- #
# 1. Frame Schemas (Slots, Types, Bilingual Prompts)
# --------------------------------------------------------------------------- #
FRAME_SCHEMAS: dict[str, dict[str, Any]] = {
    "appointment_booking": {
        "title_en": "Doctor Appointment Booking",
        "title_ar": "حجز موعد طبيب",
        "slot_order": ["specialty", "city", "day", "time", "visit_type"],
        "slots": {
            "specialty": {
                "type": "medical_specialty",
                "q_en": "Which medical specialty do you need? (e.g., Neurology, General Medicine, Cardiology, Radiology, ENT)",
                "q_ar": "ما التخصص الطبي المطلوب؟ (مثل: مخ وأعصاب، باطنة، قلب، أشعة، أنف وأذن)",
            },
            "city": {
                "type": "city",
                "q_en": "Which city would you prefer? (Cairo, Giza, Menofia, Alexandria, or Mansoura)",
                "q_ar": "في أي مدينة تفضل الحجز؟ (القاهرة، الجيزة، المنوفية، الإسكندرية، أو المنصورة)",
            },
            "day": {
                "type": "day_of_week",
                "q_en": "Which day of the week works best for you? (e.g., Friday, Sunday, Monday)",
                "q_ar": "ما اليوم المناسب لك؟ (مثل: السبت، الأحد، الإثنين، الجمعة)",
            },
            "time": {
                "type": "time_constraint",
                "q_en": "What time do you prefer? (e.g., after 6 pm, before 3 pm, or at 5 pm)",
                "q_ar": "ما الوقت المناسب لك؟ (مثل: بعد الساعة 6 مساءً، قبل الساعة 3، أو الساعة 5)",
            },
            "visit_type": {
                "type": "visit_mode",
                "q_en": "Do you prefer an in-person clinic visit or an online consultation?",
                "q_ar": "هل تفضل الكشف في العيادة أم استشارة أونلاين؟",
            },
        },
    },
    "symptom_triage": {
        "title_en": "Clinical Symptom Triage",
        "title_ar": "تقييم الأعراض المبدئي",
        "slot_order": ["symptom", "duration", "severity", "age_group", "red_flags"],
        "slots": {
            "symptom": {
                "type": "symptom",
                "q_en": "What is your main symptom? (e.g., headache, fever, dizziness, sore throat, chest pain, cough)",
                "q_ar": "ما هو العرض الرئيسي الذي تشعر به؟ (مثل: صداع، سخونية، دوخة، وجع زور، ألم صدر، كحة)",
            },
            "duration": {
                "type": "duration",
                "q_en": "How long have you had this symptom? (e.g., 2 hours, 3 days, 1 week)",
                "q_ar": "منذ متى تعاني من هذا العرض؟ (مثل: ساعتين، 3 أيام، أسبوع)",
            },
            "severity": {
                "type": "severity_level",
                "q_en": "How severe is it right now? (mild, moderate, or severe)",
                "q_ar": "ما شدة العرض حاليًا؟ (خفيف، متوسط، أم شديد؟)",
            },
            "age_group": {
                "type": "age_category",
                "q_en": "Who is this for: a child, an adult, or an older adult?",
                "q_ar": "هل الأعراض لطفل، لشخص بالغ، أم لكبير سن؟",
            },
            "red_flags": {
                "type": "warning_signs",
                "q_en": "Are there any warning signs like high fever, vomiting, sudden weakness, confusion, or trouble breathing? (or say 'none')",
                "q_ar": "هل توجد أي علامات خطورة مثل حرارة عالية، ترجيع، ضعف مفاجئ، تشوش، أو ضيق تنفس؟ (أو اكتب 'لا يوجد')",
            },
        },
    },
}

# --------------------------------------------------------------------------- #
# 2. Structured Databases (Clinics Table + Clinical Triage Rules)
# --------------------------------------------------------------------------- #
CLINIC_DATABASE: list[dict[str, Any]] = [
    {"doctor": "Dr. Ahmed El-Sharif", "specialty": "neurology", "city": "cairo", "day": "friday", "time_min": 19 * 60, "time_str": "19:00", "visit_type": "in-person", "clinic": "Maadi Neuro Center"},
    {"doctor": "Dr. Mona Hassan", "specialty": "neurology", "city": "cairo", "day": "friday", "time_min": 18 * 60 + 30, "time_str": "18:30", "visit_type": "online", "clinic": "CareVision Tele-Neuro"},
    {"doctor": "Dr. Tarek Mansour", "specialty": "neurology", "city": "cairo", "day": "sunday", "time_min": 14 * 60, "time_str": "14:00", "visit_type": "in-person", "clinic": "Nasr City Brain Clinic"},
    {"doctor": "Dr. Hala Nabil", "specialty": "neurology", "city": "menofia", "day": "saturday", "time_min": 17 * 60, "time_str": "17:00", "visit_type": "in-person", "clinic": "Shebin El-Kom Neuro Clinic"},
    {"doctor": "Dr. Khaled Amer", "specialty": "neurology", "city": "menofia", "day": "monday", "time_min": 19 * 60, "time_str": "19:00", "visit_type": "online", "clinic": "Delta Neuro Telehealth"},
    {"doctor": "Dr. Salma Adel", "specialty": "neurology", "city": "giza", "day": "tuesday", "time_min": 16 * 60, "time_str": "16:00", "visit_type": "in-person", "clinic": "Dokki Neurology Hub"},
    {"doctor": "Dr. Youssef Kamal", "specialty": "neurology", "city": "alexandria", "day": "wednesday", "time_min": 18 * 60, "time_str": "18:00", "visit_type": "in-person", "clinic": "Smouha Brain Institute"},
    {"doctor": "Dr. Noha Mostafa", "specialty": "general_medicine", "city": "cairo", "day": "friday", "time_min": 17 * 60, "time_str": "17:00", "visit_type": "in-person", "clinic": "Heliopolis Family Care"},
    {"doctor": "Dr. Omar Farouk", "specialty": "general_medicine", "city": "cairo", "day": "friday", "time_min": 20 * 60, "time_str": "20:00", "visit_type": "online", "clinic": "CareVision Virtual Clinic"},
    {"doctor": "Dr. Reem Saeed", "specialty": "general_medicine", "city": "menofia", "day": "sunday", "time_min": 11 * 60, "time_str": "11:00", "visit_type": "in-person", "clinic": "Menofia Medical Plaza"},
    {"doctor": "Dr. Karim Zaki", "specialty": "cardiology", "city": "cairo", "day": "thursday", "time_min": 18 * 60, "time_str": "18:00", "visit_type": "in-person", "clinic": "Zamalek Heart Center"},
    {"doctor": "Dr. Dalia Fouad", "specialty": "cardiology", "city": "giza", "day": "monday", "time_min": 15 * 60, "time_str": "15:00", "visit_type": "online", "clinic": "Giza Cardio Connect"},
    {"doctor": "Dr. Sherif Lotfy", "specialty": "radiology", "city": "cairo", "day": "saturday", "time_min": 10 * 60, "time_str": "10:00", "visit_type": "in-person", "clinic": "Cairo Neuro-Imaging Center"},
    {"doctor": "Dr. Rania Gamal", "specialty": "radiology", "city": "menofia", "day": "wednesday", "time_min": 13 * 60, "time_str": "13:00", "visit_type": "in-person", "clinic": "Delta Scan Radiology"},
    {"doctor": "Dr. Hesham Badr", "specialty": "ent", "city": "alexandria", "day": "thursday", "time_min": 19 * 60, "time_str": "19:00", "visit_type": "in-person", "clinic": "Alexandria ENT Clinic"},
    {"doctor": "Dr. Mariam Taha", "specialty": "general_medicine", "city": "mansoura", "day": "tuesday", "time_min": 18 * 60, "time_str": "18:00", "visit_type": "online", "clinic": "Mansoura Primary Telecare"},
]

# --------------------------------------------------------------------------- #
# 3. Lexical Dictionaries (Bilingual EN + AR)
# --------------------------------------------------------------------------- #
SPECIALTY_MAP: dict[str, list[str]] = {
    "neurology": ["neurology", "neurologist", "neuro", "brain doctor", "مخ واعصاب", "مخ وأعصاب", "اعصاب", "أعصاب", "دكتور مخ"],
    "general_medicine": ["general medicine", "general", "internal medicine", "family doctor", "gp", "باطنة", "باطنه", "طبيب عام", "دكتور عام"],
    "cardiology": ["cardiology", "cardiologist", "heart doctor", "قلب", "دكتور قلب", "اوعية دموية"],
    "radiology": ["radiology", "radiologist", "scan center", "ct scan", "mri center", "أشعة", "اشعة", "اشعه", "مركز اشعة"],
    "ent": ["ent", "ear nose throat", "throat doctor", "أنف وأذن", "انف واذن", "انف و اذن"],
}

CITY_MAP: dict[str, list[str]] = {
    "cairo": ["cairo", "القاهرة", "القاهره", "قاهرة", "قاهره", "مدينة نصر", "المعادي"],
    "giza": ["giza", "الجيزة", "الجيزه", "جيزة", "الدقي", "المهندسين", "اكتوبر"],
    "menofia": ["menofia", "monufia", "shebin", "المنوفية", "المنوفيه", "منوفية", "شبين"],
    "alexandria": ["alexandria", "alex", "الإسكندرية", "الاسكندرية", "الاسكندريه", "اسكندرية"],
    "mansoura": ["mansoura", "المنصورة", "المنصوره", "منصورة"],
}

DAY_MAP: dict[str, list[str]] = {
    "saturday": ["saturday", "sat", "السبت", "سبت"],
    "sunday": ["sunday", "sun", "الأحد", "الاحد", "حد", "أحد"],
    "monday": ["monday", "mon", "الإثنين", "الاثنين", "اتنين", "إثنين"],
    "tuesday": ["tuesday", "tue", "tues", "الثلاثاء", "التلات", "ثلاثاء"],
    "wednesday": ["wednesday", "wed", "الأربعاء", "الاربعاء", "اربع", "أربع"],
    "thursday": ["thursday", "thu", "thur", "thurs", "الخميس", "خميس"],
    "friday": ["friday", "fri", "الجمعة", "الجمعه", "جمعة", "جمعه"],
}

VISIT_TYPE_MAP: dict[str, list[str]] = {
    "in-person": ["in-person", "in person", "clinic", "hospital", "offline", "عيادة", "عياده", "حضوري", "في العيادة", "كشف عيادة"],
    "online": ["online", "virtual", "video", "telehealth", "remote", "أونلاين", "اونلاين", "عن بعد", "فيديو"],
}

SYMPTOM_MAP: dict[str, list[str]] = {
    "headache": ["headache", "migraine", "head pain", "صداع", "وجع دماغ", "ألم رأس", "الم راس", "صداع نصفي"],
    "fever": ["fever", "temperature", "chills", "سخونية", "سخونيه", "حرارة", "حراره", "حمى"],
    "dizziness": ["dizziness", "dizzy", "vertigo", "lightheaded", "دوخة", "دوخه", "دوار"],
    "sore_throat": ["sore throat", "throat pain", "وجع زور", "التهاب حلق", "زور", "حلق"],
    "chest_pain": ["chest pain", "chest tightness", "ألم صدر", "الم صدر", "وجع صدر", "صدري"],
    "cough": ["cough", "coughing", "كحة", "كحه", "سعال"],
    "nausea": ["nausea", "stomach upset", "غثيان", "ميل للقيء", "معدة"],
    "vision_changes": ["blurred vision", "double vision", "vision loss", "زغللة", "زغلله", "رؤية مزدوجة"],
}

SEVERITY_MAP: dict[str, list[str]] = {
    "severe": ["severe", "intense", "extreme", "worst", "unbearable", "very bad", "شديد", "شديدة", "قوي", "جامد", "لا يحتمل"],
    "moderate": ["moderate", "medium", "manageable", "متوسط", "متوسطة", "نص نص", "معتدل"],
    "mild": ["mild", "slight", "light", "minor", "خفيف", "خفيفة", "بسيط", "بسيطة"],
}

AGE_GROUP_MAP: dict[str, list[str]] = {
    "child": ["child", "kid", "toddler", "infant", "baby", "boy", "girl", "طفل", "طفلة", "بيبي", "ولد صغير", "بنت صغيرة"],
    "elderly": ["elderly", "senior", "older adult", "grandmother", "grandfather", "كبير سن", "مسن", "مسنة", "جدتي", "جدي", "كبار السن"],
    "adult": ["adult", "myself", "me", "i am", "i'm", "بالغ", "شاب", "شابة", "لنفسي", "انا", "أنا"],
}

RED_FLAG_MAP: dict[str, list[str]] = {
    "vomiting": ["vomiting", "vomit", "throwing up", "ترجيع", "قيء", "استفراغ"],
    "weakness": ["weakness", "numbness", "paralysis", "face droop", "slurred", "ضعف", "تنميل", "شلل", "ثقل لسان"],
    "breathing_difficulty": ["shortness of breath", "trouble breathing", "can't breathe", "ضيق تنفس", "نهجان", "مش قادر اتنفس"],
    "confusion": ["confusion", "confused", "fainting", "seizure", "تشوش", "إغماء", "اغماء", "تشنجات", "فقدان وعي"],
    "high_fever": ["high fever", "39", "40", "حرارة عالية", "سخونية عالية", "سخونيه عاليه"],
}

NO_RED_FLAGS_PHRASES = [
    "none", "no", "nope", "no warning", "no red flags", "nothing else", "normal",
    "لا", "لا يوجد", "مفيش", "مافيش", "لأ", "لا مفيش", "بدون",
]

BOOKING_TRIGGERS = [
    "book", "appointment", "schedule", "reserve", "clinic", "visit", "see a doctor",
    "find a doctor", "doctor in", "neurologist in",
    "احجز", "حجز", "موعد", "معاد", "ميعاد", "عياده", "عايز دكتور", "عايزه دكتور", "دكتور في", "حجز طبيب", "حجز دكتور",
]

TRIAGE_TRIGGERS = [
    "symptom", "symptoms", "triage", "check my health", "not feeling well", "feel sick",
    "تقييم", "اعراض", "الاعراض", "اعراضي", "فحص اعراض", "قيم اعراضي", "تعبان", "تعبانه", "شكوي",
]

CANCEL_TRIGGERS = [
    "cancel", "stop", "exit", "reset", "nevermind", "never mind",
    "إلغاء", "الغاء", "الغي", "كنسل", "وقف", "خلاص",
]

PRETTY_VALUES = {
    "neurology": ("Neurology", "المخ والأعصاب"),
    "general_medicine": ("General Medicine", "الباطنة والطب العام"),
    "cardiology": ("Cardiology", "القلب والأوعية الدموية"),
    "radiology": ("Radiology", "الأشعة التشخيصية"),
    "ent": ("ENT", "الأنف والأذن والحنجرة"),
    "cairo": ("Cairo", "القاهرة"),
    "giza": ("Giza", "الجيزة"),
    "menofia": ("Menofia", "المنوفية"),
    "alexandria": ("Alexandria", "الإسكندرية"),
    "mansoura": ("Mansoura", "المنصورة"),
    "saturday": ("Saturday", "السبت"),
    "sunday": ("Sunday", "الأحد"),
    "monday": ("Monday", "الإثنين"),
    "tuesday": ("Tuesday", "الثلاثاء"),
    "wednesday": ("Wednesday", "الأربعاء"),
    "thursday": ("Thursday", "الخميس"),
    "friday": ("Friday", "الجمعة"),
    "in-person": ("In-person clinic", "كشف بالعيادة"),
    "online": ("Online consultation", "استشارة أونلاين"),
    "headache": ("Headache", "صداع"),
    "fever": ("Fever", "سخونية / حرارة"),
    "dizziness": ("Dizziness", "دوخة"),
    "sore_throat": ("Sore throat", "التهاب / وجع الحلق"),
    "chest_pain": ("Chest pain", "ألم بالصدر"),
    "cough": ("Cough", "كحة"),
    "nausea": ("Nausea", "غثيان"),
    "vision_changes": ("Vision changes", "تغيرات بالرؤية"),
    "mild": ("Mild", "خفيف"),
    "moderate": ("Moderate", "متوسط"),
    "severe": ("Severe", "شديد"),
    "child": ("Child", "طفل"),
    "adult": ("Adult", "بالغ"),
    "elderly": ("Older adult", "كبير سن"),
    "none": ("None reported", "لا توجد علامات خطورة"),
}


def _is_arabic(text: str) -> bool:
    return bool(re.search(r"[\u0600-\u06FF]", text or ""))


def _norm_text(text: str) -> str:
    """Lowercase and normalize common Arabic letter variants (أ/إ/آ -> ا, ة -> ه, ى -> ي)."""
    s = (text or "").lower().strip()
    s = re.sub(r"[\u064B-\u065F\u0670]", "", s)
    return s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ة", "ه").replace("ى", "ي")


def _match_from_map(low: str, mapping: dict[str, list[str]]) -> str | None:
    norm = _norm_text(low)
    for canonical, phrases in mapping.items():
        for p in phrases:
            pn = _norm_text(p)
            if re.search(r"[\u0600-\u06FF]", pn):
                if pn in norm:
                    return canonical
            else:
                if re.search(rf"\b{re.escape(pn)}\b", norm):
                    return canonical
    return None


def _extract_time_slot(text: str) -> dict[str, Any] | None:
    """Extract time constraint (after / before / at) into minutes & HH:MM."""
    low = _norm_text(text)
    pattern = re.compile(
        r"(after|before|at|around|from|بعد|قبل|الساعه)?\s*(?:الساعه)?\s*"
        r"(\d{1,2})(?::(\d{2}))?\s*(am|pm|صباحا|مساء)?"
    )
    for m in pattern.finditer(low):
        op_raw, h_str, min_str, suffix = m.group(1) or "", m.group(2), m.group(3), m.group(4) or ""
        if not (op_raw or min_str or suffix):
            continue  # Ignore plain numbers like "3 days"
        if not suffix and not min_str and re.match(r"^\s*(?:days?|weeks?|months?|hours?|ايام|اسبوع|ساعات)", low[m.end():]):
            continue  # Ignore durations like "3 days"

        hour, minute = int(h_str), int(min_str or 0)
        if hour > 23 or minute > 59:
            continue

        if op_raw in ("after", "from", "بعد"):
            op = "after"
        elif op_raw in ("before", "قبل"):
            op = "before"
        else:
            op = "at"

        if suffix in ("pm", "مساء") and 1 <= hour <= 11:
            hour += 12
        elif suffix in ("am", "صباحا") and hour == 12:
            hour = 0
        elif not suffix and 1 <= hour <= 7 and op in ("after", "at"):
            hour += 12  # Assume afternoon/evening for typical clinic hours (1..7)

        hhmm = f"{hour:02d}:{minute:02d}"
        return {"op": op, "minutes": hour * 60 + minute, "hhmm": hhmm, "label": f"{op} {hhmm}"}
    return None


def _extract_duration_slot(text: str, expecting_duration: bool = False) -> str | None:
    """Extract symptom duration in English or Arabic (e.g., '3 days', 'يومين')."""
    low = _norm_text(text)
    m_en = re.search(r"\b(\d+|a|an|one|two|three|four|five)\s*(hours?|hrs?|days?|weeks?|months?)\b|today|yesterday", low)
    if m_en:
        return m_en.group(0)

    # Ignore clock expressions ("الساعه 6") and weekday phrases ("يوم الجمعه") when extracting durations
    low_clean = re.sub(r"(?:بعد|قبل)?\s*الساعه\s*\d{1,2}(?::\d{2})?", " ", low)
    low_clean = re.sub(r"يوم\s+(?:السبت|الاحد|الاثنين|الثلاثاء|التلات|الاربعاء|الخميس|الجمعه)", " ", low_clean)
    m_ar = re.search(r"\d+\s*(?:ساعه|ساعات|يوم|ايام|اسبوع|شهر)|ساعتين|يومين|اسبوعين|من امبارح|من الصبح|النهارده", low_clean)
    if m_ar:
        return m_ar.group(0)

    return text.strip() if (expecting_duration and 1 <= len(low) <= 40) else None


# --------------------------------------------------------------------------- #
# 4. Frame Detection, Slot Extraction & Database Query
# --------------------------------------------------------------------------- #
def detect_frame(utterance: str, current_frame: str | None = None) -> str | None:
    """Score whether utterance belongs to appointment_booking or symptom_triage."""
    low = _norm_text(utterance)
    if not low:
        return current_frame

    book_score = (
        (3 if any(k in low for k in BOOKING_TRIGGERS) else 0)
        + (2 if _match_from_map(low, SPECIALTY_MAP) else 0)
        + (2 if _match_from_map(low, CITY_MAP) else 0)
        + (2 if _match_from_map(low, VISIT_TYPE_MAP) else 0)
        + (2 if _extract_time_slot(low) else 0)
        + (1 if _match_from_map(low, DAY_MAP) else 0)
    )
    triage_score = (
        (3 if any(k in low for k in TRIAGE_TRIGGERS) else 0)
        + (2 if _match_from_map(low, SYMPTOM_MAP) else 0)
        + (2 if _match_from_map(low, SEVERITY_MAP) else 0)
        + (2 if _match_from_map(low, RED_FLAG_MAP) else 0)
        + (1 if _extract_duration_slot(low) else 0)
    )

    if book_score > triage_score and book_score >= 2:
        return "appointment_booking"
    if triage_score > book_score and triage_score >= 2:
        return "symptom_triage"
    return current_frame


def extract_slots(utterance: str, frame_name: str, expecting: str | None = None) -> dict[str, Any]:
    """Extract all mentioned slot values for the active frame (supports short answers via expecting)."""
    low = (utterance or "").lower().strip()
    found: dict[str, Any] = {}

    if frame_name == "appointment_booking":
        for slot_key, mapping in (
            ("specialty", SPECIALTY_MAP),
            ("city", CITY_MAP),
            ("day", DAY_MAP),
            ("visit_type", VISIT_TYPE_MAP),
        ):
            val = _match_from_map(low, mapping)
            if val:
                found[slot_key] = val

        t_slot = _extract_time_slot(utterance)
        if t_slot:
            found["time"] = t_slot
        elif expecting == "time" and low.isdigit() and 1 <= int(low) <= 23:
            hr = int(low) + (12 if 1 <= int(low) <= 7 else 0)
            found["time"] = {"op": "at", "minutes": hr * 60, "hhmm": f"{hr:02d}:00", "label": f"at {hr:02d}:00"}

        if expecting == "city" and "city" not in found and 3 <= len(low) <= 25:
            found["city"] = low

    elif frame_name == "symptom_triage":
        sym = _match_from_map(low, SYMPTOM_MAP)
        if sym:
            found["symptom"] = sym
        elif expecting == "symptom" and 2 <= len(low) <= 40:
            found["symptom"] = utterance.strip()

        dur = _extract_duration_slot(utterance, expecting_duration=(expecting == "duration"))
        if dur:
            found["duration"] = dur

        sev = _match_from_map(low, SEVERITY_MAP)
        if sev:
            found["severity"] = sev

        age = _match_from_map(low, AGE_GROUP_MAP)
        if age and (age != "adult" or expecting == "age_group" or any(w in low for w in ("adult", "بالغ", "شاب", "لنفسي"))):
            found["age_group"] = age

        flags = [f for f, phrases in RED_FLAG_MAP.items() if _match_from_map(low, {f: phrases})]
        if flags:
            found["red_flags"] = ", ".join(flags)
        elif expecting == "red_flags" and any(p in low for p in NO_RED_FLAGS_PHRASES):
            found["red_flags"] = "none"

    return found


def query_db(frame_name: str, slots: dict[str, Any]) -> dict[str, Any]:
    """Query clinic schedules or compute triage urgency once all 5 slots are filled."""
    if frame_name == "appointment_booking":
        spec, city, day, vtype = slots["specialty"], slots["city"], slots["day"], slots["visit_type"]
        t_obj = slots.get("time") or {}

        def _time_ok(row_min: int) -> bool:
            if not t_obj:
                return True
            op, target = t_obj.get("op", "at"), int(t_obj.get("minutes", 0))
            if op == "after":
                return row_min >= target
            if op == "before":
                return row_min <= target
            return abs(row_min - target) <= 60

        exact = [
            r for r in CLINIC_DATABASE
            if r["specialty"] == spec and r["city"] == city and r["day"] == day
            and r["visit_type"] == vtype and _time_ok(r["time_min"])
        ]
        if exact:
            return {"match_level": "exact", "results": exact}

        # Fallback: closest clinics with same specialty in same city or online
        relaxed = [r for r in CLINIC_DATABASE if r["specialty"] == spec and (r["city"] == city or r["visit_type"] == "online")]
        return {"match_level": "relaxed" if relaxed else "none", "results": relaxed[:3]}

    # Symptom triage urgency rules
    sym = str(slots.get("symptom", "")).lower()
    sev = str(slots.get("severity", "")).lower()
    age = str(slots.get("age_group", "")).lower()
    has_red_flags = str(slots.get("red_flags", "none")).lower() not in ("none", "", "no")

    if has_red_flags or (sym in ("chest_pain", "vision_changes", "headache") and sev == "severe"):
        return {
            "urgency": "emergency",
            "emergency_flag": True,
            "recommendation_en": "Urgent Emergency Evaluation Recommended: Please visit the nearest emergency department or call emergency services immediately.",
            "recommendation_ar": "تقييم طوارئ عاجل: يُنصح بالتوجه فورًا لأقرب قسم طوارئ أو الاتصال بالإسعاف نظرًا لوجود أعراض شديدة أو علامات خطورة.",
        }
    if sev == "severe" or age in ("child", "elderly") or sym in ("chest_pain", "dizziness", "vision_changes"):
        return {
            "urgency": "prompt_doctor",
            "emergency_flag": False,
            "recommendation_en": "Prompt Physician Review Recommended: Schedule an evaluation with a specialist or primary care doctor within 24 hours.",
            "recommendation_ar": "يُنصح بمراجعة طبيب مختص قريبًا (خلال 24 ساعة) لتقييم الحالة بدقة، ويمكنك حجز موعد مباشرة هنا.",
        }
    return {
        "urgency": "self_care",
        "emergency_flag": False,
        "recommendation_en": "Routine Self-Care & Monitoring: Rest, stay hydrated, and consult a doctor if symptoms persist or worsen.",
        "recommendation_ar": "رعاية منزلية ومتابعة: يُنصح بالراحة وشرب سوائل دافئة واستشارة الطبيب إذا استمرت الأعراض أو زادت حدتها.",
    }


# --------------------------------------------------------------------------- #
# 5. Stateful Multi-Frame Dialogue Manager (GUS Control Loop)
# --------------------------------------------------------------------------- #
SLOT_LABELS_AR = {
    "specialty": "التخصص", "city": "المدينة", "day": "اليوم", "time": "الوقت", "visit_type": "نوع الكشف",
    "symptom": "العرض", "duration": "المدة", "severity": "الشدة", "age_group": "الفئة العمرية", "red_flags": "علامات الخطورة",
}


def _pretty(val: Any, ar: bool) -> str:
    if isinstance(val, dict) and "label" in val:
        lbl = val["label"]
        return lbl.replace("after ", "بعد ").replace("before ", "قبل ").replace("at ", "الساعة ") if ar else lbl
    s = str(val)
    return (PRETTY_VALUES[s][1] if ar else PRETTY_VALUES[s][0]) if s in PRETTY_VALUES else s


class MedicalGUSAgent:
    """GUS Frame-Based Dialogue Manager: fills 5 slots per frame, asks for the next missing slot, then queries DB."""

    def __init__(self, state: dict[str, Any] | None = None):
        self.state = copy.deepcopy(state) if (state and "frames" in state) else self.empty_state()

    @staticmethod
    def empty_state() -> dict[str, Any]:
        return {
            "active_frame": None,
            "expecting": None,
            "frames": {f: {s: None for s in sc["slot_order"]} for f, sc in FRAME_SCHEMAS.items()},
        }

    def _first_missing_slot(self, frame_name: str) -> str | None:
        slots = self.state["frames"][frame_name]
        return next((s for s in FRAME_SCHEMAS[frame_name]["slot_order"] if slots.get(s) is None), None)

    def _summary(self, frame_name: str, ar: bool) -> str:
        slots = self.state["frames"][frame_name]
        parts = []
        for s in FRAME_SCHEMAS[frame_name]["slot_order"]:
            if slots.get(s) is not None:
                lbl = SLOT_LABELS_AR[s] if ar else s.replace("_", " ").title()
                parts.append(f"**{lbl}**: {_pretty(slots[s], ar)}")
        return " · ".join(parts)

    def _format_completion(self, frame_name: str, db_out: dict[str, Any], ar: bool) -> str:
        summary = self._summary(frame_name, ar)
        if frame_name == "appointment_booking":
            rows, level = db_out["results"], db_out["match_level"]
            if level == "none":
                return (
                    f"### نتائج البحث في جدول العيادات\nلا توجد مواعيد متاحة تطابق ({summary}). جرب يومًا أو مدينة أخرى."
                    if ar else f"### Available Clinic Appointments\nNo clinics matched ({summary}). Try another day or city."
                )
            intro = (
                f"### نتائج البحث في جدول العيادات\n{'تم إيجاد مواعيد مطابقة' if level == 'exact' else 'أقرب البدائل المتاحة'} لطلبك ({summary}):\n"
                if ar else f"### Available Clinic Appointments\n{'Matching appointments' if level == 'exact' else 'Closest available options'} for ({summary}):\n"
            )
            lines = [intro]
            for r in rows:
                lines.append(
                    f"- **{r['doctor']}** ({_pretty(r['specialty'], ar)}) - {r['clinic']} | "
                    f"{_pretty(r['city'], ar)} | {_pretty(r['day'], ar)} **{r['time_str']}** ({_pretty(r['visit_type'], ar)})"
                )
            return "\n".join(lines)

        # symptom_triage result
        if ar:
            return f"### ملخص تقييم الأعراض المبدئي\n{summary}\n\n**التوصية الطبية:** {db_out['recommendation_ar']}"
        return f"### Preliminary Symptom Triage Summary\n{summary}\n\n**Clinical Guidance:** {db_out['recommendation_en']}"

    def step(self, utterance: str) -> dict[str, Any]:
        """Run one turn of the GUS control loop: detect frame -> extract slots -> complete or ask next slot."""
        ar = _is_arabic(utterance)
        low = (utterance or "").lower().strip()

        # 1. Cancel / reset request
        if any(kw == low or (len(low.split()) <= 3 and kw in low) for kw in CANCEL_TRIGGERS):
            self.state = self.empty_state()
            msg = "تم إلغاء الجلسة الحالية. يمكنك بدء حجز أو تقييم جديد في أي وقت." if ar else "Cancelled. You can start a new booking or triage anytime."
            return {"handled": True, "answer": msg, "active_frame": None, "completed_frames": [], "emergency_flag": False, "dialogue_state": self.state}

        # 2. Detect active frame (supports switching between booking and triage)
        frame = detect_frame(utterance, current_frame=self.state.get("active_frame"))
        if frame is None:
            return {"handled": False, "answer": "", "active_frame": None, "completed_frames": [], "emergency_flag": False, "dialogue_state": self.state}

        # 3. Extract slots from user's message and save them into state
        new_slots = extract_slots(utterance, frame, expecting=self.state.get("expecting"))
        self.state["frames"][frame].update(new_slots)

        # 4. If all 5 slots are filled -> query DB & return final result; else ask for the first missing slot
        missing = self._first_missing_slot(frame)
        if missing is None:
            db_out = query_db(frame, self.state["frames"][frame])
            answer = self._format_completion(frame, db_out, ar)
            self.state["frames"][frame] = {s: None for s in FRAME_SCHEMAS[frame]["slot_order"]}
            self.state["active_frame"] = None
            self.state["expecting"] = None
            return {
                "handled": True,
                "answer": answer,
                "active_frame": None,
                "completed_frames": [frame],
                "emergency_flag": bool(db_out.get("emergency_flag", False)),
                "dialogue_state": self.state,
            }

        self.state["active_frame"] = frame
        self.state["expecting"] = missing
        schema = FRAME_SCHEMAS[frame]
        title = schema["title_ar" if ar else "title_en"]
        question = schema["slots"][missing]["q_ar" if ar else "q_en"]
        filled = self._summary(frame, ar)
        answer = f"**{title}** ({filled})\n\n{question}" if filled else f"**{title}**\n\n{question}"

        return {
            "handled": True,
            "answer": answer,
            "active_frame": frame,
            "completed_frames": [],
            "emergency_flag": False,
            "dialogue_state": self.state,
        }
