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
    "احجز", "حجز", "موعد", "معاد", "عيادة", "عياده", "عايز دكتور", "عايزة دكتور", "دكتور في",
]

TRIAGE_TRIGGERS = [
    "symptom check", "check my symptoms", "triage", "assess my symptoms", "evaluate my symptoms",
    "تقييم أعراض", "تقييم اعراض", "فحص أعراض", "فحص اعراض", "قيّم أعراضي", "قيم اعراضي", "تقييم لأعراض",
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


def _match_from_map(low: str, mapping: dict[str, list[str]]) -> str | None:
    for canonical, phrases in mapping.items():
        for p in phrases:
            if re.search(r"[\u0600-\u06FF]", p):
                if p in low:
                    return canonical
            else:
                if re.search(rf"\b{re.escape(p)}\b", low):
                    return canonical
    return None


def _extract_time_slot(text: str) -> dict[str, Any] | None:
    """Parse time expressions with operators (after / before / at) into minutes & HH:MM."""
    low = text.lower()
    pattern = re.compile(
        r"(?:(?P<op_en>after|before|at|around|from)|(?P<op_ar>بعد|قبل|الساعة|الساعه))?"
        r"\s*(?:الساعة|الساعه)?\s*"
        r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*"
        r"(?P<suffix>am|pm|a\.m\.|p\.m\.|صباحا|صباحاً|مساء|مساءً|م|ص)?"
    )

    for m in pattern.finditer(low):
        hour_str = m.group("hour")
        if not hour_str:
            continue
        hour = int(hour_str)
        minute = int(m.group("minute") or 0)
        suffix = (m.group("suffix") or "").strip()
        if hour > 23 or minute > 59:
            continue

        pre_ctx = low[max(0, m.start() - 14): m.start() + 14]
        post_ctx = low[m.end(): min(len(low), m.end() + 14)]

        explicit_clock = bool(
            m.group("minute")
            or suffix
            or m.group("op_en")
            or m.group("op_ar")
            or re.search(r"الساعة|الساعه|\bo'clock\b", pre_ctx)
        )
        if not explicit_clock:
            continue

        # Skip durations like "3 days", "2 hours", "3 أيام" unless explicitly marked as clock time
        if not suffix and not m.group("minute") and not re.search(r"الساعة|الساعه", pre_ctx):
            if re.match(r"^\s*(?:day|days|week|weeks|month|months|year|years|hour|hours|min|mins|أيام|ايام|أسبوع|اسبوع|ساعات|ساعة|سنة)\b", post_ctx):
                continue

        # Determine operator from local context around this time match
        local_ctx = low[max(0, m.start() - 16): m.end()]
        op = "at"
        if re.search(r"\b(after|from|starting|later than)\b|بعد", local_ctx):
            op = "after"
        elif re.search(r"\b(before|by|earlier than|until)\b|قبل", local_ctx):
            op = "before"

        if suffix in ("pm", "p.m.", "مساء", "مساءً", "م"):
            if 1 <= hour <= 11:
                hour += 12
        elif suffix in ("am", "a.m.", "صباحا", "صباحاً", "ص"):
            if hour == 12:
                hour = 0
        elif not suffix and 1 <= hour <= 7 and op in ("after", "at"):
            hour += 12

        total_min = hour * 60 + minute
        hhmm = f"{hour:02d}:{minute:02d}"
        return {"op": op, "minutes": total_min, "hhmm": hhmm, "label": f"{op} {hhmm}"}

    return None


def _extract_duration_slot(text: str, expecting_duration: bool = False) -> str | None:
    low = text.lower().strip()
    m_en = re.search(r"\b(\d+|a|an|one|two|three|four|five|six|seven)\s*(hour|hours|hr|hrs|day|days|week|weeks|month|months)\b", low)
    if m_en:
        return m_en.group(0)
    if re.search(r"\b(since morning|since yesterday|today|all day|tonight)\b", low):
        return re.search(r"\b(since morning|since yesterday|today|all day|tonight)\b", low).group(0)

    # Remove clock expressions like "الساعة 6" and weekday phrases like "يوم الجمعة" before scanning durations
    low_clean = re.sub(r"(?:بعد|قبل)?\s*(?:الساعة|الساعه)\s*\d{1,2}(?::\d{2})?", " ", low)
    low_clean = re.sub(r"يوم\s+(?:السبت|الأحد|الاحد|الإثنين|الاثنين|الثلاثاء|التلات|الأربعاء|الاربعاء|الخميس|الجمعة|الجمعه)", " ", low_clean)
    m_ar = re.search(
        r"(?:بقال[هوها]*\s+|منذ\s+|لمدة\s+|من\s+)?(\d+\s*(?:ساعة|ساعات|يوم|أيام|ايام|أسبوع|اسبوع|أسابيع|شهر|شهور)|ساعتين|يومين|أسبوعين|اسبوعين|من امبارح|من الصبح|النهاردة|(?<!ال)(?:بقال[هوها]*\s+|منذ\s+|لمدة\s+)(?:ساعة|يوم|أسبوع|اسبوع))",
        low_clean,
    )
    if m_ar:
        return m_ar.group(1).strip()

    if expecting_duration and 1 <= len(low) <= 40:
        return text.strip()
    return None


# --------------------------------------------------------------------------- #
# 4. Frame Detection & Slot Extraction
# --------------------------------------------------------------------------- #
def detect_frame(utterance: str, current_frame: str | None = None) -> str | None:
    """
    Detect which frame (`appointment_booking` or `symptom_triage`) the utterance belongs to.
    If there is no clear frame clue, stay on `current_frame`.
    """
    low = (utterance or "").lower().strip()
    if not low:
        return current_frame

    book_score = 0
    triage_score = 0

    for kw in BOOKING_TRIGGERS:
        if kw in low:
            book_score += 3
    if _match_from_map(low, SPECIALTY_MAP):
        book_score += 2
    if _match_from_map(low, CITY_MAP):
        book_score += 2
    if _match_from_map(low, DAY_MAP):
        book_score += 1
    if _match_from_map(low, VISIT_TYPE_MAP):
        book_score += 2
    if _extract_time_slot(low):
        book_score += 2

    for kw in TRIAGE_TRIGGERS:
        if kw in low:
            triage_score += 3
    if _match_from_map(low, SYMPTOM_MAP):
        triage_score += 2
    if _match_from_map(low, SEVERITY_MAP):
        triage_score += 2
    if _match_from_map(low, RED_FLAG_MAP):
        triage_score += 2
    if _extract_duration_slot(low):
        triage_score += 1

    if book_score > triage_score and book_score >= 2:
        return "appointment_booking"
    if triage_score > book_score and triage_score >= 2:
        return "symptom_triage"
    return current_frame


def is_explicit_gus_trigger(utterance: str) -> bool:
    """Return True only when a fresh user message clearly requests a task-based GUS flow."""
    low = (utterance or "").lower().strip()
    if any(kw in low for kw in BOOKING_TRIGGERS):
        return True
    if any(kw in low for kw in TRIAGE_TRIGGERS):
        return True
    # Also activate appointment booking if user mentions a specialty + city/day/time
    if _match_from_map(low, SPECIALTY_MAP) and (
        _match_from_map(low, CITY_MAP) or _match_from_map(low, DAY_MAP) or _extract_time_slot(low)
    ):
        return True
    return False


def extract_slots(utterance: str, frame_name: str, expecting: str | None = None) -> dict[str, Any]:
    """
    Extract all slot values mentioned in `utterance` for `frame_name`.
    Uses `expecting` to interpret bare short answers (e.g. "Cairo", "moderate", "no").
    """
    low = (utterance or "").lower().strip()
    found: dict[str, Any] = {}

    if frame_name == "appointment_booking":
        spec = _match_from_map(low, SPECIALTY_MAP)
        if spec:
            found["specialty"] = spec

        city = _match_from_map(low, CITY_MAP)
        if city:
            found["city"] = city

        day = _match_from_map(low, DAY_MAP)
        if day:
            found["day"] = day

        t_slot = _extract_time_slot(utterance)
        if t_slot:
            found["time"] = t_slot
        elif expecting == "time":
            # Bare numeric hour like "6" or "18" when specifically asked for time
            m_bare = re.fullmatch(r"\s*(\d{1,2})\s*", low)
            if m_bare:
                hr = int(m_bare.group(1))
                if 1 <= hr <= 23:
                    if 1 <= hr <= 7:
                        hr += 12
                    found["time"] = {"op": "at", "minutes": hr * 60, "hhmm": f"{hr:02d}:00", "label": f"at {hr:02d}:00"}

        vtype = _match_from_map(low, VISIT_TYPE_MAP)
        if vtype:
            found["visit_type"] = vtype

        # Bare answer fallback when expecting a specific slot
        if expecting and expecting not in found and len(low.split()) <= 3:
            if expecting == "city" and len(low) >= 3:
                found["city"] = low.strip()

    elif frame_name == "symptom_triage":
        sym = _match_from_map(low, SYMPTOM_MAP)
        if sym:
            found["symptom"] = sym

        dur = _extract_duration_slot(utterance, expecting_duration=(expecting == "duration"))
        if dur:
            found["duration"] = dur

        sev = _match_from_map(low, SEVERITY_MAP)
        if sev:
            found["severity"] = sev

        age = _match_from_map(low, AGE_GROUP_MAP)
        if age:
            # Avoid auto-filling "adult" from casual "I have..." unless explicitly stated or expected
            if age != "adult" or expecting == "age_group" or any(w in low for w in ("adult", "بالغ", "شاب", "شابة", "لنفسي")):
                found["age_group"] = age

        flags = [flag for flag, phrases in RED_FLAG_MAP.items() if _match_from_map(low, {flag: phrases})]
        if flags:
            found["red_flags"] = ", ".join(flags)
        elif expecting == "red_flags":
            if any(p == low or p in low.split() or p in low for p in NO_RED_FLAGS_PHRASES):
                found["red_flags"] = "none"

        if expecting == "symptom" and "symptom" not in found and 2 <= len(low) <= 40:
            found["symptom"] = utterance.strip()

    return found


def extract_all_frames(
    utterance: str,
    current_frame: str | None = None,
    expecting: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Extract slot values across all registered frames from a single utterance."""
    extracted: dict[str, dict[str, Any]] = {}
    for fname in FRAME_SCHEMAS:
        exp = expecting if fname == current_frame else None
        slots = extract_slots(utterance, fname, expecting=exp)
        if slots:
            extracted[fname] = slots
    return extracted


def query_db(frame_name: str, slots: dict[str, Any]) -> dict[str, Any]:
    """Execute the task database query once a frame is completely filled."""
    if frame_name == "appointment_booking":
        spec = slots.get("specialty")
        city = slots.get("city")
        day = slots.get("day")
        t_obj = slots.get("time") or {}
        vtype = slots.get("visit_type")

        def _time_matches(row_min: int) -> bool:
            if not t_obj:
                return True
            op = t_obj.get("op", "at")
            target = int(t_obj.get("minutes", 0))
            if op == "after":
                return row_min >= target
            if op == "before":
                return row_min <= target
            return abs(row_min - target) <= 60

        exact = [
            r for r in CLINIC_DATABASE
            if r["specialty"] == spec
            and r["city"] == city
            and r["day"] == day
            and r["visit_type"] == vtype
            and _time_matches(r["time_min"])
        ]
        if exact:
            return {"match_level": "exact", "results": exact}

        # Helpful relaxed alternatives (same specialty + city OR same specialty + online)
        relaxed = [
            r for r in CLINIC_DATABASE
            if r["specialty"] == spec and (r["city"] == city or r["visit_type"] == "online")
        ]
        return {"match_level": "relaxed" if relaxed else "none", "results": relaxed[:3]}

    if frame_name == "symptom_triage":
        sym = str(slots.get("symptom", "")).lower()
        sev = str(slots.get("severity", "")).lower()
        age = str(slots.get("age_group", "")).lower()
        flags = str(slots.get("red_flags", "none")).lower()

        has_red_flags = flags not in ("none", "", "no")
        high_risk_symptom = sym in ("chest_pain", "vision_changes") or (sym == "headache" and sev == "severe")

        if has_red_flags or (high_risk_symptom and sev == "severe"):
            level = "emergency"
            rec_en = "Urgent Emergency Evaluation Recommended: Please visit the nearest emergency department or call emergency services immediately."
            rec_ar = "تقييم طوارئ عاجل: يُنصح بالتوجه فورًا لأقرب قسم طوارئ أو الاتصال بالإسعاف نظرًا لوجود أعراض شديدة أو علامات خطورة."
        elif sev == "severe" or age in ("child", "elderly") or sym in ("chest_pain", "dizziness", "vision_changes"):
            level = "prompt_doctor"
            rec_en = "Prompt Physician Review Recommended: Schedule an evaluation with a specialist or primary care doctor within 24 hours."
            rec_ar = "يُنصح بمراجعة طبيب مختص قريبًا (خلال 24 ساعة) لتقييم الحالة بدقة، ويمكنك حجز موعد مباشرة هنا."
        else:
            level = "self_care"
            rec_en = "Routine Self-Care & Monitoring: Rest, stay hydrated, and consult a pharmacist or physician if symptoms persist or worsen."
            rec_ar = "رعاية منزلية ومتابعة: يُنصح بالراحة وشرب سوائل دافئة واستشارة الصيدلي أو الطبيب إذا استمرت الأعراض أو زادت حدتها."

        return {
            "urgency": level,
            "emergency_flag": level == "emergency",
            "recommendation_en": rec_en,
            "recommendation_ar": rec_ar,
            "summary": dict(slots),
        }

    return {"results": []}


# --------------------------------------------------------------------------- #
# 5. Stateful Multi-Frame Dialogue Manager (GUS Control Loop)
# --------------------------------------------------------------------------- #
def _pretty(val: Any, ar: bool) -> str:
    if isinstance(val, dict) and "label" in val:
        lbl = val["label"]
        if ar:
            return lbl.replace("after ", "بعد ").replace("before ", "قبل ").replace("at ", "الساعة ")
        return lbl
    s = str(val)
    if s in PRETTY_VALUES:
        return PRETTY_VALUES[s][1] if ar else PRETTY_VALUES[s][0]
    return s


class MedicalGUSAgent:
    """Multi-frame GUS dialogue manager preserving separate slot state per frame."""

    def __init__(self, state: dict[str, Any] | None = None):
        if state and isinstance(state, dict) and "frames" in state:
            self.state = copy.deepcopy(state)
        else:
            self.state = self.empty_state()

    @staticmethod
    def empty_state() -> dict[str, Any]:
        return {
            "active_frame": None,
            "expecting": None,
            "frames": {
                fname: {slot: None for slot in schema["slot_order"]}
                for fname, schema in FRAME_SCHEMAS.items()
            },
        }

    def _first_missing_slot(self, frame_name: str) -> str | None:
        slots = self.state["frames"][frame_name]
        for slot in FRAME_SCHEMAS[frame_name]["slot_order"]:
            if slots.get(slot) is None:
                return slot
        return None

    def _format_filled_summary(self, frame_name: str, ar: bool) -> str:
        slot_labels_ar = {
            "specialty": "التخصص",
            "city": "المدينة",
            "day": "اليوم",
            "time": "الوقت",
            "visit_type": "نوع الكشف",
            "symptom": "العرض",
            "duration": "المدة",
            "severity": "الشدة",
            "age_group": "الفئة العمرية",
            "red_flags": "علامات الخطورة",
        }
        slots = self.state["frames"][frame_name]
        parts = []
        for s in FRAME_SCHEMAS[frame_name]["slot_order"]:
            if slots.get(s) is not None:
                lbl = slot_labels_ar.get(s, s) if ar else s.replace("_", " ").title()
                parts.append(f"**{lbl}**: {_pretty(slots[s], ar)}")
        return " · ".join(parts)

    def _format_completion(self, frame_name: str, db_out: dict[str, Any], ar: bool) -> str:
        summary = self._format_filled_summary(frame_name, ar)
        if frame_name == "appointment_booking":
            rows = db_out.get("results", [])
            level = db_out.get("match_level", "none")
            if ar:
                header = "### نتائج البحث في جدول العيادات"
                if level == "exact":
                    lines = [f"{header}\nتم إيجاد مواعيد مطابقة لطلبك ({summary}):\n"]
                elif level == "relaxed":
                    lines = [f"{header}\nلم نجد موعدًا مطابقًا تمامًا لطلبك ({summary})، لكن إليك أقرب البدائل المتاحة:\n"]
                else:
                    return f"{header}\nللأسف لا توجد مواعيد متاحة حاليًا تطابق ({summary}). يمكنك تجربة يوم أو مدينة أخرى."
                for r in rows:
                    lines.append(
                        f"- **{r['doctor']}** ({_pretty(r['specialty'], True)}) - {r['clinic']} | "
                        f"{_pretty(r['city'], True)} | {_pretty(r['day'], True)} الساعة **{r['time_str']}** ({_pretty(r['visit_type'], True)})"
                    )
                return "\n".join(lines)
            else:
                header = "### Available Clinic Appointments"
                if level == "exact":
                    lines = [f"{header}\nMatching appointments found for ({summary}):\n"]
                elif level == "relaxed":
                    lines = [f"{header}\nNo exact slot matched ({summary}), here are the closest available options:\n"]
                else:
                    return f"{header}\nNo clinics matched ({summary}). Try another day, time, or city."
                for r in rows:
                    lines.append(
                        f"- **{r['doctor']}** ({_pretty(r['specialty'], False)}) - {r['clinic']} | "
                        f"{_pretty(r['city'], False)} | {_pretty(r['day'], False)} at **{r['time_str']}** ({_pretty(r['visit_type'], False)})"
                    )
                return "\n".join(lines)

        # symptom_triage completion
        if ar:
            return (
                f"### ملخص تقييم الأعراض المبدئي\n"
                f"{summary}\n\n"
                f"**التوصية الطبية:** {db_out['recommendation_ar']}\n\n"
                f"*(تقييم إرشادي مبدئي فقط ولا يغني عن الكشف الطبي. يمكنك أيضًا كتابة 'احجز دكتور' لحجز موعد مناسب.)*"
            )
        return (
            f"### Preliminary Symptom Triage Summary\n"
            f"{summary}\n\n"
            f"**Clinical Guidance:** {db_out['recommendation_en']}\n\n"
            f"*(Educational intake summary only, not a medical diagnosis. You can also ask to book a doctor appointment here.)*"
        )

    def step(self, utterance: str) -> dict[str, Any]:
        """Process one user turn through the GUS multi-frame dialogue state loop."""
        ar = _is_arabic(utterance)
        low = (utterance or "").lower().strip()

        # Cancel / exit active task cleanly
        if any(kw == low or (len(low.split()) <= 3 and kw in low) for kw in CANCEL_TRIGGERS):
            self.state = self.empty_state()
            msg = (
                "تم إلغاء الجلسة التفاعلية الحالية. يمكنك سؤالي أي سؤال طبي أو بدء طلب جديد في أي وقت."
                if ar
                else "Cancelled the current intake flow. Feel free to ask any medical question or start a new request anytime."
            )
            return {
                "handled": True,
                "answer": msg,
                "active_frame": None,
                "completed_frames": [],
                "emergency_flag": False,
                "dialogue_state": self.state,
            }

        prev_frame = self.state.get("active_frame")
        prev_expecting = self.state.get("expecting")

        # 1. Detect target frame (supports switching between frames!)
        target_frame = detect_frame(utterance, current_frame=prev_frame)
        if target_frame is None:
            return {
                "handled": False,
                "answer": "",
                "active_frame": None,
                "completed_frames": [],
                "emergency_flag": False,
                "dialogue_state": self.state,
            }

        # 2. Extract slots across BOTH frames (handles dual-frame sentences too!)
        all_extracted = extract_all_frames(utterance, current_frame=target_frame, expecting=prev_expecting)

        # If user is in an active frame but asks an unrelated open-ended medical question
        # with no matching slots, gracefully hand off to Hybrid Medical RAG
        if (
            prev_frame is not None
            and not all_extracted
            and not is_explicit_gus_trigger(utterance)
            and (
                "?" in utterance
                or "؟" in utterance
                or re.match(r"^(what|how|why|when|can i|should i|is |are |ما |إيه |ايه |كيف |إزاي |ازاي |لماذا |هل )", low)
            )
        ):
            return {
                "handled": False,
                "answer": "",
                "active_frame": prev_frame,
                "completed_frames": [],
                "emergency_flag": False,
                "dialogue_state": self.state,
            }

        for fname, new_slots in all_extracted.items():
            for k, v in new_slots.items():
                self.state["frames"][fname][k] = v

        # 3. Check if any frame just completed
        completed_outputs: list[str] = []
        completed_frames: list[str] = []
        emergency = False

        # Prioritize checking target_frame first, then any other frame that received slots
        frames_to_check = [target_frame] + [f for f in all_extracted if f != target_frame]
        for fname in frames_to_check:
            if self._first_missing_slot(fname) is None:
                db_out = query_db(fname, self.state["frames"][fname])
                if db_out.get("emergency_flag"):
                    emergency = True
                completed_outputs.append(self._format_completion(fname, db_out, ar))
                completed_frames.append(fname)
                # Reset only the completed frame so other in-progress frames remain intact!
                self.state["frames"][fname] = {s: None for s in FRAME_SCHEMAS[fname]["slot_order"]}

        # 4. Determine next frame/slot to ask for
        next_frame: str | None = None
        if target_frame not in completed_frames:
            next_frame = target_frame
        else:
            # If another frame still has partially filled slots, resume it cleanly!
            for other in FRAME_SCHEMAS:
                if other != target_frame and any(v is not None for v in self.state["frames"][other].values()):
                    next_frame = other
                    break

        if next_frame is None:
            self.state["active_frame"] = None
            self.state["expecting"] = None
            return {
                "handled": True,
                "answer": "\n\n---\n\n".join(completed_outputs),
                "active_frame": None,
                "completed_frames": completed_frames,
                "emergency_flag": emergency,
                "dialogue_state": self.state,
            }

        missing = self._first_missing_slot(next_frame)
        self.state["active_frame"] = next_frame
        self.state["expecting"] = missing

        schema = FRAME_SCHEMAS[next_frame]
        q_text = schema["slots"][missing]["q_ar" if ar else "q_en"]
        filled_str = self._format_filled_summary(next_frame, ar)
        title = schema["title_ar" if ar else "title_en"]

        parts: list[str] = []
        if completed_outputs:
            parts.extend(completed_outputs)
        if filled_str:
            prefix = f"**{title}** ({filled_str})\n\n" if ar else f"**{title}** ({filled_str})\n\n"
        else:
            prefix = f"**{title}**\n\n"
        parts.append(prefix + q_text)

        return {
            "handled": True,
            "answer": "\n\n---\n\n".join(parts),
            "active_frame": next_frame,
            "completed_frames": completed_frames,
            "emergency_flag": emergency,
            "dialogue_state": self.state,
        }
