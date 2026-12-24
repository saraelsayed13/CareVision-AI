"""
NeuroVision AI — Official Medical Knowledge Base Builder
Fetches verbatim, doctor-reviewed public medical documentation from:
  1. NIH MedlinePlus (Health Topics API, Medical Encyclopedia, Lab Tests)
  2. NHS (UK National Health Service — Health A-Z & Medicines)
  3. WHO (World Health Organization — Official Fact Sheets)

Every saved document preserves its exact Source Organization, Official URL, and retrieval timestamp
for full traceability and RAG citation grounding.
"""
from __future__ import annotations

import html
import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path

KB_DIR = Path(__file__).resolve().parent
BASE_DIR = KB_DIR.parent
NEURO_DIR = KB_DIR / "neuro"
GENERAL_DIR = KB_DIR / "general"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) NeuroVisionAI-AcademicRAG/1.0",
    "Accept-Language": "en-US,en;q=0.9",
}


class CleanMedicalHTMLParser(HTMLParser):
    """Extract clean readable headings, paragraphs, and list items from official medical pages."""

    SKIP_TAGS = {"script", "style", "noscript", "nav", "header", "footer", "aside", "form", "svg", "button", "iframe"}
    BLOCK_TAGS = {"h1", "h2", "h3", "h4", "p", "li", "dt", "dd"}

    def __init__(self, prefer_main: bool = True):
        super().__init__()
        self.prefer_main = prefer_main
        self.skip_depth = 0
        self.in_main = not prefer_main
        self.saw_main = False
        self.cur_tag: str | None = None
        self.cur_buf: list[str] = []
        self.blocks: list[tuple[str, str]] = []
        self.page_title: str = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs):
        tag = tag.lower()
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").lower()
        el_id = (attr_map.get("id") or "").lower()

        if tag == "title":
            self._in_title = True
            return

        if tag in ("main", "article") or el_id in ("mplus-content", "ency_summary", "maincontent", "page-content"):
            self.in_main = True
            self.saw_main = True

        if tag in self.SKIP_TAGS or any(
            bad in cls for bad in ("breadcrumb", "cookie", "feedback", "related", "share", "social", "pagination", "nhsuk-u-visually-hidden", "sidebar", "promo")
        ):
            self.skip_depth += 1
            return

        if self.skip_depth == 0 and self.in_main and tag in self.BLOCK_TAGS:
            self._flush()
            self.cur_tag = tag

    def handle_endtag(self, tag: str):
        tag = tag.lower()
        if tag == "title":
            self._in_title = False
            return
        if tag in self.SKIP_TAGS and self.skip_depth > 0:
            self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            # Handle closing divs that were skipped via class heuristic safely
            if tag in ("div", "section", "ul", "ol") and self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if tag in self.BLOCK_TAGS and self.cur_tag == tag:
            self._flush()
        if self.prefer_main and tag == "main":
            self.in_main = False

    def handle_data(self, data: str):
        if self._in_title:
            self.page_title += data
            return
        if self.skip_depth == 0 and self.in_main and self.cur_tag:
            self.cur_buf.append(data)

    def _flush(self):
        if not self.cur_tag or not self.cur_buf:
            self.cur_tag = None
            self.cur_buf = []
            return
        text = re.sub(r"\s+", " ", html.unescape("".join(self.cur_buf))).strip()
        if len(text) >= 15 or self.cur_tag.startswith("h"):
            self.blocks.append((self.cur_tag, text))
        self.cur_tag = None
        self.cur_buf = []

    def to_markdown(self) -> str:
        self._flush()
        out_lines: list[str] = []
        seen = set()
        noise_phrases = (
            "page last reviewed",
            "next review due",
            "was this page helpful",
            "skip to main content",
            "related links",
            "medical encyclopedia",
            "references",
            "review date",
            "browse the encyclopedia",
            "learn how to cite",
        )
        for tag, text in self.blocks:
            low = text.lower()
            if any(p in low for p in noise_phrases):
                continue
            if low in seen:
                continue
            seen.add(low)
            if tag == "h1":
                out_lines.append(f"# {text}")
            elif tag == "h2":
                out_lines.append(f"\n## {text}")
            elif tag in ("h3", "h4"):
                out_lines.append(f"\n### {text}")
            elif tag == "li":
                out_lines.append(f"- {text}")
            else:
                out_lines.append(text)
        return "\n".join(out_lines).strip()


def fetch_url(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def extract_clean_markdown(raw_html: str) -> tuple[str, str]:
    # Strip script/style/nav/header/footer blocks upfront with regex for reliable parsing
    cleaned = re.sub(r"<(script|style|noscript|svg|nav|header|footer|aside|form)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    parser = CleanMedicalHTMLParser(prefer_main=True)
    parser.feed(cleaned)
    md = parser.to_markdown()
    if len(md) < 400:
        parser2 = CleanMedicalHTMLParser(prefer_main=False)
        parser2.feed(cleaned)
        md = parser2.to_markdown()
        title = parser2.page_title.strip()
    else:
        title = parser.page_title.strip()
    title = re.sub(r"\s*[-|:]\s*(NHS|MedlinePlus.*|WHO.*)$", "", title, flags=re.I).strip()
    return title, md


def fetch_medlineplus_api_topic(term: str) -> tuple[str, str, str] | None:
    """Query official NIH MedlinePlus Health Topics XML Web Service."""
    q = urllib.parse.urlencode({"db": "healthTopics", "term": term, "retmax": 1})
    url = f"https://wsearch.nlm.nih.gov/ws/query?{q}"
    xml_text = fetch_url(url)
    root = ET.fromstring(xml_text)
    doc = root.find(".//document")
    if doc is None:
        return None
    topic_url = doc.attrib.get("url", "")
    fields: dict[str, list[str]] = {}
    for content in doc.findall("content"):
        name = content.attrib.get("name", "")
        txt = "".join(content.itertext()).strip()
        fields.setdefault(name, []).append(txt)

    title = re.sub(r"<[^>]+>", "", (fields.get("title") or [term])[0]).strip()
    raw_summary = (fields.get("FullSummary") or [""])[0]
    # Convert HTML inside FullSummary to clean markdown
    _, md_body = extract_clean_markdown(f"<main>{raw_summary}</main>")
    alt_titles = [re.sub(r"<[^>]+>", "", t).strip() for t in fields.get("altTitle", []) if t.strip()]
    if alt_titles:
        md_body = f"Also known as: {', '.join(alt_titles[:8])}\n\n" + md_body
    return title, topic_url, md_body


# =============================================================================
# CURATED OFFICIAL MEDICAL SOURCES (100% NIH MedlinePlus, NHS, WHO)
# =============================================================================
WEB_SOURCES = [
    # --- NEURO KB: Deep Brain Hemorrhage (all 5 RSNA subtypes), Brain Tumors, Imaging & Neurology ---
    ("neuro", "epidural_hematoma_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/001412.htm"),
    ("neuro", "subdural_hematoma_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/000713.htm"),
    ("neuro", "subdural_haematoma_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/subdural-haematoma/"),
    ("neuro", "subarachnoid_hemorrhage_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/000701.htm"),
    ("neuro", "subarachnoid_haemorrhage_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/subarachnoid-haemorrhage/"),
    ("neuro", "chronic_subdural_hematoma_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/000781.htm"),
    ("neuro", "intraventricular_hemorrhage_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/007301.htm"),
    ("neuro", "ninds_stroke_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/stroke"),
    ("neuro", "ninds_brain_tumors_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/brain-and-spinal-cord-tumors"),
    ("neuro", "ninds_tbi_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/traumatic-brain-injury-tbi"),
    ("neuro", "ninds_cerebral_aneurysms_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/cerebral-aneurysms"),
    ("neuro", "ninds_alzheimers_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/alzheimers-disease"),
    ("neuro", "ninds_epilepsy_nih", "NIH NINDS (National Institute of Neurological Disorders & Stroke)", "https://www.ninds.nih.gov/health-information/disorders/epilepsy-and-seizures"),
    ("neuro", "nci_adult_brain_glioma_pdq_nih", "NIH NCI (National Cancer Institute PDQ)", "https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq"),
    ("neuro", "nci_meningioma_nih", "NIH NCI (National Cancer Institute)", "https://www.cancer.gov/rare-brain-spine-tumor/tumors/meningioma"),
    ("neuro", "nci_pituitary_pdq_nih", "NIH NCI (National Cancer Institute PDQ)", "https://www.cancer.gov/types/pituitary/patient/pituitary-treatment-pdq"),
    ("neuro", "radiologyinfo_head_ct_rsna", "RSNA / ACR RadiologyInfo", "https://www.radiologyinfo.org/en/info/headct"),
    ("neuro", "radiologyinfo_head_mri_rsna", "RSNA / ACR RadiologyInfo", "https://www.radiologyinfo.org/en/info/headmr"),
    ("neuro", "radiologyinfo_stroke_rsna", "RSNA / ACR RadiologyInfo", "https://www.radiologyinfo.org/en/info/stroke"),
    ("neuro", "radiologyinfo_brain_tumor_rsna", "RSNA / ACR RadiologyInfo", "https://www.radiologyinfo.org/en/info/braintumor"),
    ("neuro", "brain_aneurysm_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/brain-aneurysm/"),
    ("neuro", "brain_tumours_overview_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/brain-tumours/"),
    ("neuro", "malignant_brain_tumour_symptoms_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/malignant-brain-tumour/symptoms/"),
    ("neuro", "malignant_brain_tumour_treatment_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/malignant-brain-tumour/treatment/"),
    ("neuro", "benign_brain_tumour_meningioma_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/benign-brain-tumour/"),
    ("neuro", "brain_tumor_adults_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/007222.htm"),
    ("neuro", "pituitary_tumor_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/000704.htm"),
    ("neuro", "head_ct_scan_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/003786.htm"),
    ("neuro", "head_mri_scan_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/003791.htm"),
    ("neuro", "ct_scan_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/ct-scan/"),
    ("neuro", "mri_scan_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/mri-scan/"),
    ("neuro", "stroke_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/000726.htm"),
    ("neuro", "stroke_symptoms_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/stroke/symptoms/"),
    ("neuro", "stroke_treatment_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/stroke/treatment/"),
    ("neuro", "alzheimers_disease_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/alzheimers-disease/"),
    ("neuro", "dementia_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/dementia"),
    ("neuro", "epilepsy_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/epilepsy"),
    ("neuro", "epilepsy_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/epilepsy/"),
    ("neuro", "migraine_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/migraine/"),
    ("neuro", "headaches_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/headaches/"),
    ("neuro", "head_injury_concussion_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/head-injury-and-concussion/"),
    ("neuro", "meningitis_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/meningitis"),
    ("neuro", "hydrocephalus_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/hydrocephalus/"),

    # --- GENERAL KB: Diseases, Symptoms, Medications, Lab Tests & Nutrition (WHO / NHS / MedlinePlus) ---
    # Diseases (WHO & NHS)
    ("general", "diabetes_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/diabetes"),
    ("general", "hypertension_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/hypertension"),
    ("general", "asthma_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/asthma"),
    ("general", "copd_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/chronic-obstructive-pulmonary-disease-(copd)"),
    ("general", "cardiovascular_diseases_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/cardiovascular-diseases-(cvds)"),
    ("general", "anaemia_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/anaemia"),
    ("general", "pneumonia_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/pneumonia/"),
    ("general", "hypothyroidism_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/underactive-thyroid-hypothyroidism/"),
    ("general", "hyperthyroidism_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/overactive-thyroid-hyperthyroidism/"),
    ("general", "uti_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/urinary-tract-infections-utis/"),
    ("general", "acid_reflux_gerd_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/heartburn-and-acid-reflux/"),
    ("general", "kidney_stones_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/kidney-stones/"),
    ("general", "heart_attack_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/heart-attack/"),

    # Symptoms & Everyday Complaints (NHS)
    ("general", "chest_pain_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/chest-pain/"),
    ("general", "shortness_of_breath_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/shortness-of-breath/"),
    ("general", "dizziness_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/dizziness/"),
    ("general", "fever_in_adults_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/fever-in-adults/"),
    ("general", "stomach_ache_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/stomach-ache/"),
    ("general", "fatigue_tiredness_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/tiredness-and-fatigue/"),
    ("general", "headaches_general_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/headaches/"),
    ("general", "common_cold_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/common-cold/"),
    ("general", "cough_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/cough/"),
    ("general", "sore_throat_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/sore-throat/"),
    ("general", "diarrhoea_and_vomiting_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/diarrhoea-and-vomiting/"),
    ("general", "constipation_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/constipation/"),
    ("general", "back_pain_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/back-pain/"),
    ("general", "allergies_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/allergies/"),
    ("general", "insomnia_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/insomnia/"),
    ("general", "dehydration_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/dehydration/"),
    ("general", "low_blood_pressure_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/low-blood-pressure-hypotension/"),
    ("general", "high_cholesterol_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/high-cholesterol/"),

    # Medications (NHS & WHO)
    ("general", "antibiotics_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/antibiotics/"),
    ("general", "antimicrobial_resistance_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/antimicrobial-resistance"),
    ("general", "anticoagulants_blood_thinners_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/anticoagulants/"),
    ("general", "nsaids_painkillers_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/nsaids/"),
    ("general", "paracetamol_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/medicines/paracetamol-for-adults/about-paracetamol-for-adults/"),
    ("general", "ibuprofen_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/medicines/ibuprofen-for-adults/about-ibuprofen-for-adults/"),
    ("general", "metformin_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/medicines/metformin/about-metformin/"),
    ("general", "statins_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/statins/"),
    ("general", "antihistamines_nhs", "NHS (UK National Health Service)", "https://www.nhs.uk/conditions/antihistamines/"),

    # Lab Tests (NIH MedlinePlus Official Lab Tests)
    ("general", "lab_cbc_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/complete-blood-count-cbc/"),
    ("general", "lab_hba1c_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/hemoglobin-a1c-hba1c-test/"),
    ("general", "lab_cholesterol_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/cholesterol-levels/"),
    ("general", "lab_liver_function_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/liver-function-tests/"),
    ("general", "lab_creatinine_kidney_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/creatinine-test/"),
    ("general", "lab_tsh_thyroid_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/tsh-thyroid-stimulating-hormone-test/"),
    ("general", "lab_vitamin_d_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/vitamin-d-test/"),
    ("general", "lab_vitamin_b12_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/vitamin-b-test/"),
    ("general", "lab_ferritin_iron_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/ferritin-blood-test/"),
    ("general", "lab_crp_inflammation_medlineplus", "NIH MedlinePlus Lab Tests", "https://medlineplus.gov/lab-tests/c-reactive-protein-crp-test/"),
    ("general", "lab_urinalysis_medlineplus", "NIH MedlinePlus Medical Encyclopedia", "https://medlineplus.gov/ency/article/003579.htm"),

    # Nutrition & Healthy Lifestyle (WHO)
    ("general", "healthy_diet_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/healthy-diet"),
    ("general", "physical_activity_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/physical-activity"),
    ("general", "obesity_who", "WHO (World Health Organization)", "https://www.who.int/news-room/fact-sheets/detail/obesity-and-overweight"),
]

# Additional official NIH MedlinePlus Health Topics via NLM XML API
MEDLINEPLUS_API_TOPICS = [
    ("neuro", "hemorrhagic_stroke_api", "Hemorrhagic Stroke"),
    ("neuro", "ischemic_stroke_api", "Ischemic Stroke"),
    ("neuro", "brain_tumors_api", "Brain Tumors"),
    ("neuro", "pituitary_disorders_api", "Pituitary Disorders"),
    ("neuro", "concussion_api", "Concussion"),
    ("neuro", "aneurysms_api", "Brain Aneurysm"),
    ("general", "blood_glucose_api", "Blood Glucose"),
    ("general", "pain_relievers_api", "Pain Relievers"),
    ("general", "medication_errors_api", "Medication Errors"),
    ("general", "healthy_sleep_api", "Healthy Sleep"),
]


def save_doc(category: str, slug: str, title: str, source_org: str, url: str, body: str) -> dict:
    folder = NEURO_DIR if category == "neuro" else GENERAL_DIR
    out_file = folder / f"{slug}.md"
    retrieved_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    content = (
        f"# {title}\n"
        f"- **Category:** {category}\n"
        f"- **Source:** {source_org}\n"
        f"- **Official URL:** {url}\n"
        f"- **Retrieved UTC:** {retrieved_utc}\n\n"
        f"---\n\n"
        f"{body.strip()}\n"
    )
    out_file.write_text(content, encoding="utf-8")
    return {
        "file": str(out_file.relative_to(KB_DIR)),
        "category": category,
        "title": title,
        "source": source_org,
        "url": url,
        "chars": len(body.strip()),
        "retrieved_utc": retrieved_utc,
    }


def worker_web(item):
    category, slug, org, url = item
    try:
        raw_html = fetch_url(url)
        title, md_body = extract_clean_markdown(raw_html)
        if len(md_body) < 300:
            return None, f"Too short ({len(md_body)} chars): {url}"
        rec = save_doc(category, slug, title or slug.replace("_", " ").title(), org, url, md_body)
        return rec, None
    except Exception as exc:
        return None, f"{url} -> {type(exc).__name__}: {exc}"


def worker_api(item):
    category, slug, term = item
    try:
        res = fetch_medlineplus_api_topic(term)
        if res is None:
            return None, f"No API result for '{term}'"
        title, url, md_body = res
        if len(md_body) < 200:
            return None, f"Too short API summary for '{term}'"
        rec = save_doc(category, slug, title, "NIH MedlinePlus Health Topics API", url, md_body)
        return rec, None
    except Exception as exc:
        return None, f"API '{term}' -> {type(exc).__name__}: {exc}"


def fetch_official_docs():
    NEURO_DIR.mkdir(parents=True, exist_ok=True)
    GENERAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching {len(WEB_SOURCES)} official pages + {len(MEDLINEPLUS_API_TOPICS)} NIH MedlinePlus API topics ...")
    manifest, failures = [], []

    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(worker_web, it) for it in WEB_SOURCES] + [ex.submit(worker_api, it) for it in MEDLINEPLUS_API_TOPICS]
        for fut in as_completed(futures):
            rec, err = fut.result()
            if rec:
                manifest.append(rec)
            elif err:
                failures.append(err)

    manifest.sort(key=lambda r: (r["category"], r["file"]))
    manifest_path = KB_DIR / "sources_manifest.json"
    manifest_path.write_text(json.dumps({
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_documents": len(manifest),
        "neuro_documents": sum(1 for r in manifest if r["category"] == "neuro"),
        "general_documents": sum(1 for r in manifest if r["category"] == "general"),
        "total_characters": sum(r["chars"] for r in manifest),
        "sources": manifest,
    }, indent=2), encoding="utf-8")

    print(f"\n=== Official Medical KB Complete ===")
    print(f"  Succeeded : {len(manifest)} documents "
          f"(Neuro={sum(1 for r in manifest if r['category']=='neuro')}, "
          f"General={sum(1 for r in manifest if r['category']=='general')})")
    print(f"  Total text: {sum(r['chars'] for r in manifest):,} characters")
    print(f"  Manifest  : {manifest_path}")
    if failures:
        print(f"  Skipped/Failed ({len(failures)}):")
        for f in failures:
            print(f"    - {f}")

# ===========================================================================
# Stage 2: NIH MedQuAD Q&A Dataset + System Guide
# ===========================================================================
MEDQUAD_DIR = KB_DIR / "medquad"
MEDQUAD_URL = "https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset/resolve/main/medDataset_processed.csv"
RAW_CSV = MEDQUAD_DIR / "medDataset_processed.csv"

NEURO_KEYWORDS = (
    "brain", "hemorrhage", "haemorrhage", "hematoma", "haematoma",
    "epidural", "subdural", "subarachnoid", "intraparenchymal", "intracerebral", "intraventricular",
    "glioma", "glioblastoma", "meningioma", "pituitary", "astrocytoma", "oligodendroglioma",
    "stroke", "aneurysm", "alzheimer", "dementia", "epilepsy", "seizure",
    "migraine", "headache", "concussion", "traumatic brain", "meningitis",
    "encephalitis", "hydrocephalus", "neurolog", "cerebral", "cranial",
    "intracranial", "parkinson", "multiple sclerosis", "spinal cord",
)
NEURO_PATTERN = re.compile("|".join(re.escape(k) for k in NEURO_KEYWORDS), flags=re.IGNORECASE)


def write_system_guide() -> Path:
    guide_path = NEURO_DIR / "00_neurovision_ai_guide.md"
    content = """# NeuroVision AI — Interpreting AI Scan Results, Confidence Scores, and Grad-CAM
- **Category:** neuro
- **Source:** NeuroVision AI System Documentation (Technical Guide)
- **Official URL:** local://neurovision-ai/system-guide
- **Retrieved UTC:** """ + time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + """

---

## Strict Role Separation (CNN vs. RAG)
- The **CNN image analysis models** (Modality Router, RadImageNet DenseNet121 Brain Hemorrhage CT model, and Brain Tumor MRI model) are the **only** components that analyze brain scan images and produce predictions.
- The **Neuro RAG Assistant** explains the CNN output using trusted medical literature (NIH MedlinePlus, NIH NINDS, NIH NCI, RSNA RadiologyInfo, NHS, WHO). It **never** invents, alters, or overrides a medical diagnosis.

## Understanding Confidence Scores
- The confidence score (0% to 100%) reflects how strongly the uploaded 2D slice matches visual patterns learned during training—not absolute medical certainty.
- A high confidence score still requires confirmation by a qualified radiologist or neurologist reviewing the complete 3D CT/MRI series and clinical history.
- A negative ("Normal" / "No Tumor") prediction on a single 2D slice cannot rule out abnormalities on other slices or conditions outside the model's trained classes.

## Understanding Grad-CAM Heatmaps
- **Grad-CAM (Gradient-weighted Class Activation Mapping)** visualizes which spatial regions of the brain scan contributed most strongly to the CNN's prediction using the final DenseNet121 feature maps (`features.norm5`).
- **Warm colors (red/yellow):** Regions that strongly activated the model's prediction.
- **Cool colors (blue):** Regions with low influence on the prediction.
- Grad-CAM is an explainability aid—not a precise clinical segmentation boundary.

## Clinical CT Multi-Windowing (Head CT Hemorrhage Model)
- Raw Head CT DICOM files store tissue density in physical **Hounsfield Units (HU)**.
- NeuroVision AI maps three clinical neuroradiology windows into RGB channels: **Red = Brain window (WL=40, WW=80)**, **Green = Subdural window (WL=80, WW=200)**, and **Blue = Bone window (WL=600, WW=2800)** to visualize parenchymal blood, thin extra-axial hematomas, and skull fractures simultaneously.

## Important Medical Disclaimer
- NeuroVision AI is an educational and clinical decision-support prototype, **not** a certified medical device and **not** a substitute for professional medical diagnosis or emergency care.
"""
    guide_path.write_text(content.strip() + "\n", encoding="utf-8")
    return guide_path


def fetch_medquad_and_guide():
    MEDQUAD_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_CSV.exists():
        print("Downloading NIH MedQuAD (medDataset_processed.csv) from Hugging Face ...")
        req = urllib.request.Request(MEDQUAD_URL, headers={"User-Agent": "Mozilla/5.0 (NeuroVisionAI/1.0)"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            RAW_CSV.write_bytes(resp.read())
        print(f"Downloaded {RAW_CSV.stat().st_size / (1024**2):.2f} MB -> {RAW_CSV}")

    seen_qa = set()
    neuro_rows, general_rows = [], []

    with RAW_CSV.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qtype = (row.get("qtype") or "general").strip()
            q = re.sub(r"\s+", " ", (row.get("Question") or row.get("question") or "")).strip()
            a = re.sub(r"\s+", " ", (row.get("Answer") or row.get("answer") or "")).strip()
            if len(q) < 10 or len(a) < 40:
                continue
            key = (q.lower(), a[:120].lower())
            if key in seen_qa:
                continue
            seen_qa.add(key)

            rec = {
                "qtype": qtype,
                "question": q,
                "answer": a,
                "source": "NIH MedQuAD (Official NIH Medical Q&A Dataset)",
                "url": "https://github.com/abachaa/MedQuAD",
            }
            general_rows.append(rec)
            if NEURO_PATTERN.search(q):
                neuro_rows.append(rec)

    neuro_jsonl = MEDQUAD_DIR / "medquad_neuro.jsonl"
    general_jsonl = MEDQUAD_DIR / "medquad_general.jsonl"

    with neuro_jsonl.open("w", encoding="utf-8") as fn:
        for r in neuro_rows:
            fn.write(json.dumps(r, ensure_ascii=False) + "\n")
    with general_jsonl.open("w", encoding="utf-8") as fg:
        for r in general_rows:
            fg.write(json.dumps(r, ensure_ascii=False) + "\n")

    guide_path = write_system_guide()

    # Update sources_manifest.json with MedQuAD + System Guide summary
    manifest_path = KB_DIR / "sources_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest["medquad"] = {
        "source": "NIH MedQuAD (keivalya/MedQuad-MedicalQnADataset / abachaa/MedQuAD)",
        "url": "https://huggingface.co/datasets/keivalya/MedQuad-MedicalQnADataset",
        "general_qa_pairs": len(general_rows),
        "neuro_filtered_qa_pairs": len(neuro_rows),
        "files": {
            "general": str(general_jsonl.relative_to(KB_DIR)),
            "neuro": str(neuro_jsonl.relative_to(KB_DIR)),
        },
    }
    manifest["system_guide"] = str(guide_path.relative_to(KB_DIR))
    manifest["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== Final Knowledge Base Ready ===")
    print(f"  Official Web/API Docs : {manifest.get('total_documents', 0)} "
          f"(Neuro={manifest.get('neuro_documents', 0)}, General={manifest.get('general_documents', 0)})")
    print(f"  NIH MedQuAD Q&A Pairs : General={len(general_rows):,} | Neuro-filtered={len(neuro_rows):,}")
    print(f"  System Guide          : {guide_path.name}")
    print(f"  Updated Manifest      : {manifest_path}")

# ===========================================================================
# Stage 3: Build Unified Clean Header-Aware Markdown Knowledge Bases
# ===========================================================================

# Subsections that carry no clinical/educational value for RAG (strip entire subsection)
DROP_SECTION_HEADINGS = (
    "related medlineplus",
    "related topics",
    "related information",
    "related links",
    "references",
    "further reading",
    "see also",
    "more information",
    "where can i find more information",
    "how can i or my loved one help improve care",
    "learn about related topics",
    "clinical trials",
    "ninds publication",
    "patient instructions",
    "support groups",
    "images",
    "videos",
    "alternative names",
    "who response",
    "about this",
    "find out more",
    "help and support",
    "other ways to",
    "resources",
    "research",
    "to learn more",
    "credits",
    "contributors",
    "copyright",
)

# Individual boilerplate lines to drop
DROP_LINE_PATTERNS = (
    r"^updated by:",
    r"^reviewed by:",
    r"^editorial team",
    r"^also reviewed by",
    r"^a\.d\.a\.m\.",
    r"^the ninds publication catalog",
    r"^consider participating in a clinical trial",
    r"^clinical research uses human volunteers",
    r"^for information about participating in clinical research",
    r"^learn about clinical trials",
    r"^you can find more information",
    r"^read more about",
    r"^find out more about",
    r"^see the .* page for",
    r"^for more information,? (visit|see|call)",
    r"^this summary is adapted from",
    r"^to order publications",
    r"^page last reviewed",
    r"^next review due",
    r"^back to top$",
    r"^close$",
    r"^print$",
    r"^share$",
    r"^also known as:$",
)
DROP_LINE_RE = re.compile("|".join(DROP_LINE_PATTERNS), flags=re.I)


def clean_title(title: str) -> str:
    title = re.sub(r"\s*\|.*$", "", title).strip()
    title = re.sub(r"\s*-\s*(NCI|NHS|WHO|MedlinePlus.*)$", "", title, flags=re.I).strip()
    return title


def parse_and_clean_doc(path: Path) -> str | None:
    raw = path.read_text(encoding="utf-8")
    title = path.stem.replace("_", " ").title()
    source, url = "", ""

    header_part, _, body_part = raw.partition("\n---\n")
    if not body_part:
        body_part = raw

    for ln in header_part.splitlines():
        if ln.startswith("# "):
            title = clean_title(ln[2:].strip())
        elif ln.startswith("- **Source:**"):
            source = ln.split("**Source:**", 1)[1].strip()
        elif ln.startswith("- **Official URL:**"):
            url = ln.split("**Official URL:**", 1)[1].strip()

    cleaned_lines: list[str] = []
    skip_section = False
    skip_level = 99

    for ln in body_part.strip().splitlines():
        s = ln.strip()
        if not s:
            if not skip_section and cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        # Detect Markdown heading level inside doc body
        m = re.match(r"^(#{1,6})\s*(.*)$", s)
        if m:
            hashes, htext = m.group(1), m.group(2).strip()
            if not htext:
                continue
            lvl = len(hashes)
            hlow = htext.lower()

            # Skip repeated page title
            if lvl == 1 and hlow == title.lower():
                continue

            # Check if this subheading starts a useless boilerplate section
            if any(bad in hlow for bad in DROP_SECTION_HEADINGS):
                skip_section = True
                skip_level = lvl
                continue

            # Stop skipping once we hit a heading at same or higher level
            if skip_section and lvl <= skip_level:
                skip_section = False
                skip_level = 99

            if not skip_section:
                # Normalize body headings: H1/H2 -> ##, H3+ -> ###
                new_prefix = "##" if lvl <= 2 else "###"
                cleaned_lines.append(f"{new_prefix} {htext}")
            continue

        if skip_section:
            continue

        if DROP_LINE_RE.search(s):
            continue

        cleaned_lines.append(s)

    # Remove trailing empty subheadings (headings with no content after them)
    final_lines: list[str] = []
    for idx, ln in enumerate(cleaned_lines):
        if ln.startswith("##"):
            # Look ahead to next non-empty line
            nxt = next((x for x in cleaned_lines[idx + 1:] if x != ""), None)
            if nxt is None or nxt.startswith("##"):
                continue
        final_lines.append(ln)

    body = re.sub(r"\n{3,}", "\n\n", "\n".join(final_lines)).strip()
    if len(body) < 120:
        return None

    meta = f"Source: {source}" + (f" | {url}" if url and not url.startswith("local://") else "")
    return f"# {title}\n{meta}\n\n{body}"


def clean_question(q: str) -> str:
    q = re.sub(r"\s+\?", "?", q).strip()
    q = re.sub(r"\?{2,}", "?", q)
    return q


def build_clean_md(src_dir: Path, ordered_files: list[str], medquad_jsonl: Path, out_path: Path) -> dict:
    blocks: list[str] = []
    seen_files = set()
    doc_count = 0

    all_files = [f for f in ordered_files if (src_dir / f).exists()]
    all_files += sorted(p.name for p in src_dir.glob("*.md") if p.name not in set(all_files))

    for fname in all_files:
        if fname in seen_files:
            continue
        seen_files.add(fname)
        block = parse_and_clean_doc(src_dir / fname)
        if block:
            blocks.append(block)
            doc_count += 1

    # Append clean NIH MedQuAD Q&A entries as clean `# Question` blocks
    qa_count = 0
    if medquad_jsonl.exists():
        seen_q = set()
        for ln in medquad_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            q = clean_question(rec["question"])
            a = re.sub(r"\s+", " ", rec["answer"]).strip()
            if len(a) < 50 or q.lower() in seen_q:
                continue
            seen_q.add(q.lower())
            blocks.append(f"# {q}\nSource: NIH MedQuAD | https://github.com/abachaa/MedQuAD\n\n{a}")
            qa_count += 1

    full_text = "\n\n".join(blocks).strip() + "\n"
    out_path.write_text(full_text, encoding="utf-8")

    h1 = len(re.findall(r"^# ", full_text, flags=re.M))
    h2 = len(re.findall(r"^## ", full_text, flags=re.M))
    h3 = len(re.findall(r"^### ", full_text, flags=re.M))
    return {
        "file": out_path.name,
        "size_mb": round(out_path.stat().st_size / (1024 ** 2), 2),
        "docs": doc_count,
        "qas": qa_count,
        "h1": h1,
        "h2": h2,
        "h3": h3,
    }


NEURO_ORDER = [
    "epidural_hematoma_medlineplus.md",
    "subdural_hematoma_medlineplus.md",
    "chronic_subdural_hematoma_medlineplus.md",
    "subdural_haematoma_nhs.md",
    "subarachnoid_hemorrhage_medlineplus.md",
    "subarachnoid_haemorrhage_nhs.md",
    "hemorrhagic_stroke_api.md",
    "intraventricular_hemorrhage_medlineplus.md",
    "brain_aneurysm_nhs.md",
    "ninds_cerebral_aneurysms_nih.md",
    "brain_tumours_overview_nhs.md",
    "brain_tumor_adults_medlineplus.md",
    "malignant_brain_tumour_symptoms_nhs.md",
    "malignant_brain_tumour_treatment_nhs.md",
    "nci_adult_brain_glioma_pdq_nih.md",
    "benign_brain_tumour_meningioma_nhs.md",
    "nci_meningioma_nih.md",
    "pituitary_tumor_medlineplus.md",
    "nci_pituitary_pdq_nih.md",
    "head_ct_scan_medlineplus.md",
    "radiologyinfo_head_ct_rsna.md",
    "head_mri_scan_medlineplus.md",
    "radiologyinfo_head_mri_rsna.md",
    "00_neurovision_ai_guide.md",
    "stroke_medlineplus.md",
    "stroke_symptoms_nhs.md",
    "stroke_treatment_nhs.md",
    "alzheimers_disease_nhs.md",
    "ninds_alzheimers_nih.md",
    "dementia_who.md",
    "epilepsy_nhs.md",
    "epilepsy_who.md",
    "headaches_nhs.md",
    "migraine_nhs.md",
    "head_injury_concussion_nhs.md",
    "ninds_tbi_nih.md",
    "meningitis_who.md",
    "hydrocephalus_nhs.md",
]

GENERAL_ORDER = [
    "headaches_general_nhs.md",
    "common_cold_nhs.md",
    "cough_nhs.md",
    "sore_throat_nhs.md",
    "fever_in_adults_nhs.md",
    "chest_pain_nhs.md",
    "shortness_of_breath_nhs.md",
    "dizziness_nhs.md",
    "stomach_ache_nhs.md",
    "diarrhoea_and_vomiting_nhs.md",
    "constipation_nhs.md",
    "back_pain_nhs.md",
    "allergies_nhs.md",
    "fatigue_tiredness_nhs.md",
    "insomnia_nhs.md",
    "dehydration_nhs.md",
    "diabetes_who.md",
    "hypertension_who.md",
    "heart_attack_nhs.md",
    "cardiovascular_diseases_who.md",
    "asthma_who.md",
    "copd_who.md",
    "pneumonia_nhs.md",
    "anaemia_who.md",
    "hypothyroidism_nhs.md",
    "hyperthyroidism_nhs.md",
    "uti_nhs.md",
    "acid_reflux_gerd_nhs.md",
    "kidney_stones_nhs.md",
    "high_cholesterol_nhs.md",
    "low_blood_pressure_nhs.md",
    "antibiotics_nhs.md",
    "anticoagulants_blood_thinners_nhs.md",
    "nsaids_painkillers_nhs.md",
    "paracetamol_nhs.md",
    "ibuprofen_nhs.md",
    "metformin_nhs.md",
    "statins_nhs.md",
    "antihistamines_nhs.md",
    "lab_cbc_medlineplus.md",
    "lab_hba1c_medlineplus.md",
    "lab_cholesterol_medlineplus.md",
    "lab_liver_function_medlineplus.md",
    "lab_creatinine_kidney_medlineplus.md",
    "lab_tsh_thyroid_medlineplus.md",
    "lab_vitamin_d_medlineplus.md",
    "lab_vitamin_b12_medlineplus.md",
    "lab_ferritin_iron_medlineplus.md",
    "lab_crp_inflammation_medlineplus.md",
    "lab_urinalysis_medlineplus.md",
    "healthy_diet_who.md",
    "physical_activity_who.md",
    "obesity_who.md",
]


def build_unified_markdown():
    data_dir = KB_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    n_st = build_clean_md(NEURO_DIR, NEURO_ORDER, MEDQUAD_DIR / "medquad_neuro.jsonl", data_dir / "neuro_knowledge_base.md")
    g_st = build_clean_md(GENERAL_DIR, GENERAL_ORDER, MEDQUAD_DIR / "medquad_general.jsonl", data_dir / "general_knowledge_base.md")
    for label, st in (("NEURO  ", n_st), ("GENERAL", g_st)):
        print(
            f"[{label}] {st['file']:28s} | {st['size_mb']:5.2f} MB | "
            f"Topics(#)={st['h1']:,} | Subheaders(##)={st['h2']:,} | Sub-sub(###)={st['h3']:,}"
        )

def main():
    fetch_official_docs()
    fetch_medquad_and_guide()
    build_unified_markdown()


if __name__ == "__main__":
    main()
