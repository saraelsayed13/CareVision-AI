/* ============================================================================
   CareVision AI - Flagship Interactive Frontend Controller
   Connects cleanly to CareVision FastAPI Backend (same origin or window.CAREVISION_API_URL).
   Zero internal ML jargon exposed in UI copy.
   ============================================================================ */

const API_BASE = (window.CAREVISION_API_URL || "").replace(/\/$/, "");
const STORAGE_KEY = "carevision_flagship_state_v1";

const I18N = {
  en: {
    nav_home: "Home",
    nav_consult: "Medical Consultation",
    nav_studio: "Brain Scan Studio",
    cta_launch: "Open Studio",
    hero_eyebrow: "Clinical Brain Screening & Bilingual Medical Care",
    hero_title: "Clinical Brain Vision, Explained with Clarity.",
    hero_sub: "Explainable head CT and brain MRI screening paired seamlessly with evidence-based medical guidance in English and Arabic.",
    cta_studio: "Open Brain Scan Studio",
    cta_consult: "Start Medical Consultation",
    pill_auto: "Head CT & Brain MRI Screening",
    pill_visual: "Visual Region Highlights",
    pill_sources: "Verified Medical Sources",
    preview_scan_title: "Brain Scan Studio",
    preview_scan_tag: "Visual Attention",
    preview_region: "Highlighted Region · Interactive View",
    preview_ready: "Ready for Review",
    preview_chat_title: "Medical Assistant",
    preview_chat_tag: "Bilingual · EN / عربي",
    preview_b1: "Clear plain-language summary of highlighted imaging regions.",
    preview_b2: "Guidance strictly grounded in WHO, NHS, NIH, and RSNA references.",
    preview_b3: "Voice & text consultation with instant emergency safety alerts.",
    disclaimer: "Educational screening and clinical support tool only. Not a certified medical device and does not replace evaluation by a qualified physician.",
    step_1: "Scan Type",
    step_2: "Clinical Screening",
    step_3: "Visual Highlight & Care Notes",
    btn_upload: "Upload Scan",
    btn_clear: "Clear",
    no_file: "No scan loaded",
    try_sample: "Try Sample Scan...",
    drop_title: "Drop a brain scan here or click to browse",
    drop_sub: "Supports Head CT DICOM (.dcm) and Brain MRI or CT images (.png, .jpg). Select CT or MRI above before uploading.",
    lbl_original: "Original Scan",
    lbl_highlight: "Attention Map Overlay",
    cm_split: "Split Wipe",
    cm_overlay: "Overlay",
    cm_sbs: "Side by Side",
    cm_original: "Original",
    cm_opacity: "Opacity",
    analyzing: "Analyzing brain scan...",
    lbl_certainty: "Confidence",
    btn_explain: "Explain Scan with Assistant",
    btn_pdf: "Export Clinical PDF",
    btn_book_doctor: "Book a Doctor",
    btn_book_doctor_dock: "Book a Doctor",
    booking_title: "Doctor Appointment & Triage",
    booking_sub: "Guided scheduling across medical specialties & symptom intake (EN / AR)",
    booking_reset: "Reset",
    booking_ph: "e.g., General medicine, cardiology, or neurology doctor in Cairo...",
    booking_empty_h: "Schedule a doctor or check symptoms",
    booking_empty_p: "Choose any specialty (General Medicine, Cardiology, Neurology, Radiology, ENT) in one sentence or step by step.",
    neuro_title: "Neurology Assistant",
    btn_new_chat: "New Chat",
    scan_not_linked: "Upload a scan to link clinical context",
    use_scan: "Use scan",
    neuro_ph: "Ask about this scan or neurology symptoms...",
    btn_new_consult: "New Consultation",
    recent_consults: "Recent Consultations",
    sidebar_note: "Private to your browser. Educational health guidance grounded in WHO, NHS, and NIH.",
    consult_title: "Medical Consultation",
    consult_sub: "English & Arabic · Verified Sources",
    consult_ph: "Ask about symptoms, lab tests, or medications...",
    consult_empty_h: "How can I help you today?",
    consult_empty_p: "Choose a common question below or type/speak in English or Arabic.",
    neuro_empty_h: "Ask about brain health or your scan",
    neuro_empty_p: "Upload a scan on the left for scan-linked explanations, or ask any neurology question.",
    status_urgent: "Urgent Clinical Review",
    status_specialist: "Specialist Review Recommended",
    status_clear_ct: "No Hemorrhage Flagged",
    status_clear_mri: "No Tumor Flagged",
    urgent_ct_msg: "Possible intracranial hemorrhage flagged. Urgent clinical review is recommended. If severe headache, weakness, confusion, or loss of consciousness is present, contact emergency services immediately.",
    urgent_mri_msg: "Possible intracranial lesion flagged on MRI. Prompt evaluation by a qualified radiologist or neurologist is recommended.",
    emergency_chat_msg: "This may be a medical emergency. Please contact emergency services or visit the nearest emergency department immediately.",
    linked_prefix: "Scan Linked · Clinical Guidance Only",
    unlinked_prefix: "Scan not linked to answers",
  },
  ar: {
    nav_home: "الرئيسية",
    nav_consult: "الاستشارات الطبية",
    nav_studio: "استوديو أشعة المخ",
    cta_launch: "افتح الاستوديو",
    hero_eyebrow: "فحص ذكي لأشعة المخ ورعاية طبية موثّقة",
    hero_title: "رؤية طبية واضحة لأشعة المخ، وشرح موثّق.",
    hero_sub: "فحص مبدئي قابل للتفسير لأشعة المخ المقطعية والرنين المغناطيسي مع مساعد طبي ثنائي اللغة يعتمد على المصادر الرسمية.",
    cta_studio: "افتح استوديو أشعة المخ",
    cta_consult: "ابدأ استشارة طبية",
    pill_auto: "فحص الأشعة المقطعية والرنين المغناطيسي",
    pill_visual: "خرائط تركيز بصري واضحة",
    pill_sources: "مصادر طبية رسمية وموثّقة",
    preview_scan_title: "استوديو أشعة المخ",
    preview_scan_tag: "التركيز البصري",
    preview_region: "منطقة التركيز · عرض تفاعلي",
    preview_ready: "جاهز للمراجعة",
    preview_chat_title: "المساعد الطبي",
    preview_chat_tag: "عربي وإنجليزي",
    preview_b1: "ملخص واضح ومبسّط للمناطق المميّزة داخل الأشعة.",
    preview_b2: "إجابات موثّقة حصريًا من منظمة الصحة العالمية و NHS و NIH و RSNA.",
    preview_b3: "استشارات بالكتابة أو الصوت مع تنبيهات فورية للحالات الطارئة.",
    disclaimer: "أداة فحص مبدئي وتوعية طبية فقط، وليست جهازًا طبيًا معتمدًا ولا تغني عن استشارة الطبيب المختص.",
    step_1: "اختيار نوع الأشعة",
    step_2: "الفحص المبدئي",
    step_3: "التركيز البصري والإرشاد الطبي",
    btn_upload: "رفع أشعة",
    btn_clear: "مسح",
    no_file: "لا توجد أشعة محمّلة",
    try_sample: "جرّب عينة أشعة...",
    drop_title: "اسحب صورة الأشعة هنا أو اضغط للاختيار",
    drop_sub: "يدعم ملفات الأشعة المقطعية (.dcm) وصور الرنين والمقطعية (.png, .jpg). اختر CT أو MRI بالأعلى قبل الرفع.",
    lbl_original: "الأشعة الأصلية",
    lbl_highlight: "خريطة التركيز البصري",
    cm_split: "مقارنة سحب",
    cm_overlay: "مدمج",
    cm_sbs: "جنبًا لجنب",
    cm_original: "الأصلية",
    cm_opacity: "الشفافية",
    analyzing: "جاري فحص الأشعة...",
    lbl_certainty: "الثقة",
    btn_explain: "اشرح النتيجة مع المساعد",
    btn_pdf: "تصدير تقرير PDF",
    neuro_title: "مساعد الأعصاب والأشعة",
    btn_new_chat: "محادثة جديدة",
    scan_not_linked: "ارفع أشعة لربطها بسياق المحادثة",
    use_scan: "ربط الأشعة",
    neuro_ph: "اسأل عن نتيجة الأشعة أو أعراض الأعصاب...",
    btn_new_consult: "استشارة جديدة",
    recent_consults: "الاستشارات السابقة",
    sidebar_note: "محفوظة على متصفحك فقط. إرشادات طبية موثّقة من WHO و NHS و NIH.",
    consult_title: "الاستشارات الطبية",
    consult_sub: "عربي وإنجليزي · مصادر رسمية",
    consult_ph: "اكتب سؤالك عن الأعراض أو التحاليل أو الأدوية...",
    consult_empty_h: "إزاي أقدر أساعدك النهارده؟",
    consult_empty_p: "اختار سؤال جاهز أو اكتب/سجّل سؤالك بالعربي أو الإنجليزي.",
    neuro_empty_h: "اسأل عن صحة المخ أو نتيجة الأشعة",
    neuro_empty_p: "ارفع أشعة على اليمين لشرح النتيجة أو اسأل أي سؤال في المخ والأعصاب.",
    status_urgent: "مراجعة طبية عاجلة",
    status_specialist: "يُنصح بمراجعة طبيب مختص",
    status_clear_ct: "لم يُرصد نزيف",
    status_clear_mri: "لم يُرصد ورم",
    urgent_ct_msg: "تم رصد اشتباه بنزيف داخل الجمجمة. يُنصح بمراجعة طبية عاجلة فورًا، خاصة عند وجود صداع شديد مفاجئ أو ضعف أو تلعثم.",
    urgent_mri_msg: "تم رصد اشتباه بكتلة في أشعة الرنين المغناطيسي. يُنصح بمراجعة طبيب أشعة أو مخ وأعصاب مختص.",
    emergency_chat_msg: "قد تكون هذه حالة طبية طارئة. يُرجى التوجه لأقرب قسم طوارئ أو الاتصال بالإسعاف فورًا.",
    linked_prefix: "الأشعة مربوطة · للإرشاد الطبي فقط",
    unlinked_prefix: "الأشعة غير مربوطة بالردود",
    btn_book_doctor: "احجز طبيب",
    btn_book_doctor_dock: "احجز طبيب",
    booking_title: "حجز موعد طبيب وتقييم الأعراض",
    booking_sub: "حجز العيادات في مختلف التخصصات وتقييم الأعراض بالعربي أو الإنجليزي",
    booking_reset: "إعادة ضبط",
    booking_ph: "مثال: دكتور باطنة أو قلب أو مخ وأعصاب في القاهرة...",
    booking_empty_h: "احجز طبيبًا في أي تخصص أو قيّم أعراضك",
    booking_empty_p: "اكتب التخصص والمدينة والوقت في جملة واحدة أو خطوة بخطوة (باطنة، قلب، مخ وأعصاب، أشعة، أنف وأذن).",
  },
};

const CONSULT_STARTERS = {
  en: [
    "I have a fever and a sore throat. When should I see a doctor?",
    "What do high cholesterol results mean, and how can I improve them?",
    "What does a Complete Blood Count (CBC) test measure?",
    "Can I take antibiotics for a viral common cold?",
  ],
  ar: [
    "أنا عندي برد وتكسير في جسمي، أعمل إيه؟",
    "تحليل السكر التراكمي HbA1c بيقيس إيه؟",
    "إيه هي أعراض الأنيميا ونقص الحديد؟",
    "إيه أحسن نظام أكل لمريض السكر؟",
  ],
};

const BOOKING_STARTERS = {
  en: [
    "Book a general medicine doctor in Cairo online on Friday",
    "Book a cardiology doctor in Cairo on Thursday evening",
    "Book a neurology doctor in Menofia on Saturday",
  ],
  ar: [
    "احجزلي دكتور باطنة في القاهرة أونلاين يوم الجمعة",
    "احجز دكتور قلب في القاهرة يوم الخميس بالليل",
    "احجز دكتور مخ وأعصاب في المنوفية يوم السبت",
  ],
};

const NEURO_STARTERS = {
  en: [
    "What are the early warning signs of a stroke?",
    "How does a head CT scan differ from a brain MRI?",
    "What is the difference between migraine and tension headaches?",
  ],
  ar: [
    "إيه هي العلامات المبكرة للسكتة الدماغية؟",
    "إيه الفرق بين الأشعة المقطعية والرنين المغناطيسي للمخ؟",
    "ما الفرق بين الصداع النصفي والصداع التوتري؟",
  ],
};

// ---------------------------------------------------------------------------
// App State
// ---------------------------------------------------------------------------
const state = {
  lang: "en",
  theme: "light",
  view: "landing",
  modality: "CT",
  samples: [],
  scan: null, // { name, res, origImg, heatImg }
  cinemaMode: "split", // split | overlay | sbs | original
  opacity: 0.65,
  wipeRatio: 0.52,
  zoom: 1,
  linkScan: true,
  neuroMessages: [],
  consultChats: [],
  activeConsultId: null,
  busyChat: { neuro: false, general: false, booking: false },
  bookingMessages: [],
  bookingState: null,
};

function loadLocalState() {
  try {
    const raw = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
    if (raw.lang === "ar" || raw.lang === "en") state.lang = raw.lang;
    if (raw.theme === "dark" || raw.theme === "light") state.theme = raw.theme;
    if (Array.isArray(raw.consultChats)) state.consultChats = raw.consultChats;
    if (raw.activeConsultId) state.activeConsultId = raw.activeConsultId;
  } catch {
    // ignore storage errors
  }
}

function saveLocalState() {
  try {
    localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        lang: state.lang,
        theme: state.theme,
        consultChats: state.consultChats.slice(0, 20),
        activeConsultId: state.activeConsultId,
      })
    );
  } catch {
    // ignore storage errors
  }
}

const $ = (id) => document.getElementById(id);
const t = (key) => (I18N[state.lang] && I18N[state.lang][key]) || I18N.en[key] || key;
const hasArabic = (s) => /[\u0600-\u06FF]/.test(s || "");

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdown(md) {
  // Strip inline bracket reference numbers like [1], [1, 2], [1، 2] for clean clinical prose
  const cleaned = String(md || "")
    .replace(/\s*\[\s*\d+(?:\s*[,،–\-]\s*\d+)*\s*\]/g, "")
    .replace(/ +([.,;:!?،؛])/g, "$1");
  const safe = escapeHtml(cleaned);
  const lines = safe.split(/\r?\n/);
  let html = "";
  let inList = null;

  const closeList = () => {
    if (inList) {
      html += `</${inList}>`;
      inList = null;
    }
  };
  const inline = (s) =>
    s
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>");

  for (const raw of lines) {
    const line = raw.trim();
    if (!line) {
      closeList();
      continue;
    }
    if (line.startsWith("### ")) {
      closeList();
      html += `<h4>${inline(line.slice(4))}</h4>`;
    } else if (line.startsWith("## ")) {
      closeList();
      html += `<h3>${inline(line.slice(3))}</h3>`;
    } else if (/^[-*•]\s+/.test(line)) {
      if (inList !== "ul") {
        closeList();
        html += "<ul>";
        inList = "ul";
      }
      html += `<li>${inline(line.replace(/^[-*•]\s+/, ""))}</li>`;
    } else if (/^\d+\.\s+/.test(line)) {
      if (inList !== "ol") {
        closeList();
        html += "<ol>";
        inList = "ol";
      }
      html += `<li>${inline(line.replace(/^\d+\.\s+/, ""))}</li>`;
    } else {
      closeList();
      html += `<p>${inline(line)}</p>`;
    }
  }
  closeList();
  return html;
}

// ---------------------------------------------------------------------------
// Theme, Language & View Navigation
// ---------------------------------------------------------------------------
function applyTheme() {
  document.documentElement.setAttribute("data-theme", state.theme);
  const icon = $("themeIcon");
  if (state.theme === "dark") {
    icon.innerHTML =
      '<circle cx="12" cy="12" r="5"/><line x1="12" y1="1" x2="12" y2="3"/><line x1="12" y1="21" x2="12" y2="23"/><line x1="4.22" y1="4.22" x2="5.64" y2="5.64"/><line x1="18.36" y1="18.36" x2="19.78" y2="19.78"/><line x1="1" y1="12" x2="3" y2="12"/><line x1="21" y1="12" x2="23" y2="12"/>';
  } else {
    icon.innerHTML = '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>';
  }
}

function applyLanguage() {
  document.documentElement.lang = state.lang;
  document.documentElement.dir = state.lang === "ar" ? "rtl" : "ltr";
  $("langLabel").textContent = state.lang === "ar" ? "EN / عربي" : "عربي / EN";

  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const k = el.getAttribute("data-i18n");
    if (k) el.textContent = t(k);
  });
  document.querySelectorAll("[data-i18n-placeholder]").forEach((el) => {
    const k = el.getAttribute("data-i18n-placeholder");
    if (k) el.setAttribute("placeholder", t(k));
  });

  renderSampleControls();
  if (state.scan) renderScanDiagnostics();
  renderNeuroChat();
  renderConsultSidebar();
  renderConsultChat();
  renderBookingSlots();
  renderBookingMessages();
}

function setView(view) {
  state.view = view;
  ["landing", "studio", "consult"].forEach((v) => {
    $(`view-${v}`).classList.toggle("hidden", v !== view);
  });
  const activeView = $(`view-${view}`);
  activeView.classList.remove("landing-enter");
  void activeView.offsetWidth;
  activeView.classList.add("landing-enter");
  document.querySelectorAll(".nav-pill").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === view);
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}

// ---------------------------------------------------------------------------
// Resilient API Fetch (handles cold-start 503 wake-up transparently)
// ---------------------------------------------------------------------------
async function apiFetchWithWakeup(url, makeInit, onWaking) {
  const maxAttempts = 20; // ~120s total window for free-tier container cold start
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    try {
      const r = await fetch(url, makeInit ? makeInit() : undefined);
      const ct = (r.headers.get("content-type") || "").toLowerCase();
      if (r.status === 503 || (r.status >= 502 && r.status <= 504) || (!r.ok && ct.includes("text/html"))) {
        if (onWaking) onWaking(attempt);
        await new Promise((res) => setTimeout(res, 6000));
        continue;
      }
      return r;
    } catch (err) {
      // SnapDeploy's 503 wake page lacks CORS headers, surfacing as TypeError in browser
      if (attempt < maxAttempts - 1) {
        if (onWaking) onWaking(attempt);
        await new Promise((res) => setTimeout(res, 6000));
        continue;
      }
      throw err;
    }
  }
  throw new Error("Clinical server took too long to wake up. Please try again.");
}

// ---------------------------------------------------------------------------
// Sample Scans Loader
// ---------------------------------------------------------------------------
async function fetchSamples() {
  try {
    const r = await fetch(`${API_BASE}/api/v1/samples`);
    if (r.ok) {
      state.samples = await r.json();
      renderSampleControls();
    }
  } catch {
    // offline or backend still waking up (warmUpBackend will re-trigger fetchSamples)
  }
}

function renderSampleControls() {
  const sel = $("sampleSelect");
  const chips = $("quickSampleChips");
  sel.innerHTML = `<option value="">${escapeHtml(t("try_sample"))}</option>`;
  chips.innerHTML = "";

  state.samples.forEach((s, idx) => {
    const lbl = state.lang === "ar" ? s.label_ar : s.label_en;
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = lbl;
    sel.appendChild(opt);

    if (idx < 4) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sample-chip";
      btn.textContent = lbl;
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        runSampleScan(s.id, lbl);
      });
      chips.appendChild(btn);
    }
  });
}

// ---------------------------------------------------------------------------
// Brain Scan Analysis & Interactive Cinema Renderer
// ---------------------------------------------------------------------------
function loadImageFromB64(b64) {
  return new Promise((resolve) => {
    if (!b64) return resolve(null);
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => resolve(null);
    img.src = `data:image/png;base64,${b64}`;
  });
}

function setCinemaLoading(loading, customText = null) {
  const el = $("cinemaLoading");
  el.classList.toggle("hidden", !loading);
  const txt = el.querySelector("[data-i18n='analyzing']");
  if (txt) {
    txt.textContent = customText || t("analyzing");
  }
}

async function analyzeFile(file) {
  if (!file) return;
  $("scanErrorBanner").classList.add("hidden");
  setCinemaLoading(true);
  try {
    const makeInit = () => {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("modality", state.modality);
      fd.append("include_images", "true");
      return { method: "POST", body: fd };
    };
    const r = await apiFetchWithWakeup(`${API_BASE}/api/v1/scan/analyze`, makeInit, () => {
      setCinemaLoading(
        true,
        state.lang === "ar"
          ? "جاري تشغيل محرك التحليل (أول زيارة تستغرق ~45 ثانية)..."
          : "Waking clinical analysis engine (~45s on first visit)..."
      );
    });
    const data = await r.json();
    if (!r.ok || !data.ready) {
      throw new Error(data.detail || data.message || "Could not analyze this scan.");
    }
    await applyScanResult(file.name, data);
  } catch (err) {
    showScanError(err.message || "Unable to analyze this file.");
  } finally {
    setCinemaLoading(false);
  }
}

async function runSampleScan(sampleId, displayName) {
  if (!sampleId) return;
  const sampleItem = state.samples.find((s) => s.id === sampleId);
  if (sampleItem && sampleItem.modality) {
    state.modality = sampleItem.modality;
    document.querySelectorAll("#modalityGroup .seg-btn").forEach((x) => {
      x.classList.toggle("active", x.dataset.mod === state.modality);
    });
  }
  $("scanErrorBanner").classList.add("hidden");
  setCinemaLoading(true);
  try {
    const makeInit = () => {
      const fd = new FormData();
      fd.append("modality", state.modality);
      return { method: "POST", body: fd };
    };
    const r = await apiFetchWithWakeup(
      `${API_BASE}/api/v1/samples/${encodeURIComponent(sampleId)}/analyze`,
      makeInit,
      () => {
        setCinemaLoading(
          true,
          state.lang === "ar"
            ? "جاري تشغيل محرك التحليل (أول زيارة تستغرق ~45 ثانية)..."
            : "Waking clinical analysis engine (~45s on first visit)..."
        );
      }
    );
    const data = await r.json();
    if (!r.ok || !data.ready) {
      throw new Error(data.detail || data.message || "Could not analyze sample scan.");
    }
    await applyScanResult(displayName || sampleId, data);
  } catch (err) {
    showScanError(err.message || "Unable to load sample scan.");
  } finally {
    setCinemaLoading(false);
    $("sampleSelect").value = "";
  }
}

function showScanError(msg) {
  const b = $("scanErrorBanner");
  b.textContent = msg;
  b.classList.remove("hidden");
}

async function applyScanResult(name, res) {
  const [origImg, heatImg] = await Promise.all([
    loadImageFromB64(res.display_image_b64),
    loadImageFromB64(res.heatmap_b64),
  ]);
  state.scan = { name, res, origImg, heatImg };
  state.linkScan = true;
  state.zoom = 1;
  $("zoomBtn").textContent = "1x";
  $("scanLinkCheckbox").checked = true;

  $("dropzone").classList.add("hidden");
  $("cinemaStage").classList.remove("hidden");
  $("clearScanBtn").classList.remove("hidden");
  $("activeFileName").textContent = name;

  renderCinemaCanvases();
  renderScanDiagnostics();
  renderNeuroChat();
}

function clearActiveScan() {
  state.scan = null;
  $("dropzone").classList.remove("hidden");
  $("cinemaStage").classList.add("hidden");
  $("diagSection").classList.add("hidden");
  $("scanUrgentBanner").classList.add("hidden");
  $("scanErrorBanner").classList.add("hidden");
  $("clearScanBtn").classList.add("hidden");
  $("activeFileName").textContent = t("no_file");
  $("scanFileInput").value = "";
  updatePipelineBar();
  renderNeuroChat();
}

function drawBlended(canvas, origImg, heatImg, alpha) {
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, w, h);
  if (origImg) {
    ctx.globalAlpha = 1.0;
    ctx.drawImage(origImg, 0, 0, w, h);
  }
  if (heatImg && alpha > 0) {
    ctx.globalAlpha = alpha;
    ctx.drawImage(heatImg, 0, 0, w, h);
    ctx.globalAlpha = 1.0;
  }
}

function renderCinemaCanvases() {
  if (!state.scan) return;
  const { origImg, heatImg } = state.scan;
  const mode = state.cinemaMode;

  const wipeBox = $("wipeContainer");
  const sbsBox = $("sbsContainer");
  const divider = $("wipeDivider");
  const overlayCanvas = $("overlayCanvas");

  wipeBox.style.transform = `scale(${state.zoom})`;

  if (mode === "sbs") {
    wipeBox.classList.add("hidden");
    sbsBox.classList.remove("hidden");
    drawBlended($("sbsOrigCanvas"), origImg, null, 0);
    drawBlended($("sbsOverCanvas"), origImg, heatImg, state.opacity);
    return;
  }

  sbsBox.classList.add("hidden");
  wipeBox.classList.remove("hidden");

  drawBlended($("baseCanvas"), origImg, null, 0);
  drawBlended(overlayCanvas, origImg, heatImg, mode === "original" ? 0 : state.opacity);

  if (mode === "split") {
    const pct = Math.round(state.wipeRatio * 100);
    overlayCanvas.style.clipPath = `inset(0 0 0 ${pct}%)`;
    divider.style.left = `${pct}%`;
    divider.classList.remove("hidden");
  } else if (mode === "overlay") {
    overlayCanvas.style.clipPath = "inset(0 0 0 0)";
    divider.classList.add("hidden");
  } else {
    overlayCanvas.style.clipPath = "inset(0 0 0 100%)";
    divider.classList.add("hidden");
  }
}

function updatePipelineBar() {
  const s1 = $("stepModality");
  const s2 = $("stepScreening");
  const s3 = $("stepExplain");
  [s1, s2, s3].forEach((el) => el.classList.remove("done", "alert"));

  if (!state.scan) {
    s1.innerHTML = `1. <span>${escapeHtml(t("step_1"))}</span>`;
    s2.innerHTML = `2. <span>${escapeHtml(t("step_2"))}</span>`;
    s3.innerHTML = `3. <span>${escapeHtml(t("step_3"))}</span>`;
    return;
  }

  const res = state.scan.res;
  const cnn = res.cnn_result || {};
  const modLabel = res.modality === "CT" ? (state.lang === "ar" ? "أشعة مقطعية" : "Head CT") : (state.lang === "ar" ? "رنين مغناطيسي" : "Brain MRI");
  const flagged = Boolean(cnn.hemorrhage_detected) || (res.modality === "MRI" && !String(cnn.condition || "").toLowerCase().includes("no tumor"));

  s1.classList.add("done");
  s1.textContent = `1. ${modLabel}`;

  s2.classList.add(flagged ? "alert" : "done");
  s2.textContent = `2. ${cnn.condition || t("step_2")}`;

  s3.classList.add("done");
  s3.textContent = `3. ${t("step_3")}`;
}

function renderScanDiagnostics() {
  updatePipelineBar();
  if (!state.scan) return;

  const res = state.scan.res;
  const cnn = res.cnn_result || {};
  const modality = res.modality || "CT";
  const cond = cnn.condition || "Completed";
  const hem = Boolean(cnn.hemorrhage_detected);
  const tumorPos = modality === "MRI" && !cond.toLowerCase().includes("no tumor");
  const flagged = hem || tumorPos;
  const confPct = Math.round(Number(cnn.confidence || 0) * 1000) / 10;

  $("hudLeft").textContent = `${modality === "CT" ? "HEAD CT" : "BRAIN MRI"} · INTERACTIVE VISUAL HIGHLIGHT`;
  $("diagSection").classList.remove("hidden");

  // Radial Confidence Gauge
  const circ = 207.35;
  const ring = $("confRing");
  ring.style.strokeDashoffset = String(circ * (1 - Math.min(Math.max(confPct / 100, 0), 1)));
  ring.classList.toggle("alert", flagged);
  $("confPctText").textContent = `${confPct.toFixed(1)}%`;

  $("primaryFindingText").textContent = cond;
  const pill = $("statusPill");
  pill.className = `status-pill ${flagged ? "alert" : "ok"}`;
  if (hem) pill.textContent = t("status_urgent");
  else if (tumorPos) pill.textContent = t("status_specialist");
  else pill.textContent = modality === "MRI" ? t("status_clear_mri") : t("status_clear_ct");

  $("modalityMetaText").textContent =
    modality === "CT"
      ? (state.lang === "ar" ? "أشعة مقطعية على المخ" : "Head CT Screening")
      : (state.lang === "ar" ? "رنين مغناطيسي على المخ" : "Brain MRI Screening");

  // Urgent Banner
  const urg = $("scanUrgentBanner");
  if (hem || tumorPos) {
    urg.textContent = hem ? t("urgent_ct_msg") : t("urgent_mri_msg");
    urg.classList.remove("hidden");
  } else {
    urg.classList.add("hidden");
  }

  // Likelihood Bars
  const probs = cnn.all_probabilities || {};
  const thresholds = res.thresholds || {};
  const sorted = Object.entries(probs).sort((a, b) => Number(b[1]) - Number(a[1]));
  const probList = $("probList");
  probList.innerHTML = "";
  sorted.forEach(([k, v], idx) => {
    const pct = Math.min(Math.max(Number(v) * 100, 0), 100);
    const thr = thresholds[k] ?? thresholds[String(k).toLowerCase()];
    const tickHtml = typeof thr === "number" ? `<span class="prob-tick" style="left:${Math.min(thr * 100, 100).toFixed(1)}%"></span>` : "";
    const row = document.createElement("div");
    row.className = "prob-row";
    const pretty = String(k).replace(/_/g, " ");
    const cap = pretty.charAt(0).toUpperCase() + pretty.slice(1);
    row.innerHTML = `
      <span class="prob-name" title="${escapeHtml(cap)}">${escapeHtml(cap)}</span>
      <div class="prob-track">
        <div class="prob-fill ${idx === 0 && flagged ? "alert" : ""}" style="width:${Math.max(pct, 1).toFixed(1)}%"></div>
        ${tickHtml}
      </div>
      <span class="prob-pct">${pct.toFixed(1)}%</span>
    `;
    probList.appendChild(row);
  });

  // Scan Link Bar in Neurology Assistant
  const linkBar = $("scanLinkBar");
  const toggleWrap = $("scanLinkToggleWrap");
  toggleWrap.classList.remove("hidden");
  linkBar.classList.toggle("off", !state.linkScan);
  $("scanLinkLabel").textContent = state.linkScan
    ? `${t("linked_prefix")} · ${modality}: ${cond}`
    : t("unlinked_prefix");
}

function exportClinicalPdf() {
  if (!state.scan) return;
  const { name, res, origImg, heatImg } = state.scan;
  const cnn = res.cnn_result || {};
  const tmpCanvas = document.createElement("canvas");
  tmpCanvas.width = 320;
  tmpCanvas.height = 320;
  drawBlended(tmpCanvas, origImg, heatImg, state.opacity);
  const blendedUrl = tmpCanvas.toDataURL("image/png");
  const origUrl = `data:image/png;base64,${res.display_image_b64}`;

  const probRows = Object.entries(cnn.all_probabilities || {})
    .sort((a, b) => Number(b[1]) - Number(a[1]))
    .map(([k, v]) => `<tr><td style="text-transform:capitalize">${escapeHtml(k)}</td><td>${(Number(v) * 100).toFixed(1)}%</td></tr>`)
    .join("");

  const win = window.open("", "_blank", "width=840,height=960");
  if (!win) return;
  win.document.write(`<!DOCTYPE html><html><head><meta charset="UTF-8"><title>CareVision AI — Clinical Screening Report</title>
  <style>
    body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;color:#111;padding:32px;max-width:760px;margin:0 auto}
    .hdr{display:flex;justify-content:space-between;align-items:center;border-bottom:2px solid #0e625b;padding-bottom:12px;margin-bottom:20px}
    .hdr h1{margin:0;color:#0e625b;font-size:20px}
    .meta{display:grid;grid-template-columns:1fr 1fr;gap:8px;background:#f4f8f7;padding:12px 16px;border-radius:10px;font-size:13px;margin-bottom:18px}
    .imgs{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:20px}
    .imgs figure{margin:0;text-align:center}
    .imgs img{width:100%;max-width:300px;border-radius:10px;border:1px solid #ddd;background:#000}
    .imgs figcaption{font-size:12px;color:#555;margin-top:6px}
    table{width:100%;border-collapse:collapse;font-size:13px;margin-bottom:20px}
    th,td{border:1px solid #d5dfdc;padding:8px 10px;text-align:left}
    th{background:#0e625b;color:#fff}
    .note{font-size:12px;color:#444;background:#fff8f1;border-left:4px solid #c2410c;padding:10px 14px;border-radius:6px}
  </style></head><body>
    <div class="hdr"><h1>CareVision AI — Clinical Screening Report</h1><span style="font-size:12px;color:#555">${new Date().toLocaleString()}</span></div>
    <div class="meta">
      <div><strong>Scan File:</strong> ${escapeHtml(name)}</div>
      <div><strong>Modality:</strong> ${escapeHtml(res.modality)}</div>
      <div><strong>Primary Finding:</strong> ${escapeHtml(cnn.condition || "—")}</div>
      <div><strong>Confidence:</strong> ${(Number(cnn.confidence || 0) * 100).toFixed(1)}%</div>
    </div>
    <div class="imgs">
      <figure><img src="${origUrl}"/><figcaption>Original Brain Scan</figcaption></figure>
      <figure><img src="${blendedUrl}"/><figcaption>Attention Map Highlight (${Math.round(state.opacity * 100)}% Opacity)</figcaption></figure>
    </div>
    <table><thead><tr><th>Category</th><th>Likelihood</th></tr></thead><tbody>${probRows}</tbody></table>
    <div class="note"><strong>Clinical Notice:</strong> This automated screening report is provided for clinical decision support and educational reference only. It is not a confirmed medical diagnosis and must be reviewed by a qualified radiologist or physician.</div>
  </body></html>`);
  win.document.close();
  setTimeout(() => win.print(), 350);
}

// ---------------------------------------------------------------------------
// Chat Rendering & Messaging (Neurology + General Medical Consultation)
// ---------------------------------------------------------------------------
function renderMessageList(container, messages, mode, starters) {
  container.innerHTML = "";
  if (!messages.length) {
    const empty = document.createElement("div");
    empty.className = "chat-empty";
    const h = mode === "neuro" ? t("neuro_empty_h") : t("consult_empty_h");
    const p = mode === "neuro" ? t("neuro_empty_p") : t("consult_empty_p");
    empty.innerHTML = `<h4>${escapeHtml(h)}</h4><p>${escapeHtml(p)}</p>`;
    const grid = document.createElement("div");
    grid.className = mode === "general" ? "consult-starters-grid" : "starter-chips";
    starters.forEach((prompt) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "starter-chip";
      b.dir = hasArabic(prompt) ? "rtl" : "ltr";
      b.textContent = prompt;
      b.addEventListener("click", () => sendChat(mode, prompt));
      grid.appendChild(b);
    });
    empty.appendChild(grid);
    container.appendChild(empty);
    return;
  }

  messages.forEach((m) => {
    const wrap = document.createElement("div");
    wrap.className = `msg ${m.role}`;
    const dir = hasArabic(m.content) ? "rtl" : "ltr";

    if (m.role === "assistant" && m.emergency) {
      const em = document.createElement("div");
      em.className = "urgent-banner";
      em.dir = dir;
      em.textContent = t("emergency_chat_msg");
      wrap.appendChild(em);
    }

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.dir = dir;
    if (m.pending) {
      bubble.innerHTML = '<div class="thinking-dots"><i></i><i></i><i></i></div>';
    } else if (m.role === "user") {
      bubble.textContent = m.content;
    } else {
      bubble.innerHTML = renderMarkdown(m.content);
    }
    wrap.appendChild(bubble);

    if (m.role === "assistant" && Array.isArray(m.citations) && m.citations.length) {
      const crow = document.createElement("div");
      crow.className = "citation-row";
      const seenSources = new Set();
      m.citations.forEach((c) => {
        const label = String(c.source || c.title || "Verified Source").trim();
        const key = label.toLowerCase();
        if (!label || seenSources.has(key)) return;
        seenSources.add(key);
        const tag = c.url && c.url.startsWith("http") ? document.createElement("a") : document.createElement("span");
        tag.className = "cite-pill";
        if (tag.tagName === "A") {
          tag.href = c.url;
          tag.target = "_blank";
          tag.rel = "noopener noreferrer";
        }
        tag.textContent = label;
        crow.appendChild(tag);
      });
      if (crow.childNodes.length) {
        wrap.appendChild(crow);
      }
    }

    container.appendChild(wrap);
  });

  container.scrollTop = container.scrollHeight;
}

function getActiveConsultChat(createIfMissing = false) {
  let chat = state.consultChats.find((c) => c.id === state.activeConsultId);
  if (!chat && createIfMissing) {
    chat = { id: `c_${Date.now()}`, title: t("btn_new_consult"), messages: [] };
    state.consultChats.unshift(chat);
    state.activeConsultId = chat.id;
    saveLocalState();
  }
  return chat || null;
}

function renderConsultSidebar() {
  const list = $("consultHistoryList");
  list.innerHTML = "";
  if (!state.consultChats.length) {
    list.innerHTML = `<div style="font-size:0.79rem;color:var(--ink-3);padding:6px 4px;">${
      state.lang === "ar" ? "ستظهر محادثاتك المحفوظة هنا." : "Your saved consultations will appear here."
    }</div>`;
    return;
  }
  state.consultChats.forEach((c) => {
    const item = document.createElement("div");
    item.className = `history-item ${c.id === state.activeConsultId ? "active" : ""}`;
    item.innerHTML = `<span class="history-title">${escapeHtml(c.title)}</span><button class="history-del" title="Delete">&times;</button>`;
    item.addEventListener("click", () => {
      state.activeConsultId = c.id;
      saveLocalState();
      renderConsultSidebar();
      renderConsultChat();
    });
    item.querySelector(".history-del").addEventListener("click", (e) => {
      e.stopPropagation();
      state.consultChats = state.consultChats.filter((x) => x.id !== c.id);
      if (state.activeConsultId === c.id) state.activeConsultId = state.consultChats[0]?.id || null;
      saveLocalState();
      renderConsultSidebar();
      renderConsultChat();
    });
    list.appendChild(item);
  });
}

function renderConsultChat() {
  const chat = getActiveConsultChat(false);
  renderMessageList($("consultMessages"), chat ? chat.messages : [], "general", CONSULT_STARTERS[state.lang]);
}

function renderNeuroChat() {
  if (!state.scan) {
    $("scanLinkToggleWrap").classList.add("hidden");
    $("scanLinkBar").classList.add("off");
    $("scanLinkLabel").textContent = t("scan_not_linked");
  }
  renderMessageList($("neuroMessages"), state.neuroMessages, "neuro", NEURO_STARTERS[state.lang]);
}

async function sendChat(mode, text) {
  const q = (text || "").trim();
  if (!q || state.busyChat[mode]) return;
  state.busyChat[mode] = true;

  let msgList;
  let activeConsult = null;
  if (mode === "general") {
    activeConsult = getActiveConsultChat(true);
    if (!activeConsult.messages.length) {
      activeConsult.title = q.length > 36 ? q.slice(0, 36) + "…" : q;
    }
    msgList = activeConsult.messages;
  } else {
    msgList = state.neuroMessages;
  }

  const history = msgList
    .filter((m) => !m.pending)
    .slice(-10)
    .map((m) => ({ role: m.role, content: m.content }));

  msgList.push({ role: "user", content: q });
  const pendingMsg = { role: "assistant", content: "", pending: true };
  msgList.push(pendingMsg);

  if (mode === "general") {
    renderConsultSidebar();
    renderConsultChat();
  } else {
    renderNeuroChat();
  }

  try {
    const payload = {
      query: q,
      mode,
      history,
      cnn_result: mode === "neuro" && state.scan && state.linkScan ? state.scan.res.cnn_result : null,
    };
    const r = await apiFetchWithWakeup(
      `${API_BASE}/api/v1/chat`,
      () => ({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
      () => {
        pendingMsg.content =
          state.lang === "ar"
            ? "جاري تشغيل المساعد الطبي (أول زيارة تستغرق ~45 ثانية)..."
            : "Waking medical assistant (~45s on first visit)...";
        if (mode === "general") renderConsultChat();
        else renderNeuroChat();
      }
    );
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Assistant unavailable.");
    Object.assign(pendingMsg, {
      pending: false,
      content: data.answer || "I could not generate a response right now.",
      citations: data.citations || [],
      emergency: Boolean(data.emergency_flag),
    });
  } catch {
    Object.assign(pendingMsg, {
      pending: false,
      content:
        state.lang === "ar"
          ? "تعذر الاتصال بالمساعد الطبي حاليًا. حاول مرة أخرى بعد قليل."
          : "Could not reach the medical assistant right now. Please try again shortly.",
      citations: [],
      emergency: false,
    });
  } finally {
    state.busyChat[mode] = false;
    if (mode === "general") {
      saveLocalState();
      renderConsultChat();
    } else {
      renderNeuroChat();
    }
  }
}

// ---------------------------------------------------------------------------
// Dedicated Doctor Booking & Triage Modal (Frame-Based Dialogue Endpoint)
// ---------------------------------------------------------------------------
const SLOT_META = {
  appointment_booking: [
    ["specialty", "Specialty", "التخصص"],
    ["city", "City", "المدينة"],
    ["day", "Day", "اليوم"],
    ["time", "Time", "الوقت"],
    ["visit_type", "Visit Type", "نوع الكشف"],
  ],
  symptom_triage: [
    ["symptom", "Symptom", "العرض"],
    ["duration", "Duration", "المدة"],
    ["severity", "Severity", "الشدة"],
    ["age_group", "Age Group", "الفئة العمرية"],
    ["red_flags", "Warning Signs", "علامات الخطورة"],
  ],
};

function renderBookingSlots() {
  const bar = $("bookingSlotsBar");
  if (!bar) return;
  const activeFrame = (state.bookingState && state.bookingState.active_frame) || "appointment_booking";
  const slotsObj = (state.bookingState && state.bookingState.frames && state.bookingState.frames[activeFrame]) || {};
  const meta = SLOT_META[activeFrame] || SLOT_META.appointment_booking;
  bar.innerHTML = "";
  meta.forEach(([key, lblEn, lblAr]) => {
    const val = slotsObj[key];
    const chip = document.createElement("span");
    chip.className = `slot-chip${val ? " filled" : ""}`;
    const label = state.lang === "ar" ? lblAr : lblEn;
    const valText = val ? (typeof val === "object" ? val.label : String(val)) : "";
    chip.textContent = valText ? `${label}: ${valText}` : label;
    bar.appendChild(chip);
  });
}

function renderBookingMessages() {
  const container = $("bookingMessages");
  if (!container) return;
  container.innerHTML = "";
  if (!state.bookingMessages.length) {
    const empty = document.createElement("div");
    empty.className = "chat-empty";
    empty.innerHTML = `<h4>${escapeHtml(t("booking_empty_h"))}</h4><p>${escapeHtml(t("booking_empty_p"))}</p>`;
    const chips = document.createElement("div");
    chips.className = "starter-chips";
    BOOKING_STARTERS[state.lang].forEach((prompt) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "starter-chip";
      b.dir = hasArabic(prompt) ? "rtl" : "ltr";
      b.textContent = prompt;
      b.addEventListener("click", () => sendBookingMessage(prompt));
      chips.appendChild(b);
    });
    empty.appendChild(chips);
    container.appendChild(empty);
    return;
  }

  state.bookingMessages.forEach((m) => {
    const wrap = document.createElement("div");
    wrap.className = `msg ${m.role}`;
    const dir = hasArabic(m.content) ? "rtl" : "ltr";
    if (m.role === "assistant" && m.emergency) {
      const em = document.createElement("div");
      em.className = "urgent-banner";
      em.dir = dir;
      em.textContent = t("emergency_chat_msg");
      wrap.appendChild(em);
    }
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.dir = dir;
    if (m.pending) {
      bubble.innerHTML = '<div class="thinking-dots"><i></i><i></i><i></i></div>';
    } else if (m.role === "user") {
      bubble.textContent = m.content;
    } else {
      bubble.innerHTML = renderMarkdown(m.content);
    }
    wrap.appendChild(bubble);
    container.appendChild(wrap);
  });
  container.scrollTop = container.scrollHeight;
}

async function sendBookingMessage(text) {
  const q = (text || "").trim();
  if (!q || state.busyChat.booking) return;
  state.busyChat.booking = true;

  state.bookingMessages.push({ role: "user", content: q });
  const pendingMsg = { role: "assistant", content: "", pending: true };
  state.bookingMessages.push(pendingMsg);
  renderBookingMessages();

  try {
    const r = await apiFetchWithWakeup(
      `${API_BASE}/api/v1/dialogue/step`,
      () => ({
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: q,
          dialogue_state: state.bookingState,
        }),
      }),
      () => {
        pendingMsg.content =
          state.lang === "ar"
            ? "جاري تجهيز نظام الحجز..."
            : "Connecting to scheduling assistant...";
        renderBookingMessages();
      }
    );
    const data = await r.json();
    if (!r.ok) throw new Error(data.detail || "Booking service unavailable.");
    state.bookingState = data.dialogue_state || null;
    Object.assign(pendingMsg, {
      pending: false,
      content: data.answer || "",
      emergency: Boolean(data.emergency_flag),
    });
  } catch {
    Object.assign(pendingMsg, {
      pending: false,
      content:
        state.lang === "ar"
          ? "تعذر الاتصال بخدمة الحجز حاليًا. حاول مرة أخرى بعد قليل."
          : "Could not reach the booking assistant right now. Please try again shortly.",
      emergency: false,
    });
  } finally {
    state.busyChat.booking = false;
    renderBookingSlots();
    renderBookingMessages();
  }
}

// ---------------------------------------------------------------------------
// Voice Recording (Browser MediaRecorder -> /api/v1/voice/transcribe)
// ---------------------------------------------------------------------------
let activeRecorder = null;
let activeMicBtn = null;

async function toggleVoiceRecording(btn, targetMode, inputEl) {
  if (activeRecorder && activeRecorder.state === "recording") {
    activeRecorder.stop();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert(state.lang === "ar" ? "المتصفح لا يدعم التسجيل الصوتي." : "Voice recording is not supported in this browser.");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    const rec = new MediaRecorder(stream);
    activeRecorder = rec;
    activeMicBtn = btn;
    btn.classList.add("recording");

    rec.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) chunks.push(e.data);
    };
    rec.onstop = async () => {
      btn.classList.remove("recording");
      stream.getTracks().forEach((tr) => tr.stop());
      activeRecorder = null;
      activeMicBtn = null;

      const blob = new Blob(chunks, { type: rec.mimeType || "audio/webm" });
      if (blob.size < 400) return;
      const fd = new FormData();
      fd.append("file", blob, "voice.webm");
      try {
        const r = await fetch(`${API_BASE}/api/v1/voice/transcribe`, { method: "POST", body: fd });
        const data = await r.json();
        const spoken = (data.text || "").trim();
        if (spoken) {
          inputEl.value = spoken;
          sendChat(targetMode, spoken);
          inputEl.value = "";
        }
      } catch {
        // ignore transcription error
      }
    };
    rec.start();
  } catch {
    btn.classList.remove("recording");
  }
}

// ---------------------------------------------------------------------------
// Event Wiring & Interactive Wipe Curtain
// ---------------------------------------------------------------------------
function initEvents() {
  $("brandHomeBtn").addEventListener("click", () => setView("landing"));
  $("topLaunchBtn").addEventListener("click", () => setView("studio"));
  $("heroStudioBtn").addEventListener("click", () => setView("studio"));
  $("heroConsultBtn").addEventListener("click", () => setView("consult"));

  document.querySelectorAll(".nav-pill").forEach((b) => {
    b.addEventListener("click", () => setView(b.dataset.view));
  });
  document.querySelectorAll("[data-jump]").forEach((card) => {
    card.addEventListener("click", () => setView(card.dataset.jump));
  });

  $("themeToggle").addEventListener("click", () => {
    state.theme = state.theme === "light" ? "dark" : "light";
    applyTheme();
    saveLocalState();
  });

  $("langToggle").addEventListener("click", () => {
    state.lang = state.lang === "en" ? "ar" : "en";
    applyLanguage();
    saveLocalState();
  });

  // Modality Segmented Control
  document.querySelectorAll("#modalityGroup .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.modality = b.dataset.mod;
      document.querySelectorAll("#modalityGroup .seg-btn").forEach((x) => x.classList.toggle("active", x === b));
    });
  });

  // File Upload & Drag-Drop
  const fileInput = $("scanFileInput");
  const dropzone = $("dropzone");
  $("uploadNewBtn").addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) analyzeFile(fileInput.files[0]);
  });

  ["dragenter", "dragover"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    });
  });
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) analyzeFile(f);
  });

  $("sampleSelect").addEventListener("change", (e) => {
    const id = e.target.value;
    if (!id) return;
    const item = state.samples.find((s) => s.id === id);
    runSampleScan(id, item ? (state.lang === "ar" ? item.label_ar : item.label_en) : id);
  });

  $("clearScanBtn").addEventListener("click", clearActiveScan);
  $("exportPdfBtn").addEventListener("click", exportClinicalPdf);
  $("explainScanBtn").addEventListener("click", () => {
    state.linkScan = true;
    $("scanLinkCheckbox").checked = true;
    renderScanDiagnostics();
    const prompt =
      state.lang === "ar"
        ? "اشرحلي نتيجة الأشعة دي ببساطة: إيه اللي ظهر فيها ومعناه إيه والخطوة الجاية المفروض أعمل إيه؟"
        : "Please explain my scan results in simple terms: what was flagged, what it may mean, and what I should discuss with my doctor.";
    sendChat("neuro", prompt);
  });

  // Cinema Mode Buttons, Opacity Slider, Zoom, & Interactive Swipe Curtain
  document.querySelectorAll(".c-mode-btn[data-cmode]").forEach((b) => {
    b.addEventListener("click", () => {
      state.cinemaMode = b.dataset.cmode;
      document.querySelectorAll(".c-mode-btn[data-cmode]").forEach((x) => x.classList.toggle("active", x === b));
      renderCinemaCanvases();
    });
  });

  $("opacitySlider").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    state.opacity = v / 100;
    $("opacityVal").textContent = `${v}%`;
    renderCinemaCanvases();
  });

  $("zoomBtn").addEventListener("click", () => {
    state.zoom = state.zoom === 1 ? 1.45 : state.zoom === 1.45 ? 1.9 : 1;
    $("zoomBtn").textContent = state.zoom === 1 ? "1x" : `${state.zoom}x`;
    renderCinemaCanvases();
  });

  const wipeContainer = $("wipeContainer");
  let draggingWipe = false;
  const updateWipeFromPointer = (clientX) => {
    if (state.cinemaMode !== "split") return;
    const rect = wipeContainer.getBoundingClientRect();
    const ratio = (clientX - rect.left) / Math.max(rect.width, 1);
    state.wipeRatio = Math.min(Math.max(ratio, 0.04), 0.96);
    renderCinemaCanvases();
  };
  wipeContainer.addEventListener("pointerdown", (e) => {
    if (state.cinemaMode !== "split") return;
    draggingWipe = true;
    wipeContainer.setPointerCapture(e.pointerId);
    updateWipeFromPointer(e.clientX);
  });
  wipeContainer.addEventListener("pointermove", (e) => {
    if (draggingWipe) updateWipeFromPointer(e.clientX);
  });
  wipeContainer.addEventListener("pointerup", () => {
    draggingWipe = false;
  });

  // Neurology Chat
  $("scanLinkCheckbox").addEventListener("change", (e) => {
    state.linkScan = Boolean(e.target.checked);
    renderScanDiagnostics();
  });
  $("neuroResetBtn").addEventListener("click", () => {
    state.neuroMessages = [];
    renderNeuroChat();
  });

  // Dedicated Doctor Booking & Symptom Triage Modal (Decoupled from Medical Chat)
  const openBooking = () => {
    $("bookingModal").classList.remove("hidden");
    renderBookingSlots();
    renderBookingMessages();
    setTimeout(() => $("bookingInput").focus(), 60);
  };
  const closeBooking = () => {
    $("bookingModal").classList.add("hidden");
  };
  $("openBookingLandingBtn").addEventListener("click", openBooking);
  $("openBookingTopBtn").addEventListener("click", openBooking);
  $("openBookingDiagBtn").addEventListener("click", openBooking);
  $("bookingCloseBtn").addEventListener("click", closeBooking);
  $("bookingModal").addEventListener("click", (e) => {
    if (e.target === $("bookingModal")) closeBooking();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("bookingModal").classList.contains("hidden")) closeBooking();
  });
  $("bookingResetBtn").addEventListener("click", () => {
    state.bookingMessages = [];
    state.bookingState = null;
    renderBookingSlots();
    renderBookingMessages();
  });
  $("bookingForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("bookingInput");
    const val = inp.value;
    inp.value = "";
    sendBookingMessage(val);
  });
  $("neuroForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("neuroInput");
    const val = inp.value;
    inp.value = "";
    sendChat("neuro", val);
  });
  $("neuroMicBtn").addEventListener("click", () => toggleVoiceRecording($("neuroMicBtn"), "neuro", $("neuroInput")));

  // General Consultation Chat
  $("newConsultBtn").addEventListener("click", () => {
    state.activeConsultId = null;
    saveLocalState();
    renderConsultSidebar();
    renderConsultChat();
  });
  $("consultForm").addEventListener("submit", (e) => {
    e.preventDefault();
    const inp = $("consultInput");
    const val = inp.value;
    inp.value = "";
    sendChat("general", val);
  });
  $("consultMicBtn").addEventListener("click", () =>
    toggleVoiceRecording($("consultMicBtn"), "general", $("consultInput"))
  );
}

// Silent background warm-up for free-tier container backends (wakes API while user views landing page)
async function warmUpBackend(attempt = 0) {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (res.ok) {
      if (!state.samples.length) fetchSamples();
      return;
    }
  } catch {
    // Container may still be waking from cold start
  }
  if (attempt < 12) {
    setTimeout(() => warmUpBackend(attempt + 1), 8000);
  }
}

// Bootstrap
loadLocalState();
applyTheme();
initEvents();
applyLanguage();
fetchSamples();
warmUpBackend();
