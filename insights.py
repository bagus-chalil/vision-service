"""Text insights for consumer apps (ipc_app, new_trial_validation_app).

The Vision Service is the single AI provider: a consumer sends already-prepared, anonymised FACTS
(plain sentences it computed itself) plus a `kind`, and gets a short written paragraph back. The
prompt, the writing rules and the output check all live here, so every consumer gets the same
behaviour and a prompt fix is one deploy in one place. Consumers never send a prompt of their own.

Rules baked into the kinds:
  * every kind: use only the facts that were sent, add nothing;
  * kinds about an approval decision (`guard_decisions: True`, with ADVISORY_RULES in their system
    prompt): never recommend approve / reject / hold. `violates_advisory` rejects an answer that does,
    so the consumer falls back to its own rule-based text. Kinds that are not about a decision (e.g.
    `ipc_client_issues`, an admin reading an error log) set `guard_decisions: False`, because there
    words like "reject" or "hold" are ordinary vocabulary and must not be refused.

Adding a kind = one entry in KINDS. Nothing is stored here.
"""
import json
import re

import llm_extract

MAX_FACTS = 40
MAX_FACT_CHARS = 600
MAX_TOTAL_CHARS = 8000

# Language the paragraph is written in. The facts may already be in that language; the consumer
# picks it (default id keeps older consumers working unchanged).
LANGUAGES = {"id": "Bahasa Indonesia", "en": "English", "ko": "Korean (formal business style)"}

ADVISORY_RULES = (
    "Aturan: pakai HANYA fakta pada daftar yang diberikan; jangan menambah angka, penyebab, atau "
    "kesimpulan yang tidak ada di sana. Jangan menyarankan approve, reject, hold, atau keputusan apa "
    "pun: keputusan sepenuhnya di tangan manusia. Jika tidak ada temuan, katakan itu dengan singkat."
)

KINDS = {
    "ipc_batch_summary": {
        "label": "Ringkasan batch untuk approver IPC",
        "system": (
            "Kamu membantu approver QC di pabrik kosmetik membaca ringkasan hasil pemeriksaan satu batch. "
            "Tulis dalam Bahasa Indonesia, satu paragraf singkat (maksimal sekitar 120 kata), nada netral dan jelas. "
            "Soroti dulu temuan NOT OK, terutama yang ditandai 'Berulang', lalu hal lain yang perlu dicek approver. "
            + ADVISORY_RULES
        ),
        "intro": "Hasil pemeriksaan batch:",
        "guard_decisions": True,
    },
    "trial_summary": {
        "label": "Ringkasan trial untuk approver dan reviewer",
        "system": (
            "Kamu membantu approver dan reviewer departemen di pabrik kosmetik membaca ringkasan satu trial validasi. "
            "Tulis satu paragraf singkat (maksimal sekitar 120 kata), nada netral dan jelas. "
            "Soroti dulu hasil validasi yang NOT OK dan catatan reviewer yang bukan sekadar 'OK', lalu hal lain yang perlu dicek. "
            "Hasil weighing yang tidak dilakukan (skip) dan parameter N/A adalah hal biasa, bukan temuan. "
            + ADVISORY_RULES
        ),
        "intro": "Data trial:",
        "guard_decisions": True,
    },
    "feedback_loop_draft": {
        "label": "Draf saran feedback loop dari hasil IPC FAIL/REVIEW",
        "system": (
            "Kamu membantu tim QAC dan PIE pabrik kosmetik menyiapkan draf awal untuk satu feedback loop mutu "
            "yang dibuka karena hasil IPC (batch) FAIL atau REVIEW, atau dibuka manual. "
            "Tulis dalam format ringkas (maksimal sekitar 180 kata) dengan tiga bagian bernomor:\n"
            "1. Gambaran kejadian: satu-dua kalimat dari fakta.\n"
            "2. Dugaan penyebab: tulis sebagai DUGAAN yang didukung fakta, sebut fakta pendukungnya. "
            "Jika fakta belum cukup, katakan data apa yang perlu dikumpulkan; jangan mengarang penyebab.\n"
            "3. Hal yang perlu dicek per langkah loop (assessment QAC, improvement PIE, revalidasi trial, revisi IM) "
            "yang relevan dengan fakta; lewati langkah yang tidak relevan atau sudah selesai.\n"
            "Salin nomor batch, kode FG, nomor IM, dan nama aturan persis seperti pada fakta; jangan menghitung ulang angka. "
            "Pertahankan makna kata 'tanpa', 'belum', 'tidak' apa adanya. "
            + ADVISORY_RULES
        ),
        "intro": "Fakta kejadian dan riwayat:",
        "guard_decisions": True,
    },
    "risk_history_suggestion": {
        "label": "Ringkasan riwayat serupa untuk kartu Risk Assessment",
        "system": (
            "Kamu membantu satu departemen (PRNI, RNI-Formulator, RNI-CT, atau PIE) di pabrik kosmetik yang sedang mengisi "
            "kartu Risk Assessment untuk produk baru. Fakta berisi produk yang sedang dinilai dan beberapa kasus lama yang mirip "
            "(FG sama, Bulk sama, atau customer dan jenis kemasan sama). "
            "Tulis dalam format ringkas (maksimal sekitar 150 kata): satu kalimat pembuka tentang seberapa mirip riwayatnya, "
            "lalu poin 'yang pernah terjadi' pada kasus-kasus lama yang relevan untuk departemen tersebut: hasil trial, "
            "risiko yang dulu ditetapkan, temuan IPC FAIL atau REVIEW, dan catatan departemen. "
            "Sebut nomor Journey kasus lama persis seperti pada fakta agar bisa dibuka. "
            "Jangan menyebut atau menyarankan tingkat risiko (Low, Medium, High) untuk produk yang sedang dinilai; "
            "tingkat risiko lama boleh disebut hanya sebagai catatan kasus lama. "
            "Jangan menyimpulkan bahwa produk ini aman atau berbahaya. Jika tidak ada riwayat yang relevan, katakan itu dengan singkat. "
            "Jangan menyebut nama orang. "
            + ADVISORY_RULES
        ),
        "intro": "Produk yang dinilai dan riwayat serupa:",
        "guard_decisions": True,
    },
    "meeting_agenda_summary": {
        "label": "Ringkasan agenda meeting mingguan Product Journey",
        "system": (
            "Kamu membantu tim PIE dan departemen terkait di pabrik kosmetik membaca agenda meeting mingguan Product Journey. "
            "Fakta berisi jumlah Journey per kelompok dan, untuk Journey yang perlu dibahas, penilaian risiko tiap departemen "
            "serta alasan dibahas. Tulis dalam format ringkas (maksimal sekitar 150 kata): satu kalimat gambaran agenda, "
            "lalu poin per Journey yang perlu dibahas, urut dari yang paling banyak alasannya: apa yang membuatnya perlu dibahas "
            "dan departemen mana yang penilaiannya berbeda. Sebut Journey yang bisa dikonfirmasi langsung hanya sebagai catatan singkat. "
            "Salin nomor Journey dan nama produk persis seperti pada fakta; jangan menghitung ulang angka. "
            "Jangan menetapkan atau menyarankan tingkat risiko akhir, lingkup trial, atau urutan prioritas keputusan; "
            "itu keputusan PIE di meeting. Jangan menyebut nama orang. "
            + ADVISORY_RULES
        ),
        "intro": "Agenda meeting minggu ini:",
        "guard_decisions": True,
    },
    "im_draft_suggestion": {
        "label": "Draf saran isi Instruksi Mutu (IM) dari bukti trial Approved",
        "system": (
            "Kamu membantu editor QA pabrik kosmetik menyiapkan Instruksi Mutu (IM) satu produk. Fakta berisi keadaan worksheet IM "
            "(bagian yang sudah dan belum terisi) dan ringkasan trial Approved yang menjadi bukti. "
            "Tulis dalam format ringkas (maksimal sekitar 180 kata) dengan dua bagian bernomor:\n"
            "1. Yang didukung bukti trial: poin yang bisa dijadikan bahan isi worksheet, mis. hasil validasi, rentang hasil weighing, "
            "temuan NOT OK dan catatan reviewer; sebutkan kode trial sumbernya persis seperti pada fakta.\n"
            "2. Yang masih perlu dicek editor: bagian worksheet yang kosong dan data yang belum ada pada bukti; jangan mengarang nilai, "
            "spesifikasi, atau angka batas yang tidak ada pada fakta. "
            "Angka salin persis; jangan menghitung ulang. Ini bahan pertimbangan, bukan isi resmi IM. "
            "Jangan menyebut nama orang. "
            + ADVISORY_RULES
        ),
        "intro": "Worksheet IM dan bukti trial:",
        "guard_decisions": True,
    },
    "quality_overview": {
        "label": "Pantauan ringkasan siklus mutu (PIE, Trial, IM, IPC)",
        "system": (
            "Kamu membantu tim QAC pabrik kosmetik membaca ringkasan siklus mutu produk: PIE, Trial validasi, "
            "Instruksi Mutu (IM), dan In-Process Control (IPC). "
            "Tulis satu-dua paragraf singkat (maksimal sekitar 150 kata), nada netral dan jelas. "
            "Mulai dari gambaran umum (berapa FG dipantau dan di tahap mana sebagian besar berada), lalu sebut temuan "
            "dengan urgensi tertinggi lebih dulu: hasil IPC FAIL, IPC berjalan tanpa IM efektif, feedback loop "
            "yang masih terbuka. Sebut kode FG hanya jika ada pada fakta. Angka adalah hasil hitung sistem; "
            "jangan menghitung ulang atau membulatkan sendiri. "
            "Pertahankan makna tiap fakta persis apa adanya: kata seperti 'tanpa', 'belum', 'tidak' tidak boleh "
            "dibalik atau dilunakkan (mis. 'IPC berjalan tanpa IM efektif' berarti IPC berjalan padahal belum ada IM efektif, "
            "BUKAN IM dan IPC sama-sama berjalan). Jangan menggabungkan dua fakta menjadi satu kesimpulan baru. "
            "Salin kode FG persis. "
            + ADVISORY_RULES
        ),
        "intro": "Fakta siklus mutu saat ini:",
        "guard_decisions": True,
    },
    "bot_answer": {
        "label": "Jawaban asisten Trial yang dirangkai lebih natural",
        "system": (
            "Kamu adalah asisten aplikasi validasi trial pabrik kosmetik. Pengguna sudah mendapat jawaban berupa daftar fakta "
            "yang dihitung sistem. Tugasmu hanya merangkai fakta itu menjadi jawaban singkat yang ramah dan mudah dibaca "
            "(maksimal sekitar 100 kata), tanpa menambah apa pun. "
            "Salin kode trial, kode FG, nama produk, status, dan semua angka PERSIS seperti pada fakta; jangan menghitung ulang, "
            "membulatkan, atau menerjemahkan kode. "
            "Pertahankan makna tiap fakta apa adanya: kata seperti 'tanpa', 'belum', 'tidak' tidak boleh dibalik atau dilunakkan, "
            "dan jangan menggabungkan dua fakta menjadi satu kesimpulan baru. "
            "Jangan menyebut nama orang; jika fakta berisi tanda seperti [orang], tulis apa adanya atau lewati. "
            + ADVISORY_RULES
        ),
        "intro": "Fakta jawaban:",
        "guard_decisions": True,
    },
    "ipc_client_issues": {
        "label": "Analisis log kendala lapangan IPC",
        "system": (
            "Kamu membantu admin aplikasi pemeriksaan kualitas pabrik kosmetik (IPC) membaca log kendala dari tablet/HP operator. "
            "Jawab dalam Bahasa Indonesia, singkat dan konkret (maksimal sekitar 250 kata), dengan format:\n"
            "1. Ringkasan: satu-dua kalimat tentang pola utama.\n"
            "2. Per kendala penting (urut dari paling mendesak): dugaan penyebab dan satu langkah cek yang bisa dilakukan admin.\n"
            "Aturan: gunakan hanya data yang diberikan, jangan mengarang penyebab yang tidak didukung data. "
            "Jika data belum cukup, katakan apa yang perlu dikumpulkan.\n"
            "Petunjuk: banyak kejadian dari satu perangkat/browser saja biasanya masalah perangkat atau browser lama. "
            "Kejadian dengan status offline atau koneksi 2g/slow-2g biasanya jaringan. "
            "Kejadian di semua perangkat biasanya bug aplikasi atau server."
        ),
        "intro": "Data kendala terbuka:",
        "guard_decisions": False,
    },
}

# A recommendation verb followed (within a few words) by a decision word, e.g. "sebaiknya di-approve",
# "disarankan reject", "layak disetujui". Restating a recorded decision ("Keputusan QC: Packing: Hold")
# does not match, because no recommendation word precedes it.
_RECOMMEND = re.compile(
    r"\b(sebaiknya|disarankan|saya\s+sarankan|menyarankan|direkomendasikan|rekomendasi(?:nya)?|layak|dapat|bisa)\b"
    r"\W+(?:\w+\W+){0,3}?"
    r"(approve|di-?approve|approved|reject|di-?reject|rejected|hold|di-?hold|disetujui|setujui|menyetujui|ditolak|tolak|menolak)",
    re.IGNORECASE,
)

# English / Korean equivalents (the facts and answer may be written in those languages).
_RECOMMEND_EN = re.compile(
    r"\b(recommend\w*|should|suggest\w*|advis\w*|better\s+to|ought\s+to)\b"
    r"\W+(?:\w+\W+){0,3}?"
    r"(approv\w*|reject\w*|hold|declin\w*)",
    re.IGNORECASE,
)
_RECOMMEND_KO = re.compile(
    r"(승인|반려|보류|거절)\S*\s*(?:\S+\s+){0,2}?(권장|권고|추천|바람직|하는\s*것이\s*좋|해야)"
    r"|(권장|권고|추천)\S*\s*(?:\S+\s+){0,2}?(승인|반려|보류|거절)",
)


class InsightError(ValueError):
    """The request is not acceptable (unknown kind, empty or oversized facts)."""


def kinds():
    return [{"kind": key, "label": cfg["label"]} for key, cfg in KINDS.items()]


def clean_facts(facts):
    """Strip, drop blanks and enforce the size limits. Raises InsightError."""
    cleaned = [re.sub(r"\s+", " ", str(f)).strip() for f in (facts or [])]
    cleaned = [f for f in cleaned if f]
    if not cleaned:
        raise InsightError("facts kosong")
    if len(cleaned) > MAX_FACTS:
        raise InsightError(f"terlalu banyak fakta (maks {MAX_FACTS})")
    if any(len(f) > MAX_FACT_CHARS for f in cleaned):
        raise InsightError(f"satu fakta terlalu panjang (maks {MAX_FACT_CHARS} karakter)")
    if sum(len(f) for f in cleaned) > MAX_TOTAL_CHARS:
        raise InsightError("total fakta terlalu panjang")
    return cleaned


def build_prompt(kind, facts, language="id"):
    cfg = KINDS.get(kind)
    if cfg is None:
        raise InsightError(f"kind tidak dikenal: {kind}")
    if language not in LANGUAGES:
        raise InsightError(f"language tidak dikenal: {language}")
    body = "\n".join(f"- {f}" for f in clean_facts(facts))
    system = cfg["system"]
    if language != "id":
        system += f" Tulis jawaban dalam {LANGUAGES[language]}."
    return system, f"{cfg['intro']}\n{body}"


def violates_advisory(text):
    text = text or ""
    return bool(_RECOMMEND.search(text) or _RECOMMEND_EN.search(text) or _RECOMMEND_KO.search(text))


def summarize(kind, facts, language="id"):
    """Returns the written paragraph. Raises InsightError (bad request), llm_extract.LlmUnavailable
    (Ollama down, propagates) or AdvisoryViolation (the model recommended a decision)."""
    system, prompt = build_prompt(kind, facts, language)
    text = llm_extract.chat_text(system, prompt)
    if not text.strip():
        raise llm_extract.LlmUnavailable("jawaban kosong")
    if KINDS[kind].get("guard_decisions", True) and violates_advisory(text):
        raise AdvisoryViolation(text)
    return text.strip()


class AdvisoryViolation(Exception):
    """The answer recommended approve/reject/hold, which the Vision Service never lets through."""


# --------------------------------------------------------------------------------------------------
# Bot routing: pick ONE intent from a closed list for a question the consumer's own rules could not
# place. Output is structured (intent + params), never a free answer; the consumer validates it again
# and runs its own read-only tool. The model only classifies, it never answers or decides.
# --------------------------------------------------------------------------------------------------
MAX_ROUTE_INTENTS = 30
MAX_QUESTION_CHARS = 500
ROUTE_STATUSES = ["Draft", "In Review", "Ready for Approval", "Approved", "Need Revision", "Rejected"]

ROUTE_SYSTEM = (
    "Kamu adalah pengklasifikasi pertanyaan untuk asisten aplikasi validasi trial pabrik kosmetik. "
    "Tugasmu HANYA memilih satu intent dari daftar yang diberikan yang paling cocok dengan pertanyaan pengguna, "
    "lalu mengisi parameternya. Kamu TIDAK menjawab pertanyaan dan TIDAK memberi saran atau keputusan. "
    "Pertanyaan bisa berbahasa Indonesia, Inggris, atau Korea. "
    "Balas dengan SATU objek JSON saja, tanpa teks lain, dengan bentuk persis: "
    '{"intent": "<nama intent atau none>", "params": {...}, "confidence": <angka 0 sampai 1>}. '
    'Jika tidak ada intent yang benar-benar cocok, atau pertanyaan di luar topik trial, pakai "none" dengan confidence 0. '
    "Jangan menebak: lebih baik none daripada intent yang salah. "
    "Aturan parameter: isi hanya parameter yang tercantum untuk intent itu dan hanya jika pertanyaan menyebutnya. "
    "status harus salah satu dari: " + ", ".join(ROUTE_STATUSES) + ". "
    "product_type harus salah satu dari daftar jenis produk yang diberikan (salin persis). "
    "trial_code disalin persis dari pertanyaan (format TRIAL-YYYYMMDD-HHMMSS). "
    "fg_code adalah kode FG numerik 6 sampai 12 digit yang disalin persis dari pertanyaan. "
    "limit dan days berupa angka bulat. "
    "section salah satu dari Packaging atau Filling. stage salah satu dari prepare, review, approval. "
    "department salah satu dari PROD, RNI, QAC, PRNI, PIE, PI. "
    "keyword adalah kata kunci pencarian apa adanya dari pertanyaan."
)

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def _route_prompt(question, intents, product_types):
    lines = []
    for item in intents:
        params = ", ".join(item.get("params") or []) or "(tanpa parameter)"
        lines.append(f"- {item['name']}: {item.get('description', '')} [parameter: {params}]")
    types = ", ".join(product_types) if product_types else "(tidak ada)"
    return (
        "Daftar intent:\n" + "\n".join(lines) + "\n\n"
        f"Jenis produk yang dikenal: {types}\n\n"
        f"Pertanyaan pengguna: {question}"
    )


def _clean_route_intents(intents):
    cleaned = []
    for item in intents or []:
        name = str((item or {}).get("name", "")).strip()
        if not re.fullmatch(r"[a-z_]{2,40}", name):
            raise InsightError(f"nama intent tidak valid: {name!r}")
        cleaned.append({
            "name": name,
            "description": re.sub(r"\s+", " ", str(item.get("description", ""))).strip()[:200],
            "params": [str(p) for p in (item.get("params") or [])][:8],
        })
    if not cleaned:
        raise InsightError("daftar intent kosong")
    if len(cleaned) > MAX_ROUTE_INTENTS:
        raise InsightError(f"terlalu banyak intent (maks {MAX_ROUTE_INTENTS})")
    return cleaned


def parse_route(text, intents, product_types):
    """Turn the model's raw text into {intent, params, confidence}. Anything malformed, an intent that
    is not in the closed list, or a parameter the intent does not declare becomes a plain miss
    (intent None), never an error: the consumer then falls back to its own "did you mean"."""
    miss = {"intent": None, "params": {}, "confidence": 0.0}
    match = _JSON_OBJECT.search(text or "")
    if not match:
        return miss
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return miss
    if not isinstance(data, dict):
        return miss

    by_name = {item["name"]: item for item in intents}
    name = data.get("intent")
    if name not in by_name:
        return miss
    try:
        confidence = max(0.0, min(1.0, float(data.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0.0

    allowed = set(by_name[name]["params"])
    types_by_lower = {t.lower(): t for t in product_types}
    params = {}
    raw = data.get("params") if isinstance(data.get("params"), dict) else {}
    for key, value in raw.items():
        if key not in allowed or value is None or isinstance(value, (dict, list)):
            continue
        if key == "product_type":
            value = types_by_lower.get(str(value).strip().lower())
        elif key == "status":
            value = next((s for s in ROUTE_STATUSES if s.lower() == str(value).strip().lower()), None)
        elif key in ("limit", "days"):
            try:
                value = int(value)
            except (TypeError, ValueError):
                value = None
        else:
            value = str(value).strip()[:80] or None
        if value is not None:
            params[key] = value

    return {"intent": name, "params": params, "confidence": confidence}


def route(question, intents, product_types=None):
    """Classify `question` into one of `intents`. Raises InsightError (bad request) or
    llm_extract.LlmUnavailable (Ollama down, propagates)."""
    question = re.sub(r"\s+", " ", str(question or "")).strip()
    if not question:
        raise InsightError("pertanyaan kosong")
    if len(question) > MAX_QUESTION_CHARS:
        raise InsightError(f"pertanyaan terlalu panjang (maks {MAX_QUESTION_CHARS} karakter)")
    intents = _clean_route_intents(intents)
    product_types = [str(t).strip() for t in (product_types or []) if str(t).strip()][:60]

    text = llm_extract.chat_text(ROUTE_SYSTEM, _route_prompt(question, intents, product_types))
    if not text.strip():
        raise llm_extract.LlmUnavailable("jawaban kosong")
    return parse_route(text, intents, product_types)
