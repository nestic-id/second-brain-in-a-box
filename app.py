#!/usr/bin/env python3
"""Second Brain in a Box — Fly.io Hack-mas personal agent.

Stdlib-only Python. Deterministic local BM25 retrieval always works with no
API key; OpenRouter (free GLM), Box and Pinecone are optional env-configured
integrations. No secret is ever hard-coded.
"""
import hashlib
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE / "data"))
STORE_PATH = DATA_DIR / "store.json"
SEED_DIR = BASE / "seed"
PORT = int(os.environ.get("PORT", "8080"))

OPENROUTER_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
# Also usable through a Fly Sprites connector URL (key held by Fly, not here):
# set OPENROUTER_BASE_URL to the connector endpoint and leave the key empty.
OPENROUTER_MODELS = [m.strip() for m in os.environ.get(
    "OPENROUTER_MODELS",
    "z-ai/glm-5.3:free,nvidia/nemotron-3-ultra-550b-a55b:free,google/gemma-4-31b-it:free",
).split(",") if m.strip()]
MODEL_TIMEOUT = float(os.environ.get("MODEL_TIMEOUT_SECONDS", "12"))

BOX_TOKEN = os.environ.get("BOX_ACCESS_TOKEN", "")
BOX_FOLDER_ID = os.environ.get("BOX_FOLDER_ID", "0")
BOX_API = os.environ.get("BOX_API_BASE", "https://api.box.com/2.0")
BOX_UPLOAD = os.environ.get("BOX_UPLOAD_BASE", "https://upload.box.com/api/2.0")

PINECONE_KEY = os.environ.get("PINECONE_API_KEY", "")
PINECONE_HOST = os.environ.get("PINECONE_INDEX_HOST", "").rstrip("/")
PINECONE_NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "second-brain")

STOPWORDS = set("""a an the and or of to in on for with is are was were be been
what who whom when where why how which whose do does did can could should
would i you he she it we they my your his her its our their me him us them
this that these those at by from as into about over after before between
ada adalah dan atau di ke dari yang untuk dengan pada ini itu apa siapa
kapan dimana mengapa bagaimana berapa apakah saya kamu dia kami mereka""".split())

_answer_cache = {}

SEED_VERSION = 2

# Bilingual query expansion: an English question over Indonesian documents
# (and vice versa) still retrieves, and coverage is judged on the original
# term being satisfied by itself or any of its equivalents.
QUERY_SYNONYMS = {
    "passport": ["paspor"], "paspor": ["passport"],
    "coordinator": ["koordinator"], "koordinator": ["coordinator"],
    "garden": ["kebun"], "kebun": ["garden"],
    "insurance": ["asuransi"], "asuransi": ["insurance"],
    "policy": ["polis"], "polis": ["policy"],
    "expire": ["berakhir", "berlaku"], "expires": ["berakhir", "berlaku"],
    "expiry": ["berakhir", "berlaku"], "berakhir": ["expire", "expires"],
    "berlaku": ["valid", "expire"], "valid": ["berlaku"],
    "latest": ["terbaru"], "newest": ["terbaru"], "terbaru": ["latest"],
    "old": ["lama"], "lama": ["old"],
    "vehicle": ["motor"], "motorcycle": ["motor"],
    "registration": ["stnk"], "tax": ["pajak"], "pajak": ["tax"],
    "rent": ["sewa"], "rental": ["sewa"], "sewa": ["rent"],
    "contract": ["kontrak"], "kontrak": ["contract"],
    "house": ["rumah"], "rumah": ["house"],
    "invoice": ["invoice"], "due": ["tempo", "jatuh"],
    "warranty": ["garansi"], "garansi": ["warranty"],
    "fridge": ["kulkas"], "refrigerator": ["kulkas"], "kulkas": ["fridge"],
    "immunization": ["imunisasi"], "imunisasi": ["immunization"],
    "child": ["anak"], "anak": ["child"],
    "family": ["keluarga"], "keluarga": ["family"],
    "number": ["nomor"], "nomor": ["number"],
    "date": ["tanggal"], "tanggal": ["date"],
    "premium": ["premi"], "premi": ["premium"],
    "deposit": ["deposit"],
    "meeting": ["pertemuan"], "pertemuan": ["meeting"],
    # Deadline vocabulary -> corpus date terms, so "tenggat"/"deadlines"
    # are never unknown_terms against documents that say berakhir/berlaku.
    "tenggat": ["berakhir", "berlaku", "tempo", "tanggal"],
    "deadline": ["berakhir", "berlaku", "tempo", "tanggal"],
    "deadlines": ["berakhir", "berlaku", "tempo", "tanggal"],
    "kedaluwarsa": ["berakhir", "berlaku"],
    "expired": ["berakhir", "berlaku"],
    "renewal": ["perpanjangan", "berakhir", "berlaku"],
    "perpanjangan": ["renewal", "berakhir", "berlaku"],
    "dates": ["tanggal"], "important": ["tanggal"],
    "upcoming": ["berikutnya", "berakhir", "berlaku"],
    "nearest": ["terdekat", "berikutnya"],
}

DATE_RE = re.compile(
    r"\b\d{1,2}\s+(januari|februari|maret|april|mei|juni|juli|agustus|"
    r"september|oktober|november|desember|january|february|march|april|"
    r"may|june|july|august|september|october|november|december)\s+\d{4}\b"
    r"|\b\d{4}-\d{2}-\d{2}\b", re.I)
DATE_QUESTION_TERMS = {"kapan", "when", "tanggal", "date", "berakhir",
                       "berlaku", "tempo", "expire", "expires", "expiry",
                       "jatuh", "deadline", "deadlines", "tenggat",
                       "kedaluwarsa", "expired", "renewal", "perpanjangan",
                       "mulai", "start", "starts"}

# Refusal calibration (Zerodot review, 27 Dec 2026): a question whose key
# term appears nowhere in the corpus (e.g. "paspor") must be refused even
# if other terms hit; weak best-hit coverage/score is also refused.
MIN_BEST_SCORE = 1.0
MIN_BEST_COVERAGE = 0.34


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tokenize(text):
    out = []
    for t in re.findall(r"[a-z0-9]+", text.lower()):
        if t in STOPWORDS or len(t) <= 1:
            continue
        # Light Indonesian suffix stripping so "preminya" matches "premi"
        # and "berakhirnya" matches "berakhir" on both sides.
        if len(t) > 6 and t.endswith("nya"):
            t = t[:-3]
        out.append(t)
    return out


def expand_query_terms(terms):
    """Original terms plus bilingual equivalents, order-preserving."""
    out = []
    for term in terms:
        for cand in [term] + QUERY_SYNONYMS.get(term, []):
            if cand not in out:
                out.append(cand)
    return out


def term_satisfied(term, token_set):
    return term in token_set or any(
        syn in token_set for syn in QUERY_SYNONYMS.get(term, []))


def is_date_question(question):
    words = set(re.findall(r"[a-z]+", question.lower()))
    return bool(words & DATE_QUESTION_TERMS)


MONTHS = {m: i + 1 for i, m in enumerate(
    "januari februari maret april mei juni juli agustus september "
    "oktober november desember".split())}
MONTHS.update({m: i + 1 for i, m in enumerate(
    "january february march april may june july august september "
    "october november december".split())})
DEADLINE_CUE_RE = re.compile(
    r"berakhir|berlaku sampai|jatuh tempo|perpanjangan|kedaluwarsa|"
    r"berikutnya|dijadwalkan|paling lambat|expire|expiry|due|renewal|"
    r"deadline|tenggat", re.I)


def _parse_date(text):
    m = re.match(r"(\d{1,2})\s+([a-z]+)\s+(\d{4})", text.lower())
    if m and m.group(2) in MONTHS:
        try:
            return datetime(int(m.group(3)), MONTHS[m.group(2)],
                            int(m.group(1))).date()
        except ValueError:
            return None
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", text)
    if m:
        try:
            return datetime(int(m.group(1)), int(m.group(2)),
                            int(m.group(3))).date()
        except ValueError:
            return None
    return None


def extract_deadlines(store, upcoming_only=True):
    """Dated deadline sentences across all documents, soonest first.

    A sentence qualifies when it carries a date and a deadline cue
    (berakhir / berlaku sampai / jatuh tempo / berikutnya / ...). When a
    sentence holds several dates (start + end), the date governed by the
    cue wins. Past dates are dropped, which also drops trap documents
    like the expired STNK lama.
    """
    today = datetime.now(timezone.utc).date()
    out, seen = [], set()
    for doc in store.docs.values():
        if doc["name"].startswith("second-brain-daily-"):
            continue  # our own summary must not feed back into synthesis
        body = doc["text"].replace("\n", " ")
        body = re.sub(r"^#.*?(?<=[.!?])\s+", "", body.lstrip(), count=1) \
            if body.lstrip().startswith("#") else body
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = sent.strip().lstrip("# ").strip()
            if len(sent) < 15 or not DEADLINE_CUE_RE.search(sent):
                continue
            dates = [(m.group(0), _parse_date(m.group(0)), m.start())
                     for m in DATE_RE.finditer(sent)]
            dates = [d for d in dates if d[1]]
            if not dates:
                continue
            # Prefer the date right after a cue; else the last date
            # (start-date ... end-date sentences put the deadline last).
            chosen = dates[-1]
            for raw, parsed, pos in dates:
                if DEADLINE_CUE_RE.search(sent[max(0, pos - 45):pos]):
                    chosen = (raw, parsed, pos)
            raw, parsed, _pos = chosen
            if upcoming_only and parsed < today:
                continue
            key = (parsed.isoformat(), doc["name"])
            if key in seen:
                continue
            seen.add(key)
            out.append({"date": parsed, "date_text": raw,
                        "name": doc["name"], "sentence": sent})
    out.sort(key=lambda d: (d["date"], d["name"]))
    return out


# Generic deadline-synthesis questions ("apa saja tenggat saya",
# "what deadlines do I have", "sebutkan semua tenggat",
# "list all upcoming deadlines", "tenggat apa saja di bulan Maret 2027?")
# ask over the whole corpus; they must list deadlines, not be refused
# because "tenggat" itself is not in a document. A specific subject term
# (paspor, KTP, email, STNK, ...) still blocks synthesis and keeps the
# normal retrieval/refusal gate.
SYNTHESIS_GENERIC = {
    "tenggat", "deadline", "deadlines", "kedaluwarsa", "expired",
    "expiry", "renewal", "perpanjangan", "jatuh", "tempo", "berakhir",
    "berlaku", "tanggal", "date", "dates", "penting", "important",
    "semua", "all", "saja", "daftar", "list", "sebutkan", "tampilkan",
    "tunjukkan", "show", "display", "terdekat", "nearest", "upcoming",
    "mendatang", "next", "coming", "berikutnya", "dokumen", "document",
    "documents", "have", "punya", "ada", "kapan", "when", "bulan",
    "month", "tahun", "year", "selama", "dalam",
}
SYNTHESIS_TRIGGERS = {
    "tenggat", "deadline", "deadlines", "kedaluwarsa", "expired",
    "expiry", "renewal", "perpanjangan", "tempo", "terdekat", "nearest",
    "upcoming", "mendatang", "penting", "important", "dates",
}


def _deadline_month_year_filter(question):
    """(month, year, month_name) named in the question, either may be None."""
    words = re.findall(r"[a-z]+", question.lower())
    month = month_name = None
    for w in words:
        if w in MONTHS:
            month, month_name = MONTHS[w], w.title()
            break
    years = re.findall(r"\b(20\d{2})\b", question)
    return month, (int(years[0]) if years else None), month_name


def is_deadline_synthesis(store, question):
    terms = set(tokenize(question))
    month, year, _name = _deadline_month_year_filter(question)
    # Month/year words are a filter on the list, not a specific subject.
    terms = {t for t in terms if t not in MONTHS
             and not re.fullmatch(r"20\d{2}", t)}
    if not terms or terms - SYNTHESIS_GENERIC:
        return False  # a specific subject -> normal retrieval/refusal
    if not (terms & SYNTHESIS_TRIGGERS):
        return False
    return bool(extract_deadlines(store))


def deadline_synthesis_answer(store, question):
    month, year, month_name = _deadline_month_year_filter(question)
    deadlines = extract_deadlines(store)
    if month is not None:
        deadlines = [d for d in deadlines if d["date"].month == month]
    if year is not None:
        deadlines = [d for d in deadlines if d["date"].year == year]
    deadlines = deadlines[:8]
    english = bool(set(re.findall(r"[a-z]+", question.lower())) &
                   {"what", "deadlines", "deadline", "dates", "have",
                    "list", "all", "upcoming", "show", "display"})
    if (month is not None or year is not None) and not deadlines:
        label = " ".join(x for x in (month_name, str(year) if year else "")
                         if x)
        return {"answer": (f"No deadlines in your documents fall in "
                           f"{label}." if english else
                           f"Tidak ada tenggat di dokumen Anda pada "
                           f"{label}."),
                "engine": "local-deadline-synthesis", "citations": [],
                "refused": False,
                "relevance": {"ok": True, "reason": "deadline_synthesis",
                              "coverage": 1.0, "unknown_terms": []},
                "cached": False}
    lines = []
    for d in deadlines:
        lines.append(f"- {d['date_text']}: {d['sentence']} [{d['name']}]")
    if month is not None or year is not None:
        label = " ".join(x for x in (month_name, str(year) if year else "")
                         if x)
        head = (f"Deadlines in your documents in {label}, soonest first:"
                if english else
                f"Tenggat di dokumen Anda pada {label}, terdekat dulu:")
    else:
        head = ("Upcoming deadlines in your documents, soonest first:"
                if english else
                "Tenggat mendatang di dokumen Anda, terdekat dulu:")
    citations = [{"name": d["name"], "chunk": 0, "quote": d["sentence"],
                  "score": 1.0} for d in deadlines]
    return {"answer": head + "\n" + "\n".join(lines),
            "engine": "local-deadline-synthesis", "citations": citations,
            "refused": False,
            "relevance": {"ok": True, "reason": "deadline_synthesis",
                          "coverage": 1.0, "unknown_terms": []},
            "cached": False}


def chunk_text(text, max_chars=600, overlap=120):
    """Split into overlapping chunks on paragraph/sentence boundaries."""
    text = re.sub(r"\r\n?", "\n", text).strip()
    # Markdown headings become their own paragraph so they never glue
    # onto the first real sentence of a chunk.
    text = re.sub(r"(?m)^(#{1,6}\s+.*)$", r"\1\n", text)
    if not text:
        return []
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            units.append(para)
        else:
            units.extend(s.strip() for s in
                         re.split(r"(?<=[.!?])\s+", para) if s.strip())
    chunks, cur = [], ""
    for unit in units:
        if len(unit) > max_chars:  # hard-split very long unit
            if cur:
                chunks.append(cur)
                cur = ""
            step = max_chars - overlap
            for i in range(0, len(unit), step):
                chunks.append(unit[i:i + max_chars])
            continue
        candidate = f"{cur} {unit}".strip() if cur else unit
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = f"{tail} {unit}".strip()
    if cur:
        chunks.append(cur)
    return chunks


class Store:
    """Documents + chunks, persisted as JSON. Rebuilt BM25 index in memory."""

    def __init__(self, path=STORE_PATH, seed_dir=SEED_DIR):
        self.path = Path(path)
        self.docs = {}          # id -> {id,name,text,source,added_at,updated_at,hash}
        self.changes = []       # [{at, action, name}]
        self.meta = {}
        self._load()
        if seed_dir and Path(seed_dir).is_dir() and (
                not self.docs or self.meta.get("seed_version", 0) < SEED_VERSION):
            # First run, or an older persisted store (e.g. the live Sprite
            # with only the 3 garden seeds): add/update seed docs by name.
            for f in sorted(Path(seed_dir).glob("*.md")) + sorted(Path(seed_dir).glob("*.txt")):
                self.add_document(f.name, f.read_text(encoding="utf-8"),
                                  source="seed", record_change=False)
            self.meta["seed_version"] = SEED_VERSION
            self._save()
        self._reindex()

    def _load(self):
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.docs = data.get("docs", {})
                self.changes = data.get("changes", [])
                self.meta = data.get("meta", {})
            except (ValueError, OSError):
                self.docs, self.changes, self.meta = {}, [], {}

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"docs": self.docs, "changes": self.changes,
                                   "meta": self.meta},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def _reindex(self):
        self.chunks = []        # {doc_id, name, idx, text, tokens}
        for doc in self.docs.values():
            for i, piece in enumerate(chunk_text(doc["text"])):
                self.chunks.append({"doc_id": doc["id"], "name": doc["name"],
                                    "idx": i, "text": piece,
                                    "tokens": tokenize(piece)})
        n = len(self.chunks)
        df = Counter()
        for c in self.chunks:
            df.update(set(c["tokens"]))
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5))
                    for t, d in df.items()}
        self.avg_len = (sum(len(c["tokens"]) for c in self.chunks) / n) if n else 0

    def add_document(self, name, text, source="upload", record_change=True):
        name = (name or "untitled.txt").strip()[:200]
        text = (text or "").strip()
        if not text:
            raise ValueError("document text is empty")
        digest = hashlib.sha256(text.encode()).hexdigest()
        existing = next((d for d in self.docs.values() if d["name"] == name), None)
        if existing and existing["hash"] == digest:
            return existing, "unchanged"
        if existing:
            existing.update(text=text, source=source, hash=digest,
                            updated_at=now_iso())
            action, doc = "updated", existing
        else:
            doc = {"id": uuid.uuid4().hex[:12], "name": name, "text": text,
                   "source": source, "hash": digest,
                   "added_at": now_iso(), "updated_at": now_iso()}
            self.docs[doc["id"]] = doc
            action = "added"
        if record_change:
            self.changes.append({"at": now_iso(), "action": action, "name": name})
            self.changes = self.changes[-200:]
        self._save()
        self._reindex()
        return doc, action

    def delete_document(self, doc_id):
        doc = self.docs.pop(doc_id, None)
        if doc:
            self.changes.append({"at": now_iso(), "action": "deleted",
                                 "name": doc["name"]})
            self._save()
            self._reindex()
        return doc

    def search(self, query, k=4):
        """BM25 over chunks. Returns [{name, idx, text, score}].

        Query terms are expanded bilingually; date questions boost chunks
        that actually contain a date; a "terbaru/latest" question demotes
        chunks marked lama/old (and vice versa) so trap documents that
        differ only in a number/date lose to the current one.
        """
        q_orig = tokenize(query)
        q = expand_query_terms(q_orig)
        if not q or not self.chunks:
            return []
        date_q = is_date_question(query)
        wants_latest = bool(set(q_orig) & {"terbaru", "latest", "newest"})
        wants_old = bool(set(q_orig) & {"lama", "old"})
        k1, b = 1.5, 0.75
        scored = []
        for c in self.chunks:
            tf = Counter(c["tokens"])
            length = len(c["tokens"]) or 1
            score = 0.0
            for term in q:
                if term not in tf:
                    continue
                denom = tf[term] + k1 * (1 - b + b * length / (self.avg_len or 1))
                score += self.idf.get(term, 0) * tf[term] * (k1 + 1) / denom
            if score <= 0:
                continue
            token_set = set(c["tokens"])
            covered = sum(1 for t in q_orig if term_satisfied(t, token_set))
            score *= 0.6 + 0.4 * (covered / max(len(q_orig), 1))
            if date_q and DATE_RE.search(c["text"]):
                score *= 1.6
            if wants_latest and token_set & {"lama", "old"} \
                    and not token_set & {"terbaru", "latest"}:
                score *= 0.35
            if wants_old and token_set & {"terbaru", "latest"} \
                    and not token_set & {"lama", "old"}:
                score *= 0.35
            scored.append({**{kk: c[kk] for kk in ("doc_id", "name", "idx", "text")},
                           "score": round(score, 4)})
        scored.sort(key=lambda r: -r["score"])
        # Prefer diversity: at most 2 chunks per document in the top-k.
        picked, per_doc = [], Counter()
        for r in scored:
            if per_doc[r["name"]] >= 2:
                continue
            picked.append(r)
            per_doc[r["name"]] += 1
            if len(picked) >= k:
                break
        return picked

    def daily_summary(self):
        today = datetime.now(timezone.utc).date().isoformat()
        todays = [c for c in self.changes if c["at"].startswith(today)]
        lines = [f"# Second Brain — daily summary {today}", ""]
        if todays:
            lines.append("## What changed today")
            lines += [f"- {c['action']}: {c['name']} ({c['at'][11:19]} UTC)"
                      for c in todays]
        else:
            lines.append("## What changed today")
            lines.append("- No document changes recorded today.")
        deadlines = extract_deadlines(self)
        lines += ["", "## Upcoming deadlines"]
        if deadlines:
            lines += [f"- **{d['date_text']}** — {d['sentence']} "
                      f"[{d['name']}]" for d in deadlines]
        else:
            lines.append("- No upcoming deadlines found in the documents.")
        lines += ["", f"## Library ({len(self.docs)} documents, "
                      f"{len(self.chunks)} chunks)"]
        for doc in sorted(self.docs.values(), key=lambda d: d["name"]):
            first = re.split(r"(?<=[.!?])\s+", doc["text"].replace("\n", " "))[0]
            lines.append(f"- **{doc['name']}** ({doc['source']}): {first[:180]}")
        return "\n".join(lines) + "\n"


def assess_relevance(store, question, hits):
    """Decide answer vs honest refusal.

    Refuse when: no hits; any original question term appears nowhere in
    the corpus (itself or a synonym) — the passport case, where other
    terms hit but the asked-for fact does not exist; best-hit coverage
    of question terms is low; or the best score is weak.
    """
    q_orig = tokenize(question)
    if not hits or not q_orig:
        return {"ok": False, "reason": "no_hits", "coverage": 0.0,
                "unknown_terms": q_orig}
    vocab = set(store.idf)
    unknown = [t for t in q_orig if not term_satisfied(t, vocab)]
    if unknown:
        return {"ok": False, "reason": "unknown_terms", "coverage": 0.0,
                "unknown_terms": unknown}
    best_tokens = set(tokenize(hits[0]["text"]))
    coverage = (sum(1 for t in q_orig if term_satisfied(t, best_tokens))
                / len(q_orig))
    if coverage < MIN_BEST_COVERAGE:
        return {"ok": False, "reason": "low_coverage",
                "coverage": round(coverage, 3), "unknown_terms": []}
    if hits[0]["score"] < MIN_BEST_SCORE:
        return {"ok": False, "reason": "low_score",
                "coverage": round(coverage, 3), "unknown_terms": []}
    return {"ok": True, "reason": "ok", "coverage": round(coverage, 3),
            "unknown_terms": []}


def refusal_answer(question):
    words = set(re.findall(r"[a-z]+", question.lower()))
    if words & {"apa", "kapan", "siapa", "berapa", "dimana", "bagaimana",
                "apakah", "nomor", "paspor", "dokumen"}:
        return ("Tidak tahu — itu tidak ada di dokumen yang tersimpan. "
                "Saya tidak akan mengarang; tambahkan dokumen yang "
                "memuatnya lalu tanya lagi.")
    return ("I don't know — that is not in the stored documents. "
            "I won't make it up; add a document that covers it and "
            "ask again.")


def extractive_answer(question, hits):
    """Deterministic answer: best-matching sentences, each cited.

    Date questions prefer sentences containing an actual date, and
    multi-document questions keep at least one sentence per top document
    so cross-document date synthesis answers with both dates cited.
    """
    if not hits:
        return refusal_answer(question)
    qterms = set(expand_query_terms(tokenize(question)))
    date_q = is_date_question(question)
    sentences = []
    for hit in hits:
        body = hit["text"].replace("\n", " ")
        if body.lstrip().startswith("#"):
            # Drop the glued-on markdown heading (and the first sentence
            # it merged with) so answers never start mid-heading.
            body = re.sub(r"^#.*?(?<=[.!?])\s+", "", body.lstrip(), count=1)
        for sent in re.split(r"(?<=[.!?])\s+", body):
            sent = sent.strip().lstrip("# ").strip()
            if len(sent) < 15 or sent.startswith("#"):
                continue
            overlap = len(qterms & set(tokenize(sent)))
            has_date = bool(DATE_RE.search(sent))
            rank = overlap + (2 if date_q and has_date else 0)
            sentences.append((rank, overlap, hit["score"], sent, hit["name"]))
    sentences.sort(key=lambda s: (-s[0], -s[2]))
    # Only documents scoring near the best may contribute a sentence, so a
    # demoted trap document (STNK lama) never gets quoted next to the
    # current one, while genuine cross-document synthesis still can.
    best_score = max(h["score"] for h in hits) or 1
    eligible = {h["name"] for h in hits if h["score"] >= 0.6 * best_score}
    chosen, seen, docs_used = [], set(), set()
    # First pass: best sentence per document (synthesis across documents).
    for rank, overlap, _score, sent, name in sentences:
        if sent in seen or name in docs_used or overlap == 0:
            continue
        if name not in eligible:
            continue
        if date_q and not DATE_RE.search(sent) and len(chosen) >= 1:
            continue
        chosen.append(f"{sent} [{name}]")
        seen.add(sent)
        docs_used.add(name)
        if len(chosen) >= 3:
            break
    # Second pass: fill only from eligible documents. A single cited
    # sentence is a complete answer; never pad it with a trap document.
    if len(chosen) < 2 and not (date_q and chosen
                                 and DATE_RE.search(chosen[0])):
        for rank, overlap, _score, sent, name in sentences:
            if sent in seen or overlap == 0 or name not in eligible:
                continue
            chosen.append(f"{sent} [{name}]")
            seen.add(sent)
            if len(chosen) >= 2:
                break
    if not chosen:
        top = hits[0]
        return f"{top['text'][:400]} [{top['name']}]"
    return " ".join(chosen)


def http_json(url, payload=None, headers=None, timeout=20, raw=None,
              content_type="application/json"):
    data = raw if raw is not None else (
        json.dumps(payload).encode() if payload is not None else None)
    req = urllib.request.Request(url, data=data, headers={
        "Content-Type": content_type, "User-Agent": "second-brain-in-a-box/1.0",
        **(headers or {})}, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8", "replace")
        return json.loads(body) if body.strip() else {}


def model_answer(question, hits):
    """One logical OpenRouter call (free GLM first). Returns (text, model)
    or (None, None). Retries the next free model only on failure, so a
    healthy question costs exactly one request against the 50/day quota."""
    if not (OPENROUTER_KEY or os.environ.get("OPENROUTER_BASE_URL")):
        return None, None
    context = "\n\n".join(f"[{h['name']} chunk {h['idx']}]\n{h['text']}"
                          for h in hits)
    prompt = (
        "You are a personal second-brain agent. Answer the question using ONLY "
        "the document excerpts below. Cite every fact with the exact file name "
        "in square brackets, e.g. [notes.md]. If the excerpts do not contain "
        "the answer, say so plainly. Be concise (max 120 words).\n\n"
        f"EXCERPTS:\n{context}\n\nQUESTION: {question}")
    headers = {"Authorization": f"Bearer {OPENROUTER_KEY}"} if OPENROUTER_KEY else {}
    for model in OPENROUTER_MODELS:
        try:
            out = http_json(f"{OPENROUTER_BASE}/chat/completions",
                            {"model": model, "temperature": 0.2,
                             "messages": [{"role": "user", "content": prompt}]},
                            headers=headers, timeout=MODEL_TIMEOUT)
            text = out["choices"][0]["message"]["content"].strip()
            if text:
                return text, model
        except Exception:
            continue
    return None, None


# --- Box (optional) -------------------------------------------------------
BOX_GATEWAY = "sprite.internal" in BOX_API  # Sprites connector holds the credential

def _box_headers():
    return {"Authorization": f"Bearer {BOX_TOKEN}"} if BOX_TOKEN else {}

def box_sync(store):
    """Pull text-like files from a Box folder into the store."""
    if not (BOX_TOKEN or BOX_GATEWAY):
        return {"ok": False, "error": "BOX_ACCESS_TOKEN not set"}
    headers = _box_headers()
    listing = http_json(
        f"{BOX_API}/folders/{BOX_FOLDER_ID}/items?fields=id,name,type,size&limit=200",
        headers=headers)
    imported = []
    for item in listing.get("entries", []):
        if item.get("type") != "file":
            continue
        name = item.get("name", "")
        if not name.lower().endswith((".txt", ".md", ".markdown", ".csv", ".json")):
            continue
        req = urllib.request.Request(
            f"{BOX_API}/files/{item['id']}/content", headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            text = resp.read().decode("utf-8", "replace")
        _doc, action = store.add_document(name, text, source="box")
        imported.append({"name": name, "action": action})
        pinecone_upsert(_doc)
    return {"ok": True, "imported": imported}


def box_write_summary(store):
    if not (BOX_TOKEN or BOX_GATEWAY):
        return {"ok": False, "error": "BOX_ACCESS_TOKEN not set"}
    name = f"second-brain-daily-{datetime.now(timezone.utc).date().isoformat()}.md"
    boundary = uuid.uuid4().hex
    attrs = json.dumps({"name": name, "parent": {"id": BOX_FOLDER_ID}})
    body = (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"attributes\"\r\n\r\n"
        f"{attrs}\r\n--{boundary}\r\nContent-Disposition: form-data; "
        f"name=\"file\"; filename=\"{name}\"\r\nContent-Type: text/markdown\r\n\r\n"
        f"{store.daily_summary()}\r\n--{boundary}--\r\n").encode()
    try:
        out = http_json(f"{BOX_UPLOAD}/files/content", raw=body,
                        headers=_box_headers(),
                        content_type=f"multipart/form-data; boundary={boundary}")
    except Exception:
        # Same-day summary already in Box: replace its content in place.
        listing = http_json(
            f"{BOX_API}/folders/{BOX_FOLDER_ID}/items?fields=id,name,type&limit=200",
            headers=_box_headers())
        fid = next((i["id"] for i in listing.get("entries", [])
                    if i.get("name") == name and i.get("type") == "file"), None)
        if not fid:
            raise
        out = http_json(f"{BOX_UPLOAD}/files/{fid}/content", raw=body,
                        headers=_box_headers(),
                        content_type=f"multipart/form-data; boundary={boundary}")
    return {"ok": True, "file": name, "box": out}


# --- Pinecone (optional, integrated-embedding records API) ----------------
# NOTE: implemented against Pinecone's documented records API for indexes
# with integrated embedding. Not yet verified against a live index — see
# README "Honest limits". Every call is best-effort; local BM25 is primary.
def pinecone_upsert(doc):
    if not (PINECONE_KEY and PINECONE_HOST):
        return {"ok": False, "skipped": True}
    try:
        lines = []
        for i, piece in enumerate(chunk_text(doc["text"])):
            lines.append(json.dumps({
                "_id": f"{doc['id']}-{i}", "text": piece,
                "name": doc["name"], "chunk": i}))
        http_json(f"{PINECONE_HOST}/records/namespaces/{PINECONE_NAMESPACE}/upsert",
                  raw=("\n".join(lines)).encode(),
                  headers={"Api-Key": PINECONE_KEY},
                  content_type="application/x-ndjson")
        return {"ok": True, "records": len(lines)}
    except Exception as exc:  # never break ingest on Pinecone
        return {"ok": False, "error": str(exc)[:200]}


def pinecone_search(question, k=4):
    if not (PINECONE_KEY and PINECONE_HOST):
        return []
    try:
        out = http_json(
            f"{PINECONE_HOST}/records/namespaces/{PINECONE_NAMESPACE}/search",
            {"query": {"inputs": {"text": question}, "top_k": k},
             "fields": ["text", "name", "chunk"]},
            headers={"Api-Key": PINECONE_KEY}, timeout=5)
        hits = []
        for h in out.get("result", {}).get("hits", []):
            f = h.get("fields", {})
            if f.get("text"):
                hits.append({"name": f.get("name", "pinecone"),
                             "idx": f.get("chunk", 0), "text": f["text"],
                             "score": h.get("_score", 0), "doc_id": h.get("_id", "")})
        return hits
    except Exception:
        return []


def connector_status(store):
    return {
        "local_bm25": {"ready": True, "documents": len(store.docs),
                       "chunks": len(store.chunks)},
        "openrouter_glm": {
            "configured": bool(OPENROUTER_KEY or os.environ.get("OPENROUTER_BASE_URL")),
            "models": OPENROUTER_MODELS,
            "note": "free :free models, 50 req/day on a never-paid account; "
                    "max 1 model call per question, answers cached"},
        "box": {"configured": bool(BOX_TOKEN or BOX_GATEWAY), "folder_id": BOX_FOLDER_ID},
        "pinecone": {"configured": bool(PINECONE_KEY and PINECONE_HOST),
                     "namespace": PINECONE_NAMESPACE,
                     "note": "records API, not yet verified against a live index"},
    }


def answer_question(store, question):
    question = (question or "").strip()
    if not question:
        raise ValueError("question is empty")
    cache_key = hashlib.sha256(
        (question.lower() + "|" + ",".join(sorted(
            d["hash"] for d in store.docs.values()))).encode()).hexdigest()
    if cache_key in _answer_cache:
        return {**_answer_cache[cache_key], "cached": True}
    if is_deadline_synthesis(store, question):
        result = deadline_synthesis_answer(store, question)
        _answer_cache[cache_key] = result
        return result
    hits = store.search(question, k=5)
    relevance = assess_relevance(store, question, hits)
    if not relevance["ok"]:
        result = {"answer": refusal_answer(question),
                  "engine": "local-bm25-refusal", "citations": [],
                  "refused": True, "relevance": relevance, "cached": False}
        _answer_cache[cache_key] = result
        return result
    pine_hits = pinecone_search(question, k=4)
    seen = {(h["name"], h["idx"]) for h in hits}
    hits = hits + [h for h in pine_hits if (h["name"], h["idx"]) not in seen]
    hits = hits[:5]
    best_score = max(h["score"] for h in hits) or 1
    citations = [{"name": h["name"], "chunk": h["idx"],
                  "quote": h["text"][:500], "score": h["score"]}
                 for h in hits if h["score"] >= 0.6 * best_score]
    text, model = model_answer(question, hits)
    if text:
        result = {"answer": text, "engine": f"openrouter:{model}",
                  "citations": citations, "refused": False,
                  "relevance": relevance, "cached": False}
    else:
        result = {"answer": extractive_answer(question, hits),
                  "engine": "local-bm25-extractive",
                  "citations": citations, "refused": False,
                  "relevance": relevance, "cached": False}
    _answer_cache[cache_key] = result
    return result


UI = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Second Brain in a Box</title><style>
:root{--bg:#0f1420;--card:#1a2233;--ink:#e8ecf4;--mut:#93a1b8;--acc:#ffb347;--acc2:#5eead4}
*{box-sizing:border-box}body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--ink)}
.wrap{max-width:980px;margin:0 auto;padding:28px 18px 60px}
h1{font-size:34px;margin:0}h1 .box{color:var(--acc)}.sub{color:var(--mut);margin:6px 0 22px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid #26314a;border-radius:14px;padding:18px}
.card h2{margin:0 0 12px;font-size:16px;letter-spacing:.04em;text-transform:uppercase;color:var(--acc2)}
input,textarea,button{width:100%;border-radius:9px;border:1px solid #33415e;background:#111827;color:var(--ink);padding:10px 12px;font:inherit;margin-bottom:10px}
button{background:var(--acc);color:#1a1206;font-weight:700;border:0;cursor:pointer}button:hover{filter:brightness(1.08)}
button.ghost{background:#24304a;color:var(--ink)}
.doc{display:flex;justify-content:space-between;gap:8px;padding:8px 0;border-bottom:1px solid #26314a;font-size:14px}
.badge{font-size:11px;color:#0f1420;background:var(--acc2);border-radius:20px;padding:2px 8px;font-weight:700}
#answer{white-space:pre-wrap;line-height:1.55;background:#111827;border-radius:10px;padding:14px;min-height:70px}
.cite{border-left:3px solid var(--acc);padding:6px 12px;margin:10px 0;color:#cfd8ea;font-size:14px;background:#141c2d}
.cite b{color:var(--acc)}small{color:var(--mut)}pre{white-space:pre-wrap;font-size:13px;color:#cfd8ea}
.pill{display:inline-block;margin:0 6px 6px 0;padding:4px 10px;border:1px solid #33415e;border-radius:20px;font-size:12px}
.on{color:var(--acc2)}.off{color:var(--mut)}
</style></head><body><div class="wrap">
<h1>🧠 Second Brain <span class="box">in a Box</span></h1>
<p class="sub">Your documents, remembered. Ask anything — every answer cites the exact file it came from. Runs on a Fly.io Sprite; works even with zero API keys.</p>
<div id="status"></div>
<div class="grid">
<section class="card"><h2>Ask your brain</h2>
<input id="q" placeholder="e.g. What is the emergency irrigation valve code?">
<button onclick="ask()">Ask</button>
<div id="answer">Try the question above — the answer lives in only one of the seed documents.</div>
<div id="cites"></div></section>
<section class="card"><h2>Documents</h2><div id="docs"></div>
<h2 style="margin-top:18px">Add a document</h2>
<input id="name" placeholder="file name, e.g. notes.md">
<textarea id="text" rows="5" placeholder="Paste text here…"></textarea>
<input type="file" id="file" accept=".txt,.md,.markdown,.csv,.json">
<button onclick="add()">Add to brain</button>
<button class="ghost" onclick="boxSync()">Sync from Box</button></section>
<section class="card"><h2>What changed today</h2><pre id="summary">…</pre>
<button class="ghost" onclick="summaryToBox()">Write summary back to Box</button></section>
<section class="card"><h2>How it works</h2>
<p><small>Documents are chunked and indexed locally with BM25, so recall never dies on a quota. Box supplies the files and receives the on-demand “what changed today” summary. Optional integrations, only when configured and verified: one free GLM call (OpenRouter <code>z-ai/glm-5.3:free</code>) can phrase answers, and Pinecone can mirror chunks for semantic search.</small></p>
</section></div></div><script>
const $=id=>document.getElementById(id);
async function j(url,opt){const r=await fetch(url,opt);const d=await r.json();if(!r.ok)throw new Error(d.error||r.status);return d}
async function refresh(){
 const s=await j('/api/status');
 $('status').innerHTML=Object.entries(s).map(([k,v])=>{
  const on=v.ready||v.configured;return `<span class="pill ${on?'on':'off'}">${on?'●':'○'} ${k.replaceAll('_',' ')}</span>`}).join('');
 const docs=await j('/api/docs');
 $('docs').innerHTML=docs.documents.map(d=>`<div class="doc"><span>${d.name}</span><span class="badge">${d.source}</span></div>`).join('')||'<small>No documents yet.</small>';
 $('summary').textContent=(await j('/api/summary')).summary;
}
async function ask(){
 $('answer').textContent='Thinking…';$('cites').innerHTML='';
 try{const d=await j('/api/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:$('q').value})});
 $('answer').textContent=d.answer+`\\n\\n— engine: ${d.engine}${d.cached?' (cached)':''}`;
 $('cites').innerHTML=d.citations.map(c=>`<div class="cite"><b>${c.name}</b> · chunk ${c.chunk}<br>“${c.quote}”</div>`).join('');
 }catch(e){$('answer').textContent='Error: '+e.message}}
$('q').addEventListener('keydown',e=>{if(e.key==='Enter')ask()});
$('file').addEventListener('change',async e=>{const f=e.target.files[0];if(!f)return;$('name').value=f.name;$('text').value=await f.text()});
async function add(){try{await j('/api/docs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:$('name').value,text:$('text').value})});$('text').value='';refresh()}catch(e){alert(e.message)}}
async function boxSync(){try{const d=await j('/api/box/sync',{method:'POST'});alert(JSON.stringify(d));refresh()}catch(e){alert(e.message)}}
async function summaryToBox(){try{const d=await j('/api/summary/box',{method:'POST'});alert(JSON.stringify(d))}catch(e){alert(e.message)}}
refresh();
</script></body></html>"""


def make_handler(store):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, content_type="application/json"):
            raw = body if isinstance(body, bytes) else (
                json.dumps(body, ensure_ascii=False).encode()
                if content_type == "application/json" else body.encode())
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _body_json(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length > 5_000_000:
                raise ValueError("body too large (max 5 MB)")
            raw = self.rfile.read(length) if length else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_GET(self):
            try:
                if self.path == "/":
                    self._send(200, UI, "text/html; charset=utf-8")
                elif self.path in ("/api/health", "/api/warmup"):
                    # Lightweight wake-up probe: hit this before recording
                    # the demo so a sleeping Sprite is already warm.
                    self._send(200, {"ok": True, "service": "second-brain-in-a-box",
                                     "documents": len(store.docs),
                                     "chunks": len(store.chunks), "time": now_iso()})
                elif self.path == "/api/status":
                    self._send(200, connector_status(store))
                elif self.path == "/api/docs":
                    docs = [{k: d[k] for k in ("id", "name", "source", "added_at",
                                                "updated_at")}
                            for d in sorted(store.docs.values(),
                                            key=lambda d: d["name"])]
                    self._send(200, {"documents": docs})
                elif self.path == "/api/summary":
                    self._send(200, {"summary": store.daily_summary()})
                else:
                    self._send(404, {"error": "not found"})
            except Exception as exc:
                self._send(500, {"error": str(exc)[:300]})

        def do_POST(self):
            try:
                if self.path == "/api/ask":
                    data = self._body_json()
                    self._send(200, answer_question(store, data.get("question", "")))
                elif self.path == "/api/docs":
                    data = self._body_json()
                    doc, action = store.add_document(data.get("name", ""),
                                                     data.get("text", ""))
                    pine = pinecone_upsert(doc)
                    _answer_cache.clear()
                    self._send(201, {"id": doc["id"], "name": doc["name"],
                                     "action": action, "pinecone": pine})
                elif self.path == "/api/box/sync":
                    self._body_json()
                    result = box_sync(store)
                    _answer_cache.clear()
                    self._send(200 if result["ok"] else 400, result)
                elif self.path == "/api/summary/box":
                    self._body_json()
                    result = box_write_summary(store)
                    self._send(200 if result["ok"] else 400, result)
                else:
                    self._send(404, {"error": "not found"})
            except ValueError as exc:
                self._send(400, {"error": str(exc)})
            except Exception as exc:
                self._send(500, {"error": str(exc)[:300]})

        def do_DELETE(self):
            if self.path.startswith("/api/docs/"):
                doc = store.delete_document(self.path.rsplit("/", 1)[-1])
                _answer_cache.clear()
                self._send(200 if doc else 404,
                           {"deleted": doc["name"]} if doc else {"error": "not found"})
            else:
                self._send(404, {"error": "not found"})

    return Handler


def main():
    store = Store()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), make_handler(store))
    print(f"Second Brain in a Box on 0.0.0.0:{PORT} "
          f"({len(store.docs)} docs, {len(store.chunks)} chunks)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
