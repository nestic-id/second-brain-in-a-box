# 🧠 Second Brain in a Box

A personal agent for **Fly.io Hack-mas** (26 Dec 2026 – 1 Jan 2027): it eats
your documents (from a Box folder, upload, or paste), indexes them locally,
answers questions with **exact file citations**, synthesizes deadlines across
documents, and writes a "what changed today" summary back to Box. It runs on
a Fly.io **Sprite**. The Box Sprites connector is verified end-to-end in the
live demo; OpenRouter and Pinecone integrations are implemented as optional
connectors but are not yet claimed as live.

**The demo never dies on a quota.** Retrieval is deterministic local BM25 and
answers fall back to extractive, cited sentences with **zero API keys**. When
OpenRouter is configured, exactly **one** free GLM call per question
(`z-ai/glm-5.3:free`, 50 req/day on a never-paid account) can phrase the
answer over the retrieved excerpts; answers are cached.

Verified in the live demo: verbatim citations, a latest-vs-old document trap,
bilingual honest refusal (5/5 in retest), free-form cross-document deadline
synthesis, a deadline-bearing daily summary, and Box write-back plus sync.

Stdlib-only Python 3.11+ — no pip installs, so Sprite deploy is just copying
files.

## Run locally

```bash
cd second-brain-in-a-box
python3 app.py            # http://localhost:8080  (PORT env to change)
python3 -m unittest discover -s tests -v
```

Eleven fictional seed documents load automatically (garden meeting note,
operations memo, volunteer roster, plus Indonesian demo documents: latest
STNK, an old-STNK trap document with a different date, insurance policy,
house rental contract, UMKM invoice, fridge warranty, child immunization
record, and family notes — each marked fictional). Ask:
*"What is the emergency irrigation valve code?"* — the answer (4271) exists
only in document 2, and the citation proves it. Ask *"Apa nomor paspor
koordinator kebun?"* and it honestly refuses: no passport exists in the
documents, so it says it doesn't know instead of quoting an irrelevant
sentence. Ask *"Kapan masa berlaku pajak STNK terbaru Rina?"* and it picks
the latest STNK (14 Maret 2027), not the old trap document (2026).

## Deploy to a Fly.io Sprite

Free plan, **no card**: a new Fly account gets $1 credit for 7 days, up to
3 Sprites — a mostly-sleeping demo Sprite fits easily. Do **not** add a card
unless you mean it: exceeding $5/month on the card path auto-upgrades the
org and bills the whole month from the first cent.

```bash
fly auth login                                   # flyctl v0.5.34+
fly sprites create -o <your-org> second-brain --skip-console

# push the code (tarball keeps it one file)
tar czf /tmp/second-brain.tgz --exclude data --exclude __pycache__ .
fly sprites file push -o <your-org> -s second-brain /tmp/second-brain.tgz /tmp/second-brain.tgz

# unpack + register the persistent HTTP service on port 8080
fly sprites exec -o <your-org> -s second-brain -- sh -lc \
  'mkdir -p ~/second-brain && tar xzf /tmp/second-brain.tgz -C ~/second-brain'
fly sprites services register -o <your-org> second-brain http \
  --port 8080 --protocol http --restart always -- \
  sh -lc 'cd ~/second-brain && PORT=8080 python3 app.py'

fly sprites url -o <your-org> second-brain       # https://second-brain-ORGCODE.sprites.app/
fly sprites config update -o <your-org> second-brain --url-auth public
```

Then open the URL, run the 60-second demo below, and verify from outside
before recording.

### Connectors (set up once in the Fly dashboard)

Sprites connectors hold credentials in Fly's control plane — keys never enter
the Sprite; the Sprite calls the connector URL. Set these up per connector
in the dashboard and grant access to this Sprite by label/name:

- **Box** (partner, verified live): connect Box in the Fly dashboard, grant
  the Sprite access, and point `BOX_API_BASE` / `BOX_UPLOAD_BASE` at the
  Sprites connector gateway. A direct `BOX_ACCESS_TOKEN` also works.
- **OpenRouter** (optional, not yet live in this demo): point
  `OPENROUTER_BASE_URL` at the connector endpoint and leave
  `OPENROUTER_API_KEY` empty, or set a direct key as a Sprite env var.
- **Pinecone** (optional, not yet live in this demo): set
  `PINECONE_API_KEY` + `PINECONE_INDEX_HOST` for an integrated-embedding
  index; chunks are mirrored via the records API and semantic hits merge
  with local BM25 results.

## Environment variables

See `.env.example`. All optional:

| Var | Purpose |
|---|---|
| `PORT` | Listen port (default 8080, binds 0.0.0.0) |
| `DATA_DIR` | Where `store.json` persists (default `./data`) |
| `OPENROUTER_API_KEY` | Direct OpenRouter key (skip if using the Fly connector URL) |
| `OPENROUTER_BASE_URL` | API base or Sprites connector endpoint |
| `OPENROUTER_MODELS` | Ordered free-model fallback list |
| `BOX_ACCESS_TOKEN`, `BOX_FOLDER_ID` | Direct Box token (not needed with connector gateway) |
| `BOX_API_BASE`, `BOX_UPLOAD_BASE` | Box API or Sprites connector gateway endpoints |
| `PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, `PINECONE_NAMESPACE` | Pinecone mirror + semantic search |
| `MODEL_TIMEOUT_SECONDS` | Optional model call timeout (default 12) |

## Architecture

```
Box folder ──sync──┐
upload / paste ────┼─► chunker ─► local BM25 index ─► top excerpts ─► cited extractive answer
seed docs ─────────┘        ├────► optional Pinecone mirror          └─► optional 1× GLM phrasing
change log + deadlines ─► "what changed today" summary ─► written back to Box
```

- `app.py` — everything: store, chunking, BM25, extractive answers,
  OpenRouter/Box/Pinecone clients, HTTP API, embedded web UI.
- `seed/` — 11 interrelated fictional demo documents (incl. trap pair).
- `tests/test_app.py` — unittest: chunking, retrieval, citation, no-key
  fallback, persistence, HTTP health/ask/status/docs.
- API: `GET /`, `/api/health`, `/api/warmup` (lightweight Sprite wake-up
  probe — hit it before recording so a sleeping Sprite is warm),
  `/api/status`, `/api/docs`, `/api/summary`;
  `POST /api/ask`, `/api/docs`, `/api/box/sync`, `/api/summary/box`;
  `DELETE /api/docs/<id>`.

## Honest limits

- **Box is live; OpenRouter and Pinecone are not yet claimed.** On 27 Dec
  2026 the Box connector was verified from inside the Sprite: the folder is
  readable, the deadline-bearing summary is written to Box, and sync pulls
  it back. Do **not** claim Pinecone indexing or GLM phrasing until each is
  verified end-to-end. Proven today: public UI, local BM25 retrieval with
  exact citations, deadline synthesis, honest refusal, zero-key fallback,
  and Box sync/write-back.
- **Refusal behaviour:** if a question's key term appears nowhere in the
  corpus, or best-hit coverage/score is weak, the agent answers "Tidak
  tahu / I don't know" with no citations rather than quoting an
  irrelevant low-score sentence. Date questions boost chunks containing
  real dates and can synthesize across documents, each date cited.
- **OpenRouter/Pinecone dashboard setup is not yet verified live.** Each
  integration is env-configured and independently optional; local BM25 is
  always primary.
- **Pinecone path is implemented against the documented records API**
  (integrated embedding). A free Starter index exists, but the app path is
  **not yet verified against that live index**. Every Pinecone call is
  best-effort.
- Citations name the source file and chunk; they are not yet clickable Box
  links. The summary is generated on demand, not by a proven nightly job.
- Box sync imports text-like files (.txt/.md/.csv/.json); PDFs/images are
  skipped, not OCR'd.
- Free OpenRouter quota is 50 requests/day; the app spends at most one
  model call per uncached question and degrades to cited extractive answers.

## 60-second demo script

0. Before recording: `curl https://<sprite>/api/warmup` so the Sprite is
   awake (cold start caused >60s first answers in review).
1. (0–10s) Open the Sprite URL. "This is my second brain, living on a Fly
   Sprite. Eleven documents are already inside."
2. (10–22s) Ask: *"Apa nomor paspor koordinator kebun?"* It refuses:
   "Tidak tahu — itu tidak ada di dokumen." "It would rather admit
   ignorance than invent a passport number."
3. (22–38s) Ask: *"Kapan masa berlaku pajak STNK terbaru Rina?"* Answer
   14 Maret 2027 citing `[04-stnk-terbaru.md]` — not the old trap
   document's 2026 date. Then the valve-code question (4271, cited).
4. (38–50s) Ask the cross-document date question (STNK + rental contract
   end dates), both dates cited from their own files.
5. (50–60s) Show "What changed today", its upcoming-deadlines section, and
   connector status honestly: Box live, local BM25 always on, and
   Pinecone/GLM only claimed once verified.

## Submission description (draft, 1–2 sentences)

> Second Brain in a Box is a personal agent on a Fly.io Sprite that syncs
> documents from Box, indexes them locally, answers with exact file
> citations, refuses when the documents do not know, and synthesizes
> deadlines across files. It writes a deadline-bearing "what changed today"
> summary back to Box, while deterministic no-key retrieval keeps recall
> alive without a model quota.

## Method note (JEJAK)

Built 27 Dec 2026. SUPERAGENT V10 router run by the lead agent:
PRIMARY `ai-builder`, SUPPORTING `infra-deploy`, both read in full before
the build. Connector and Sprite research was checked against official
Fly/OpenRouter/Box/Pinecone pages on 27 Dec 2026.

## License

MIT — see `LICENSE`.
