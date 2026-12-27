import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app  # noqa: E402


def fresh_store(tmp):
    return app.Store(path=Path(tmp) / "store.json",
                     seed_dir=Path(app.BASE) / "seed")


class ChunkingTest(unittest.TestCase):
    def test_chunks_respect_limit_and_keep_content(self):
        text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(6))
        chunks = app.chunk_text(text, max_chars=300)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(c) <= 460 for c in chunks))  # overlap tail ok
        self.assertIn("Paragraph 0", chunks[0])

    def test_empty_text(self):
        self.assertEqual(app.chunk_text("   "), [])


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = fresh_store(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_seed_docs_loaded(self):
        self.assertEqual(len(self.store.docs), 11)

    def test_fact_only_in_second_doc_is_found_first(self):
        hits = self.store.search("What is the emergency irrigation valve code?")
        self.assertTrue(hits)
        self.assertEqual(hits[0]["name"], "02-garden-operations-memo.md")
        self.assertIn("4271", hits[0]["text"])

    def test_answer_cites_exact_file_without_any_key(self):
        self.assertFalse(app.OPENROUTER_KEY)  # test env has no key
        result = app.answer_question(
            self.store, "What is the emergency irrigation valve code?")
        self.assertEqual(result["engine"], "local-bm25-extractive")
        self.assertIn("4271", result["answer"])
        self.assertIn("[02-garden-operations-memo.md]", result["answer"])
        self.assertTrue(result["citations"])
        self.assertIn("4271", result["citations"][0]["quote"])

    def test_unknown_question_is_honest(self):
        result = app.answer_question(self.store, "quantum chromodynamics lattice")
        self.assertTrue(result["refused"])
        self.assertIn("don't know", result["answer"])
        self.assertEqual(result["citations"], [])

    def test_passport_question_is_refused_without_citations(self):
        # "paspor" appears nowhere in the seed; other terms hit, but the
        # asked-for fact does not exist, so no cited non-answer.
        result = app.answer_question(
            self.store, "Apa nomor paspor koordinator kebun?")
        self.assertTrue(result["refused"])
        self.assertIn("Tidak tahu", result["answer"])
        self.assertEqual(result["citations"], [])
        self.assertEqual(result["relevance"]["unknown_terms"], ["paspor"])

    def test_trap_similar_stnk_picks_latest_document(self):
        result = app.answer_question(
            self.store, "Kapan masa berlaku pajak STNK terbaru Rina?")
        self.assertFalse(result["refused"])
        self.assertIn("14 Maret 2027", result["answer"])
        self.assertNotIn("14 Maret 2026", result["answer"])
        self.assertIn("[04-stnk-terbaru.md]", result["answer"])
        self.assertEqual([c["name"] for c in result["citations"]],
                         ["04-stnk-terbaru.md"])

    def test_cross_document_date_synthesis(self):
        result = app.answer_question(
            self.store,
            "Kapan masa berlaku pajak STNK terbaru dan kapan kontrak "
            "sewa rumah berakhir?")
        self.assertFalse(result["refused"])
        self.assertIn("14 Maret 2027", result["answer"])
        self.assertIn("[04-stnk-terbaru.md]", result["answer"])
        self.assertIn("31 Maret 2028", result["answer"])
        self.assertIn("[07-kontrak-sewa-rumah.md]", result["answer"])

    def test_indonesian_suffix_and_premium_question(self):
        result = app.answer_question(
            self.store, "Kapan polis asuransi berakhir dan berapa preminya?")
        self.assertFalse(result["refused"])
        self.assertIn("31 Januari 2027", result["answer"])
        self.assertIn("[06-polis-asuransi.md]", result["answer"])

    def test_deadline_synthesis_formulations(self):
        # Zerodot re-test: generic deadline synthesis was refused with
        # unknown_terms ("tenggat"/"deadlines") in 4 natural phrasings.
        for question in (
                "Apa saja tenggat di dokumen saya?",
                "What deadlines do I have in my documents?",
                "Sebutkan semua tanggal penting di dokumen saya",
                "Jatuh tempo terdekat apa?"):
            result = app.answer_question(self.store, question)
            self.assertFalse(result["refused"], question)
            self.assertIn("14 Maret 2027", result["answer"], question)
            self.assertIn("[04-stnk-terbaru.md]", result["answer"], question)
            self.assertIn("31 Maret 2028", result["answer"], question)
            self.assertIn("[07-kontrak-sewa-rumah.md]",
                          result["answer"], question)
            self.assertTrue(result["citations"], question)
            # Expired trap document never listed as an upcoming deadline.
            self.assertNotIn("14 Maret 2026", result["answer"], question)
        # Nearest first: invoice due date leads the list.
        result = app.answer_question(self.store, "Jatuh tempo terdekat apa?")
        self.assertLess(result["answer"].index("18 Januari 2027"),
                        result["answer"].index("14 Maret 2027"))

    def test_deadline_synthesis_free_form_and_month_filter(self):
        # Zerodot second re-test: free-form synthesis phrasings and a
        # month+year filter were still refused.
        for question in ("Sebutkan semua tenggat",
                         "List all upcoming deadlines",
                         "Tampilkan daftar tenggat",
                         "Show all deadlines"):
            result = app.answer_question(self.store, question)
            self.assertFalse(result["refused"], question)
            self.assertEqual(result["engine"], "local-deadline-synthesis",
                             question)
            self.assertIn("14 Maret 2027", result["answer"], question)
            self.assertIn("31 Maret 2028", result["answer"], question)
            self.assertTrue(result["citations"], question)
            self.assertNotIn("14 Maret 2026", result["answer"], question)
        # Month+year filter: only March 2027 deadlines are listed.
        result = app.answer_question(
            self.store, "Tenggat apa saja di bulan Maret 2027?")
        self.assertFalse(result["refused"])
        self.assertIn("14 Maret 2027", result["answer"])
        self.assertIn("[04-stnk-terbaru.md]", result["answer"])
        for other in ("18 Januari 2027", "31 Januari 2027",
                      "31 Maret 2028", "14 Maret 2030"):
            self.assertNotIn(other, result["answer"])
        self.assertEqual([c["name"] for c in result["citations"]],
                         ["04-stnk-terbaru.md"])
        # A month with no deadline is answered honestly, not refused.
        result = app.answer_question(
            self.store, "Tenggat apa saja di bulan Juni 2027?")
        self.assertFalse(result["refused"])
        self.assertIn("Tidak ada tenggat", result["answer"])
        self.assertEqual(result["citations"], [])
        # Specific subjects keep the old refusal gate, filter or not.
        for question in ("Apa nomor KTP saya?",
                         "Apa alamat email koordinator?",
                         "Apa nomor paspor koordinator kebun?",
                         "Tenggat paspor apa saja di bulan Maret 2027?"):
            result = app.answer_question(self.store, question)
            self.assertTrue(result["refused"], question)
            self.assertEqual(result["citations"], [], question)

    def test_daily_summary_lists_real_deadlines(self):
        summary = self.store.daily_summary()
        self.assertIn("Upcoming deadlines", summary)
        for expected in ("14 Maret 2027", "[04-stnk-terbaru.md]",
                         "31 Januari 2027", "[06-polis-asuransi.md]",
                         "31 Maret 2028", "[07-kontrak-sewa-rumah.md]"):
            self.assertIn(expected, summary)
        self.assertNotIn("14 Maret 2026", summary)  # expired trap

    def test_add_update_and_daily_summary(self):
        doc, action = self.store.add_document("notes.md", "The cat sleeps.")
        self.assertEqual(action, "added")
        _doc, action = self.store.add_document("notes.md", "The cat sleeps.")
        self.assertEqual(action, "unchanged")
        _doc, action = self.store.add_document("notes.md", "The dog runs.")
        self.assertEqual(action, "updated")
        summary = self.store.daily_summary()
        self.assertIn("notes.md", summary)
        self.assertIn("What changed today", summary)

    def test_persistence_roundtrip(self):
        self.store.add_document("keep.md", "Persistent fact about mangoes.")
        again = app.Store(path=Path(self.tmp.name) / "store.json", seed_dir=None)
        hits = again.search("mangoes")
        self.assertEqual(hits[0]["name"], "keep.md")


class HttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.store = fresh_store(cls.tmp.name)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0),
                                         app.make_handler(cls.store))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever,
                                      daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.tmp.cleanup()

    def call(self, path, payload=None):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode() if payload is not None else None,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())

    def test_health(self):
        status, body = self.call("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["documents"], 11)

    def test_ask_endpoint(self):
        status, body = self.call(
            "/api/ask", {"question": "emergency irrigation valve code"})
        self.assertEqual(status, 200)
        self.assertIn("4271", body["answer"])
        self.assertEqual(body["citations"][0]["name"],
                         "02-garden-operations-memo.md")

    def test_warmup_endpoint(self):
        status, body = self.call("/api/warmup")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])

    def test_status_and_docs(self):
        _s, status = self.call("/api/status")
        self.assertTrue(status["local_bm25"]["ready"])
        _s, docs = self.call("/api/docs")
        self.assertEqual(len(docs["documents"]), 11)


if __name__ == "__main__":
    unittest.main()
