"""Тесты сервисов, перенесённых из engine.py: загрузка/повтор/переиндексация, ChatService, запуск, диагностика."""
import json
import os
import tempfile
import unittest

from core.application import SingleInstanceLock, prepare_runtime
from core.chat import ChatService, MessageSaveError, clean_history, ContextCalibration
from core.document_processing import DocumentError
from core.http_routes import HtmlTemplate
from core.http_server import ClientGone, make_server
from core.ollama_client import OllamaClient
from tests.test_relocated_logic import DeleteDocumentsTests, FakeResponse


class ProcessorOperationsTests(DeleteDocumentsTests):
    def upload(self, content, name="n.txt", where="n.txt", sha=None, chat_id=None):
        fd, tmp = tempfile.mkstemp(dir=self.tmp.name); os.close(fd)
        with open(tmp, "wb") as fh: fh.write(content)
        pid = self.db.query("SELECT id FROM projects LIMIT 1")[0]["id"]
        res = self.proc.accept_upload(tmp, name=name, where=where, ext=".txt", size=len(content),
                                      sha=sha or content.decode(), project_id=pid, chat_id=chat_id)
        return res, tmp

    def drain(self):
        out = []
        while not self.proc.jobs.empty(): out.append(self.proc.jobs.get())
        return out

    def test_new_duplicate_and_replace(self):
        res, tmp = self.upload(b"v1", where="same.txt")
        self.assertEqual((res["dup"], res["replaced"]), (False, False))
        self.assertFalse(os.path.exists(tmp))
        self.assertTrue(os.path.exists(os.path.join(self.tmp.name, "files", f"{res['id']}.txt")))
        self.assertEqual(self.drain(), [res["id"]])
        dup, tmp2 = self.upload(b"v1", where="other.txt")
        self.assertEqual((dup["id"], dup["dup"]), (res["id"], True))
        self.assertFalse(os.path.exists(tmp2))
        self.proc.settings["replace_versions"] = True
        rep, _ = self.upload(b"v2", where="same.txt")
        self.assertEqual((rep["id"], rep["replaced"]), (res["id"], True))
        self.assertEqual(self.db.query("SELECT sha FROM documents WHERE id=?", (res["id"],))[0]["sha"], "v2")

    def test_upload_into_chat_links_document(self):
        pid = self.db.query("SELECT id FROM projects LIMIT 1")[0]["id"]
        cid = self.db.query("INSERT INTO chats(title,scope,updated,project_id) VALUES('c','all',0,?)", (pid,), True)
        res, _ = self.upload(b"zz", chat_id=cid)
        self.assertEqual([r["doc_id"] for r in self.db.query("SELECT doc_id FROM chat_docs WHERE chat_id=?", (cid,))], [res["id"]])

    def test_replace_of_busy_document_raises_409_and_removes_tmp(self):
        res, _ = self.upload(b"v1", where="busy.txt"); self.drain()
        self.proc.settings["replace_versions"] = True
        self.proc.lock_document = lambda i, t=120: (_ for _ in ()).throw(TimeoutError("busy"))
        with self.assertRaises(DocumentError) as ctx:
            self.upload(b"v2", where="busy.txt")
        self.assertEqual(ctx.exception.status, 409)
        self.assertNotIn(res["id"], self.proc.cancelled_docs)

    def test_retry_rules(self):
        i = self.ids[0]
        with self.assertRaises(DocumentError) as ctx: self.proc.retry(i, 9999)   # чужой проект
        self.assertEqual(ctx.exception.status, 404)
        self.db.query("UPDATE documents SET status='processing' WHERE id=?", (i,), True)
        with self.assertRaises(DocumentError) as ctx: self.proc.retry(i, 1)
        self.assertEqual(ctx.exception.status, 409)
        self.db.query("UPDATE documents SET status='error' WHERE id=?", (i,), True)
        self.proc.retry(i, 1)
        self.assertEqual(self.db.query("SELECT status FROM documents WHERE id=?", (i,))[0]["status"], "queued")
        self.assertEqual(self.drain(), [i])

    def test_reindex_all_and_busy(self):
        self.assertEqual(self.proc.reindex_all(), 2)
        self.assertEqual(sorted(self.drain()), sorted(self.ids))
        with self.assertRaises(DocumentError) as ctx: self.proc.reindex_all()   # документы в очереди
        self.assertEqual(ctx.exception.status, 409)

    def test_reindex_without_documents(self):
        self.proc.delete_documents(self.ids)
        self.assertEqual(self.proc.reindex_all(), 0)


class ChatServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        from core.database import Database
        self.db = Database(os.path.join(self.tmp.name, "app.db"), self.tmp.name, 5)
        self.db.initialize(lambda t: [], lambda p: "", lambda s: s, "bge-m3", "bge-m3")
        self.pid = self.db.query("SELECT id FROM projects LIMIT 1")[0]["id"]
        self.cid = self.db.query("INSERT INTO chats(title,scope,updated,project_id) VALUES('Новый чат','all',0,?)", (self.pid,), True)
        self.chat = self.db.query("SELECT * FROM chats WHERE id=?", (self.cid,))[0]
        self.settings = {"history_msgs": 6, "num_ctx": 8192, "chat_model": "m", "system_prompt": "s" * 600, "temperature": 0.1,
                         "top_p": 0.9, "top_k": 40, "min_p": 0.0, "repeat_penalty": 1.1, "num_predict": 100, "seed": None,
                         "think": True, "keep_alive": "1m", "verify_answers": True}
        meta = {}
        self.events, self.lock_log, self.started = [], [], []
        class Ctx:
            def build(s, chat, txt, prev, em, settings): return "КОНТЕКСТ", [{"name": "d", "text": "t" * 700}]
        class Ver:
            def start(s, *a): self_.started.append(a)
        self_ = self
        self.stream = [{"message": {"thinking": "дум"}}, {"message": {"content": "От"}}, {"message": {"content": "вет"}},
                       {"done": True, "done_reason": "stop", "prompt_eval_count": 400, "eval_count": 10, "eval_duration": 10**9}]
        self.svc = ChatService(
            query=self.db.query, database=self.db, context_builder=Ctx(),
            calibration=ContextCalibration(lambda k, d="": meta.get(k, d), meta.__setitem__),
            oll=lambda path, pl, *a, **k: FakeResponse("\n".join(json.dumps(x) for x in self.stream).encode() + b"\n"),
            acquire_ollama=lambda: self.lock_log.append("acq"), release_ollama=lambda: self.lock_log.append("rel"),
            verification=Ver(), client_gone=ClientGone)

    def test_save_user_message_sets_title_and_returns_clean_history(self):
        self.db.query("INSERT INTO messages(chat_id,role,content,created) VALUES(?,?,?,0)", (self.cid, "user", "сирота"), True)
        prev = self.svc.save_user_message(self.chat, "Вопрос про насос", self.settings)
        self.assertEqual(prev, [])                                   # «осиротевший» вопрос отброшен
        self.assertEqual(self.db.query("SELECT title FROM chats WHERE id=?", (self.cid,))[0]["title"], "Вопрос про насос")
        self.assertEqual(self.db.query("SELECT COUNT(*) n FROM messages WHERE chat_id=?", (self.cid,))[0]["n"], 2)

    def test_save_user_message_failure(self):
        self.svc.database = type("B", (), {"connect": staticmethod(lambda **k: (_ for _ in ()).throw(RuntimeError("db down")))})()
        with self.assertRaises(MessageSaveError): self.svc.save_user_message(self.chat, "x", self.settings)

    def test_generate_streams_saves_and_starts_verification(self):
        stats, mid, gone = self.svc.generate(self.chat, "вопрос", [], self.settings, self.events.append)
        kinds = [e["t"] for e in self.events]
        self.assertEqual(kinds, ["src", "think", "tok", "tok", "done"])
        row = self.db.query("SELECT content,thinking,stats FROM messages WHERE id=?", (mid,))[0]
        self.assertEqual((row["content"], row["thinking"]), ("Ответ", "дум"))
        self.assertTrue(json.loads(row["stats"])["verifying"])
        self.assertEqual(len(self.started), 1)
        self.assertEqual(self.lock_log, ["acq", "rel"])
        self.assertFalse(gone)
        self.assertEqual(self.svc.calibration.cpt("m")[1], 1)       # замер записан

    def test_generate_client_disconnect_saves_partial(self):
        def emit(o):
            if o["t"] == "tok": raise BrokenPipeError()
            self.events.append(o)
        stats, mid, gone = self.svc.generate(self.chat, "в", [], self.settings, emit)
        self.assertTrue(gone)
        self.assertTrue(json.loads(self.db.query("SELECT stats FROM messages WHERE id=?", (mid,))[0]["stats"])["stopped"]) if mid else None
        self.assertEqual(self.lock_log, ["acq", "rel"])
        self.assertNotIn("done", [e["t"] for e in self.events])

    def test_generate_error_reported_and_lock_released(self):
        self.stream = [{"error": "out of memory"}]
        stats, mid, gone = self.svc.generate(self.chat, "в", [], self.settings, self.events.append)
        self.assertIn({"t": "err", "x": "out of memory"}, self.events)
        self.assertIsNone(mid)
        self.assertEqual(self.lock_log, ["acq", "rel"])

    def test_clean_history(self):
        h = [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}, {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]
        self.assertEqual([m["content"] for m in clean_history(h)], ["b", "c"])


class OllamaDiagnosticsTests(unittest.TestCase):
    def test_loaded_models_parses_and_caches(self):
        calls = []
        class Opener:
            def open(s, req, timeout=None):
                calls.append(req.full_url)
                return FakeResponse(json.dumps({"models": [{"name": "m", "size": 100, "size_vram": 60, "context_length": 4096},
                                                           {"model": "z", "size": 0, "size_vram": 0}]}).encode())
        client = OllamaClient({"ollama_url": "http://x"}, opener=Opener())
        out = client.loaded_models()
        self.assertEqual(out[0], {"name": "m", "size": 100, "size_vram": 60, "gpu_pct": 60, "ctx": 4096})
        self.assertIsNone(out[1]["gpu_pct"])
        client.loaded_models()
        self.assertEqual(len(calls), 1)                              # кэш 3 с

    def test_loaded_models_none_when_unreachable(self):
        class Opener:
            def open(s, *a, **k): raise OSError("down")
        self.assertIsNone(OllamaClient({"ollama_url": "http://x"}, opener=Opener()).loaded_models())


class StartupHelpersTests(unittest.TestCase):
    def test_single_instance_lock(self):
        with tempfile.TemporaryDirectory() as d:
            first, second = SingleInstanceLock(os.path.join(d, "l")), SingleInstanceLock(os.path.join(d, "l"))
            self.assertTrue(first.acquire())
            if os.name != "nt": self.assertFalse(second.acquire())
            first.release(); first.release()                          # повторный release безопасен
            self.assertTrue(second.acquire()); second.release()

    def test_prepare_runtime_creates_files_dir(self):
        with tempfile.TemporaryDirectory() as d:
            prepare_runtime(d, os.path.join(d, "x.log"))
            self.assertTrue(os.path.isdir(os.path.join(d, "files")))

    def test_make_server_skips_busy_port(self):
        class H: pass
        from http.server import BaseHTTPRequestHandler
        first, p1 = make_server(BaseHTTPRequestHandler, 8931)
        try:
            second, p2 = make_server(BaseHTTPRequestHandler, p1)
            second.server_close()
            self.assertEqual(p2, p1 + 1)
        finally:
            first.server_close()

    def test_html_template_is_lazy_and_cached(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "i.html")
            t = HtmlTemplate(path)                                    # файла ещё нет — конструктор ничего не читает
            with open(path, "w", encoding="utf-8") as fh: fh.write("<p>1</p>")
            self.assertEqual(t.load(), "<p>1</p>")
            with open(path, "w", encoding="utf-8") as fh: fh.write("<p>2</p>")
            self.assertEqual(t.load(), "<p>1</p>")


class ChatDocumentsTests(unittest.TestCase):
    """Режим «только отмеченные»: Database.set_chat_documents и маршрут PUT /api/chats/{id}/docs."""

    def setUp(self):
        from core.database import Database
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.db = Database(os.path.join(self.tmp.name, "app.db"), self.tmp.name, 5)
        self.db.initialize(lambda t: [], lambda p: "", lambda s: s, "bge-m3", "bge-m3")
        self.pid = self.db.query("SELECT id FROM projects LIMIT 1")[0]["id"]
        self.cid = self.db.query("INSERT INTO chats(title,scope,updated,project_id) VALUES('c','selected',0,?)", (self.pid,), True)

    def make_docs(self, n=3):
        ids = []
        for i in range(n):
            ids.append(self.db.query("INSERT INTO documents(name,ext,size,sha,status,created,project_id) VALUES(?,?,?,?,?,0,?)",
                                     (f"d{i}", ".txt", 1, f"s{i}", "ready", self.pid), True))
        return ids

    def test_replace_filters_foreign_and_unknown_ids(self):
        a, b, c = self.make_docs()
        other = self.db.query("INSERT INTO projects(name,created) VALUES('Другой',0)", (), True)
        foreign = self.db.query("INSERT INTO documents(name,ext,size,sha,status,created,project_id) VALUES('x','.txt',1,'zz','ready',0,?)", (other,), True)
        self.assertEqual(self.db.set_chat_documents(self.cid, self.pid, [c, a, foreign, 9999, a]), sorted([a, c]))
        self.assertEqual(sorted(r["doc_id"] for r in self.db.query("SELECT doc_id FROM chat_docs WHERE chat_id=?", (self.cid,))), sorted([a, c]))
        self.assertEqual(self.db.set_chat_documents(self.cid, self.pid, [b]), [b])          # замена, а не добавление
        self.assertEqual(self.db.set_chat_documents(self.cid, self.pid, []), [])
        self.assertEqual(self.db.query("SELECT COUNT(*) n FROM chat_docs")[0]["n"], 0)

    def route(self):
        import re
        from core.http_server import RouteRegistry
        from core.http_routes import register_project_chat_routes
        registry = RouteRegistry()
        register_project_chat_routes(registry, query=self.db.query, database=self.db, active_project_id=lambda: self.pid,
                                     default_project_id=lambda: self.pid, meta_set=lambda *a: None,
                                     delete_documents=lambda ids: 0, bump=lambda *a: None, fix_stats=lambda m, r: {})
        for method, pattern, fn in registry.routes:
            if method == "PUT" and "docs" in pattern.pattern: return pattern, fn
        self.fail("маршрут PUT /api/chats/{id}/docs не зарегистрирован")

    def call(self, chat_id, body):
        pattern, fn = self.route(); out = {}
        class H:
            def jbody(s): return body
            def js(s, data, code=200): out.update(code=code, data=data)
        fn(H(), pattern.match(f"/api/chats/{chat_id}/docs"), {})
        return out

    def test_route_saves_selection(self):
        a, b, _ = self.make_docs()
        out = self.call(self.cid, {"ids": [b, a]})
        self.assertEqual((out["code"], out["data"]), (200, {"ok": 1, "docs": sorted([a, b])}))

    def test_route_validation(self):
        self.assertEqual(self.call(9999, {"ids": []})["code"], 404)
        self.assertEqual(self.call(self.cid, {})["code"], 400)
        self.assertEqual(self.call(self.cid, {"ids": "1,2"})["code"], 400)
        self.assertEqual(self.call(self.cid, {"ids": ["x"]})["code"], 400)


class OcrPreprocessToggleTests(unittest.TestCase):
    def variants(self, enabled):
        import io
        from PIL import Image
        from core.document_extraction import DocumentExtractor
        buf = io.BytesIO(); Image.new("RGB", (300, 200), "white").save(buf, "PNG")
        ex = DocumentExtractor(settings={"ocr_preprocess": enabled}, data_dir=".", base_dir=".", cancelled=Exception,
                               numpy=None, fitz=None, openpyxl=None, has_pil=True, abbyy_module=None, nowin=0)
        return [name for _, _, name in ex._ocr_variants(buf.getvalue())]

    def test_disabled_gives_only_original(self):
        self.assertEqual(self.variants(False), ["original"])

    def test_enabled_adds_variants(self):
        names = self.variants(True)
        self.assertEqual(names[0], "original")
        self.assertIn("contrast_sharp", names)


if __name__ == "__main__":
    unittest.main()
