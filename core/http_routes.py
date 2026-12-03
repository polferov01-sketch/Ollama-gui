"""HTTP-маршруты приложения: статика, настройки, проекты, чаты, документы, статус, знания, сообщения.

Модуль не знает о состоянии приложения: зависимости передаются явно
при регистрации маршрутов. Бизнес-логика (обработка документов, генерация
ответов, диагностика) находится в профильных модулях core/.
"""
import json
import os
import re
import sqlite3
import tempfile
import threading
import time

from core.chat import MessageSaveError
from core.document_processing import DocumentError
from core.http_server import BadRequest


class HtmlTemplate:
    """Ленивая загрузка HTML-шаблона: импорт приложения не читает web-ресурсы."""

    def __init__(self, path):
        self.path = path
        self._html = None
        self._lock = threading.Lock()

    def load(self):
        if self._html is not None:
            return self._html
        with self._lock:
            if self._html is None:
                with open(self.path, encoding="utf-8") as template_file:
                    self._html = template_file.read()
        return self._html


def register_static_routes(registry, *, load_html, web_root):
    """Регистрирует главную страницу, favicon и локальные web/static ресурсы."""

    @registry.route("GET", "/")
    def index(handler, _match, _query):
        body = load_html().encode()
        handler.send_response(200)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        handler.wfile.write(body)

    @registry.route("GET", "/favicon.ico")
    def favicon(handler, _match, _query):
        handler.send_response(204)
        handler.send_header("Content-Length", "0")
        handler.end_headers()

    @registry.route("GET", r"/static/(app\.js|md\.js|style\.css)")
    def static_asset(handler, match, _query):
        asset = match[1]
        path = os.path.join(web_root, "static", asset)
        with open(path, "rb") as source:
            body = source.read()
        content_type = (
            "application/javascript; charset=utf-8"
            if asset.endswith(".js")
            else "text/css; charset=utf-8"
        )
        handler.send_response(200)
        handler.send_header("Content-Type", content_type)
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        handler.wfile.write(body)

    return index, favicon, static_asset



def register_settings_routes(registry, *, service):
    """Регистрирует совместимые GET/PUT API настроек через SettingsUpdateService."""

    @registry.route("GET", "/api/settings")
    def get_settings(handler, _match, _query):
        handler.js(service.get_payload())

    @registry.route("PUT", "/api/settings")
    def update_settings(handler, _match, _query):
        payload, status = service.update(handler.jbody())
        handler.js(payload, status)

    return get_settings, update_settings


def register_project_chat_routes(
    registry, *, query, database, active_project_id, default_project_id,
    meta_set, delete_documents, bump, fix_stats,
):
    """Регистрирует API проектов и чатов; инфраструктурные зависимости передаются явно."""
    import json
    import sqlite3
    import time

    @registry.route("GET", "/api/projects")
    def list_projects(handler, _match, _query):
        handler.js({
            "projects": query(
                "SELECT id,name,created FROM projects ORDER BY "
                "CASE WHEN name='По умолчанию' THEN 0 ELSE 1 END,name COLLATE NOCASE"
            ),
            "active_id": active_project_id(),
        })

    @registry.route("POST", "/api/projects")
    def create_project(handler, _match, _query):
        name = str(handler.jbody().get("name", "")).strip()
        if not name or len(name) > 80:
            return handler.js({"error": "Название проекта: от 1 до 80 символов"}, 400)
        try:
            pid = query("INSERT INTO projects(name,created) VALUES(?,?)", (name, time.time()), True)
        except sqlite3.IntegrityError:
            return handler.js({"error": "Проект с таким названием уже существует"}, 409)
        meta_set("active_project_id", pid)
        handler.js({"ok": 1, "id": pid})

    @registry.route("PUT", "/api/projects/active")
    def activate_project(handler, _match, _query):
        pid = int(handler.jbody().get("id", 0))
        if not query("SELECT id FROM projects WHERE id=?", (pid,)):
            return handler.js({"error": "Проект не найден"}, 404)
        meta_set("active_project_id", pid)
        handler.js({"ok": 1, "id": pid})

    @registry.route("PATCH", r"/api/projects/(\d+)")
    def rename_project(handler, match, _query):
        pid = int(match[1])
        name = str(handler.jbody().get("name", "")).strip()
        row = query("SELECT name FROM projects WHERE id=?", (pid,))
        if not row:
            return handler.js({"error": "Проект не найден"}, 404)
        if row[0]["name"] == "По умолчанию":
            return handler.js({"error": "Проект «По умолчанию» нельзя переименовать"}, 400)
        if not name or len(name) > 80:
            return handler.js({"error": "Название проекта: от 1 до 80 символов"}, 400)
        try:
            query("UPDATE projects SET name=? WHERE id=?", (name, pid))
        except sqlite3.IntegrityError:
            return handler.js({"error": "Проект с таким названием уже существует"}, 409)
        handler.js({"ok": 1})

    @registry.route("DELETE", r"/api/projects/(\d+)")
    def delete_project(handler, match, query_params):
        pid = int(match[1])
        default_id = default_project_id()
        if pid == default_id:
            return handler.js({"error": "Проект «По умолчанию» нельзя удалить"}, 400)
        if not query("SELECT id FROM projects WHERE id=?", (pid,)):
            return handler.js({"error": "Проект не найден"}, 404)
        if query_params.get("mode") == "purge":
            count = delete_documents([
                row["id"] for row in query("SELECT id FROM documents WHERE project_id=?", (pid,))
            ])
            query("DELETE FROM chats WHERE project_id=?", (pid,))
            query("DELETE FROM projects WHERE id=?", (pid,))
            if active_project_id() == pid:
                meta_set("active_project_id", default_id)
            bump()
            return handler.js({"ok": 1, "purged_docs": count})

        connection = database.connect(timeout=30)
        connection.execute("PRAGMA foreign_keys=ON")
        try:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                "INSERT OR IGNORE INTO glossary_entries(project_id,term,normalized_term,expansion,notes,created,updated) "
                "SELECT ?,term,normalized_term,expansion,notes,created,updated FROM glossary_entries WHERE project_id=?",
                (default_id, pid),
            )
            connection.execute(
                "INSERT INTO manual_knowledge(project_id,title,text,source_doc_id,source_page,source_chunk_id,created,updated) "
                "SELECT ?,title,text,source_doc_id,source_page,source_chunk_id,created,updated FROM manual_knowledge WHERE project_id=?",
                (default_id, pid),
            )
            connection.execute("DELETE FROM manual_knowledge WHERE project_id=?", (pid,))
            connection.execute("UPDATE chats SET project_id=? WHERE project_id=?", (default_id, pid))
            connection.execute("UPDATE documents SET project_id=? WHERE project_id=?", (default_id, pid))
            connection.execute("DELETE FROM projects WHERE id=?", (pid,))
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        if active_project_id() == pid:
            meta_set("active_project_id", default_id)
        bump()
        handler.js({"ok": 1, "moved_to": default_id})

    @registry.route("GET", "/api/chats")
    def list_chats(handler, _match, _query):
        handler.js(query(
            "SELECT id,title,scope,project_id FROM chats WHERE project_id=? ORDER BY updated DESC",
            (active_project_id(),),
        ))

    @registry.route("POST", "/api/chats")
    def create_chat(handler, _match, _query):
        handler.js({"id": query(
            "INSERT INTO chats(title,scope,updated,project_id) VALUES('Новый чат','all',?,?)",
            (time.time(), active_project_id()), True,
        )})

    @registry.route("GET", r"/api/chats/(\d+)")
    def get_chat(handler, match, _query):
        chat_id = int(match[1])
        chats = query(
            "SELECT id,title,scope,project_id FROM chats WHERE id=? AND project_id=?",
            (chat_id, active_project_id()),
        )
        if not chats:
            return handler.js({"error": "Чат не найден"}, 404)
        messages = query(
            "SELECT id,role,content,thinking,sources,stats,rating FROM messages WHERE chat_id=? ORDER BY id",
            (chat_id,),
        )
        for message in messages:
            if message["stats"]:
                message["stats"] = json.dumps(fix_stats(message["id"], message["stats"]), ensure_ascii=False)
        handler.js({
            "chat": chats[0],
            "docs": [row["doc_id"] for row in query("SELECT doc_id FROM chat_docs WHERE chat_id=?", (chat_id,))],
            "msgs": messages,
        })

    @registry.route("PATCH", r"/api/chats/(\d+)")
    def update_chat(handler, match, _query):
        body = handler.jbody()
        chat_id = int(match[1])
        if not query("SELECT id FROM chats WHERE id=? AND project_id=?", (chat_id, active_project_id())):
            return handler.js({"error": "Чат не найден в текущем проекте"}, 404)
        if "scope" in body:
            if body["scope"] not in ("all", "selected"):
                return handler.js({"error": "Некорректная область поиска"}, 400)
            query("UPDATE chats SET scope=? WHERE id=?", (body["scope"], chat_id))
        if "title" in body:
            title = body["title"]
            if not isinstance(title, str) or not title.strip() or len(title.strip()) > 200:
                return handler.js({"error": "Название чата: от 1 до 200 символов"}, 400)
            query("UPDATE chats SET title=? WHERE id=?", (title.strip(), chat_id))
        handler.js({"ok": 1})

    @registry.route("PUT", r"/api/chats/(\d+)/docs")
    def set_chat_docs(handler, match, _query):
        """Сохраняет отмеченные документы чата; интерфейс шлёт {"ids": [...]} при каждом изменении отметок."""
        chat_id = int(match[1]); pid = active_project_id()
        if not query("SELECT id FROM chats WHERE id=? AND project_id=?", (chat_id, pid)):
            return handler.js({"error": "Чат не найден в текущем проекте"}, 404)
        ids = handler.jbody().get("ids")
        if not isinstance(ids, list):
            return handler.js({"error": "ids: ожидается список чисел"}, 400)
        try:
            ids = [int(i) for i in ids if not isinstance(i, bool)]
        except (TypeError, ValueError):
            return handler.js({"error": "ids: ожидается список чисел"}, 400)
        handler.js({"ok": 1, "docs": database.set_chat_documents(chat_id, pid, ids)})

    @registry.route("DELETE", r"/api/chats/(\d+)")
    def delete_chat(handler, match, _query):
        chat_id = int(match[1])
        if not query("SELECT id FROM chats WHERE id=? AND project_id=?", (chat_id, active_project_id())):
            return handler.js({"error": "Чат не найден в текущем проекте"}, 404)
        query("DELETE FROM chats WHERE id=?", (chat_id,))
        handler.js({"ok": 1})

    return {
        "projects": (list_projects, create_project, activate_project, rename_project, delete_project),
        "chats": (list_chats, create_chat, get_chat, update_chat, delete_chat),
    }



def register_document_read_routes(registry, *, query, active_project_id, files_dir):
    """Регистрирует чтение документов и переименование через явные зависимости."""
    import os
    import shutil

    @registry.route("GET", "/api/docs")
    def list_documents(handler, _match, _query):
        handler.js(query("SELECT id,name,orig,ext,size,status,progress,error,pages,ocr_pages,chunks FROM documents WHERE project_id=? ORDER BY id DESC", (active_project_id(),)))

    @registry.route("GET", r"/api/docs/(\d+)/detail")
    def document_detail(handler, match, _query):
        rows = query("SELECT id,name,orig,ext,size,status,progress,error,pages,ocr_pages,chunks,chars,chunk_size,chunk_overlap,summary,created FROM documents WHERE id=? AND project_id=?", (int(match[1]), active_project_id()))
        if not rows: return handler.js({"error": "Документ не найден в текущем проекте"}, 404)
        handler.js(rows[0])

    @registry.route("GET", r"/api/docs/(\d+)/text")
    def document_text(handler, match, params):
        try:
            offset = max(0, int(params.get("offset", "0")))
            limit = max(1000, min(100000, int(params.get("limit", "40000"))))
        except (TypeError, ValueError):
            return handler.js({"error": "Некорректные параметры фрагмента текста"}, 400)
        rows = query("SELECT length(COALESCE(fulltext,'')) AS total,substr(COALESCE(fulltext,''),?,?) AS text FROM documents WHERE id=? AND project_id=?", (offset + 1, limit, int(match[1]), active_project_id()))
        if not rows: return handler.js({"error": "Документ не найден в текущем проекте"}, 404)
        total = int(rows[0]["total"] or 0)
        handler.js({"offset": offset, "limit": limit, "total": total, "text": rows[0]["text"] or "", "next": offset + limit if offset + limit < total else None})

    @registry.route("GET", r"/api/docs/(\d+)/chunks")
    def document_chunks(handler, match, params):
        try:
            offset = max(0, int(params.get("offset", "0")))
            limit = max(1, min(100, int(params.get("limit", "24"))))
        except (TypeError, ValueError):
            return handler.js({"error": "Некорректные параметры списка фрагментов"}, 400)
        did = int(match[1])
        exists = query("SELECT id,chunks FROM documents WHERE id=? AND project_id=?", (did, active_project_id()))
        if not exists: return handler.js({"error": "Документ не найден в текущем проекте"}, 404)
        rows = query("SELECT id,page,heading,text FROM chunks WHERE doc_id=? ORDER BY id LIMIT ? OFFSET ?", (did, limit, offset))
        for number, row in enumerate(rows, offset + 1): row["number"] = number
        total = int(exists[0]["chunks"] or 0)
        handler.js({"doc_id": did, "total": total, "offset": offset, "limit": limit, "chunks": rows, "next": offset + limit if offset + limit < total else None})

    @registry.route("GET", r"/api/docs/(\d+)/open")
    def open_document(handler, match, _query):
        did = int(match[1])
        rows = query("SELECT name,ext FROM documents WHERE id=? AND project_id=?", (did, active_project_id()))
        if not rows: return handler.js({"error": "Документ не найден в текущем проекте"}, 404)
        path = os.path.join(files_dir, f"{did}{rows[0]['ext']}")
        if rows[0]["ext"] == ".pdf" and os.path.exists(path):
            handler.send_response(200)
            handler.send_header("Content-Type", "application/pdf")
            handler.send_header("Content-Length", str(os.path.getsize(path)))
            handler.send_header("Content-Disposition", "inline")
            handler.end_headers()
            with open(path, "rb") as source: shutil.copyfileobj(source, handler.wfile, 1 << 20)
            return
        fulltext = query("SELECT fulltext FROM documents WHERE id=?", (did,))[0]["fulltext"] or ""
        body = (rows[0]["name"] + "\n" + "=" * 40 + "\n\n" + fulltext).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "text/plain; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        handler.wfile.write(body)

    @registry.route("PATCH", r"/api/docs/(\d+)")
    def rename_document(handler, match, _query):
        name = (handler.jbody().get("name") or "").strip()
        did = int(match[1])
        if not query("SELECT id FROM documents WHERE id=? AND project_id=?", (did, active_project_id())):
            return handler.js({"error": "Документ не найден в текущем проекте"}, 404)
        if name: query("UPDATE documents SET name=? WHERE id=?", (name[:200], did))
        handler.js({"ok": 1})

    return list_documents, document_detail, document_text, document_chunks, open_document, rename_document


def register_status_routes(
    registry, *, settings, query, meta_get, ollama, processor, extractor,
    knowledge_service, version, capabilities,
):
    """Статус окружения (Ollama, OCR, GPU, reranker) и ручная проверка reranker."""

    def reranker_model():
        return settings.get("reranker_model") or "BAAI/bge-reranker-v2-m3"

    @registry.route("POST", "/api/reranker/test")
    def reranker_test(h, _m, _qs):
        """Ручная проверка reranker: загружает модель (если ещё нет) и сравнивает оценки релевантного и нерелевантного фрагментов."""
        res = knowledge_service.reranker_selftest(model_name=reranker_model(),
                                                  device=settings.get("reranker_device", "auto"))
        res["status"] = knowledge_service.reranker_status(
            model_name=reranker_model(), enabled=bool(settings.get("reranker_enabled", True)),
            device=settings.get("reranker_device", "auto"))
        h.js(res)

    @registry.route("GET", "/api/status")
    def status(h, _m, _qs):
        st = {"ollama": False, "models": [], "tess": False, "langs": [], "pdf": capabilities["pdf"], "xlsx": capabilities["xlsx"],
              "numpy": capabilities["numpy"], "pil": capabilities["pil"],
              "embedding_model_indexed": meta_get("embedding_model", settings["embed_model"]), "version": version,
              "queue": processor.jobs.qsize(), "busy": ollama.interactive_waiters[0] > 0}
        try:
            # lock=False: список моделей — лёгкий запрос, он не должен ждать окончания генерации или индексации
            with ollama.request("/api/tags", t=5, lock=False) as r:
                st["models"] = [x["name"] for x in json.loads(r.read())["models"]]; st["ollama"] = True
        except Exception as e: st["err"] = str(e)
        cs, co = processor.chunk_params()
        st["chunking"] = {"size": cs, "overlap": co, "stale": len(processor.stale_chunk_docs()), "running": len(processor.rechunk_docs),
                          "total": query("SELECT COUNT(*) n FROM documents WHERE status='ready'")[0]["n"]}
        st["loaded"] = ollama.loaded_models() if st["ollama"] else None
        st["gpu"] = ollama.gpu_info()
        st["tess"], st["langs"] = extractor.tesseract_info()
        exe = extractor._abbyy_exe(); st["abbyy"] = bool(exe); st["abbyy_path"] = exe or ""; st["ocr_engine"] = settings.get("ocr_engine", "tesseract")
        st["reranker"] = knowledge_service.reranker_status(
            model_name=settings.get("reranker_model", "BAAI/bge-reranker-v2-m3"),
            enabled=bool(settings.get("reranker_enabled", True)),
            device=settings.get("reranker_device", "auto"),
        )
        h.js(st)

    return reranker_test, status


def register_document_write_routes(
    registry, *, query, active_project_id, processor, settings, files_dir,
    supported_extensions, start_document_analysis,
):
    """Анализ документа, загрузка, повторная обработка, переиндексация, переразбиение и удаление."""

    @registry.route("POST", r"/api/docs/(\d+)/analysis")
    def analysis_start(h, m, _qs):
        did = int(m[1])
        try: rid = start_document_analysis(did, active_project_id())
        except ValueError as exc: return h.js({"error": str(exc)}, 400)
        h.js({"run_id": rid})

    @registry.route("GET", r"/api/docs/(\d+)/analysis")
    def analysis_get(h, m, _qs):
        did = int(m[1]); pid = active_project_id()
        rows = query("SELECT id,status,progress,total,phase,error,result,model,created,updated FROM document_analysis_runs WHERE doc_id=? AND project_id=? ORDER BY id DESC LIMIT 1", (did, pid))
        if not rows: return h.js({"run": None, "sections": []})
        run = rows[0]
        sections = query("SELECT section_no,page_start,page_end,status,summary FROM document_analysis_sections WHERE run_id=? ORDER BY section_no", (run["id"],))
        if run.get("result"):
            try: run["result"] = json.loads(run["result"])
            except Exception: run["result"] = None
        h.js({"run": run, "sections": sections})

    @registry.route("POST", "/api/upload")
    def upload(h, _m, qs):
        name = os.path.basename(qs.get("name", "doc").replace("\\", "/")); ext = os.path.splitext(name)[1].lower()
        where = (qs.get("path") or name)[:500]; pid = active_project_id()
        if ext not in supported_extensions:
            h.close_connection = True; return h.js({"error": f"«{name}»: формат не поддерживается ({', '.join(supported_extensions)})"}, 400)
        if qs.get("chat") and not query("SELECT id FROM chats WHERE id=? AND project_id=?", (int(qs["chat"]), pid)):
            h.close_connection = True; return h.js({"error": "Чат не найден в текущем проекте"}, 404)
        fd, tmp = tempfile.mkstemp(prefix="upload_", dir=files_dir); os.close(fd)
        def cleanup():
            if os.path.exists(tmp):
                try: os.remove(tmp)
                except OSError: pass
        try:
            # Тело принимается в уникальный временный файл БЕЗ общей блокировки: медленная загрузка не стопорит остальные запросы.
            size, sha = h.body_to(tmp, int(settings["max_upload_mb"]) * 1024 * 1024)
            if size == 0: cleanup(); return h.js({"error": "Файл пуст"}, 400)
            result = processor.accept_upload(tmp, name=name, where=where, ext=ext, size=size, sha=sha,
                                             project_id=pid, chat_id=qs.get("chat"))
        except DocumentError as exc:
            cleanup(); return h.js({"error": str(exc)}, exc.status)
        except BaseException:
            cleanup(); raise
        h.js(result)

    @registry.route("POST", r"/api/docs/(\d+)/retry")
    def retry(h, m, _qs):
        try: processor.retry(int(m[1]), active_project_id())
        except DocumentError as exc: return h.js({"error": str(exc)}, exc.status)
        h.js({"ok": 1})

    @registry.route("POST", "/api/reindex")
    def reindex(h, _m, _qs):
        try: queued = processor.reindex_all()
        except DocumentError as exc: return h.js({"error": str(exc)}, exc.status)
        if not queued: return h.js({"ok": 1, "queued": 0})
        h.js({"ok": 1, "queued": queued, "model": settings["embed_model"]})

    @registry.route("POST", "/api/rechunk")
    def rechunk(h, _m, _qs):
        try: queued = processor.rechunk_stale()
        except DocumentError as exc: return h.js({"error": str(exc)}, exc.status)
        if not queued: return h.js({"ok": 1, "queued": 0})
        cs, co = processor.chunk_params()
        h.js({"ok": 1, "queued": queued, "chunk_size": cs, "chunk_overlap": co})

    @registry.route("DELETE", r"/api/docs/(\d+)")
    def delete_one(h, m, _qs):
        i = int(m[1])
        if not query("SELECT id FROM documents WHERE id=? AND project_id=?", (i, active_project_id())): return h.js({"error": "Документ не найден в текущем проекте"}, 404)
        processor.delete_documents([i])   # если документ обрабатывается — обработка прерывается
        h.js({"ok": 1})

    @registry.route("POST", "/api/docs/delete")
    def delete_many(h, _m, _qs):
        pid = active_project_id()
        try: ids = sorted(set(int(x) for x in h.jbody().get("ids", [])))
        except (TypeError, ValueError): raise BadRequest("ids: ожидается список чисел")
        if not ids: return h.js({"deleted": 0})
        valid = []
        for k in range(0, len(ids), 500):
            part = ids[k:k + 500]
            valid += [r["id"] for r in query("SELECT id FROM documents WHERE project_id=? AND id IN (%s)" % ",".join("?" * len(part)), [pid] + part)]
        h.js({"deleted": processor.delete_documents(valid)})

    return (analysis_start, analysis_get, upload, retry, reindex, rechunk, delete_one, delete_many)


def _glossary_payload(body):
    term = re.sub(r"\s+", " ", str(body.get("term") or "").strip())
    expansion = str(body.get("expansion") or "").strip()
    notes = str(body.get("notes") or "").strip()
    if not term or len(term) > 100:
        raise ValueError("Обозначение: от 1 до 100 символов")
    if not expansion or len(expansion) > 2000:
        raise ValueError("Расшифровка/значение: от 1 до 2000 символов")
    if len(notes) > 3000:
        raise ValueError("Примечание: максимум 3000 символов")
    normalized = term.casefold()
    return term, normalized, expansion, notes


def _manual_knowledge_payload(body):
    title = str(body.get("title") or "").strip()[:160]
    text = str(body.get("text") or "").strip()
    if not text: raise ValueError("Текст ручного знания пуст")
    if len(text) > 20000: raise ValueError("Ручное знание не должно превышать 20 000 символов")
    if not title: title = re.sub(r"\s+", " ", text.splitlines()[0])[:160]
    return title, text


def register_knowledge_routes(registry, *, query, active_project_id):
    """Справочник обозначений, ручные знания и совместимый endpoint заметок."""

    @registry.route("GET", "/api/glossary")
    def glossary_list(h, _m, _qs):
        h.js(query("SELECT id,term,expansion,notes,created,updated FROM glossary_entries WHERE project_id=? ORDER BY term COLLATE NOCASE,id", (active_project_id(),)))

    @registry.route("POST", "/api/glossary")
    def glossary_create(h, _m, _qs):
        try:
            term, normalized, expansion, notes = _glossary_payload(h.jbody())
        except ValueError as e:
            return h.js({"error": str(e)}, 400)
        now = time.time()
        try:
            gid = query("INSERT INTO glossary_entries(project_id,term,normalized_term,expansion,notes,created,updated) VALUES(?,?,?,?,?,?,?)",
                        (active_project_id(), term, normalized, expansion, notes, now, now), True)
        except sqlite3.IntegrityError:
            return h.js({"error": "Такое обозначение уже есть в справочнике этого проекта"}, 409)
        h.js({"id": gid, "ok": 1})

    @registry.route("PATCH", r"/api/glossary/(\d+)")
    def glossary_update(h, m, _qs):
        gid = int(m[1]); pid = active_project_id()
        if not query("SELECT id FROM glossary_entries WHERE id=? AND project_id=?", (gid, pid)):
            return h.js({"error": "Запись справочника не найдена"}, 404)
        try:
            term, normalized, expansion, notes = _glossary_payload(h.jbody())
        except ValueError as e:
            return h.js({"error": str(e)}, 400)
        try:
            query("UPDATE glossary_entries SET term=?,normalized_term=?,expansion=?,notes=?,updated=? WHERE id=? AND project_id=?",
                  (term, normalized, expansion, notes, time.time(), gid, pid), True)
        except sqlite3.IntegrityError:
            return h.js({"error": "Такое обозначение уже есть в справочнике этого проекта"}, 409)
        h.js({"ok": 1})

    @registry.route("DELETE", r"/api/glossary/(\d+)")
    def glossary_delete(h, m, _qs):
        gid = int(m[1]); pid = active_project_id()
        if not query("SELECT id FROM glossary_entries WHERE id=? AND project_id=?", (gid, pid)):
            return h.js({"error": "Запись справочника не найдена"}, 404)
        query("DELETE FROM glossary_entries WHERE id=? AND project_id=?", (gid, pid), True)
        h.js({"ok": 1})

    @registry.route("GET", "/api/manual-knowledge")
    def manual_list(h, _m, _qs):
        h.js(query("SELECT id,title,text,source_doc_id,source_page,source_chunk_id,created,updated FROM manual_knowledge WHERE project_id=? ORDER BY updated DESC", (active_project_id(),)))

    @registry.route("POST", "/api/manual-knowledge")
    def manual_create(h, _m, _qs):
        body = h.jbody()
        try: title, text = _manual_knowledge_payload(body)
        except ValueError as exc: return h.js({"error": str(exc)}, 400)
        pid = active_project_id(); did = body.get("source_doc_id"); page = body.get("source_page"); cid = body.get("source_chunk_id")
        if did is not None and not query("SELECT id FROM documents WHERE id=? AND project_id=?", (int(did), pid)):
            return h.js({"error": "Исходный документ не найден в текущем проекте"}, 404)
        now = time.time()
        mid = query("INSERT INTO manual_knowledge(project_id,title,text,source_doc_id,source_page,source_chunk_id,created,updated) VALUES(?,?,?,?,?,?,?,?)",
                    (pid, title, text, int(did) if did is not None else None, int(page) if page is not None else None, int(cid) if cid is not None else None, now, now), True)
        h.js({"id": mid, "ok": 1})

    @registry.route("PATCH", r"/api/manual-knowledge/(\d+)")
    def manual_update(h, m, _qs):
        mid = int(m[1]); pid = active_project_id()
        if not query("SELECT id FROM manual_knowledge WHERE id=? AND project_id=?", (mid, pid)): return h.js({"error": "Ручное знание не найдено"}, 404)
        try: title, text = _manual_knowledge_payload(h.jbody())
        except ValueError as exc: return h.js({"error": str(exc)}, 400)
        query("UPDATE manual_knowledge SET title=?,text=?,updated=? WHERE id=? AND project_id=?", (title, text, time.time(), mid, pid), True)
        h.js({"ok": 1})

    @registry.route("DELETE", r"/api/manual-knowledge/(\d+)")
    def manual_delete(h, m, _qs):
        mid = int(m[1]); pid = active_project_id()
        if not query("SELECT id FROM manual_knowledge WHERE id=? AND project_id=?", (mid, pid)): return h.js({"error": "Ручное знание не найдено"}, 404)
        query("DELETE FROM manual_knowledge WHERE id=? AND project_id=?", (mid, pid), True); h.js({"ok": 1})

    @registry.route("POST", "/api/notes")
    def notes_create(h, _m, _qs):
        # Совместимый endpoint старой формы: теперь запись сохраняется именно в отдельный ручной слой.
        body = h.jbody()
        try: title, text = _manual_knowledge_payload(body)
        except ValueError as exc: return h.js({"error": str(exc)}, 400)
        pid = active_project_id()
        duplicate = query("SELECT id FROM manual_knowledge WHERE project_id=? AND title=? AND text=?", (pid, title, text))
        if duplicate: return h.js({"id": duplicate[0]["id"], "dup": True})
        now = time.time()
        mid = query("INSERT INTO manual_knowledge(project_id,title,text,created,updated) VALUES(?,?,?,?,?)", (pid, title, text, now, now), True)
        h.js({"id": mid, "manual": True})

    return (glossary_list, glossary_create, glossary_update, glossary_delete,
            manual_list, manual_create, manual_update, manual_delete, notes_create)


def register_message_routes(registry, *, query, active_project_id, fix_stats):
    """Оценки и статистика сообщений, выгрузка отзывов и экспорт чата."""

    @registry.route("PATCH", r"/api/messages/(\d+)")
    def message_rate(h, m, _qs):
        r = h.jbody().get("rating")
        if r not in (-1, 0, 1): return h.js({"error": "rating: -1, 0 или 1"}, 400)
        mid = int(m[1])
        if not query("SELECT m.id FROM messages m JOIN chats c ON c.id=m.chat_id WHERE m.id=? AND m.role='assistant' AND c.project_id=?", (mid, active_project_id())):
            return h.js({"error": "Сообщение не найдено в текущем проекте"}, 404)
        query("UPDATE messages SET rating=? WHERE id=?", (r or None, mid)); h.js({"ok": 1})

    @registry.route("GET", r"/api/messages/(\d+)")
    def message_get(h, m, _qs):
        mid = int(m[1])
        r = query("SELECT m.id,m.stats FROM messages m JOIN chats c ON c.id=m.chat_id WHERE m.id=? AND c.project_id=?", (mid, active_project_id()))
        if not r: return h.js({"error": "Сообщение не найдено в текущем проекте"}, 404)
        h.js({"id": mid, "stats": fix_stats(mid, r[0]["stats"])})

    @registry.route("GET", "/api/feedback")
    def feedback(h, _m, _qs):
        rows = query("""SELECT a.id,a.chat_id,a.rating,a.content AS answer,a.sources,a.created,
                    (SELECT u.content FROM messages u WHERE u.chat_id=a.chat_id AND u.id<a.id AND u.role='user' ORDER BY u.id DESC LIMIT 1) AS question
                    FROM messages a JOIN chats c ON c.id=a.chat_id WHERE a.role='assistant' AND a.rating IS NOT NULL AND c.project_id=? ORDER BY a.id""", (active_project_id(),))
        for r in rows:
            try: r["sources"] = [{"name": x.get("name"), "page": x.get("page"), "score": x.get("score")} for x in json.loads(r["sources"] or "[]")]
            except Exception: r["sources"] = []
        b = json.dumps(rows, ensure_ascii=False, indent=1).encode("utf-8")
        h.send_response(200); h.send_header("Content-Type", "application/json; charset=utf-8")
        h.send_header("Content-Disposition", "attachment; filename=feedback.json"); h.send_header("Content-Length", str(len(b))); h.end_headers(); h.wfile.write(b)

    @registry.route("GET", r"/api/chats/(\d+)/export")
    def chat_export(h, m, qs):
        cid = int(m[1]); fmt = qs.get("format", "md").lower()
        if fmt not in ("md", "txt"): return h.js({"error": "Формат экспорта: md или txt"}, 400)
        chats_row = query("SELECT title FROM chats WHERE id=? AND project_id=?", (cid, active_project_id()))
        if not chats_row: return h.js({"error": "Чат не найден"}, 404)
        msgs = query("SELECT role,content,thinking,sources,created FROM messages WHERE chat_id=? ORDER BY id", (cid,))
        title = chats_row[0]["title"] or "Чат"
        lines = [("# " + title) if fmt == "md" else title, ""]
        for x in msgs:
            role = "Пользователь" if x["role"] == "user" else "Ассистент"
            lines += [(("## " if fmt == "md" else "") + role), x["content"] or "", ""]
            if x["sources"]:
                try: sources = json.loads(x["sources"])
                except Exception: sources = []
                if sources:
                    lines.append("Источники:" if fmt == "txt" else "**Источники:**")
                    for z in sources:
                        lines.append(f"- {z.get('name','Документ')}" + (f", стр. {z['page']}" if z.get("page") else ""))
                    lines.append("")
        data = "\n".join(lines).encode("utf-8")
        h.send_response(200); h.send_header("Content-Type", "text/plain; charset=utf-8")
        h.send_header("Content-Disposition", f"attachment; filename=chat_{cid}.{fmt}")
        h.send_header("Content-Length", str(len(data))); h.end_headers(); h.wfile.write(data)

    return message_rate, message_get, feedback, chat_export


def register_diagnostics_routes(registry, *, diagnostics):
    """Управление подробной диагностикой и безопасная отдача ZIP-архива."""

    @registry.route("GET", "/api/diagnostics")
    def diagnostics_status(h, _m, _qs):
        h.js(diagnostics.status())

    @registry.route("POST", "/api/diagnostics")
    def diagnostics_toggle(h, _m, _qs):
        payload = h.jbody()
        enabled = payload.get("enabled")
        if not isinstance(enabled, bool):
            return h.js({"error": "Параметр enabled должен быть boolean"}, 400)
        h.js(diagnostics.set_enabled(enabled))

    @registry.route("GET", "/api/diagnostics/export")
    def diagnostics_export(h, _m, _qs):
        try:
            path = diagnostics.export_zip()
            size = os.path.getsize(path)
            h.send_response(200)
            h.send_header("Content-Type", "application/zip")
            h.send_header("Content-Disposition", 'attachment; filename="ollama-gui-diagnostics.zip"')
            h.send_header("Content-Length", str(size))
            h.send_header("Cache-Control", "no-store")
            h.end_headers()
            with open(path, "rb") as stream:
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    h.wfile.write(chunk)
        except Exception as error:
            h.js({"error": "Не удалось сформировать архив: " + str(error)}, 500)

    return diagnostics_status, diagnostics_toggle, diagnostics_export


def register_chat_send_route(registry, *, query, active_project_id, chat_service, settings, serialize):
    """Отправка вопроса в чат: NDJSON-поток событий. Генерация — в core.chat.ChatService."""

    @registry.route("POST", r"/api/chats/(\d+)/send")
    @serialize
    def send(h, m, _qs):
        raw_txt = h.jbody().get("content")
        txt = raw_txt.strip() if isinstance(raw_txt, str) else ""
        cid = int(m[1]); chat = query("SELECT * FROM chats WHERE id=? AND project_id=?", (cid, active_project_id()))
        if not chat or not txt: return h.js({"error": "Пустой запрос"}, 400)
        chat = chat[0]
        if len(txt) > 20000: return h.js({"error": "Сообщение слишком длинное (лимит 20 000 символов)"}, 413)
        current = dict(settings)
        try:
            prev = chat_service.save_user_message(chat, txt, current)
        except MessageSaveError as exc:
            return h.js({"error": str(exc)}, 500)

        h.send_response(200)
        h.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        h.send_header("Cache-Control", "no-store")
        h.send_header("Connection", "close")
        h.end_headers()
        h.close_connection = True

        def emit(o):
            h.wfile.write((json.dumps(o, ensure_ascii=False) + "\n").encode()); h.wfile.flush()

        chat_service.generate(chat, txt, prev, current, emit)

    return send
