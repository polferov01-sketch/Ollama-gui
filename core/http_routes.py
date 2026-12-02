"""HTTP-маршруты для статических ресурсов интерфейса.

Модуль не знает о состоянии приложения: зависимости передаются явно
при регистрации маршрутов.
"""
import os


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

    @registry.route("PATCH", r"/api/projects/(\\d+)")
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

    @registry.route("DELETE", r"/api/projects/(\\d+)")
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

    @registry.route("GET", r"/api/chats/(\\d+)")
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

    @registry.route("PATCH", r"/api/chats/(\\d+)")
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

    @registry.route("DELETE", r"/api/chats/(\\d+)")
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
