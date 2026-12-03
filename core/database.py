"""SQLite storage, schema initialization, and verified backups.

The on-disk schema and SQL semantics are kept compatible with the previous engine.
Connection creation is centralized; multi-statement callers retain explicit
transaction control where it is required.
"""
import json
import logging
import os
import re
import shutil
import sqlite3
import time


class Database:
    """SQLite access for one application data directory."""

    def __init__(self, path, data_dir, schema_version):
        self.path = path
        self.data_dir = data_dir
        self.schema_version = int(schema_version)
        self.has_fts5 = True

    def connect(
        self,
        timeout=60,
        *,
        row_factory=False,
        foreign_keys=False,
        busy_timeout_ms=None,
        path=None,
    ):
        """Open an independent connection with explicit, consistent options."""
        connection = sqlite3.connect(path or self.path, timeout=timeout)
        if row_factory:
            connection.row_factory = sqlite3.Row
        if foreign_keys:
            connection.execute("PRAGMA foreign_keys=ON")
        if busy_timeout_ms is not None:
            connection.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
        return connection

    def query(self, sql, params=(), write=False):
        """Execute one statement, commit it, and return rows or lastrowid."""
        connection = self.connect(
            timeout=60,
            row_factory=True,
            foreign_keys=True,
            busy_timeout_ms=60000,
        )
        try:
            cursor = connection.execute(sql, params)
            connection.commit()
            return cursor.lastrowid if write else [dict(row) for row in cursor.fetchall()]
        finally:
            connection.close()

    def set_chat_documents(self, chat_id, project_id, doc_ids):
        """Атомарно заменяет набор документов чата (режим поиска «только отмеченные»).
        Идентификаторы, которых нет среди документов проекта (например, уже удалённых), отбрасываются.
        Возвращает отсортированный список фактически сохранённых идентификаторов."""
        ids = sorted({int(i) for i in doc_ids})
        connection = self.connect(timeout=60, foreign_keys=True, busy_timeout_ms=60000)
        try:
            connection.execute("BEGIN IMMEDIATE")
            valid = []
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                valid += [
                    row[0] for row in connection.execute(
                        "SELECT id FROM documents WHERE project_id=? AND id IN (%s)" % ",".join("?" * len(part)),
                        [project_id] + part,
                    )
                ]
            valid.sort()
            connection.execute("DELETE FROM chat_docs WHERE chat_id=?", (chat_id,))
            connection.executemany("INSERT INTO chat_docs VALUES(?,?)", [(chat_id, i) for i in valid])
            connection.commit()
            return valid
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def meta_get(self, key, default=""):
        rows = self.query("SELECT value FROM app_meta WHERE key=?", (key,))
        return rows[0]["value"] if rows else default

    def meta_set(self, key, value):
        self.query(
            "INSERT OR REPLACE INTO app_meta(key,value) VALUES(?,?)",
            (key, str(value)),
            True,
        )

    def default_project_id(self):
        r = self.query("SELECT id FROM projects WHERE name='По умолчанию' ORDER BY id LIMIT 1")
        if not r: raise RuntimeError("Не найден проект «По умолчанию»")
        return int(r[0]["id"])

    def active_project_id(self):
        try:
            pid = int(self.meta_get("active_project_id", self.default_project_id()))
            if self.query("SELECT id FROM projects WHERE id=?", (pid,)): return pid
        except Exception: pass
        pid = self.default_project_id(); self.meta_set("active_project_id", pid); return pid

    def initialize(
        self,
        extract_identifiers,
        make_doc_summary,
        compact_sources,
        embed_model,
        default_embed_model,
    ):
        """Create or migrate schema, preserving existing rows and column formats."""
        self.has_fts5 = True
        c = self.connect(timeout=60, busy_timeout_ms=60000)
        try:
            c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA synchronous=NORMAL")
            uv = c.execute("PRAGMA user_version").fetchone()[0]
            c.executescript("""
            CREATE TABLE IF NOT EXISTS projects(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, created REAL NOT NULL);
            CREATE TABLE IF NOT EXISTS chats(id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, scope TEXT, updated REAL, project_id INTEGER REFERENCES projects(id));
            CREATE TABLE IF NOT EXISTS messages(id INTEGER PRIMARY KEY AUTOINCREMENT, chat_id INTEGER REFERENCES chats(id) ON DELETE CASCADE,
                role TEXT, content TEXT, thinking TEXT, sources TEXT, stats TEXT, created REAL);
            CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, ext TEXT, size INTEGER, sha TEXT, status TEXT,
                progress TEXT, error TEXT, pages INTEGER DEFAULT 0, ocr_pages INTEGER DEFAULT 0, chunks INTEGER DEFAULT 0, chars INTEGER DEFAULT 0,
                fulltext TEXT, created REAL, project_id INTEGER REFERENCES projects(id));
            CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE,
                page INTEGER, text TEXT, emb BLOB);
            CREATE INDEX IF NOT EXISTS ix_chunks_doc ON chunks(doc_id);
            CREATE TABLE IF NOT EXISTS chat_docs(chat_id INTEGER REFERENCES chats(id) ON DELETE CASCADE,
                doc_id INTEGER REFERENCES documents(id) ON DELETE CASCADE, PRIMARY KEY(chat_id, doc_id));
            CREATE TABLE IF NOT EXISTS app_meta(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE IF NOT EXISTS glossary_entries(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                term TEXT NOT NULL,
                normalized_term TEXT NOT NULL,
                expansion TEXT NOT NULL,
                notes TEXT DEFAULT '',
                created REAL NOT NULL,
                updated REAL NOT NULL,
                UNIQUE(project_id, normalized_term)
            );
            CREATE INDEX IF NOT EXISTS ix_glossary_project ON glossary_entries(project_id, term COLLATE NOCASE);
            CREATE TABLE IF NOT EXISTS manual_knowledge(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                source_doc_id INTEGER REFERENCES documents(id) ON DELETE SET NULL,
                source_page INTEGER,
                source_chunk_id INTEGER,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_manual_knowledge_project ON manual_knowledge(project_id, updated DESC);
            CREATE TABLE IF NOT EXISTS document_analysis_runs(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
                status TEXT NOT NULL DEFAULT 'queued',
                progress INTEGER NOT NULL DEFAULT 0,
                total INTEGER NOT NULL DEFAULT 0,
                phase TEXT DEFAULT '',
                error TEXT DEFAULT '',
                result TEXT DEFAULT '',
                model TEXT NOT NULL,
                created REAL NOT NULL,
                updated REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS ix_analysis_doc ON document_analysis_runs(doc_id, created DESC);
            CREATE TABLE IF NOT EXISTS document_analysis_sections(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL REFERENCES document_analysis_runs(id) ON DELETE CASCADE,
                section_no INTEGER NOT NULL,
                page_start INTEGER,
                page_end INTEGER,
                status TEXT NOT NULL DEFAULT 'queued',
                summary TEXT DEFAULT '',
                UNIQUE(run_id, section_no)
            );
            CREATE INDEX IF NOT EXISTS ix_analysis_sections_run ON document_analysis_sections(run_id, section_no);
            CREATE TABLE IF NOT EXISTS identifier_index(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
                original TEXT NOT NULL,
                normalized TEXT NOT NULL,
                page INTEGER,
                heading TEXT,
                UNIQUE(chunk_id, normalized, original)
            );
            CREATE INDEX IF NOT EXISTS ix_identifier_normalized ON identifier_index(normalized);
            CREATE INDEX IF NOT EXISTS ix_identifier_doc ON identifier_index(doc_id);
            CREATE INDEX IF NOT EXISTS ix_identifier_chunk ON identifier_index(chunk_id);
            """)
            # Идемпотентная миграция: старые чаты и документы остаются на месте.
            chat_cols = {r[1] for r in c.execute("PRAGMA table_info(chats)")}
            if "project_id" not in chat_cols: c.execute("ALTER TABLE chats ADD COLUMN project_id INTEGER REFERENCES projects(id)")
            doc_cols = {r[1] for r in c.execute("PRAGMA table_info(documents)")}
            if "orig" not in doc_cols: c.execute("ALTER TABLE documents ADD COLUMN orig TEXT")
            if "project_id" not in doc_cols: c.execute("ALTER TABLE documents ADD COLUMN project_id INTEGER REFERENCES projects(id)")
            if "summary" not in doc_cols: c.execute("ALTER TABLE documents ADD COLUMN summary TEXT")
            if "chunk_size" not in doc_cols: c.execute("ALTER TABLE documents ADD COLUMN chunk_size INTEGER")        # размер нарезки, с которой проиндексирован документ
            if "chunk_overlap" not in doc_cols: c.execute("ALTER TABLE documents ADD COLUMN chunk_overlap INTEGER")
            chunk_cols = {r[1] for r in c.execute("PRAGMA table_info(chunks)")}
            if "heading" not in chunk_cols: c.execute("ALTER TABLE chunks ADD COLUMN heading TEXT")
            if "rating" not in {r[1] for r in c.execute("PRAGMA table_info(messages)")}: c.execute("ALTER TABLE messages ADD COLUMN rating INTEGER")
            c.execute("CREATE INDEX IF NOT EXISTS ix_chats_project ON chats(project_id, updated DESC)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_documents_project ON documents(project_id, status)")
            c.execute("CREATE INDEX IF NOT EXISTS ix_documents_project_sha ON documents(project_id, sha)")
            c.execute("INSERT OR IGNORE INTO projects(name,created) VALUES('По умолчанию',?)", (time.time(),))
            default_id = c.execute("SELECT id FROM projects WHERE name='По умолчанию'").fetchone()[0]
            c.execute("UPDATE chats SET project_id=? WHERE project_id IS NULL", (default_id,))
            c.execute("UPDATE documents SET project_id=? WHERE project_id IS NULL", (default_id,))
            c.execute("INSERT OR IGNORE INTO app_meta(key,value) VALUES('active_project_id',?)", (str(default_id),))
            # Полнотекстовый индекс SQLite FTS5 с BM25 и автоматической миграцией существующих чанков.
            try:
                c.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, chunk_id UNINDEXED, doc_id UNINDEXED, tokenize='unicode61')")
                self.has_fts5 = True
                fts_cnt = c.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
                chk_cnt = c.execute("SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'").fetchone()[0]
                missing_fts = c.execute("SELECT 1 FROM chunks c JOIN documents d ON d.id=c.doc_id LEFT JOIN chunks_fts f ON f.rowid=c.id WHERE d.status='ready' AND f.rowid IS NULL LIMIT 1").fetchone()
                orphan_fts = c.execute("SELECT 1 FROM chunks_fts f LEFT JOIN chunks c ON c.id=f.rowid LEFT JOIN documents d ON d.id=c.doc_id WHERE c.id IS NULL OR d.status!='ready' LIMIT 1").fetchone()
                if fts_cnt != chk_cnt or missing_fts or orphan_fts:
                    logging.warning("Обнаружено расхождение FTS5 (fts=%s, ready_chunks=%s); перестраиваем индекс", fts_cnt, chk_cnt)
                    c.execute("DELETE FROM chunks_fts")
                    c.execute("INSERT INTO chunks_fts(rowid, text, chunk_id, doc_id) SELECT c.id, c.text, c.id, c.doc_id FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'")
            except sqlite3.OperationalError:
                self.has_fts5 = False
                logging.warning("SQLite FTS5 недоступен; используется резервный лексический поиск")
            # Заполняем карточки (summary) для уже готовых документов, если они ещё не сформированы.
            for row in c.execute("SELECT id, fulltext FROM documents WHERE status='ready' AND (summary IS NULL OR summary='') AND fulltext IS NOT NULL").fetchall():
                sm = make_doc_summary([(None, row[1])])
                if sm:
                    c.execute("UPDATE documents SET summary=? WHERE id=?", (sm, row[0]))
            # Однократное заполнение identifier_index для уже существующих чанков.
            # Эмбеддинги и текущие чанки не пересчитываются; переиндексация модели не требуется.
            id_ver = c.execute("SELECT value FROM app_meta WHERE key='identifier_index_version'").fetchone()
            if not id_ver or id_ver[0] != "1":
                old_chunks = c.execute(
                    "SELECT c.id,c.doc_id,c.page,c.heading,c.text FROM chunks c "
                    "JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'"
                ).fetchall()
                for cid, did, page_no, heading, chunk_text in old_chunks:
                    found_ids = extract_identifiers(chunk_text or "")
                    if found_ids:
                        c.executemany(
                            "INSERT OR IGNORE INTO identifier_index(doc_id,chunk_id,original,normalized,page,heading) VALUES(?,?,?,?,?,?)",
                            [(did, cid, original, normalized, page_no, heading) for original, normalized in found_ids]
                        )
                c.execute("INSERT OR REPLACE INTO app_meta(key,value) VALUES('identifier_index_version','1')")
                logging.info("Identifier index initialized for %s existing chunks", len(old_chunks))
            c.commit()
            # Старые базы: считаем текущую модель моделью уже существующих векторов.
            row = c.execute("SELECT value FROM app_meta WHERE key='embedding_model'").fetchone()
            if not row:
                c.execute("INSERT OR REPLACE INTO app_meta(key,value) VALUES('embedding_model',?)", (str(embed_model or default_embed_model),))
            # v3: в messages.sources раньше хранились полные тексты чанков (и целые документы) — ужимаем до превью.
            shrunk = 0
            if uv < 3:
                for mid, raw in c.execute("SELECT id, sources FROM messages WHERE sources IS NOT NULL AND length(sources) > 3000").fetchall():
                    try:
                        c.execute("UPDATE messages SET sources=? WHERE id=?", (json.dumps(compact_sources(json.loads(raw)), ensure_ascii=False), mid))
                        shrunk += 1
                    except Exception:
                        pass
            # Однократный перенос старых .note в отдельный приоритетный слой. Исходные документы не удаляем.
            migrated = c.execute("SELECT value FROM app_meta WHERE key='manual_knowledge_migrated_v1'").fetchone()
            if not migrated:
                legacy = c.execute("SELECT id,project_id,name,fulltext,created FROM documents WHERE ext='.note' AND fulltext IS NOT NULL AND trim(fulltext)!=''").fetchall()
                for did, pid, name, fulltext, created in legacy:
                    title = (name or 'Ручная запись').removeprefix('Заметка: ').strip()[:160]
                    text = str(fulltext).strip()
                    if text.startswith(title): text = text[len(title):].lstrip('\r\n :')
                    if text:
                        c.execute("INSERT INTO manual_knowledge(project_id,title,text,source_doc_id,created,updated) VALUES(?,?,?,?,?,?)",
                                  (pid,title,text,did,created or time.time(),created or time.time()))
                c.execute("INSERT OR REPLACE INTO app_meta(key,value) VALUES('manual_knowledge_migrated_v1','1')")
            c.execute(f"PRAGMA user_version={self.schema_version}")
            c.commit()
            if shrunk >= 100:
                try:
                    logging.info("Сжато sources у %s сообщений; выполняется VACUUM", shrunk); c.execute("VACUUM")
                except Exception as e:
                    logging.warning("VACUUM не выполнен: %s", e)
        
        finally:
            c.close()
        return self.has_fts5

    def integrity_check(self, path=None):
        """Run a full SQLite structural check and foreign-key consistency check."""
        connection = self.connect(timeout=60, path=path)
        try:
            integrity_rows = [row[0] for row in connection.execute("PRAGMA integrity_check")]
            foreign_key_rows = [
                tuple(row) for row in connection.execute("PRAGMA foreign_key_check")
            ]
            return {
                "ok": integrity_rows == ["ok"] and not foreign_key_rows,
                "integrity": integrity_rows,
                "foreign_key_errors": foreign_key_rows,
            }
        finally:
            connection.close()

    def backup(self):
        """Create a snapshot and publish it only after independent integrity checks."""
        if not (os.path.exists(self.path) and os.path.getsize(self.path) > 0):
            return None

        try:
            source = self.connect(timeout=5)
            try:
                user_version = source.execute("PRAGMA user_version").fetchone()[0]
            finally:
                source.close()
        except Exception:
            user_version = 0

        migrating = user_version < self.schema_version
        regular = sorted(
            name for name in os.listdir(self.data_dir)
            if re.fullmatch(r"app_backup_\d{8}_\d{6}\.db", name)
        )
        last_age = (
            time.time() - os.path.getmtime(os.path.join(self.data_dir, regular[-1]))
            if regular else float("inf")
        )
        if not migrating and last_age < 12 * 3600:
            return None

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        name = (
            f"app_premigrate_v{user_version}_{timestamp}.db"
            if migrating else f"app_backup_{timestamp}.db"
        )
        final_path = os.path.join(self.data_dir, name)
        temporary_path = final_path + ".tmp"
        size = os.path.getsize(self.path)

        try:
            free = shutil.disk_usage(self.data_dir).free
            if free < size * 1.2 + 50 * 1024 * 1024:
                raise OSError(
                    f"недостаточно места на диске: свободно {free // 2**20} МБ, "
                    f"нужно около {int(size * 1.2) // 2**20} МБ"
                )

            source = self.connect(timeout=5)
            destination = None
            try:
                destination = sqlite3.connect(temporary_path, timeout=5)
                source.backup(destination)
                integrity_rows = [
                    row[0] for row in destination.execute("PRAGMA integrity_check")
                ]
                foreign_key_rows = destination.execute(
                    "PRAGMA foreign_key_check"
                ).fetchall()
                if integrity_rows != ["ok"] or foreign_key_rows:
                    raise sqlite3.DatabaseError(
                        "Проверка резервной копии не пройдена: "
                        f"integrity_check={integrity_rows}, "
                        f"foreign_key_errors={len(foreign_key_rows)}"
                    )
            finally:
                if destination is not None:
                    destination.close()
                source.close()

            os.replace(temporary_path, final_path)
        except Exception as error:
            logging.exception("Не удалось создать или проверить резервную копию БД")
            try:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
            except OSError:
                logging.warning("Не удалось удалить временную резервную копию: %s", temporary_path)
            if migrating:
                raise SystemExit(
                    "Запуск отменён: не удалось создать и проверить резервную копию "
                    f"перед миграцией базы ({error})."
                )
            print("Предупреждение: резервная копия БД не создана:", error)
            return None

        for pattern, keep in (
            (r"app_backup_\d{8}_\d{6}\.db", 7),
            (r"app_premigrate_v\d+_\d{8}_\d{6}\.db", 3),
        ):
            old_files = sorted(
                name for name in os.listdir(self.data_dir)
                if re.fullmatch(pattern, name)
            )
            for old_name in old_files[:-keep]:
                try:
                    os.remove(os.path.join(self.data_dir, old_name))
                except OSError:
                    logging.warning("Не удалось удалить старую резервную копию: %s", old_name)

        return final_path
