"""Очередь, блокировки и индексирование документов."""
import json
import logging
import os
import re
import queue
import threading
import time
from array import array


class DocumentError(Exception):
    """Ожидаемая ошибка операции с документом; status — предлагаемый HTTP-код (404, 409 и т.п.)."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def auto_title(raw, ext, *, settings, oll, strip_think):
    """Название по содержимому: сначала через модель чата, при сбое — первая осмысленная строка."""
    text = re.sub(r"\s+", " ", raw).strip()[:2000]; t = ""
    if text:
        try:
            pl = {"model": settings["chat_model"], "stream": False, "think": False, "keep_alive": settings["keep_alive"],
                  "options": {"temperature": 0.2, "num_predict": 48, "num_ctx": int(settings["num_ctx"])},  # num_ctx как у чата: иначе Ollama перезагружает модель
                  "messages": [{"role": "user", "content": "Придумай короткое название документа (3–8 слов, без кавычек и расширения файла) "
                                "по началу его текста. Ответь только названием.\n\nТЕКСТ:\n" + text}]}
            try: r = oll("/api/chat", pl, 180, background=True)
            except RuntimeError as e:
                if "think" not in str(e): raise
                pl.pop("think"); r = oll("/api/chat", pl, 180, background=True)
            with r: t = json.loads(r.read())["message"]["content"]
        except Exception: t = ""
    t = strip_think(t)
    if len(t) < 3: t = next((l.strip() for l in raw.split("\n") if len(re.findall(r"\w", l)) >= 8), "")
    t = next((l for l in t.split("\n") if l.strip()), "")
    t = re.sub(r"\s+", " ", re.sub(r'[\\/:*?"<>|«»]+', "", t)).strip(" .-—#*")[:90].strip()
    return t + ext if len(t) >= 3 else ""


class DocumentProcessor:
    """Координирует извлечение, разбиение, эмбеддинги и атомарную запись чанков."""

    def __init__(self, settings, data_dir, database, query, has_fts5,
                 extract, auto_title, embed, nrm, split_rich, pages_from_fulltext,
                 make_doc_summary, extract_identifiers, bump, cancelled,
                 max_extracted_chars, max_chunk=4000, state_lock=None, diagnostics=None):
        self.settings = settings
        self.data_dir = data_dir
        self.database = database
        self.query = query
        self.has_fts5 = has_fts5
        self.extract = extract
        self.auto_title = auto_title
        self.embed = embed
        self.nrm = nrm
        self.split_rich = split_rich
        self.pages_from_fulltext = pages_from_fulltext
        self.make_doc_summary = make_doc_summary
        self.extract_identifiers = extract_identifiers
        self.bump = bump
        self.cancelled = cancelled
        self.max_extracted_chars = max_extracted_chars
        self.max_chunk = max_chunk
        self.diagnostics = diagnostics
        # Короткие критические секции: проверка дубликатов + вставка, постановка в очередь (общий с SettingsUpdateService).
        self.state_lock = state_lock or threading.RLock()
        self.jobs = queue.Queue()
        self.document_locks = {}
        self.document_locks_guard = threading.Lock()
        self.cancelled_docs = set()
        self.rechunk_docs = set()

    def document_lock(self, doc_id):
        with self.document_locks_guard:
            return self.document_locks.setdefault(int(doc_id), threading.RLock())

    def check_cancel(self, doc_id):
        if int(doc_id) in self.cancelled_docs:
            raise self.cancelled()

    def lock_document(self, doc_id, timeout=120):
        lock = self.document_lock(doc_id)
        if not lock.acquire(timeout=timeout):
            raise TimeoutError("Документ ещё обрабатывается — повторите через минуту")
        return lock

    def forget_document(self, doc_id):
        with self.document_locks_guard:
            self.document_locks.pop(int(doc_id), None)
        self.cancelled_docs.discard(int(doc_id))

    def accept_upload(self, tmp, *, name, where, ext, size, sha, project_id, chat_id=None):
        """Регистрирует уже принятый во временный файл документ: дубликат (по SHA-256), новая версия
        (тот же путь) или новый документ. Временный файл либо переносится, либо удаляется.
        При исключении вызывающий удаляет tmp, если он ещё существует. Возвращает {"id","replaced","dup"}."""
        q, pid = self.query, project_id
        did = None; replaced = dup = False
        requeue = False; old_id = None
        with self.state_lock:   # иначе параллельные загрузки создают дубли
            # Дубликат определяется по SHA-256 содержимого, а не по имени/пути.
            ex = q("SELECT id,name,orig,status FROM documents WHERE project_id=? AND sha=? ORDER BY id LIMIT 1", (pid, sha))
            if ex:
                did = ex[0]["id"]; dup = True; os.remove(tmp)
                requeue = ex[0]["status"] == "error"   # идентичный файл ранее не проиндексировался — запускаем повторно
            else:
                old = q("SELECT id,status FROM documents WHERE project_id=? AND orig=? AND ext=?", (pid, where, ext)) if self.settings.get("replace_versions") else []
                if old:
                    old_id = old[0]["id"]
                else:
                    did = q("INSERT INTO documents(name,orig,ext,size,sha,status,created,project_id) VALUES(?,?,?,?,?,'queued',?,?)", (name, where, ext, size, sha, time.time(), pid), True)
                    try: os.replace(tmp, f"{self.data_dir}/files/{did}{ext}")
                    except Exception:
                        q("DELETE FROM documents WHERE id=?", (did,)); raise
                    self.jobs.put(did)
        if requeue:
            try: lk = self.lock_document(did, 5)
            except TimeoutError: lk = None
            if lk:
                try:
                    current = q("SELECT status FROM documents WHERE id=? AND project_id=?", (did, pid))
                    if current and current[0]["status"] == "error":
                        q("UPDATE documents SET status='queued',progress='Повторная обработка',error=NULL WHERE id=?", (did,))
                        self.jobs.put(did); self.bump(did)
                finally: lk.release()
        elif old_id is not None:
            # Новая версия файла с тем же путём: текущая обработка старой версии ПРЕРЫВАЕТСЯ, а не ожидается.
            did = old_id
            self.cancelled_docs.add(did)
            try: lk = self.lock_document(did, 180)
            except TimeoutError:
                self.cancelled_docs.discard(did)
                os.remove(tmp)
                raise DocumentError(f"«{name}» сейчас обрабатывается; повторите загрузку через минуту", 409)
            try:
                self.cancelled_docs.discard(did)
                current = q("SELECT status FROM documents WHERE id=? AND project_id=?", (did, pid))
                if not current: raise RuntimeError("Документ исчез из базы во время загрузки; повторите попытку")
                os.replace(tmp, f"{self.data_dir}/files/{did}{ext}")
                q("UPDATE documents SET sha=?,size=?,status='queued',progress='Новая версия в очереди',error=NULL,pages=0,ocr_pages=0,chunks=0,chars=0 WHERE id=?", (sha, size, did))
                self.bump(did); replaced = True
                if current[0]["status"] != "queued": self.jobs.put(did)
            finally: lk.release()
        if chat_id: q("INSERT OR IGNORE INTO chat_docs VALUES(?,?)", (int(chat_id), did))
        return {"id": did, "replaced": replaced, "dup": dup}

    def retry(self, doc_id, project_id):
        """Повторная обработка документа в состоянии «ошибка» или «готов»."""
        q, i = self.query, int(doc_id)
        if not q("SELECT id FROM documents WHERE id=? AND project_id=?", (i, project_id)):
            raise DocumentError("Документ не найден", 404)
        try: lk = self.lock_document(i, 5)
        except TimeoutError: raise DocumentError("Документ уже обрабатывается", 409)
        try:
            r = q("SELECT status FROM documents WHERE id=? AND project_id=?", (i, project_id))
            if not r: raise DocumentError("Документ не найден", 404)
            if r[0]["status"] not in ("error", "ready"): raise DocumentError("Документ уже обрабатывается", 409)
            self.cancelled_docs.discard(i)
            q("UPDATE documents SET status='queued',error=NULL WHERE id=?", (i,))
            self.jobs.put(i); self.bump(i)
        finally: lk.release()

    def reindex_all(self):
        """Полная переиндексация (повторное извлечение и OCR). Возвращает число поставленных в очередь документов."""
        q = self.query
        with self.state_lock:
            active = q("SELECT COUNT(*) n FROM documents WHERE status IN ('queued','processing')")[0]["n"]
            if active or self.rechunk_docs: raise DocumentError("Дождитесь завершения текущей обработки документов.", 409)
            ids = [r["id"] for r in q("SELECT id FROM documents ORDER BY id")]
            if not ids: return 0
            q("UPDATE documents SET status='queued',progress='Ожидание переиндексации',error=NULL")
            self.bump()
            for i in ids: self.jobs.put(i)
        return len(ids)

    def rechunk_stale(self):
        """Переразбивает готовые документы на фрагменты текущего размера из сохранённого текста: без повторного
        извлечения и OCR. Документы остаются доступными для поиска до замены фрагментов. Возвращает число документов."""
        q = self.query
        with self.state_lock:
            busy = q("SELECT COUNT(*) n FROM documents WHERE status IN ('queued','processing')")[0]["n"]
            if busy or self.rechunk_docs: raise DocumentError("Дождитесь завершения текущей обработки документов.", 409)
            ids = [r["id"] for r in self.stale_chunk_docs()]
            if not ids: return 0
            for k in range(0, len(ids), 400):
                part = ids[k:k + 400]
                q(f"UPDATE documents SET progress='Ожидание переразбиения',error=NULL WHERE id IN ({','.join('?' * len(part))})", part, True)
            self.rechunk_docs.update(ids)
            for i in ids: self.jobs.put(i)
        return len(ids)

    def delete_documents(self, ids):
        """Удаляет документы с чанками, FTS-записями и файлами. Идущая обработка прерывается (cancelled_docs), а не ожидается."""
        ids = sorted({int(i) for i in ids})
        if not ids: return 0
        for i in ids: self.cancelled_docs.add(i)
        locks, got = [], []
        try:
            for i in ids:
                locks.append(self.lock_document(i, 120)); got.append(i)
            ph = ",".join("?" * len(ids))
            c = self.database.connect(timeout=60); c.execute("PRAGMA foreign_keys=ON"); c.execute("PRAGMA busy_timeout=60000")
            try:
                exts = {r[0]: r[1] for r in c.execute(f"SELECT id,ext FROM documents WHERE id IN ({ph})", ids)}
                if self.database.has_fts5: c.execute(f"DELETE FROM chunks_fts WHERE doc_id IN ({ph})", ids)
                c.execute(f"DELETE FROM documents WHERE id IN ({ph})", ids); c.commit()
            finally:
                c.close()
            self.bump(*ids)
            for i, ext in exts.items():
                try: os.remove(f"{self.data_dir}/files/{i}{ext}")
                except OSError: pass
            for i in ids: self.forget_document(i)
            return len(exts)
        except BaseException:
            for i in got: self.cancelled_docs.discard(i)   # эти документы не обрабатывались — флаг отмены им не нужен
            raise
        finally:
            for lk in reversed(locks): lk.release()

    def chunk_params(self):
        size = max(200, min(int(self.settings["chunk_size"]), self.max_chunk))
        overlap = max(0, min(int(self.settings["chunk_overlap"]), size // 2))
        return size, overlap

    def stale_chunk_docs(self):
        size, overlap = self.chunk_params()
        return self.query(
            "SELECT id FROM documents WHERE status='ready' AND chars>0 "
            "AND ((chunk_size IS NULL AND ?=0) OR "
            "(chunk_size IS NOT NULL AND (chunk_size!=? OR chunk_overlap!=?)))",
            (int((size, overlap) == (500, 100)), size, overlap),
        )

    def process(self, doc_id):
        doc_id = int(doc_id)
        rows = self.query("SELECT ext,name,orig,status FROM documents WHERE id=?", (doc_id,))
        if not rows:
            return
        document = rows[0]
        if self.diagnostics is not None:
            self.diagnostics.record("document.processing_started", document_id=doc_id, name=document.get("name"), extension=document.get("ext"), original_path=document.get("orig"))
        saved = None
        if doc_id in self.rechunk_docs and document["status"] == "ready":
            row = self.query("SELECT fulltext,pages,ocr_pages FROM documents WHERE id=?", (doc_id,))[0]
            if (row["fulltext"] or "").strip():
                saved = row

        source_path = os.path.join(self.data_dir, "files", f"{doc_id}{document['ext']}")
        if saved is None and not os.path.isfile(source_path):
            raise RuntimeError("Не найден исходный файл документа")

        def progress(message):
            self.check_cancel(doc_id)
            if self.diagnostics is not None:
                self.diagnostics.record("document.progress", document_id=doc_id, name=name if 'name' in locals() else document.get("name"), progress=message)
            if saved is not None:
                self.query("UPDATE documents SET progress=? WHERE id=?", (message, doc_id))
            else:
                self.query("UPDATE documents SET status='processing',progress=?,error=NULL WHERE id=?", (message, doc_id))

        name = document["name"]
        if saved is not None:
            progress("Переразбиение…")
            pages = self.pages_from_fulltext(saved["fulltext"])
            page_count = int(saved["pages"] or 1)
            ocr_count = int(saved["ocr_pages"] or 0)
        else:
            progress("Подготовка…")
            self.bump(doc_id)
            pages, page_count, ocr_count = self.extract(source_path, document["ext"], progress)
            total_chars = sum(len(text) for _, text in pages)
            if total_chars > self.max_extracted_chars:
                raise RuntimeError(f"Извлечённый текст превышает лимит {self.max_extracted_chars:,} символов")
            if self.settings["auto_rename"] and document["orig"] and document["name"] == os.path.basename(document["orig"].replace("\\", "/")):
                progress("Подбор названия…")
                name = self.auto_title("\n".join(text for _, text in pages), document["ext"]) or name

        chunks = []
        current_heading = ""
        chunk_size, chunk_overlap = self.chunk_params()
        for page_no, text in pages:
            page_chunks = self.split_rich(text, chunk_size, chunk_overlap, initial_heading=current_heading)
            for chunk_text, heading in page_chunks:
                chunks.append((page_no, chunk_text, heading))
                if heading:
                    current_heading = heading
        if not chunks:
            raise RuntimeError("Текст не найден (в том числе после OCR)")

        embedding_inputs = []
        for page_no, chunk_text, heading in chunks:
            meta = [f"Документ: {name}"]
            if page_no: meta.append(f"Стр. {page_no}")
            if heading: meta.append(f"Раздел: {heading}")
            embedding_inputs.append("[" + " | ".join(meta) + "]\n" + chunk_text)

        vectors = []
        for offset in range(0, len(embedding_inputs), 16):
            progress(f"Индексация {offset}/{len(embedding_inputs)}")
            vectors.extend(
                array("f", self.nrm(vector)).tobytes()
                for vector in self.embed(embedding_inputs[offset:offset + 16], background=True)
            )

        full_text = saved["fulltext"] if saved is not None else "\n\n".join(
            (f"[стр. {page_no}]\n" if page_no else "") + text for page_no, text in pages
        )
        summary = self.make_doc_summary(pages)
        self.check_cancel(doc_id)

        connection = self.database.connect(timeout=60)
        connection.execute("PRAGMA foreign_keys=ON")
        connection.execute("PRAGMA busy_timeout=60000")
        try:
            connection.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            if self.has_fts5():
                connection.execute("DELETE FROM chunks_fts WHERE doc_id=?", (doc_id,))
            connection.executemany(
                "INSERT INTO chunks(doc_id,page,heading,text,emb) VALUES(?,?,?,?,?)",
                [(doc_id, page_no, heading, text, vector)
                 for (page_no, text, heading), vector in zip(chunks, vectors)],
            )
            if self.has_fts5():
                connection.execute(
                    "INSERT INTO chunks_fts(rowid, text, chunk_id, doc_id) "
                    "SELECT id, text, id, doc_id FROM chunks WHERE doc_id=?", (doc_id,),
                )
            connection.execute("DELETE FROM identifier_index WHERE doc_id=?", (doc_id,))
            for chunk_id, page_no, heading, chunk_text in connection.execute(
                "SELECT id,page,heading,text FROM chunks WHERE doc_id=?", (doc_id,),
            ).fetchall():
                identifiers = self.extract_identifiers(chunk_text or "")
                if identifiers:
                    connection.executemany(
                        "INSERT OR IGNORE INTO identifier_index"
                        "(doc_id,chunk_id,original,normalized,page,heading) VALUES(?,?,?,?,?,?)",
                        [(doc_id, chunk_id, original, normalized, page_no, heading)
                         for original, normalized in identifiers],
                    )
            connection.execute(
                "UPDATE documents SET status='ready',progress='',error=NULL,"
                "pages=?,ocr_pages=?,chunks=?,chars=?,fulltext=?,summary=?,name=?,"
                "chunk_size=?,chunk_overlap=? WHERE id=?",
                (page_count, ocr_count, len(chunks), len(full_text), full_text,
                 summary, name, chunk_size, chunk_overlap, doc_id),
            )
            connection.commit()
        finally:
            connection.close()
        self.bump(doc_id)

    def worker(self, stop_event=None):
        """Обрабатывает очередь до сигнала остановки.

        Без stop_event сохраняется прежнее поведение бесконечного worker для
        совместимых точек входа. При штатной остановке текущая задача завершается,
        а новые задачи из очереди не запускаются.
        """
        while stop_event is None or not stop_event.is_set():
            try:
                doc_id = self.jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            except Exception:
                logging.exception("Неожиданная ошибка worker-потока при получении задания")
                continue

            # Сигнал мог прийти между проверкой цикла и получением задания.
            # Возвращаем задачу в очередь, чтобы обработать её как ожидающую.
            if stop_event is not None and stop_event.is_set():
                self.jobs.put(doc_id)
                self.jobs.task_done()
                break

            try:
                with self.document_lock(doc_id):
                    self.process(doc_id)
            except self.cancelled:
                logging.info("Обработка документа %s отменена", doc_id)
                self.cancelled_docs.discard(doc_id)
                try:
                    self.query(
                        "UPDATE documents SET status='error',progress='',error='Обработка отменена' "
                        "WHERE id=? AND status='processing'", (doc_id,),
                    )
                except Exception:
                    logging.exception("Не удалось записать статус отмены для документа %s", doc_id)
                finally:
                    self.bump(doc_id)
            except Exception as error:
                if self.diagnostics is not None:
                    self.diagnostics.record("document.processing_error", document_id=doc_id, error=str(error))
                logging.exception("Ошибка обработки документа %s", doc_id)
                try:
                    status_rows = self.query("SELECT status FROM documents WHERE id=?", (doc_id,))
                    if doc_id in self.rechunk_docs and status_rows and status_rows[0]["status"] == "ready":
                        self.query(
                            "UPDATE documents SET progress='',error=? WHERE id=?",
                            ("Переразбиение не выполнено: " + str(error)[:300], doc_id),
                        )
                    else:
                        self.query(
                            "UPDATE documents SET status='error',progress='',error=? WHERE id=?",
                            (str(error)[:400], doc_id),
                        )
                except Exception:
                    logging.exception("Не удалось записать статус ошибки для документа %s", doc_id)
                finally:
                    self.bump(doc_id)
            finally:
                self.rechunk_docs.discard(doc_id)
                try:
                    self.jobs.task_done()
                except Exception:
                    logging.exception("Не удалось отметить задание %s завершённым", doc_id)

        if stop_event is not None and stop_event.is_set():
            # Обычные документы уже имеют status='queued'/'processing' в SQLite
            # и будут восстановлены при следующем запуске. Переразбиение не меняет
            # status='ready', поэтому очищаем только его временную отметку прогресса.
            while True:
                try:
                    pending_id = self.jobs.get_nowait()
                except queue.Empty:
                    break
                try:
                    try:
                        pending_id = int(pending_id)
                    except (TypeError, ValueError):
                        logging.error("Пропущено некорректное задание в очереди при остановке: %r", pending_id)
                        continue
                    if pending_id in self.rechunk_docs:
                        try:
                            self.query(
                                "UPDATE documents SET progress='',error=NULL "
                                "WHERE id=? AND status='ready'",
                                (pending_id,),
                            )
                        except Exception:
                            logging.exception(
                                "Не удалось очистить отметку незавершённого переразбиения документа %s",
                                pending_id,
                            )
                        finally:
                            self.rechunk_docs.discard(pending_id)
                finally:
                    try:
                        self.jobs.task_done()
                    except Exception:
                        logging.exception("Не удалось отметить ожидающее задание завершённым")
