"""Иерархический анализ документов с сохранением покрытия страниц и разделов.

Модуль не зависит от HTTP-обработчиков и конкретного клиента Ollama.
Доступ к БД, настройки, чат-модель и разбор текста передаются через конструктор.
"""
import json
import logging
import threading
import time


ANALYSIS_SYSTEM_PROMPT = (
    "Ты анализируешь техническую документацию. Используй только предоставленный текст. "
    "Не додумывай отсутствующие сведения. Сохраняй обозначения, числа, единицы измерения и условия. "
    "Если данных нет, прямо укажи это."
)


def analysis_chat(prompt, settings, *, oll, acquire_ollama, release_ollama):
    """Один запрос к чат-модели для анализа документа; зависимости от Ollama передаются явно."""
    options = {"temperature": 0.2, "top_p": 0.85, "num_ctx": int(settings.get("num_ctx", 8192)),
               "num_predict": min(1200, max(700, int(settings.get("num_predict", 1000) or 1000)))}
    payload = {"model": settings["chat_model"], "stream": False, "think": False,
               "messages": [{"role": "system", "content": ANALYSIS_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt}],
               "options": options, "keep_alive": settings.get("keep_alive", "30m")}
    acquire_ollama()
    try:
        try:
            with oll("/api/chat", payload, t=900, lock=False) as response:
                data = json.loads(response.read().decode("utf-8"))
        except RuntimeError as exc:
            if "think" not in str(exc): raise
            payload.pop("think", None)
            with oll("/api/chat", payload, t=900, lock=False) as response:
                data = json.loads(response.read().decode("utf-8"))
    finally:
        release_ollama()
    message = (data.get("message") or {}).get("content", "").strip()
    if not message:
        raise RuntimeError("Модель вернула пустой результат анализа")
    return message


class DocumentAnalyzer:
    """Координирует фоновый анализ документа и сохранение промежуточных результатов."""

    def __init__(self, query, settings, chat, pages_from_fulltext,
                 thread_factory=None):
        self.query = query
        self.settings = settings
        self.chat = chat
        self.pages_from_fulltext = pages_from_fulltext
        self.thread_factory = thread_factory or threading.Thread
        self.lock = threading.Lock()
        self.active = set()
        self.threads = {}

    def update(self, run_id, **fields):
        """Атомарно обновляет поля запуска и время последнего изменения."""
        allowed = {"status", "progress", "total", "phase", "error", "result"}
        unknown = set(fields) - allowed
        if unknown:
            raise ValueError("Недопустимые поля запуска анализа: " + ", ".join(sorted(unknown)))
        fields["updated"] = time.time()
        assignments = ",".join(f"{name}=?" for name in fields)
        self.query(
            f"UPDATE document_analysis_runs SET {assignments} WHERE id=?",
            tuple(fields.values()) + (int(run_id),),
        )

    def _chat(self, prompt):
        return self.chat(prompt, dict(self.settings))

    def run(self, run_id, doc_id, project_id):
        """Выполняет анализ разделов, промежуточное сведение и финальный обзор."""
        run_id, doc_id, project_id = int(run_id), int(doc_id), int(project_id)
        try:
            rows = self.query(
                "SELECT name,fulltext,pages FROM documents "
                "WHERE id=? AND project_id=? AND status='ready'",
                (doc_id, project_id),
            )
            if not rows or not (rows[0].get("fulltext") or "").strip():
                raise RuntimeError("Документ не найден или в нём отсутствует извлечённый текст")
            doc = rows[0]
            pages = self.pages_from_fulltext(doc["fulltext"])
            pages_with_text = [int(page) for page, text in pages if page and (text or "").strip()]
            pages_without_text = [int(page) for page, text in pages if page and not (text or "").strip()]

            # Сохраняем исходную группировку: максимум 5 страниц или около 11.5 тыс. символов.
            groups, current, chars = [], [], 0
            for page_no, page_text in pages:
                page_text = (page_text or "").strip()
                if not page_text:
                    continue
                if current and (len(current) >= 5 or chars + len(page_text) > 11500):
                    groups.append(current)
                    current, chars = [], 0
                current.append((page_no, page_text))
                chars += len(page_text)
            if current:
                groups.append(current)
            if not groups:
                raise RuntimeError("Не удалось выделить текстовые разделы")

            self.query(
                "UPDATE document_analysis_runs SET total=?,status='running',"
                "phase='Анализ разделов',updated=? WHERE id=?",
                (len(groups), time.time(), run_id),
            )
            section_results = []
            for index, group in enumerate(groups, 1):
                if not self.query(
                    "SELECT id FROM document_analysis_runs WHERE id=?", (run_id,)
                ):
                    raise RuntimeError("Анализ отменён: документ или запись анализа удалены")
                start_page = next((page for page, _ in group if page), None)
                end_page = next((page for page, _ in reversed(group) if page), start_page)
                body = "\n\n".join(
                    (f"[Страница {page}]\n" if page else "") + text
                    for page, text in group
                )
                prompt = (
                    f"Документ: {doc['name']}\nРаздел {index} из {len(groups)}; "
                    f"страницы {start_page or '?'}–{end_page or '?'}\n\n"
                    "Проанализируй этот фрагмент документа. Верни структурированный результат с разделами: "
                    "1) Основное содержание; 2) Факты, параметры и числовые значения (с единицами); "
                    "3) Операции, требования и ограничения; 4) Обозначения и сокращения; "
                    "5) Связи с другими разделами/ссылки; 6) Неясности и недостающие данные. "
                    "Не делай выводов за пределами текста. Сохраняй номера страниц.\n\nТЕКСТ:\n" + body
                )
                self.query(
                    "INSERT OR REPLACE INTO document_analysis_sections"
                    "(run_id,section_no,page_start,page_end,status,summary) VALUES(?,?,?,?,?,?)",
                    (run_id, index, start_page, end_page, "running", ""),
                )
                summary = self._chat(prompt)
                self.query(
                    "UPDATE document_analysis_sections SET status='done',summary=? "
                    "WHERE run_id=? AND section_no=?",
                    (summary, run_id, index),
                )
                section_results.append({
                    "section": index, "page_start": start_page,
                    "page_end": end_page, "summary": summary,
                })
                self.update(
                    run_id, progress=index,
                    phase=f"Обработано разделов: {index}/{len(groups)}",
                )

            self.update(run_id, phase="Иерархическое сведение результатов")
            level = [
                {
                    "label": f"раздел {item['section']}",
                    "pages": f"{item['page_start']}–{item['page_end']}",
                    "text": item["summary"],
                }
                for item in section_results
            ]
            level_no = 1
            while len(level) > 5:
                reduced = []
                for offset in range(0, len(level), 5):
                    batch = level[offset:offset + 5]
                    material = "\n\n".join(
                        f"{item['label']} (стр. {item['pages']}):\n{item['text']}"
                        for item in batch
                    )
                    prompt = (
                        f"Документ: {doc['name']}. Уровень сводки {level_no}.\n"
                        "Сведи следующие аналитические сводки в одну компактную промежуточную сводку. "
                        "Сохрани все значимые числовые параметры, обозначения, требования, зависимости, противоречия и номера страниц. "
                        "Не добавляй внешние сведения и не теряй оговорки. Объём — не более 700 слов.\n\n"
                        + material
                    )
                    text_out = self._chat(prompt)
                    reduced.append({
                        "label": f"сводка уровня {level_no}, блок {offset // 5 + 1}",
                        "pages": f"{batch[0]['pages']} … {batch[-1]['pages']}",
                        "text": text_out,
                    })
                level = reduced
                level_no += 1
                self.update(run_id, phase=f"Сведение уровня {level_no}")

            compact = "\n\n".join(
                f"{item['label']} (стр. {item['pages']}):\n{item['text']}"
                for item in level
            )
            final_prompt = (
                f"Документ: {doc['name']}\nПроанализировано разделов: {len(groups)}.\n\n"
                "Сведи результаты в целостный технический обзор. Не теряй противоречия между разделами и не сглаживай их. "
                "Структура: 1) Назначение и общая структура; 2) Ключевые технические сведения; "
                "3) Параметры и требования; 4) Обозначения; 5) Межраздельные зависимости; "
                "6) Противоречия и пробелы; 7) Указатель важных сведений по страницам. "
                "Не добавляй внешние сведения. Если результат не помещается, приоритизируй точность и ссылки на страницы.\n\n"
                + compact
            )
            final = self._chat(final_prompt)
            coverage = [
                {
                    "section": item["section"], "page_start": item["page_start"],
                    "page_end": item["page_end"], "status": "done",
                }
                for item in section_results
            ]
            coverage.extend(
                {"section": None, "page_start": page, "page_end": page, "status": "no_text"}
                for page in pages_without_text
            )
            result = {
                "document": doc["name"],
                "pages_detected": int(doc.get("pages") or len(pages)),
                "pages_with_text": pages_with_text,
                "pages_without_text": pages_without_text,
                "sections_processed": len(groups),
                "coverage": coverage,
                "section_results": section_results,
                "final": final,
            }
            self.update(
                run_id, status="done", progress=len(groups), total=len(groups),
                phase="Завершено", result=json.dumps(result, ensure_ascii=False), error="",
            )
        except Exception as exc:
            logging.exception("Document analysis run %s failed", run_id)
            try:
                self.update(run_id, status="error", error=str(exc)[:1000], phase="Ошибка")
            except Exception:
                logging.exception("Не удалось сохранить ошибку анализа %s", run_id)
        finally:
            with self.lock:
                self.active.discard(run_id)
                self.threads.pop(run_id, None)

    def start(self, doc_id, project_id):
        """Создаёт один запуск на документ и запускает фоновый поток."""
        doc_id, project_id = int(doc_id), int(project_id)
        rows = self.query(
            "SELECT id FROM documents WHERE id=? AND project_id=? AND status='ready'",
            (doc_id, project_id),
        )
        if not rows:
            raise ValueError("Документ не готов к анализу или не принадлежит текущему проекту")
        with self.lock:
            active = self.query(
                "SELECT id FROM document_analysis_runs "
                "WHERE doc_id=? AND status IN ('queued','running')",
                (doc_id,),
            )
            if active:
                return active[0]["id"]
            now = time.time()
            run_id = self.query(
                "INSERT INTO document_analysis_runs"
                "(doc_id,project_id,status,model,created,updated) VALUES(?,?,?,?,?,?)",
                (doc_id, project_id, "queued", self.settings["chat_model"], now, now),
                True,
            )
            self.active.add(run_id)
            try:
                thread = self.thread_factory(
                    target=self.run, args=(run_id, doc_id, project_id),
                    daemon=True, name=f"doc-analysis-{run_id}",
                )
                self.threads[run_id] = thread
                thread.start()
            except Exception as exc:
                self.threads.pop(run_id, None)
                self.active.discard(run_id)
                self.update(run_id, status="error", error=str(exc)[:1000], phase="Ошибка запуска")
                raise
            return run_id

    def wait_for_idle(self):
        """Ожидает завершения всех запущенных анализов и очищает их записи."""
        while True:
            with self.lock:
                pending = list(self.threads.items())
            if not pending:
                return
            for run_id, thread in pending:
                thread.join()
                with self.lock:
                    if self.threads.get(run_id) is thread:
                        self.threads.pop(run_id, None)
