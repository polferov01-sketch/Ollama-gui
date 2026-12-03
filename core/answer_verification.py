"""Проверка ответов по первоисточникам без зависимости от глобального engine.py."""
import json
import re
import threading


def _cited_numbers(text):
    """Номера источников, на которые ответ ссылается в виде [1], [2, 3]."""
    nums = []
    for grp in re.findall(r"\[([\d,;\s–-]+)\]", text or ""):
        nums += [int(x) for x in re.findall(r"\d+", grp)]
    return nums


class AnswerVerifier:
    """Проверяет тезисы и дословные цитаты по переданным фрагментам."""

    def __init__(self, *, oll, acquire_ollama, release_ollama, json_object_from_text, logger):
        dependencies = {
            "oll": oll,
            "acquire_ollama": acquire_ollama,
            "release_ollama": release_ollama,
            "json_object_from_text": json_object_from_text,
            "logger.exception": getattr(logger, "exception", None),
        }
        invalid = [name for name, value in dependencies.items() if not callable(value)]
        if invalid:
            raise TypeError("Некорректные зависимости AnswerVerifier: " + ", ".join(invalid))
        self.oll = oll
        self.acquire_ollama = acquire_ollama
        self.release_ollama = release_ollama
        self.json_object_from_text = json_object_from_text
        self.logger = logger

    def verify(self, answer, sources, settings):
        """Проверяет тезисы по найденным фрагментам; точные цитаты сверяются программно.
        Источники, на которые ответ ссылается, попадают в проверку первыми; всё, что не вместилось, честно отмечается."""
        if not answer.strip():
            return {"status": "not_checked", "summary": "Ответ пустой — проверка не проводилась.", "claims": []}
        if not sources:
            return {"status": "no_sources", "summary": "Источники не найдены. Ответ не подтверждён документами проекта.", "claims": []}
        try:
            num_ctx = max(2048, int(settings.get("num_ctx", 8192)))
        except Exception:
            num_ctx = 8192
        # Бюджет: контекст минус место под JSON-ответ проверяющего (≈1400 токенов) и инструкцию; ~2 символа на токен.
        total_chars = max(4000, min(24000, int((num_ctx - 1700) * 2.0)))
        answer_budget = min(9000, max(1800, int(total_chars * 0.45)))
        evidence_budget = max(1500, total_chars - answer_budget - 900)
        answer_text = answer[:answer_budget]
        truncated = len(answer) > answer_budget
        n_src = min(len(sources), 12)
        cited = [n for n in dict.fromkeys(_cited_numbers(answer_text)) if 1 <= n <= n_src]
        order = cited + [n for n in range(1, n_src + 1) if n not in cited]
        evidence, source_texts, skipped = [], {}, []
        remaining = evidence_budget
        for i in order:
            src = sources[i - 1]
            txt = re.sub(r"\s+", " ", str(src.get("text") or "")).strip()
            if not txt:
                continue
            take = min(len(txt), 1500, remaining)
            if remaining < 100 or take < 80:
                skipped.append(i); continue
            label = f"[{i}] {src.get('name','Источник')}" + (f", стр. {src.get('page')}" if src.get('page') else "")
            source_texts[i] = txt[:take]
            evidence.append(label + "\n" + txt[:take])
            remaining -= take
        if not evidence:
            return {"status": "not_checked", "summary": "В результатах поиска нет текста фрагментов для проверки.", "claims": []}
        prompt = (
            "Ты — проверяющий достоверность ответа по первоисточникам. Проверь каждый самостоятельный фактический тезис ответа "
            "ТОЛЬКО по предоставленным фрагментам. Не используй общие знания и не додумывай. "
            "Числа, единицы, обозначения, условия и отрицания сверяй буквально. "
            "Статусы: supported — прямо подтверждено; partial — подтверждена только часть/не хватает условий; "
            "unsupported — подтверждения нет или источник говорит другое. Противоречия отмечай conflict=true. "
            "Для supported ОБЯЗАТЕЛЬНО приведи короткую дословную цитату из источника в поле quote (без пересказа); "
            "если дословной цитаты нет, используй partial. Указывай номера источников (они совпадают со ссылками [№] в ответе). Максимум 10 тезисов. "
            "Верни ТОЛЬКО JSON: {\"overall\":\"supported|partial|unsupported\",\"summary\":\"...\","
            "\"claims\":[{\"claim\":\"...\",\"status\":\"supported|partial|unsupported\","
            "\"evidence\":\"...\",\"quote\":\"дословная цитата или пусто\",\"sources\":[1],\"conflict\":false}]}\n\n"
            "ПЕРВОИСТОЧНИКИ:\n" + "\n\n".join(evidence) + "\n\nОТВЕТ ДЛЯ ПРОВЕРКИ:\n" + answer_text
        )
        model = (settings.get("verify_model") or "").strip() or settings["chat_model"]
        pl = {"model": model, "stream": False, "think": False, "format": "json",
              "keep_alive": settings["keep_alive"],
              "options": {"temperature": 0, "num_predict": 1400, "num_ctx": num_ctx},
              "messages": [{"role": "user", "content": prompt}]}
        try:
            self.acquire_ollama()   # проверка уступает очередь чату и не блокирует интерфейс
            try:
                try:
                    try: r = self.oll("/api/chat", pl, 180, background=True)
                    except RuntimeError as e:
                        if "think" not in str(e): raise
                        pl.pop("think"); r = self.oll("/api/chat", pl, 180, background=True)
                    with r: response = json.loads(r.read())
                except RuntimeError as e:
                    # Совместимость со старыми сборками Ollama без режима format=json.
                    if "format" not in str(e).lower(): raise
                    pl.pop("format", None)
                    with self.oll("/api/chat", pl, 180, background=True) as r: response = json.loads(r.read())
                raw = (response.get("message") or {}).get("content", "")
                if not raw: raise ValueError("Ollama вернула пустое поле message.content")
                try:
                    data = self.json_object_from_text(raw)
                except Exception as first_error:
                    # Одна повторная генерация: просим исправить формат, не меняя исходные данные.
                    retry = dict(pl)
                    retry["format"] = "json"
                    retry["options"] = dict(pl["options"], num_predict=1800)
                    retry["messages"] = [{"role": "user", "content":
                        "Преобразуй результат проверки ниже в корректный JSON строго по заданной схеме. "
                        "Не добавляй новые тезисы и не меняй фактические оценки. Верни только JSON-объект.\n\n" +
                        "СХЕМА: {\"overall\":\"supported|partial|unsupported\",\"summary\":\"...\","
                        "\"claims\":[{\"claim\":\"...\",\"status\":\"supported|partial|unsupported\","
                        "\"evidence\":\"...\",\"quote\":\"...\",\"sources\":[1],\"conflict\":false}]}\n\n"
                        "НЕПРАВИЛЬНЫЙ ОТВЕТ:\n" + str(raw)[:12000]}]
                    try:
                        try:
                            with self.oll("/api/chat", retry, 180, background=True) as r: retry_response = json.loads(r.read())
                        except RuntimeError as retry_api_error:
                            if "format" not in str(retry_api_error).lower(): raise
                            retry.pop("format", None)
                            with self.oll("/api/chat", retry, 180, background=True) as r: retry_response = json.loads(r.read())
                        retry_raw = (retry_response.get("message") or {}).get("content", "")
                        data = self.json_object_from_text(retry_raw)
                    except Exception as retry_error:
                        raise ValueError(f"JSON не удалось разобрать после повторной попытки: {retry_error}; первая ошибка: {first_error}")
            finally:
                self.release_ollama()
            if not isinstance(data, dict):
                raise ValueError("Проверяющая модель вернула JSON не в виде объекта")
            raw_claims = data.get("claims")
            if not isinstance(raw_claims, list):
                raise ValueError("В JSON проверки отсутствует массив claims")
            allowed = {"supported", "partial", "unsupported"}
            claims = []
            for c in raw_claims[:10]:
                if not isinstance(c, dict): continue
                status = c.get("status") if c.get("status") in allowed else "partial"
                raw_refs = c.get("sources", [])
                if not isinstance(raw_refs, list): raw_refs = [raw_refs]
                refs = sorted({int(x) for x in raw_refs if str(x).strip().isdigit() and int(x) in source_texts})
                quote = re.sub(r"\s+", " ", str(c.get("quote", ""))).strip()[:500]
                # Проверяем цитату только в источниках, на которые ссылается тезис.
                quote_ok = bool(quote) and any(quote.casefold() in re.sub(r"\s+", " ", source_texts[x]).casefold() for x in refs)
                if status == "supported" and not quote_ok:
                    status = "partial"
                claims.append({"claim": str(c.get("claim", ""))[:500], "status": status,
                               "evidence": str(c.get("evidence", ""))[:700], "quote": quote if quote_ok else "",
                               "quote_valid": quote_ok, "sources": refs,
                               "conflict": bool(c.get("conflict", False))})
            if not claims:
                raise ValueError("Проверяющая модель не вернула список тезисов")
            statuses = [c["status"] for c in claims]
            counts = {k: statuses.count(k) for k in ("supported", "partial", "unsupported")}
            if counts["unsupported"] == len(claims):
                overall = "unsupported"
            elif counts["unsupported"]:
                overall = "mixed"          # есть и подтверждённое, и неподтверждённое — не прячем в «частично»
            elif counts["partial"] or any(c["conflict"] for c in claims):
                overall = "partial"
            else:
                overall = "supported"
            if truncated and overall == "supported":
                overall = "partial"        # проверена только часть ответа — «полностью подтверждено» утверждать нельзя
            notes = ["Дословные цитаты проверены программно; отсутствие подтверждения не означает, что тезис ложен.",
                     "Проверку выполняет языковая модель — её вердикт не заменяет сверку с документом."]
            if truncated: notes.append(f"Проверена только начальная часть ответа ({len(answer_text)} из {len(answer)} символов).")
            if skipped: notes.append("В проверку не поместились источники: " + ", ".join(f"[{n}]" for n in sorted(skipped)) + ".")
            return {"status": overall, "summary": str(data.get("summary", "Проверка выполнена."))[:1000], "claims": claims,
                    "counts": counts, "verification_note": " ".join(notes), "context_chars": total_chars, "model": model,
                    "truncated": truncated, "answer_chars": len(answer), "checked_chars": len(answer_text),
                    "unchecked_sources": sorted(skipped)}
        except Exception as e:
            self.logger.exception("Проверка ответа по источникам не выполнена")
            return {"status": "error", "summary": f"Не удалось проверить подтверждаемость: {str(e)[:250]}", "claims": []}



class AnswerVerificationManager:
    """Управляет фоновыми проверками и записью результатов в сообщения.

    Менеджер владеет реестром потоков, чтобы Application мог дождаться
    завершения всех проверок до освобождения блокировки базы данных.
    Схема БД и формат messages.stats не меняются.
    """

    def __init__(self, verifier, *, query, logger, thread_factory=None):
        if not callable(getattr(verifier, "verify", None)):
            raise TypeError("verifier должен предоставлять метод verify")
        if not callable(query):
            raise TypeError("query должен быть вызываемым объектом")
        if not callable(getattr(logger, "exception", None)):
            raise TypeError("logger должен предоставлять метод exception")
        self.verifier = verifier
        self.query = query
        self.logger = logger
        self.thread_factory = thread_factory or threading.Thread
        self.active = set()
        self.threads = {}
        self.lock = threading.Lock()

    def is_active(self, message_id):
        with self.lock:
            return int(message_id) in self.active

    def fix_stats(self, message_id, raw):
        """Разбирает stats сообщения; «висящая» проверка (приложение перезапускали) помечается как прерванная."""
        try: st = json.loads(raw) if raw else {}
        except Exception: st = {}
        if st.get("verifying") and not self.is_active(message_id):
            st.pop("verifying", None)
            st["verification"] = {"status": "not_checked", "summary": "Проверка была прервана (перезапуск приложения).", "claims": []}
        return st

    def _forget(self, message_id, thread=None):
        message_id = int(message_id)
        with self.lock:
            current = self.threads.get(message_id)
            if thread is None or current is thread:
                self.threads.pop(message_id, None)
                self.active.discard(message_id)

    def _run(self, message_id, answer, sources, settings):
        message_id = int(message_id)
        try:
            try:
                result = self.verifier.verify(answer, sources, settings)
            except Exception as exc:
                self.logger.exception("Сбой фоновой проверки ответа")
                result = {
                    "status": "error",
                    "summary": f"Не удалось проверить подтверждаемость: {str(exc)[:250]}",
                    "claims": [],
                }
            rows = self.query("SELECT stats FROM messages WHERE id=?", (message_id,))
            if rows:
                try:
                    stats = json.loads(rows[0]["stats"] or "{}")
                except Exception:
                    stats = {}
                stats.pop("verifying", None)
                stats["verification"] = result
                self.query(
                    "UPDATE messages SET stats=? WHERE id=?",
                    (json.dumps(stats, ensure_ascii=False), message_id),
                    True,
                )
        except Exception:
            self.logger.exception(
                "Не удалось сохранить результат фоновой проверки сообщения %s",
                message_id,
            )
        finally:
            self._forget(message_id, threading.current_thread())

    def start(self, message_id, answer, sources, settings):
        """Регистрирует и запускает проверку; при ошибке старта снимает регистрацию."""
        message_id = int(message_id)
        thread = self.thread_factory(
            target=self._run,
            args=(message_id, answer, sources, settings),
            daemon=True,
            name=f"answer-verification-{message_id}",
        )
        with self.lock:
            if message_id in self.active:
                raise RuntimeError(f"Проверка сообщения {message_id} уже выполняется")
            self.active.add(message_id)
            self.threads[message_id] = thread
        try:
            thread.start()
        except BaseException:
            self._forget(message_id, thread)
            raise
        return thread

    def wait_for_idle(self):
        """Ожидает завершения всех потоков, не освобождая реестр преждевременно."""
        while True:
            with self.lock:
                pending = list(self.threads.items())
            if not pending:
                return
            for message_id, thread in pending:
                thread.join()
                self._forget(message_id, thread)
