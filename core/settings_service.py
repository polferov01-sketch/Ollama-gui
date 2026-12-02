"""Валидация и применение изменений настроек приложения.

HTTP и детали Ollama здесь не реализуются: сервис получает необходимые
локальные зависимости явно. Формат settings.json и порядок переиндексации
сохранены совместимыми с прежним API-обработчиком.
"""


class SettingsUpdateService:
    """Проверяет настройки и координирует смену embedding-модели."""

    FLOAT_FIELDS = (
        "temperature", "top_p", "min_p", "repeat_penalty", "rag_min_score",
    )
    NUMERIC_RANGES = {
        "temperature": (0, 2), "top_p": (0, 1), "top_k": (1, 1000),
        "min_p": (0, 1), "repeat_penalty": (0.1, 3),
        "num_ctx": (2048, 131072), "num_predict": (-1, 131072),
        "seed": (-1, 2147483647), "rag_top_k": (1, 100),
        "rag_min_score": (-1, 1), "chunk_size": (200, 4000),
        "chunk_overlap": (0, 2000), "history_msgs": (0, 100),
        "ocr_dpi": (100, 600), "ocr_workers": (1, 16),
        "max_upload_mb": (1, 4096), "max_pdf_pages": (0, 1000000),
        "rag_neighbors": (0, 3), "max_docx_ocr_images": (0, 500),
        "abbyy_timeout": (60, 86400),
    }
    BOOLEAN_FIELDS = (
        "think", "auto_rename", "full_doc", "rag_fill", "ocr_preprocess",
        "pdf_tables", "replace_versions", "rewrite_followups", "rag_spread",
        "verify_answers", "skip_hidden_sheets", "abbyy_fallback",
        "abbyy_embedded_images", "reranker_enabled",
    )
    STRING_FIELDS = (
        "chat_model", "embed_model", "ollama_url", "keep_alive",
        "system_prompt", "ocr_lang", "tesseract_cmd", "tessdata_dir",
        "verify_model", "ocr_mode", "ocr_engine", "abbyy_cmd", "abbyy_lang",
        "abbyy_pdf_scope", "reranker_model", "reranker_device",
    )
    REQUIRED_STRINGS = ("chat_model", "embed_model", "ollama_url", "tesseract_cmd")

    def __init__(
        self, *, settings, defaults, query, jobs, bump, meta_set, state_lock,
        save, find_finecmd, ollama_url_validator,
    ):
        dependencies = {
            "query": query, "bump": bump, "meta_set": meta_set,
            "save": save, "find_finecmd": find_finecmd,
            "ollama_url_validator": ollama_url_validator,
        }
        invalid = [name for name, value in dependencies.items() if not callable(value)]
        if invalid:
            raise TypeError(
                "Некорректные зависимости SettingsUpdateService: " + ", ".join(invalid)
            )
        if not callable(getattr(jobs, "put", None)):
            raise TypeError("jobs должен предоставлять метод put")
        if not callable(getattr(state_lock, "__enter__", None)):
            raise TypeError("state_lock должен поддерживать контекстный менеджер")

        self.settings = settings
        self.defaults = defaults
        self.query = query
        self.jobs = jobs
        self.bump = bump
        self.meta_set = meta_set
        self.state_lock = state_lock
        self.save = save
        self.find_finecmd = find_finecmd
        self.ollama_url_validator = ollama_url_validator

    def get_payload(self):
        """Сохраняет прежний контракт GET /api/settings."""
        return {"s": self.settings, "def": self.defaults}

    def validate(self, incoming):
        """Возвращает только известные настройки после прежней валидации."""
        if not isinstance(incoming, dict):
            raise ValueError("Ожидался JSON-объект")

        values = {
            key: value
            for key, value in incoming.items()
            if key in self.defaults and key != "settings_version"
        }

        for key, (lower, upper) in self.NUMERIC_RANGES.items():
            if key not in values:
                continue
            if isinstance(values[key], bool):
                raise ValueError(f"{key}: ожидается число")
            try:
                value = float(values[key]) if key in self.FLOAT_FIELDS else int(values[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key}: ожидается число")
            if value != value or not lower <= value <= upper:
                raise ValueError(f"{key}: допустимый диапазон {lower}–{upper}")
            values[key] = value

        if (
            "chunk_overlap" in values
            and values["chunk_overlap"]
            > int(values.get("chunk_size", self.settings["chunk_size"])) // 2
        ):
            raise ValueError("chunk_overlap не должен превышать половину chunk_size")

        for key in self.BOOLEAN_FIELDS:
            if key in values and not isinstance(values[key], bool):
                raise ValueError(f"{key}: ожидается логическое значение")

        for key in self.STRING_FIELDS:
            if key in values:
                if not isinstance(values[key], str):
                    raise ValueError(f"{key}: ожидается строка")
                values[key] = values[key].strip()

        for key in self.REQUIRED_STRINGS:
            if key in values and not values[key]:
                raise ValueError(f"{key}: значение не может быть пустым")

        if "ocr_mode" in values and values["ocr_mode"] not in ("auto", "force", "never"):
            raise ValueError("ocr_mode: auto, force или never")
        if "ocr_engine" in values and values["ocr_engine"] not in ("tesseract", "abbyy"):
            raise ValueError("ocr_engine: tesseract или abbyy")
        if "abbyy_pdf_scope" in values and values["abbyy_pdf_scope"] not in ("scans", "mixed", "all"):
            raise ValueError("abbyy_pdf_scope: scans, mixed или all")
        if "reranker_device" in values and values["reranker_device"] not in ("auto", "cuda", "cpu"):
            raise ValueError("reranker_device: auto, cuda или cpu")
        if "reranker_model" in values and not values["reranker_model"]:
            raise ValueError("reranker_model: значение не может быть пустым")

        if (
            values.get("ocr_engine", self.settings["ocr_engine"]) == "abbyy"
            and not self.find_finecmd(values.get("abbyy_cmd", self.settings["abbyy_cmd"]))
        ):
            raise ValueError(
                "ABBYY FineCmd.exe не найден. Укажите полный путь в поле «Путь к FineCmd.exe» "
                "(например, C:\\Program Files (x86)\\ABBYY FineReader 15\\FineCmd.exe) "
                "или выберите движок tesseract."
            )

        if "ollama_url" in values and not self.ollama_url_validator(values["ollama_url"]):
            raise ValueError(
                "Для автономного режима адрес Ollama должен быть локальным: localhost, "
                "адрес частной сети (192.168.x.x, 10.x.x.x, 172.16–31.x.x), "
                "host.docker.internal или имя хоста без домена"
            )
        return values

    def update(self, incoming):
        """Применяет настройки; возвращает прежнюю пару (JSON payload, HTTP status)."""
        try:
            values = self.validate(incoming)
        except ValueError as exc:
            return {"error": str(exc)}, 400

        old_embed = self.settings["embed_model"]
        new_embed = values.get("embed_model", old_embed)
        if new_embed != old_embed:
            with self.state_lock:
                active = self.query(
                    "SELECT COUNT(*) n FROM documents WHERE status IN ('queued','processing')"
                )[0]["n"]
                if active:
                    return {
                        "error": "Дождитесь завершения текущей обработки документов перед сменой embedding-модели."
                    }, 409

                count = self.query("SELECT COUNT(*) n FROM documents")[0]["n"]
                if count and not incoming.get("reindex"):
                    return {
                        "error": "Смена embedding-модели требует полной переиндексации. "
                                 "Подтвердите действие повторным сохранением с параметром reindex=true."
                    }, 409

                if count:
                    self.settings.update(values)
                    self.query(
                        "UPDATE documents SET status='queued',"
                        "progress='Ожидание переиндексации',error=NULL"
                    )
                    for document in self.query(
                        "SELECT id FROM documents WHERE status='queued'"
                    ):
                        self.jobs.put(document["id"])
                    self.bump()

                self.meta_set("embedding_model", new_embed)

        self.settings.update(values)
        self.save()
        return self.settings, 200
