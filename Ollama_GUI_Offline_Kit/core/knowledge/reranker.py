# -*- coding: utf-8 -*-
"""Локальный cross-encoder reranker: ленивая загрузка, fp16 на GPU, CPU fallback с возвратом на CUDA,
метрики работы и самопроверка для индикатора в интерфейсе."""
import logging
import os
import json
import time
import threading
import importlib.util
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]


class LocalCrossEncoderReranker:
    """Оценивает пары (вопрос, фрагмент) через локальную Transformers-модель.

    Веса загружаются только из локального кеша/пути. Сетевые загрузки запрещены.
    При отсутствии зависимостей или модели возвращает None, чтобы сохранить
    работоспособность существующего гибридного поиска.

    Блокировки:
      _lock  — долгие операции (загрузка весов, скоринг); держится на время всей операции.
      _state — короткая блокировка метрик и флагов; status() берёт только её, поэтому
               индикатор в интерфейсе не зависает, пока идёт загрузка или скоринг.
    """

    MAX_LENGTH = 1024          # токенов на пару «вопрос + фрагмент»: при 512 фрагмент крупнее ≈1400 символов оценивался бы по усечённому тексту
    CUDA_RETRY_SECONDS = 300   # через сколько секунд после сбоя CUDA пробуем вернуть модель на GPU
    LOAD_RETRY_SECONDS = 30    # через сколько секунд повторять неудачную загрузку (например, после копирования весов)

    def __init__(self):
        self._lock = threading.RLock()
        self._state = threading.Lock()
        self._model_name = None
        self._requested_device = None
        self._tokenizer = None
        self._model = None
        self._torch = None
        self._device = None
        self._dtype = None
        self._load_error = None
        self._load_attempted = False
        self._load_failed_at = 0.0
        self._loading = False
        self._fallback_at = 0.0
        self._fallback_reason = ""
        self._last_failed = False
        self._stats = {"calls": 0, "failures": 0, "pairs": 0, "last_ok_at": None, "last_ms": None,
                       "last_pairs": 0, "last_error": "", "selftest": None}
        self._static_cache = None
        self._static_cache_at = 0.0

    # ───────────── загрузка ─────────────
    def _drop_model(self):
        """Выгружает модель и возвращает видеопамять Ollama и другим процессам."""
        torch = self._torch
        self._tokenizer = self._model = None
        self._device = self._dtype = None
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def _load(self, model_name, requested_device="auto"):
        same = self._model_name == model_name and self._requested_device == requested_device
        if self._load_attempted and same:
            if self._model is not None:
                return True
            if time.monotonic() - self._load_failed_at < self.LOAD_RETRY_SECONDS:
                return False   # недавняя неудача: не повторяем на каждый запрос, но и не блокируем навсегда

        if self._model is not None:
            self._drop_model()   # смена модели/устройства: сначала освобождаем прежнюю
        self._model_name = model_name
        self._requested_device = requested_device
        self._load_error = None
        self._load_attempted = True
        with self._state:
            self._loading = True
            self._static_cache = None
        try:
            # Проверяем файлы ДО импорта torch: без модели не тратим секунды на загрузку фреймворка.
            local_path = self._resolve_local_model(model_name)
            ok, message = self._has_model_files(local_path) if local_path else (False, "Модель не найдена в локальном кеше или по указанному пути")
            if not ok:
                raise FileNotFoundError(message)

            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            if requested_device == "cpu":
                device = "cpu"
            elif requested_device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("Запрошен CUDA, но CUDA недоступна")
                device = "cuda"
            else:
                device = "cuda" if torch.cuda.is_available() else "cpu"

            tokenizer = AutoTokenizer.from_pretrained(local_path, local_files_only=True, trust_remote_code=False)
            # Веса читаются на CPU в fp32. На GPU переносим в fp16: вдвое меньше видеопамяти (≈1,1 ГБ вместо ≈2,3 ГБ).
            model = AutoModelForSequenceClassification.from_pretrained(local_path, local_files_only=True, trust_remote_code=False)
            dtype = "fp32"
            if device == "cuda":
                try:
                    model.half().to("cuda")
                    dtype = "fp16"
                except Exception as gpu_exc:
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    logging.warning("Не удалось разместить reranker на CUDA; переход на CPU: %s", gpu_exc)
                    model.float().to("cpu")
                    device = "cpu"
                    with self._state:
                        self._fallback_at = time.monotonic()
                        self._fallback_reason = f"не удалось разместить на CUDA: {str(gpu_exc)[:160]}"
            else:
                model.float().to("cpu")
            model.eval()
            self._torch, self._tokenizer, self._model = torch, tokenizer, model
            self._device, self._dtype = device, dtype
            logging.info("Knowledge reranker загружен: %s (%s, %s)", model_name, device, dtype)
            return True
        except Exception as exc:
            self._load_error = str(exc) or exc.__class__.__name__
            self._model = self._tokenizer = None
            self._device = self._dtype = None
            self._load_failed_at = time.monotonic()
            logging.warning("Knowledge reranker недоступен; используется hybrid ranking: %s", exc)
            return False
        finally:
            with self._state:
                self._loading = False
                self._static_cache = None

    def _maybe_restore_cuda(self):
        """После временного сбоя CUDA периодически возвращаем модель на GPU (раньше она оставалась на CPU до перезапуска)."""
        if self._model is None or self._device != "cpu" or self._requested_device == "cpu" or not self._fallback_at:
            return
        if time.monotonic() - self._fallback_at < self.CUDA_RETRY_SECONDS:
            return
        torch = self._torch
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA недоступна")
            self._model.half().to("cuda")
            with self._state:
                self._device, self._dtype = "cuda", "fp16"
                self._fallback_at = 0.0
                self._fallback_reason = ""
            logging.info("Knowledge reranker возвращён на CUDA")
        except Exception as exc:
            try:
                self._model.float().to("cpu")
                torch.cuda.empty_cache()
            except Exception:
                pass
            with self._state:
                self._fallback_at = time.monotonic()
            logging.warning("Возврат reranker на CUDA не удался: %s", exc)

    # ───────────── скоринг ─────────────
    def _run_batches(self, pairs, batch_size):
        """Оценки в исходном порядке пар. Пары сортируются по длине, чтобы padding не раздувал батчи."""
        torch = self._torch
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][1]))
        step = max(1, int(batch_size))
        scored = {}
        for start in range(0, len(order), step):
            idx = order[start:start + step]
            batch = [pairs[i] for i in idx]
            encoded = self._tokenizer(batch, padding=True, truncation=True, max_length=self.MAX_LENGTH, return_tensors="pt")
            encoded = {key: value.to(self._device) for key, value in encoded.items()}
            with torch.inference_mode():
                logits = self._model(**encoded).logits
            values = logits[:, -1] if (logits.ndim == 2 and logits.shape[-1] > 1) else logits.reshape(-1)
            for i, x in zip(idx, values.detach().float().cpu().tolist()):
                scored[i] = float(x)
        return [scored[i] for i in range(len(pairs))]

    def _record(self, ok, pairs=0, elapsed_ms=None, error=""):
        with self._state:
            self._stats["calls"] += 1
            if ok:
                self._stats["pairs"] += pairs
                self._stats["last_ok_at"] = time.time()
                self._stats["last_ms"] = elapsed_ms
                self._stats["last_pairs"] = pairs
                self._last_failed = False
            else:
                self._stats["failures"] += 1
                self._stats["last_error"] = str(error)[:300]
                self._last_failed = True
            self._static_cache = None

    def score(self, query, texts, model_name="BAAI/bge-reranker-v2-m3", device="auto", batch_size=8):
        """Возвращает список float-оценок либо None при недоступности модели."""
        if not texts:
            return []
        with self._lock:
            if not self._load(model_name, device):
                return None
            self._maybe_restore_cuda()
            torch = self._torch
            pairs = [[str(query), str(text or "")] for text in texts]
            started = time.perf_counter()
            try:
                values = self._run_batches(pairs, batch_size)
            except Exception as exc:
                values = None
                if self._device == "cuda":
                    # 1) нехватка VRAM — чистим кэш и повторяем мелкими батчами на GPU;
                    # 2) не помогло — временный откат на CPU (с возвратом на CUDA через CUDA_RETRY_SECONDS).
                    logging.warning("Ошибка CUDA reranker; повтор малыми батчами: %s", exc)
                    try:
                        torch.cuda.empty_cache()
                        values = self._run_batches(pairs, 2)
                    except Exception as exc2:
                        logging.warning("Повтор на CUDA не удался; временный переход на CPU: %s", exc2)
                        try:
                            self._model.float().to("cpu")
                            torch.cuda.empty_cache()
                            with self._state:
                                self._device, self._dtype = "cpu", "fp32"
                                self._fallback_at = time.monotonic()
                                self._fallback_reason = f"ошибка CUDA: {str(exc2)[:160]}"
                            values = self._run_batches(pairs, batch_size)
                        except Exception as cpu_exc:
                            exc = cpu_exc
                if values is None:
                    logging.exception("Ошибка reranker; откат к hybrid ranking: %s", exc)
                    self._record(False, error=exc)
                    self._load_error = str(exc)
                    self._drop_model()
                    self._load_failed_at = time.monotonic()
                    return None
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            if self._device == "cuda":
                try:
                    torch.cuda.empty_cache()   # кэш аллокатора PyTorch не держит видеопамять, нужную Ollama
                except Exception:
                    pass
            self._record(True, pairs=len(pairs), elapsed_ms=elapsed_ms)
            return values

    def selftest(self, model_name="BAAI/bge-reranker-v2-m3", device="auto"):
        """Реальная проверка: релевантный фрагмент обязан получить оценку выше нерелевантного."""
        query = "Какое рабочее давление в гидросистеме?"
        good = "Рабочее давление в гидросистеме составляет 21 МПа."
        bad = "В столовой по пятницам подают борщ и котлеты."
        started = time.perf_counter()
        with self._lock:
            self._load_failed_at = float("-inf")   # ручная проверка всегда делает свежую попытку загрузки
            scores = self.score(query, [bad, good], model_name=model_name, device=device)
        elapsed = round((time.perf_counter() - started) * 1000, 1)
        if scores is None or len(scores) != 2:
            result = {"ok": False, "error": self._load_error or "Модель недоступна", "ms": elapsed}
        else:
            result = {"ok": scores[1] > scores[0], "good": round(scores[1], 3), "bad": round(scores[0], 3), "ms": elapsed}
            if not result["ok"]:
                result["error"] = "Модель загружена, но не отличает релевантный фрагмент от нерелевантного"
        result.update(device=self._device or device, dtype=self._dtype or "", at=time.time())
        with self._state:
            self._stats["selftest"] = result
            self._static_cache = None
        return dict(result)

    # ───────────── диагностика ─────────────
    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    @staticmethod
    def _has_model_files(model_dir):
        """Проверяет наличие конфигурации, токенизатора и весов без загрузки модели."""
        root = Path(model_dir)
        if not root.is_dir() or not (root / "config.json").is_file():
            return False, "Не найдена config.json модели"

        tokenizer_files = ("tokenizer.json", "sentencepiece.bpe.model", "spiece.model", "vocab.json")
        if not any((root / name).is_file() for name in tokenizer_files):
            return False, "Не найдены файлы токенизатора"

        weight_files = ("model.safetensors", "pytorch_model.bin")
        index_files = ("model.safetensors.index.json", "pytorch_model.bin.index.json")
        if any((root / name).is_file() for name in weight_files):
            return True, "Локальные файлы модели найдены"

        for index_name in index_files:
            index_path = root / index_name
            if index_path.is_file():
                try:
                    data = json.loads(index_path.read_text(encoding="utf-8"))
                    shards = set((data.get("weight_map") or {}).values())
                    if shards and all((root / shard).is_file() for shard in shards):
                        return True, "Найдены все файлы модели"
                    return False, "Отсутствуют части весов модели"
                except (OSError, ValueError, TypeError):
                    return False, "Не удалось проверить индекс весов модели"
        return False, "Файлы весов модели не найдены"

    @staticmethod
    def _resolve_local_model(model_name):
        """Ищет локальную папку (в т.ч. относительно папки проекта) либо snapshot в HF Hub cache; сеть не используется."""
        candidate = Path(os.path.expandvars(os.path.expanduser(str(model_name))))
        if candidate.is_dir():
            return str(candidate.resolve())
        if not candidate.is_absolute():
            rel = PROJECT_DIR / candidate
            if rel.is_dir():
                return str(rel.resolve())

        repo_dir_name = "models--" + str(model_name).replace("/", "--")
        cache_roots = []
        for env_name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            value = os.environ.get(env_name)
            if value:
                cache_roots.append(Path(value).expanduser())
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")).expanduser()
        cache_roots.extend((hf_home / "hub", Path(os.environ.get("TRANSFORMERS_CACHE", hf_home / "hub")).expanduser()))

        checked = set()
        for cache_root in cache_roots:
            repo_root = cache_root / repo_dir_name
            snapshots = repo_root / "snapshots"
            if not snapshots.is_dir() or str(snapshots) in checked:
                continue
            checked.add(str(snapshots))
            try:
                dirs = sorted((x for x in snapshots.iterdir() if x.is_dir()),
                              key=lambda x: x.stat().st_mtime, reverse=True)
            except OSError:
                continue
            for snapshot in dirs:
                ok, _ = LocalCrossEncoderReranker._has_model_files(snapshot)
                if ok:
                    return str(snapshot.resolve())
        return None

    def _static_status(self, model_name, requested_device):
        """Дорогая часть диагностики (файловая система, find_spec): кэшируется на 5 секунд."""
        now = time.monotonic()
        key = (str(model_name), str(requested_device))
        with self._state:
            if self._static_cache and self._static_cache[0] == key and now - self._static_cache_at < 5:
                return self._static_cache[1]
        missing = [name for name in ("torch", "transformers") if importlib.util.find_spec(name) is None]
        local_path = self._resolve_local_model(model_name) if model_name else None
        files_ok, files_message = self._has_model_files(local_path) if local_path else (False, "Модель не найдена в локальном кеше или по указанному пути")
        if files_ok and local_path and any(Path(local_path, n).is_file() for n in ("model.safetensors", "model.safetensors.index.json")) and importlib.util.find_spec("safetensors") is None:
            missing.append("safetensors")
        data = {"missing": missing, "local_path": local_path, "files_ok": files_ok, "files_message": files_message}
        with self._state:
            self._static_cache = (key, data)
            self._static_cache_at = now
        return data

    def status(self, model_name="BAAI/bge-reranker-v2-m3", enabled=True, requested_device="auto"):
        """Диагностика готовности и фактической работы. Не загружает веса и не ждёт загрузку/скоринг (_lock не берёт)."""
        static = self._static_status(model_name, requested_device)
        missing, local_path, files_ok, files_message = static["missing"], static["local_path"], static["files_ok"], static["files_message"]
        torch_module = self._torch or sys.modules.get("torch")   # не импортируем PyTorch ради индикатора: это замедлит запуск UI
        cuda_available = None
        if torch_module is not None:
            try:
                cuda_available = bool(torch_module.cuda.is_available())
            except Exception:
                cuda_available = None
        if requested_device == "cuda" and not missing and cuda_available is None:
            try:
                import torch
                cuda_available = bool(torch.cuda.is_available())
            except Exception:
                cuda_available = False

        with self._state:
            model, loading = self._model, self._loading
            same = self._model_name == model_name
            load_error = self._load_error if (self._load_attempted and same) else None
            stats = dict(self._stats)
            last_failed, fallback_reason = self._last_failed, self._fallback_reason
            device, dtype = self._device, self._dtype

        loaded = model is not None and same
        device_unavailable = requested_device == "cuda" and cuda_available is False
        ready = not missing and files_ok and not device_unavailable and not load_error
        if loaded:
            message, state = "Модель загружена и готова к использованию", "loaded"
        elif loading:
            message, state = "Загрузка модели в память…", "loading"
        elif missing:
            message, state = "Не установлены зависимости: " + ", ".join(missing), "dependencies_missing"
        elif not files_ok:
            message, state = files_message, "model_missing"
        elif device_unavailable:
            message, state = "Выбрана CUDA, но CUDA недоступна. Выберите auto или cpu либо установите CUDA-сборку PyTorch", "cuda_unavailable"
        elif load_error:
            message, state = "Ошибка загрузки модели: " + load_error, "load_error"
        else:
            message, state = "Локальные файлы и зависимости найдены; модель загрузится при первом запросе", "ready"

        degraded_reason = ""
        if loaded and fallback_reason and device == "cpu" and requested_device != "cpu":
            degraded_reason = f"работает на CPU ({fallback_reason}); возврат на GPU будет предпринят автоматически"
        elif loaded and last_failed:
            degraded_reason = "последний вызов завершился ошибкой: " + (stats["last_error"] or "неизвестная ошибка")

        if not enabled:
            health = "disabled"
        elif loading:
            health = "loading"
        elif state in ("dependencies_missing", "model_missing", "cuda_unavailable", "load_error"):
            health = "unavailable"
        elif loaded and degraded_reason:
            health = "degraded"
        elif loaded and stats["calls"] and stats["last_ok_at"]:
            health = "ok"
        elif loaded:
            health = "idle"
        else:
            health = "ready"

        vram_mb = None
        if loaded and device == "cuda" and torch_module is not None:
            try:
                vram_mb = round(torch_module.cuda.memory_allocated() / 1048576)
            except Exception:
                vram_mb = None
        last_ago = round(time.time() - stats["last_ok_at"]) if stats["last_ok_at"] else None
        return {
            "model": str(model_name), "enabled": bool(enabled), "ready": bool(ready),
            "loaded": bool(loaded), "state": state, "message": message,
            "model_path": local_path or "", "device": device or requested_device,
            "cuda_available": cuda_available, "dependencies_missing": missing,
            "health": health, "degraded_reason": degraded_reason, "dtype": dtype or "",
            "calls": stats["calls"], "failures": stats["failures"], "pairs": stats["pairs"],
            "last_ms": stats["last_ms"], "last_pairs": stats["last_pairs"], "last_ago_s": last_ago,
            "last_error": stats["last_error"], "selftest": stats["selftest"], "vram_mb": vram_mb,
        }

    @property
    def last_error(self):
        return self._load_error
