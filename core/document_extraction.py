"""Извлечение документов и OCR.

Класс получает зависимости приложения явно. Существующие алгоритмы извлечения,
ABBYY/Tesseract fallback и формат результата сохранены.
"""
import datetime
import hashlib
import importlib.util
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

try:
    import numpy as _numpy
except ImportError:
    _numpy = None
try:
    import fitz as _fitz
except ImportError:
    _fitz = None
try:
    import openpyxl as _openpyxl
except ImportError:
    _openpyxl = None

from core import abbyy as _abbyy
from core.textutil import (
    _hf_sig, _is_broken_text_layer, merge_ocr_text,
    tesseract_tsv_paragraphs, choose_abbyy_text,
)

_IMG = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
ABBYY_BATCH = 50
ABBYY_MIN_LAYER_CHARS = 80
ABBYY_MIXED_RASTER = 0.03


class Cancelled(Exception):
    """Обработка документа прервана пользователем (удаление или замена файла)."""


class DocumentExtractor:
    """Извлекатель PDF/Office/text/image с локальными OCR-движками."""

    def __init__(
        self, settings, data_dir, base_dir, cancelled=Cancelled,
        numpy=_numpy, fitz=_fitz, openpyxl=_openpyxl,
        has_pil=None, abbyy_module=_abbyy, nowin=None,
        max_docx_unpacked=250 * 1024 * 1024,
        max_xlsx_cells=600_000,
    ):
        self.settings = settings
        self.data_dir = data_dir
        self.base_dir = base_dir
        self.cancelled = cancelled
        self.np = numpy
        self.fitz = fitz
        self.openpyxl = openpyxl
        self.has_pil = importlib.util.find_spec("PIL") is not None if has_pil is None else has_pil
        self.abbyy = abbyy_module
        self.nowin = getattr(subprocess, "CREATE_NO_WINDOW", 0) if nowin is None else nowin
        self.max_docx_unpacked = max_docx_unpacked
        self.max_xlsx_cells = max_xlsx_cells
        self._ctx = threading.local()
        self._tess_cache = {"key": None, "t": 0.0, "ok": False, "langs": []}


    def _skew(self, im):
        """Угол (в градусах, против часовой) для выравнивания: максимум контраста профиля строк текста. Работает по «чернильности», без порога."""
        sm = im.copy(); sm.thumbnail((800, 800))
        arr = self.np.asarray(sm, dtype=self.np.float32); bg = float(self.np.median(arr))
        if self.np.clip(bg - arr, 0, None).mean() < 1.0: return 0.0  # почти пустая страница
        def var(a):
            r = self.np.clip(bg - self.np.asarray(sm.rotate(a, fillcolor=int(bg)), dtype=self.np.float32), 0, None)
            return float(r.sum(axis=1).astype(self.np.float64).var())
        base = var(0.0)
        best = max((var(a), a) for a in self.np.arange(-6.0, 6.01, 0.5))
        fine = max((var(a), a) for a in self.np.arange(best[1] - 0.4, best[1] + 0.41, 0.1))
        return float(fine[1]) if fine[0] > base * 1.05 else 0.0

    def _preprocess(self, data):
        """Серый + автоконтраст + выравнивание небольшого наклона. При любой ошибке возвращает исходные данные."""
        if not self.settings.get("ocr_preprocess") or self.np is None: return data
        try:
            import io
            from PIL import Image, ImageOps
            im = ImageOps.autocontrast(Image.open(io.BytesIO(data)).convert("L"), cutoff=1)
            ang = self._skew(im)
            if abs(ang) >= 0.3: im = im.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=255)
            out = io.BytesIO(); im.save(out, "PNG"); return out.getvalue()
        except Exception:
            return data

    def _ocr_variants(self, data, ext=".png"):
        """Создаёт независимые варианты изображения; исходник всегда остаётся первым."""
        variants = [(data, ext, "original")]
        if not self.has_pil or not self.settings.get("ocr_preprocess"):
            return variants   # настройка «Предобработка сканов» выключена или нет Pillow: только исходное изображение
        try:
            import io
            from PIL import Image, ImageOps, ImageEnhance
            src = Image.open(io.BytesIO(data)).convert("L")
            # Вариант 1: мягкая коррекция контраста и резкости без бинаризации.
            enhanced = ImageOps.autocontrast(src, cutoff=1)
            enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.6)
            b = io.BytesIO(); enhanced.save(b, "PNG")
            variants.append((b.getvalue(), ".png", "contrast_sharp"))
            # Вариант 2: адаптивная бинаризация, полезна при неравномерном фоне.
            # Порог вычисляется локально, чтобы не терять тонкие штрихи на светлом фоне.
            if self.np is not None:
                arr = self.np.asarray(enhanced, dtype=self.np.uint8)
                try:
                    import cv2
                    th = cv2.adaptiveThreshold(arr, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, 35, 11)
                    binary = Image.fromarray(th)
                except Exception:
                    # Pillow fallback: несколько уровней порога; не заменяет исходный вариант.
                    binary = enhanced.point(lambda x: 255 if x > 175 else 0)
                b = io.BytesIO(); binary.save(b, "PNG")
                variants.append((b.getvalue(), ".png", "adaptive_threshold"))
            # Вариант 3: увеличение небольших сканов; ограничиваем размер, чтобы не
            # создавать гигантские изображения на страницах большого формата.
            w, h = enhanced.size
            scale = min(2.0, 4200 / max(w, h, 1))
            if scale >= 1.15:
                up = enhanced.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
                b = io.BytesIO(); up.save(b, "PNG")
                variants.append((b.getvalue(), ".png", "upscaled"))
        except Exception as e:
            logging.debug("OCR: варианты изображения не созданы: %s", e)
        return variants


    def _decode_tesseract_stdout(self, raw):
        """Tesseract emits UTF-8. Decode strictly: never silently replace bytes."""
        if not raw:
            return ""
        try:
            return raw.decode("utf-8-sig", "strict")
        except UnicodeDecodeError as e:
            raise RuntimeError(f"Tesseract вернул невалидный UTF-8 (byte {e.start})") from e


    def _tsv_quality(self, tsv):
        """Средняя confidence и число слов с confidence ниже 60; только word-строки."""
        import csv, io
        vals = []
        required = ["level", "page_num", "block_num", "par_num", "line_num", "word_num",
                    "left", "top", "width", "height", "conf", "text"]
        try:
            reader = csv.reader(io.StringIO((tsv or "").lstrip("\ufeff")), delimiter="\t", strict=True)
            header = next(reader, None)
            if not header or [x.strip().lstrip("\ufeff") for x in header] != required:
                return 0.0, 0, 0
            for row in reader:
                if len(row) != 12 or row[0].strip() != "5" or not row[11].strip():
                    continue
                try: conf = float(row[10])
                except (TypeError, ValueError): continue
                if conf >= 0: vals.append(conf)
        except (csv.Error, TypeError):
            return 0.0, 0, 0
        return (sum(vals) / len(vals) if vals else 0.0, sum(x < 60 for x in vals), len(vals))


    def _ocr_text_quality(self, text, avg_conf=0.0, word_count=0, lang="rus"):
        """Оценка читаемости без словаря: кириллица, смешение алфавитов, цифры внутри слов."""
        letters = re.findall(r"[А-Яа-яЁёA-Za-z]", text or "")
        cyr = sum("А" <= ch <= "я" or ch in "Ёё" for ch in letters)
        lat = len(letters) - cyr
        total = max(1, len(letters))
        cyr_share = cyr / total
        tokens = re.findall(r"[А-Яа-яЁёA-Za-z0-9]+", text or "")
        mixed = sum(bool(re.search(r"[А-Яа-яЁё]", w) and re.search(r"[A-Za-z]", w)) for w in tokens)
        alpha_digit = sum(bool(re.search(r"[А-Яа-яЁёA-Za-z]", w) and re.search(r"\d", w)) for w in tokens)
        token_n = max(1, len(tokens))
        # Для русского прохода смешанные кирилло-латинские слова — сильный признак
        # подмены похожих глифов. Буквенно-цифровые коды штрафуются намного слабее.
        ru_expected = "rus" in (lang or "").lower()
        score = min(100.0, max(0.0, float(avg_conf)))
        if ru_expected and cyr:
            score += 18.0 * cyr_share
        score -= 32.0 * mixed / token_n
        score -= 5.0 * alpha_digit / token_n
        return score


    def _tsv_leak_lines(self, text):
        """Удаляет только строки, похожие на сырые 12-колоночные TSV-записи Tesseract."""
        out = []
        # level page block par line word left top width height conf text
        pat = re.compile(r"^\s*5\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+\s+-?\d+\s+-?\d+\s+\d+\s+\d+\s+(?:-1|(?:100(?:\.0+)?|[0-9]{1,2}(?:\.[0-9]+)?))\s+.+$")
        for line in (text or "").splitlines():
            if pat.match(line):
                continue
            out.append(line)
        return "\n".join(out).strip()


    def _ocr_language_passes(self, configured):
        """Возвращает доступные по настройке языковые комбинации в безопасном порядке."""
        configured = (configured or "rus+eng").strip()
        passes = []
        if "rus" in configured.split("+"):
            passes.append("rus")
        passes.append(configured)
        # Убираем повторы, не меняя порядок.
        return list(dict.fromkeys(x for x in passes if x))


    def _ocr_tesseract(self, data, ext=".png"):
        """Многоступенчатый OCR с раздельными языковыми проходами и строгим TSV-парсером.

        Альтернативные проходы сравниваются, но их абзацы не склеиваются друг с другом:
        такое склеивание смешивало варианты написания и создавало ложные дубли.
        """
        variants = self._ocr_variants(data, ext)
        candidates, errors = [], []
        languages = self._ocr_language_passes(self.settings.get("ocr_lang", "rus+eng"))
        with tempfile.TemporaryDirectory() as t:
            env = dict(os.environ, OMP_THREAD_LIMIT="1") if int(self.settings.get("ocr_workers", 1)) > 1 else None
            for vi, (image_data, image_ext, variant_name) in enumerate(variants):
                image_path = os.path.join(t, f"image_{vi}{image_ext}")
                with open(image_path, "wb") as f:
                    f.write(image_data)
                if variant_name == "original":
                    psms = (3, 6, 11)
                elif variant_name == "contrast_sharp":
                    psms = (3, 6, 11)
                else:
                    psms = (3,)
                # Русский проход обязателен, комбинированный сохраняет английские
                # фрагменты и технические обозначения. На дополнительных вариантах
                # оставляем оба языка, но ограничиваем PSM ради времени.
                for lang in languages:
                    for psm in psms:
                        cmd = [self.settings["tesseract_cmd"], image_path, "stdout", "-l", lang]
                        if self.settings.get("tessdata_dir"):
                            cmd += ["--tessdata-dir", self.settings["tessdata_dir"]]
                        cmd += ["--oem", "1", "--psm", str(psm), "-c", "preserve_interword_spaces=1", "tsv"]
                        try:
                            r = subprocess.run(cmd, capture_output=True, timeout=180, creationflags=self.nowin, env=env)
                            if r.returncode != 0:
                                err = self._decode_tesseract_stdout(r.stderr)[:220] if r.stderr else f"exit={r.returncode}"
                                errors.append(f"{variant_name}/{lang}/PSM{psm}: {err}")
                                continue
                            raw = self._decode_tesseract_stdout(r.stdout)
                            paras = tesseract_tsv_paragraphs(raw)
                            avg, low, count = self._tsv_quality(raw)
                            text = self._tsv_leak_lines("\n\n".join(x[2] for x in paras if x[2].strip()))
                            if not text:
                                errors.append(f"{variant_name}/{lang}/PSM{psm}: TSV не содержит корректных word-записей")
                                continue
                            compact = len(re.sub(r"\s+", "", text))
                            lang_quality = self._ocr_text_quality(text, avg, count, lang)
                            # Полнота остаётся значимой, но смешение алфавитов штрафуется.
                            # Русский проход получает небольшой приоритет только при наличии кириллицы.
                            lang_bonus = 3.0 if lang == "rus" and re.search(r"[А-Яа-яЁё]", text) else 0.0
                            score = compact * (0.48 + min(100.0, max(0.0, avg)) / 230.0) + lang_quality * 0.30 + lang_bonus
                            candidates.append({"text": text, "score": score, "avg": avg, "low": low,
                                               "words": count, "variant": variant_name, "psm": psm,
                                               "lang": lang, "lang_quality": lang_quality})
                        except Exception as e:
                            errors.append(f"{variant_name}/{lang}/PSM{psm}: {str(e)[:220]}")

        if not candidates:
            raise RuntimeError("Tesseract: " + ("; ".join(errors) or "не удалось получить корректный TSV/текст"))

        best = max(candidates, key=lambda x: x["score"])
        result = self._tsv_leak_lines(best["text"])
        logging.info("OCR quality: selected=%s/%s/PSM%s, conf=%.1f, lang_quality=%.1f, low_conf=%s/%s, candidates=%s, chars=%s",
                     best["variant"], best["lang"], best["psm"], best["avg"], best["lang_quality"],
                     best["low"], best["words"], len(candidates), len(result))
        for cand in sorted(candidates, key=lambda x: x["score"], reverse=True):
            logging.info("OCR candidate: lang=%s variant=%s psm=%s score=%.1f conf=%.1f chars=%s",
                         cand["lang"], cand["variant"], cand["psm"], cand["score"], cand["avg"], len(cand["text"]))
        if best["low"]:
            logging.warning("OCR: %s слов имеют confidence ниже 60; рекомендуется визуальная проверка", best["low"])
        if errors:
            logging.warning("OCR: ошибки отдельных проходов: %s", " | ".join(errors[:8]))
        return result

    # ───────────────────────── ABBYY FineReader (FineCmd.exe) ─────────────────────────


    def tesseract_info(self):
        """Результат `tesseract --list-langs` кэшируется на минуту: статус опрашивается интерфейсом регулярно."""
        cache = self._tess_cache
        key = self.settings["tesseract_cmd"]
        if cache["key"] == key and time.time() - cache["t"] < 60:
            return cache["ok"], cache["langs"]
        ok, langs = False, []
        try:
            r = subprocess.run([key, "--list-langs"], capture_output=True, timeout=10, creationflags=self.nowin)
            ok = r.returncode == 0
            langs = [l.strip() for l in r.stdout.decode("utf-8", "replace").splitlines()[1:] if l.strip()]
        except Exception:
            pass
        cache.update(key=key, t=time.time(), ok=ok, langs=langs)
        return ok, langs

    def _abbyy_exe(self, ):
        return self.abbyy.find_finecmd(self.settings.get("abbyy_cmd", ""))


    def _abbyy_require(self, ):
        exe = self._abbyy_exe()
        if not exe:
            raise RuntimeError("ABBYY FineCmd.exe не найден. Укажите путь в настройках («Путь к FineCmd.exe») "
                               "или переключите движок OCR на Tesseract.")
        return exe


    def _ocr_abbyy_image(self, data, ext=".png"):
        """Одно изображение → текст через ABBYY (результат TXT; страницы многостраничного TIFF объединяются)."""
        exe = self._abbyy_require()
        ext = ext.lower() if ext.lower() in _IMG else ".png"
        td = tempfile.mkdtemp(prefix="abbyy_", dir=self.data_dir)
        try:
            src = os.path.join(td, "in" + ext)
            with open(src, "wb") as f:
                f.write(data)
            out = self.abbyy.run_finecmd(exe, src, ".txt", self.abbyy.parse_langs(self.settings.get("abbyy_lang")), td,
                                    timeout=int(self.settings.get("abbyy_timeout", 1200)))
            return "\n\n".join(x for x in self.abbyy.read_txt_pages(out) if x.strip())
        finally:
            shutil.rmtree(td, ignore_errors=True)


    def ocr(self, data, ext=".png"):
        """OCR одного изображения выбранным движком. При ocr_engine=abbyy и сбое ABBYY — Tesseract (если включено).

        Изображения внутри DOCX/XLSX по умолчанию остаются на Tesseract: запуск ABBYY на каждую
        маленькую картинку слишком медленный. Включается настройкой abbyy_embedded_images.
        """
        use_abbyy = self.settings.get("ocr_engine") == "abbyy" and (
            not getattr(self._ctx, "embedded", False) or self.settings.get("abbyy_embedded_images"))
        if use_abbyy:
            try:
                return self._ocr_abbyy_image(data, ext)
            except self.cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                if not self.settings.get("abbyy_fallback"):
                    raise
                logging.warning("ABBYY: изображение не распознано (%s); используется Tesseract", e)
        return self._ocr_tesseract(data, ext)


    def _ov(self, a, b):  # площадь пересечения прямоугольников (x0, y0, x1, y1)
        w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
        return w * h if w > 0 and h > 0 else 0.0



    def _page_text(self, pg, skip_hf=None):
        """Текст страницы; найденные таблицы выводятся построчно через « | », колонтитулы из skip_hf отбрасываются."""
        h = float(pg.rect.height or 1.0)
        top_cut, bot_cut = h * 0.07, h * 0.93
        def _is_hf(r, txt):
            if not skip_hf:
                return False
            if r[3] <= top_cut or r[1] >= bot_cut:
                return _hf_sig(txt) in skip_hf
            return False

        if not self.settings.get("pdf_tables") or not hasattr(pg, "find_tables"):
            if not skip_hf:
                return pg.get_text() or ""
            blocks = []
            for b in pg.get_text("blocks", sort=True):
                if b[6] == 0 and b[4].strip() and not _is_hf(tuple(b[:4]), b[4]):
                    blocks.append(b[4].strip())
            return "\n\n".join(blocks)

        t = pg.get_text() or ""
        try:
            tabs = [tb for tb in pg.find_tables().tables if tb.row_count >= 2 and tb.col_count >= 2]
            if not tabs and not skip_hf:
                return t
            items = []
            for b in pg.get_text("blocks", sort=True):
                r = tuple(b[:4]); area = max((r[2] - r[0]) * (r[3] - r[1]), 1.0)
                if b[6] == 0 and b[4].strip() and not _is_hf(r, b[4]):
                    if not any(self._ov(r, tuple(tb.bbox)) > 0.5 * area for tb in tabs):
                        items.append((r[1], r[0], b[4].strip()))
            for tb in tabs:
                rows = [" | ".join((c or "").replace("\n", " ").strip() for c in row) for row in tb.extract()]
                rows = [x for x in rows if x.strip(" |")]
                if len(rows) >= 2: items.append((tb.bbox[1], tb.bbox[0], "\n".join(rows)))
            items.sort(key=lambda x: (x[0], x[1]))
            structured = "\n\n".join(x[2] for x in items)
            # Не заменяем исходный текст реконструированными блоками: таблицы могут
            # извлекаться неполно, поэтому сохраняем оба представления.
            if structured and structured.strip() != t.strip():
                return t + "\n\n[Структурированное представление таблиц]\n" + structured
            return t
        except Exception:
            return t


    def _find_local_exe(self, names):
        """Ищет конвертер в PATH и рядом с portable-приложением."""
        roots = [self.base_dir, os.path.join(self.base_dir, "tools"), os.path.join(self.base_dir, "bin"),
                 os.path.join(self.base_dir, "LibreOffice", "program"), os.path.join(self.base_dir, "Programs", "LibreOffice", "program"),
                 os.path.join(self.base_dir, "LibreOfficePortable", "App", "libreoffice", "program"),
                 os.path.join(self.base_dir, "LibreOfficePortable", "App", "LibreOffice", "program")]
        for name in names:
            found = shutil.which(name)
            if found:
                return found
            for root in roots:
                candidate = os.path.join(root, name)
                if os.path.isfile(candidate):
                    return candidate
        return None

    def _extract_legacy_doc(self, path):
        """Извлекает текст из бинарного Word 97–2003 DOC через локальный конвертер."""
        # LibreOffice: наиболее полное сохранение абзацев и таблиц.
        soffice = self._find_local_exe(("soffice.exe", "soffice", "libreoffice.exe", "libreoffice"))
        if soffice:
            with tempfile.TemporaryDirectory(prefix="doc_convert_", dir=self.data_dir) as td:
                cmd = [soffice, "-env:UserInstallation=" + __import__("pathlib").Path(td).resolve().as_uri() + "/profile",
                       "--headless", "--convert-to", "txt:Text", "--outdir", td, path]
                try:
                    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          timeout=120, creationflags=self.nowin)
                    out = os.path.join(td, os.path.splitext(os.path.basename(path))[0] + ".txt")
                    if run.returncode == 0 and os.path.isfile(out):
                        with open(out, "rb") as _fh: raw = _fh.read()
                        for enc in ("utf-8", "utf-16", "cp1251"):
                            try:
                                text = raw.decode(enc)
                                if text.strip(): return text
                            except UnicodeDecodeError:
                                continue
                except Exception as e:
                    logging.warning("LibreOffice не смог обработать DOC: %s", e)
        # Antiword — компактный автономный конвертер; часто используется в portable-наборах.
        antiword = self._find_local_exe(("antiword.exe", "antiword"))
        if antiword:
            for args in ([antiword, "-m", "UTF-8.txt", path], [antiword, path]):
                try:
                    run = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                          timeout=90, creationflags=self.nowin)
                    if run.returncode == 0 and run.stdout.strip():
                        for enc in ("utf-8", "cp1251", "latin-1"):
                            try: return run.stdout.decode(enc)
                            except UnicodeDecodeError: pass
                except Exception as e:
                    logging.warning("Antiword не смог обработать DOC: %s", e)
        # Microsoft Word через COM — если Word уже установлен, без установки дополнительных пакетов.
        try:
            import win32com.client
            word = win32com.client.DispatchEx("Word.Application")
            word.Visible = False
            word.DisplayAlerts = 0
            doc = None
            try:
                doc = word.Documents.Open(os.path.abspath(path), ReadOnly=True, AddToRecentFiles=False)
                text = doc.Content.Text or ""
                if text.strip(): return text
            finally:
                if doc is not None: doc.Close(False)
                word.Quit()
        except Exception as e:
            logging.debug("Word COM недоступен для DOC: %s", e)
        raise RuntimeError("Формат DOC (Word 97–2003) распознан, но не найден конвертер. "
                           "Поместите portable LibreOffice (soffice.exe) в папку LibreOffice\\program рядом с app.py, "
                           "либо добавьте antiword.exe в tools\\. Если Microsoft Word уже установлен, можно использовать его через COM.")


    def _page_scan_coverage(self, pg):
        """True — страница в основном занята картинкой (скан), False — нет, None — определить не удалось."""
        try:
            area = max(float(pg.rect.width * pg.rect.height), 1.0)
            for im in pg.get_image_info():
                x0, y0, x1, y1 = im["bbox"]
                if (x1 - x0) * (y1 - y0) >= 0.45 * area:
                    return True
            return False
        except Exception:
            return None

    def _needs_ocr(self, mode, t, broken, pg):
        """Политика полноты: в auto и force OCR выполняется для КАЖДОЙ страницы.

        Текстовый слой не является доказательством отсутствия текста в картинках,
        таблицах, штампах и схемах. never оставлен только для обратной совместимости.
        """
        return True

    def _extract_pdf_tesseract(self, p, pr, mode):
        if not self.fitz: raise RuntimeError("Не установлен PyMuPDF: pip install pymupdf")
        doc = self.fitz.open(p)
        try:
            if getattr(doc, "needs_pass", False):
                raise RuntimeError("PDF защищён паролем — снимите защиту и загрузите файл заново")
            n = len(doc); out = {}; no = 0
            if int(self.settings["max_pdf_pages"]) and n > int(self.settings["max_pdf_pages"]): raise RuntimeError(f"PDF содержит {n} страниц; лимит {self.settings['max_pdf_pages']} (настройка «Макс. страниц в PDF», 0 — без ограничений)")
            # Предварительный проход для выявления повторяющихся верхних/нижних колонтитулов (в 7% высоты страницы)
            skip_hf = set()
            if n >= 3:
                hf_counts = {}
                for pg in doc:
                    ph = float(pg.rect.height or 1.0)
                    top_cut, bot_cut = ph * 0.07, ph * 0.93
                    page_sigs = set()
                    for b in pg.get_text("blocks"):
                        if b[6] == 0 and b[4].strip() and (b[3] <= top_cut or b[1] >= bot_cut):
                            sig = _hf_sig(b[4])
                            if 2 <= len(sig) <= 160:
                                page_sigs.add(sig)
                    for sig in page_sigs:
                        hf_counts[sig] = hf_counts.get(sig, 0) + 1
                min_pages = max(3, int(n * 0.3))
                skip_hf = {sig for sig, cnt in hf_counts.items() if cnt >= min_pages}

            workers = max(1, int(self.settings.get("ocr_workers", 1))); pool = ThreadPoolExecutor(max_workers=workers); jobs = {}
            ocr_fail, ocr_err = 0, ""
            def settle(k):  # дожидаемся OCR страницы k и добавляем распознанный текст
                nonlocal no, ocr_fail, ocr_err
                fut, t, broken, pg = jobs.pop(k)
                try:
                    o = fut.result()
                except Exception as e:
                    # Если Tesseract отработал, но не вернул текст, повторяем страницу
                    # с более высоким разрешением. Ошибки отсутствующего исполняемого
                    # файла/языкового пакета повторять бессмысленно.
                    if "не удалось получить текст" in str(e) and int(self.settings.get("ocr_dpi", 400)) < 600:
                        try:
                            retry_dpi = min(600, int(self.settings.get("ocr_dpi", 400)) + 100)
                            logging.warning("OCR страницы %s: повтор при %s DPI", k, retry_dpi)
                            o = self.ocr(pg.get_pixmap(dpi=retry_dpi).tobytes("png"))
                        except Exception as retry_error:
                            e = retry_error
                            o = None
                    else:
                        o = None
                    if o is None:
                        ocr_fail += 1; ocr_err = ocr_err or str(e)
                        logging.warning("OCR страницы %s не удался: %s", k, e)
                        marker = f"[ВНИМАНИЕ: OCR страницы {k} не выполнен: {e}]"
                        out[k] = (t + "\n\n" + marker).strip()
                        return
                if len(re.sub(r"\s+", "", o)) < 12 and int(self.settings.get("ocr_dpi", 400)) < 600:
                    try:
                        retry_dpi = min(600, int(self.settings.get("ocr_dpi", 400)) + 100)
                        logging.warning("PDF %s: мало текста на странице %s; повтор OCR при %s DPI", os.path.basename(p), k, retry_dpi)
                        retry_text = self.ocr(pg.get_pixmap(dpi=retry_dpi).tobytes("png"))
                        o, _ = merge_ocr_text(o, retry_text)
                    except Exception as retry_error:
                        logging.warning("PDF %s: повтор OCR страницы %s не удался: %s", os.path.basename(p), k, retry_error)
                # Сохраняем исходный слой даже при подозрении на битую кодировку:
                # он может содержать отдельные корректные числа/обозначения. OCR добавляется
                # рядом; дальнейшая очистка не должна уничтожать исходный материал.
                t2, added = merge_ocr_text(t, o)
                no += 1  # счётчик страниц, реально прошедших OCR, а не только страниц с новыми строками
                ocr_chars = len(re.sub(r"\s+", "", o))
                ocr_words = len(re.findall(r"\w+", o, flags=re.UNICODE))
                if ocr_chars < 12:
                    logging.warning("PDF %s: OCR страницы %s дал подозрительно мало текста (%s символов)", os.path.basename(p), k, ocr_chars)
                else:
                    logging.info("PDF %s: OCR страницы %s — %s символов, %s слов", os.path.basename(p), k, ocr_chars, ocr_words)
                if added:
                    t = t2
                if broken:
                    logging.warning("PDF %s: страница %s имеет подозрительный текстовый слой; сохранён вместе с OCR", os.path.basename(p), k)
                out[k] = t
            try:
                for k, pg in enumerate(doc, 1):
                    pr(f"Страница {k}/{n}"); t = self._page_text(pg, skip_hf=None)
                    broken = _is_broken_text_layer(t)
                    if self._needs_ocr(mode, t, broken, pg):
                        png = pg.get_pixmap(dpi=int(self.settings["ocr_dpi"])).tobytes("png")  # рендер — в основном потоке, OCR — параллельно
                        jobs[k] = (pool.submit(ocr, png), t, broken, pg)
                        while len(jobs) > workers * 2: settle(min(jobs))  # ограничиваем число изображений в памяти
                    else: out[k] = t
                while jobs:
                    pr(f"OCR: осталось страниц {len(jobs)}"); settle(min(jobs))
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
            if ocr_fail >= n:
                raise RuntimeError("OCR не удался ни на одной странице: " + ocr_err)
            if ocr_fail:
                logging.warning("PDF %s: OCR не удался для %s стр.", os.path.basename(p), ocr_fail)
            return [(k, out[k]) for k in sorted(out)], n, no
        finally:
            try: doc.close()
            except Exception: pass

    def _abbyy_page_needs_ocr(self, layer, pg):
        """Страница требует ABBYY, если текстового слоя нет/мало, он «битый» или страница — картинка-скан
        (в том числе скан с чужим скрытым слоем плохого OCR)."""
        if len(re.sub(r"\s+", "", layer or "")) < ABBYY_MIN_LAYER_CHARS: return True
        if _is_broken_text_layer(layer): return True
        return self._page_scan_coverage(pg) is True


    def _page_raster_ratio(self, pg):
        """Доля площади страницы, занятая растровыми изображениями (0…1). Мелкие логотипы дают доли процента."""
        try:
            area = max(float(pg.rect.width * pg.rect.height), 1.0); tot = 0.0
            for im in pg.get_image_info():
                x0, y0, x1, y1 = im["bbox"]; tot += max(0.0, x1 - x0) * max(0.0, y1 - y0)
            return min(1.0, tot / area)
        except Exception:
            return 0.0


    def _read_pdf_output_pages(self, path):
        d = self.fitz.open(path)
        try: return [self._page_text(pg, skip_hf=None) for pg in d]
        finally:
            try: d.close()
            except Exception: pass


    def _abbyy_run_pages(self, exe, src, workdir, count, pr, label):
        """Один пакет страниц → ABBYY → список текстов (len == count).

        Сначала результат сохраняется как PDF (текст по страницам читается PyMuPDF с тем же разбором таблиц,
        что и для исходных PDF). Если текста в PDF нет (в настройках формата PDF выбран режим «только
        изображения») или число страниц не совпало — повторяем с результатом TXT (страницы разделены \\f)."""
        langs = self.abbyy.parse_langs(self.settings.get("abbyy_lang")); timeout = int(self.settings.get("abbyy_timeout", 1200)); errors = []
        def tick(el, what): pr(f"ABBYY: {label} — {what}, {int(el)} с")
        for fmt in ("pdf", "txt"):
            try:
                out = self.abbyy.run_finecmd(exe, src, "." + fmt, langs, workdir, timeout=timeout, tick=tick)
                pages = self._read_pdf_output_pages(out) if fmt == "pdf" else self.abbyy.read_txt_pages(out)
            except self.cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                errors.append(f"{fmt}: {e}"); continue
            if len(pages) != count:
                errors.append(f"{fmt}: страниц в результате {len(pages)}, ожидалось {count}"); continue
            if not sum(len(re.sub(r"\s+", "", t)) for t in pages):
                errors.append(f"{fmt}: результат не содержит текста"); continue
            return pages
        raise RuntimeError("ABBYY: " + "; ".join(errors))


    def _extract_pdf_abbyy(self, p, pr, mode):
        """PDF через ABBYY. Что уходит в ABBYY (abbyy_pdf_scope):
          scans — только страницы без нормального текстового слоя: скан, мало текста, «битая» кодировка;
          mixed — то же + страницы с хорошим слоем, но с растровыми вставками ≥ 3 % площади (штамп, таблица-картинка);
          all   — все страницы (в том числе схемы с текстом, переведённым в кривые).
        Скан: результат ABBYY ЗАМЕНЯЕТ слой. Страница с хорошим слоем: слой остаётся как есть (точные обозначения),
        из результата ABBYY добавляется только то, чего в слое нет."""
        if not self.fitz: raise RuntimeError("Не установлен PyMuPDF: pip install pymupdf")
        exe = self._abbyy_require(); scope = self.settings.get("abbyy_pdf_scope", "scans")
        doc = self.fitz.open(p)
        try:
            if getattr(doc, "needs_pass", False):
                raise RuntimeError("PDF защищён паролем — снимите защиту и загрузите файл заново")
            n = len(doc)
            if int(self.settings["max_pdf_pages"]) and n > int(self.settings["max_pdf_pages"]): raise RuntimeError(f"PDF содержит {n} страниц; лимит {self.settings['max_pdf_pages']} (настройка «Макс. страниц в PDF», 0 — без ограничений)")
            layer, why = {}, {}
            for k, pg in enumerate(doc, 1):
                pr(f"Страница {k}/{n}: текстовый слой")
                layer[k] = self._page_text(pg, skip_hf=None)
                if self._abbyy_page_needs_ocr(layer[k], pg): why[k] = "scan"
                elif scope == "all": why[k] = "all"
                elif scope == "mixed" and self._page_raster_ratio(pg) >= ABBYY_MIXED_RASTER: why[k] = "mixed"
            need = sorted(why)
            out, no = dict(layer), 0
            logging.info("PDF %s: ABBYY, к распознаванию %s из %s стр. (сканы %s, со слоем %s; режим %s)", os.path.basename(p), len(need), n,
                         sum(1 for v in why.values() if v == "scan"), sum(1 for v in why.values() if v != "scan"), scope)
            for b0 in range(0, len(need), ABBYY_BATCH):
                batch = need[b0:b0 + ABBYY_BATCH]; label = f"стр. {batch[0]}–{batch[-1]} из {n}"
                pr(f"ABBYY: {label}")
                td = tempfile.mkdtemp(prefix="abbyy_", dir=self.data_dir)
                try:
                    src = os.path.join(td, "in.pdf")
                    if len(batch) == n: shutil.copyfile(p, src)  # целый файл — без пересборки
                    else:
                        sub = self.fitz.open()
                        try:
                            for k in batch: sub.insert_pdf(doc, from_page=k - 1, to_page=k - 1)
                            sub.save(src)
                        finally: sub.close()
                    texts = self._abbyy_run_pages(exe, src, td, len(batch), pr, label)
                finally:
                    shutil.rmtree(td, ignore_errors=True)
                for k, a in zip(batch, texts):
                    out[k], used = choose_abbyy_text(layer[k], a, keep_layer=(why[k] != "scan"))
                    if used: no += 1
                    else: logging.warning("PDF %s: ABBYY не вернул текст страницы %s; оставлен текстовый слой", os.path.basename(p), k)
            return [(k, out[k]) for k in sorted(out)], n, no
        finally:
            try: doc.close()
            except Exception: pass


    def _extract_pdf(self, p, pr, mode):
        """Выбор движка для PDF. При сбое ABBYY и включённом abbyy_fallback — прежний путь через Tesseract."""
        if self.settings.get("ocr_engine") == "abbyy" and mode != "never":
            try:
                return self._extract_pdf_abbyy(p, pr, mode)
            except self.cancelled:
                raise
            except Exception as e:  # noqa: BLE001
                if not self.settings.get("abbyy_fallback"): raise
                logging.warning("PDF %s: ABBYY не справился (%s); весь файл обрабатывается Tesseract", os.path.basename(p), e)
                pr("ABBYY недоступен — распознавание Tesseract")
        return self._extract_pdf_tesseract(p, pr, mode)


    def _wtext(self, p):
        """Текст абзаца DOCX: без свойств (pPr/rPr), без дублей mc:Fallback, вложенные абзацы (надписи) — через перенос строки."""
        parts = []
        def rec(x, top):
            tag = x.tag
            if tag in (MC + "Fallback", W + "pPr", W + "rPr", W + "instrText", W + "delText"): return
            if tag in (W + "t", A + "t"):
                parts.append(x.text or ""); return
            if tag == W + "tab": parts.append("\t"); return
            if tag in (W + "br", W + "cr"): parts.append("\n"); return
            if tag == W + "noBreakHyphen": parts.append("-"); return
            for ch in x: rec(ch, False)
            if tag == W + "p" and not top: parts.append("\n")
        rec(p, True)
        return "".join(parts).strip()

    def _docx_blocks(self, parent, out):
        for c in parent:
            if c.tag == W + "p":
                t = self._wtext(c)
                if t: out.append(t)
            elif c.tag == W + "tbl":
                self._docx_table(c, out)
            elif c.tag == W + "sdt":
                sc = c.find(W + "sdtContent")
                if sc is not None: self._docx_blocks(sc, out)

    def _docx_table(self, tbl, out):
        """Строки таблицы через « | ». Вложенные таблицы выводятся отдельно после строки (без дублирования текста)."""
        for tr in tbl.findall(W + "tr"):
            cells, nested = [], []
            for tc in tr.findall(W + "tc"):
                texts = []
                for ch in tc:
                    if ch.tag == W + "p":
                        t = self._wtext(ch)
                        if t: texts.append(t)
                    elif ch.tag == W + "tbl":
                        nested.append(ch)
                    elif ch.tag == W + "sdt":
                        sub = []; sc = ch.find(W + "sdtContent")
                        if sc is not None: self._docx_blocks(sc, sub)
                        texts.extend(sub)
                cells.append(" ".join(texts).strip())
            if any(cells): out.append(" | ".join(cells))
            for nt in nested: self._docx_table(nt, out)

    def _docx_extra_parts(self, z):
        """Сноски, концевые сноски и колонтитулы (уникальные строки)."""
        names = set(z.namelist()); extra = []
        def load(nm):
            if z.getinfo(nm).file_size > 50 * 1024 * 1024: return None
            return ET.fromstring(z.read(nm))
        for nm, tag, label in (("word/footnotes.xml", "footnote", "Сноска"), ("word/endnotes.xml", "endnote", "Концевая сноска")):
            if nm in names:
                root = load(nm)
                for fn in (root.findall(W + tag) if root is not None else []):
                    if fn.get(W + "type") in ("separator", "continuationSeparator", "continuationNotice"): continue
                    t = " ".join(x for x in (self._wtext(pp) for pp in fn.iter(W + "p")) if x)
                    if t: extra.append(f"[{label}] {t}")
        hf = []
        for nm in sorted(names):
            if re.fullmatch(r"word/(?:header|footer)\d*\.xml", nm):
                root = load(nm)
                for pp in (root.iter(W + "p") if root is not None else []):
                    t = self._wtext(pp)
                    if t and t not in hf: hf.append(t)
        if hf: extra.append("[Колонтитулы]\n" + "\n".join(hf))
        # Текст диаграмм, SmartArt и DrawingML-надписей хранится в отдельных XML-частях.
        for nm in sorted(names):
            if re.fullmatch(r"word/(?:charts|diagrams)/[^/]+\.xml", nm):
                root = load(nm)
                vals = [x.text.strip() for x in (root.iter(A + "t") if root is not None else []) if x.text and x.text.strip()]
                if vals:
                    extra.append(f"[Текст графического объекта: {nm}]\n" + "\n".join(vals))
        return extra

    def _extract_docx(self, p, pr, mode):
        with zipfile.ZipFile(p) as z:
            if sum(x.file_size for x in z.infolist()) > self.max_docx_unpacked: raise RuntimeError("DOCX превышает лимит распакованного размера")
            body = ET.fromstring(z.read("word/document.xml")).find(W + "body")
            if body is None: raise RuntimeError("Некорректный DOCX: в document.xml нет тела документа")
            L = []; self._docx_blocks(body, L)
            out = [(None, "\n\n".join(L))]; no = 0
            for extra in self._docx_extra_parts(z):
                out.append((None, extra))
            # Полное извлечение: все встроенные изображения без лимита и без режима пропуска.
            imgs = [nm for nm in z.namelist() if nm.startswith("word/media/") and nm.lower().endswith(_IMG)]
            seen = set()
            for nm in imgs:
                data = z.read(nm); h = hashlib.sha1(data).hexdigest()
                if h in seen: continue  # одинаковый файл изображения распознаём один раз
                seen.add(h)
                pr("OCR изображения " + nm.split("/")[-1])
                try:
                    o = self.ocr(data, os.path.splitext(nm)[1])
                except Exception as e:  # сбой OCR одной картинки не должен убивать весь документ
                    logging.warning("OCR изображения %s не удался: %s", nm, e)
                    out.append((None, f"[ВНИМАНИЕ: OCR изображения {nm} не выполнен: {e}]"))
                    continue
                if o.strip(): out.append((None, "[Изображение в документе]\n" + o)); no += 1
            return out, 1, no

    def _fmt_cell(self, v):
        if v is None: return ""
        if isinstance(v, bool): return "ИСТИНА" if v else "ЛОЖЬ"
        if isinstance(v, float) and v.is_integer() and abs(v) < 1e15: return str(int(v))   # 380.0 → 380
        if isinstance(v, datetime.datetime): return v.date().isoformat() if v.time() == datetime.time(0) else v.isoformat(sep=" ")
        if isinstance(v, datetime.date): return v.isoformat()
        return str(v)

    def _extract_xlsx(self, p, pr):
        if self.openpyxl is None: raise RuntimeError("Для XLSX установите openpyxl: pip install openpyxl")
        wb = self.openpyxl.load_workbook(p, read_only=True, data_only=True)
        wf = None
        try:  # вторая копия — чтобы вместо пустоты показать формулы, у которых нет кэшированного значения
            wf = self.openpyxl.load_workbook(p, read_only=True, data_only=False)
        except Exception:
            wf = None
        out = []
        try:
            cell_count = 0
            for ws in wb.worksheets:
                pr(f"Лист: {ws.title}")
                # У read_only некоторые книги содержат неверный dimension ref; сброс
                # заставляет openpyxl читать фактический XML диапазон листа.
                try: ws.reset_dimensions()
                except Exception: pass
                wsf = None
                if wf is not None and ws.title in wf.sheetnames:
                    wsf = wf[ws.title]
                    try: wsf.reset_dimensions()
                    except Exception: pass
                lines = [f"Лист: {ws.title}"]
                rows_f = wsf.iter_rows(values_only=True) if wsf is not None else ()
                for row_v, row_f in zip_longest(ws.iter_rows(values_only=True), rows_f, fillvalue=()):
                    cell_count += len(row_v)
                    if cell_count > self.max_xlsx_cells: raise RuntimeError(f"XLSX превышает лимит {self.max_xlsx_cells} ячеек")
                    vals = []
                    for k in range(max(len(row_v), len(row_f))):
                        v = row_v[k] if k < len(row_v) else None
                        f = row_f[k] if k < len(row_f) else None
                        if v is None and isinstance(f, str) and f.startswith("="):
                            vals.append(f + " [значение не вычислено]")
                        else:
                            vals.append(self._fmt_cell(v))
                    while vals and not vals[-1].strip(): vals.pop()
                    if any(v.strip() for v in vals): lines.append(" | ".join(vals))
                out.append((None, "\n".join(lines)))
        finally:
            wb.close()
            if wf is not None: wf.close()
        # Встроенные изображения Excel могут содержать скриншоты таблиц, штампы и схемы.
        # Извлекаем все media-файлы независимо от наличия текстовых ячеек на листе.
        image_count = 0
        try:
            with zipfile.ZipFile(p) as z:
                # Текстовые подписи диаграмм и текстовые блоки DrawingML.
                for nm in sorted(z.namelist()):
                    if re.fullmatch(r"xl/(?:charts|drawings)/[^/]+\.xml", nm):
                        try:
                            root = ET.fromstring(z.read(nm))
                            vals = [x.text.strip() for x in root.iter(A + "t") if x.text and x.text.strip()]
                            if vals:
                                out.append((None, f"[Текст графического объекта Excel: {nm}]\n" + "\n".join(vals)))
                        except Exception as e:
                            logging.warning("XLSX %s: не удалось извлечь текст %s: %s", os.path.basename(p), nm, e)
                media = [nm for nm in z.namelist() if nm.startswith("xl/media/") and nm.lower().endswith(_IMG)]
                seen = set()
                for nm in media:
                    data = z.read(nm)
                    digest = hashlib.sha1(data).hexdigest()
                    if digest in seen:
                        continue
                    seen.add(digest)
                    pr("OCR изображения Excel " + nm.split("/")[-1])
                    try:
                        txt = self.ocr(data, os.path.splitext(nm)[1])
                        if txt.strip():
                            out.append((None, "[Изображение Excel: " + nm.split("/")[-1] + "]\n" + txt))
                            image_count += 1
                    except Exception as e:
                        logging.warning("XLSX %s: OCR изображения %s не удался: %s", os.path.basename(p), nm, e)
                        out.append((None, f"[ВНИМАНИЕ: OCR изображения Excel {nm} не выполнен: {e}]"))
        except Exception as e:
            logging.warning("XLSX %s: не удалось прочитать встроенные изображения: %s", os.path.basename(p), e)
        return out, max(1, len(out)), image_count

    def _decode_text(self, raw):
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")): return raw.decode("utf-16", "replace")
        try: return raw.decode("utf-8-sig")
        except UnicodeDecodeError: pass
        try: return raw.decode("cp1251")
        except UnicodeDecodeError: return raw.decode("cp1251", "replace")

    def extract(self, p, ext, pr):
        """→ ([(страница|None, текст)], число страниц, число страниц/картинок, прошедших OCR)"""
        mode = self.settings["ocr_mode"]
        if ext == ".pdf": return self._extract_pdf(p, pr, mode)
        if ext == ".doc":
            pr("Извлечение текста Word 97–2003…")
            return [(None, self._extract_legacy_doc(p))], 1, 0
        if ext in (".docx", ".xlsx", ".xlsm"):
            self._ctx.embedded = True  # картинки внутри Office-файлов: см. self.ocr() и abbyy_embedded_images
            try: return self._extract_docx(p, pr, mode) if ext == ".docx" else self._extract_xlsx(p, pr)
            finally: self._ctx.embedded = False
        if ext in (".txt", ".md", ".note"):
            with open(p, "rb") as f: raw = f.read()
            return [(None, self._decode_text(raw))], 1, 0
        pr("OCR изображения")
        with open(p, "rb") as f: return [(None, self.ocr(f.read(), ext))], 1, 1








