# -*- coding: utf-8 -*-
"""Запуск ABBYY FineReader через командную строку (FineCmd.exe).

Модуль не зависит от engine.py и настроек приложения: всё передаётся параметрами,
поэтому его можно тестировать с «поддельным» FineCmd.

Как это работает:
  FineCmd.exe <файл> /lang Russian English /out <результат.расширение>
Формат результата определяется расширением. Сохранение через командную строку
требует лицензии с поддержкой расширенного CLI (у вас она есть).

Особенности:
  * Десктопный FineReader не рассчитан на параллельные запуски — используется общая блокировка.
  * Файл копируется во временную папку под ASCII-именем (in.pdf): кириллица и пробелы
    в путях не влияют на запуск, исходный файл не изменяется.
  * Ожидание завершения не опирается только на код возврата: FineCmd может передать работу
    другому процессу FineReader и сразу завершиться. Ждём появления файла результата и
    стабилизации его размера. Таймаут и отмена завершают запущенный процесс.
"""
import glob
import logging
import os
import shutil
import subprocess
import threading
import time

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Десктопный FineReader — один запуск за раз.
ABBYY_LOCK = threading.Lock()

DEFAULT_LANGS = ["Russian", "English"]

# Тайминги ожидания, секунды (в тестах уменьшаются).
POLL = 0.5     # период опроса процесса и файла результата
SETTLE = 3.0   # размер файла не меняется после завершения процесса
HOLD = 20.0    # то же, если процесс ещё жив (FineCmd иногда остаётся открытым после сохранения)
GRACE = 45.0   # сколько ждать файл после завершения процесса с кодом 0 (передача работы другому процессу)


class AbbyyError(RuntimeError):
    """Ошибка запуска/ожидания ABBYY (в том числе таймаут)."""


def find_finecmd(configured=""):
    """Путь к FineCmd.exe или None.

    Если путь задан явно — используется только он (файл, папка установки или имя в PATH):
    молча подставлять другую установку нельзя. Если не задан — автоопределение.
    """
    c = (configured or "").strip().strip('"')
    if c:
        if os.path.isfile(c):
            return c
        if os.path.isdir(c):
            p = os.path.join(c, "FineCmd.exe")
            return p if os.path.isfile(p) else None
        return shutil.which(c)
    found = shutil.which("FineCmd.exe") or shutil.which("FineCmd")
    if found:
        return found
    for env in ("ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        base = os.environ.get(env)
        if not base:
            continue
        hits = sorted(glob.glob(os.path.join(base, "ABBYY FineReader*", "FineCmd.exe")), reverse=True)
        if hits:
            return hits[0]
    return None


def parse_langs(value):
    """'Russian English' → ['Russian', 'English']; пусто → русский + английский."""
    langs = [x for x in (value or "").replace(",", " ").replace("+", " ").split() if x]
    return langs or list(DEFAULT_LANGS)


def decode_text(raw):
    """TXT-результат ABBYY: BOM UTF-16/UTF-8, иначе CP1251."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", "replace")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1251", "replace")


def read_txt_pages(path):
    """TXT → список страниц. Страницы разделяет символ перевода страницы (\\f)."""
    with open(path, "rb") as f:
        text = decode_text(f.read())
    pages = text.split("\f")
    if len(pages) > 1 and not pages[-1].strip():
        pages.pop()
    return [p.strip() for p in pages]


def _kill_tree(proc):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=20, creationflags=NOWIN)
        else:
            proc.kill()
    except Exception as e:  # noqa: BLE001
        logging.debug("ABBYY: не удалось завершить процесс: %s", e)
    try:
        proc.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass


def run_finecmd(exe, src, out_ext, langs, workdir, timeout=1200, tick=None, tick_every=2.0):
    """Распознаёт src и сохраняет результат в workdir/out<out_ext>. Возвращает путь к результату.

    tick(elapsed_seconds, stage) вызывается каждые tick_every секунд (и пока ждём очередь);
    исключение из tick (например, отмена обработки документа) прерывает запуск и завершает процесс.
    Ожидание: см. константы SETTLE / HOLD / GRACE / POLL в начале модуля.
    """
    poll, settle, hold, grace = POLL, SETTLE, HOLD, GRACE
    ext_in = os.path.splitext(src)[1].lower() or ".pdf"
    in_path = os.path.join(workdir, "in" + ext_in)
    if os.path.abspath(src) != os.path.abspath(in_path):
        shutil.copyfile(src, in_path)
    out_path = os.path.join(workdir, "out" + out_ext)
    if os.path.exists(out_path):
        os.remove(out_path)
    cmd = [exe, in_path, "/lang"] + list(langs) + ["/out", out_path]

    t_wait = time.time()
    last_tick = 0.0
    while not ABBYY_LOCK.acquire(timeout=1.0):
        if tick and time.time() - last_tick >= tick_every:
            last_tick = time.time()
            tick(time.time() - t_wait, "ожидание очереди ABBYY")
    proc = None
    try:
        t_run = time.time()
        try:
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, creationflags=NOWIN, cwd=workdir)
        except OSError as e:
            raise AbbyyError(f"Не удалось запустить {exe}: {e}") from e
        last_size, stable_since, exit_seen = -1, None, None
        last_tick = 0.0
        while True:
            now = time.time()
            if tick and now - last_tick >= tick_every:
                last_tick = now
                tick(now - t_run, "распознавание")
            rc = proc.poll()
            try:
                size = os.path.getsize(out_path) if os.path.isfile(out_path) else -1
            except OSError:
                size = -1
            if size > 0:
                exit_seen = None
                if size == last_size:
                    if stable_since is None:
                        stable_since = now
                    if now - stable_since >= (settle if rc is not None else hold):
                        break
                else:
                    last_size, stable_since = size, None
            else:
                last_size, stable_since = size, None
                if rc is not None:
                    if exit_seen is None:
                        exit_seen = now
                    if now - exit_seen >= (grace if rc == 0 else min(grace, 5.0)):
                        raise AbbyyError(f"FineCmd завершился (код {rc}), файл результата не создан. "
                                         "Проверьте, что лицензия поддерживает сохранение через командную строку, "
                                         "и что программа не ждёт ответа в диалоговом окне.")
            if now - t_run > timeout:
                raise AbbyyError(f"Превышено время ожидания ABBYY ({int(timeout)} с)")
            time.sleep(poll)
        return out_path
    finally:
        if proc is not None and proc.poll() is None:
            _kill_tree(proc)
        ABBYY_LOCK.release()
