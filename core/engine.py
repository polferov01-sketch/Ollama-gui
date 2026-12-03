#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Локальный GUI для Qwen3 8B (Ollama), SQLite RAG (FTS5 BM25 + BGE-M3), PDF/DOCX/XLSX и Tesseract.
Работает полностью офлайн. Запуск:  python app.py   (откроется http://127.0.0.1:8765)
Зависимости: pip install -r requirements.txt   (pymupdf, numpy, Pillow, openpyxl)
Чистые функции обработки текста вынесены в core/textutil.py; тесты — в tests/.

ИСТОРИЯ ИЗМЕНЕНИЙ
 v1 — добавлена проверка ответа по найденным фрагментам первоисточников.
 v2 — усилен приоритет точных технических обозначений; бюджет проверки адаптирован
      к num_ctx; добавлена проверка дословных цитат; проверка пропускается при разрыве
      соединения; исправлена обработка незакрытого <think>; добавлен reset_dimensions()
      для XLSX в read_only-режиме.
 v5.3 — многоступенчатый OCR с confidence и вариантами предобработки.
 v5.4 — строгий TSV, UTF-8 без потерь, русскоязычный проход и выбор без смешивания результатов.
 v5.5 — переключаемый движок OCR: Tesseract или ABBYY FineReader (FineCmd.exe), см. core/abbyy.py.
 v5.8 — полный иерархический анализ документов с контролем покрытия страниц и сохранением результатов по разделам.
 v5.7 — отдельный менеджер БД, просмотр полного текста и RAG-фрагментов, ручные знания, глоссарий обозначений,
      фрагменты с начала/конца документов, размер чанка по умолчанию 2400/400.
 v5.6 — без лимита страниц PDF; больше источников в ответе (лимиты поиска, шапка контекста, предупреждение о нехватке num_ctx);
      слияние слоя и OCR без искажённых дублей; ABBYY и для страниц с растровыми вставками (режим mixed).
 v5 — см. CHANGELOG в README.md (очередь Ollama с приоритетом чата, отмена обработки документов,
      сохранение прерванных ответов, фоновая проверка ответа, поиск по проекту, переписанный интерфейс).
"""
import os, subprocess, threading, logging
try: import numpy as np
except ImportError: np = None
try: import fitz  # PyMuPDF
except ImportError: fitz = None
try: import openpyxl
except ImportError: openpyxl = None
import importlib.util
HAS_PIL = importlib.util.find_spec("PIL") is not None

from core import abbyy  # noqa: E402
from core.knowledge import KnowledgeService, SQLiteHybridRetriever  # noqa: E402
from core.textutil import (  # noqa: E402  (чистые функции вынесены в отдельный модуль)
    _strip_think, _STOP, _stem, _terms, _extract_anchors, _anchor_is_strong,
    _extract_identifiers, _query_identifiers, split_rich, pages_from_fulltext, make_doc_summary,
    _json_object_from_text, compact_sources, normalize_vector,
)

APP_VERSION = "v5.9"
SCHEMA_VERSION = 5   # v5 = ручные приоритетные знания отдельно от документных

PORT = 8765
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("QWEN_DATA_DIR") or os.path.join(BASE, "data")
DB, SETF = DATA + "/app.db", DATA + "/settings.json"
EXT = (".pdf", ".doc", ".docx", ".xlsx", ".xlsm", ".txt", ".md", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_EXTRACTED_CHARS = 60_000_000
MAX_DOCX_UNPACKED = 250 * 1024 * 1024
MAX_XLSX_CELLS = 600_000
LOGF = os.path.join(DATA, "app.log")
from core.diagnostics import DiagnosticManager  # noqa: E402
DIAGNOSTICS = DiagnosticManager(DATA, DB, LOGF)
from core.application import prepare_runtime as _prepare_runtime, SingleInstanceLock  # noqa: E402
# Файловые ресурсы создаются только при явном запуске приложения (core.application.prepare_runtime).


def prepare_runtime():
    """Готовит каталог данных и файловое логирование; безопасно вызывать повторно."""
    _prepare_runtime(DATA, LOGF)


def migrate_settings():
    """Применяет совместимые миграции настроек после захвата блокировки экземпляра."""
    _migrate_settings()

NOWIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

from core.settings import DEFAULT_SETTINGS as DEF, SettingsStore, ollama_url_ok as _ollama_url_ok  # noqa: E402

SETTINGS = SettingsStore(SETF)
S = SETTINGS.values
save_settings = SETTINGS.save
_migrate_settings = SETTINGS.migrate
# Миграция settings.json выполняется из application.run() после захвата блокировки.

# ───────────────────────── БД ─────────────────────────

from core.database import Database  # noqa: E402

DATABASE = Database(DB, DATA, SCHEMA_VERSION)
HAS_FTS5 = True

def q(sql, a=(), w=False):
    return DATABASE.query(sql, a, w)

def meta_get(key, default=""):
    return DATABASE.meta_get(key, default)

def meta_set(key, value):
    return DATABASE.meta_set(key, value)

def init_db():
    global HAS_FTS5
    HAS_FTS5 = DATABASE.initialize(
        _extract_identifiers, make_doc_summary, compact_sources,
        S.get("embed_model", DEF["embed_model"]), DEF["embed_model"],
    )

# ───────────────────────── Ollama ─────────────────────────
from core.ollama_client import OllamaClient, DEFAULT_LOCK_WAIT as LOCK_WAIT  # noqa: E402

OLLAMA_CLIENT = OllamaClient(S)
OLLAMA_LOCK = OLLAMA_CLIENT.lock
_INTERACTIVE = OLLAMA_CLIENT.interactive_waiters
_INT_GUARD = OLLAMA_CLIENT.interactive_guard

def _acquire_ollama(background=False, wait=LOCK_WAIT):
    return OLLAMA_CLIENT.acquire(background=background, wait=wait)

def oll(path, body=None, t=900, lock=True, background=False, wait=LOCK_WAIT):
    return OLLAMA_CLIENT.request(
        path, body=body, t=t, lock=lock, background=background, wait=wait
    )

def embed(texts, model=None, keep_alive=None, background=False):
    return OLLAMA_CLIENT.embed(
        texts, model=model, keep_alive=keep_alive, background=background
    )

def default_project_id():
    return DATABASE.default_project_id()

def active_project_id():
    return DATABASE.active_project_id()

nrm = normalize_vector

# ───────────────────────── Векторный и лексический поиск (FTS5 BM25 + Anchors) ─────────────────────────
RETRIEVER = SQLiteHybridRetriever(
    DATABASE,
    numpy_module=np,
    has_fts5=lambda: DATABASE.has_fts5,
    terms=_terms,
    extract_anchors=_extract_anchors,
    anchor_is_strong=_anchor_is_strong,
    stem=_stem,
    stop_words=_STOP,
    query_identifiers=_query_identifiers,
)


def bump(*doc_ids):
    """Совместимый адаптер инвалидирования прежнего поискового индекса."""
    return RETRIEVER.bump(*doc_ids)


def index():
    """Совместимый адаптер доступа к актуальному кэшу эмбеддингов."""
    return RETRIEVER.index()


def search(qv, allowed, boost, k, min_score, query_text="", fallback_text="", _full_scan=False):
    """Совместимый адаптер прежнего контракта гибридного поиска."""
    return RETRIEVER.search(qv, allowed, boost, k, min_score, query_text, fallback_text, _full_scan)


KNOWLEDGE = KnowledgeService(search)

# ───────────────────────── Извлечение текста + OCR ─────────────────────────
from core.document_extraction import Cancelled, DocumentExtractor  # noqa: E402

EXTRACTOR = DocumentExtractor(
    settings=S, data_dir=DATA, base_dir=BASE, numpy=np, fitz=fitz,
    openpyxl=openpyxl, has_pil=HAS_PIL, abbyy_module=abbyy, nowin=NOWIN,
    max_docx_unpacked=MAX_DOCX_UNPACKED, max_xlsx_cells=MAX_XLSX_CELLS,
)

def _abbyy_exe():
    return EXTRACTOR._abbyy_exe()

def extract(p, ext, pr):
    return EXTRACTOR.extract(p, ext, pr)

# ───────────────────────── Фоновая обработка документов ─────────────────────────
from core.document_processing import DocumentProcessor, auto_title as _auto_title  # noqa: E402

def auto_title(raw, ext):
    """Совместимый адаптер; реализация находится в core.document_processing."""
    return _auto_title(raw, ext, settings=S, oll=oll, strip_think=_strip_think)


MAX_CHUNK = 4000
_STATE_LOCK = threading.RLock()   # общая короткая секция: дубликаты при загрузке, постановка в очередь, смена настроек
PROCESSOR = DocumentProcessor(settings=S, data_dir=DATA, database=DATABASE, query=q,
    has_fts5=lambda: DATABASE.has_fts5, extract=extract, auto_title=auto_title, embed=embed, nrm=nrm,
    split_rich=split_rich, pages_from_fulltext=pages_from_fulltext, make_doc_summary=make_doc_summary,
    extract_identifiers=_extract_identifiers, bump=bump, cancelled=Cancelled,
    max_extracted_chars=MAX_EXTRACTED_CHARS, max_chunk=MAX_CHUNK, state_lock=_STATE_LOCK,
    diagnostics=DIAGNOSTICS)
JOBS = PROCESSOR.jobs
_DOC_LOCKS = PROCESSOR.document_locks
_DOC_LOCKS_GUARD = PROCESSOR.document_locks_guard
CANCEL = PROCESSOR.cancelled_docs
RECHUNK = PROCESSOR.rechunk_docs
def document_lock(doc_id): return PROCESSOR.document_lock(doc_id)
def _check_cancel(doc_id): return PROCESSOR.check_cancel(doc_id)
def lock_document(doc_id, timeout=120): return PROCESSOR.lock_document(doc_id, timeout)
def forget_document(doc_id): return PROCESSOR.forget_document(doc_id)
def _chunk_params(): return PROCESSOR.chunk_params()
def _stale_chunk_docs(): return PROCESSOR.stale_chunk_docs()
def process(doc_id): return PROCESSOR.process(doc_id)
def worker(): return PROCESSOR.worker()

# ───────────────────────── RAG-контекст ─────────────────────────
# ───────────────────────── Калибровка бюджета контекста по замерам Ollama ─────────────────────────
from core.chat import ContextCalibration  # noqa: E402

CALIBRATION = ContextCalibration(meta_get, meta_set)
_calib_load = CALIBRATION._load
calib_cpt = CALIBRATION.cpt
calib_reserve = CALIBRATION.reserve
calib_record = CALIBRATION.record

from core.chat import ChatContextBuilder  # noqa: E402

CHAT_CONTEXT = ChatContextBuilder(
    query=q,
    meta_get=meta_get,
    embed=embed,
    oll=oll,
    knowledge=KNOWLEDGE,
    normalize_vector=nrm,
    chunk_params=_chunk_params,
    calib_reserve=calib_reserve,
    calib_cpt=calib_cpt,
    settings_provider=lambda: S,
)


def build_ctx(chat, question, prev, em, settings=None):
    """Совместимый адаптер; реализация сборки контекста находится в core.chat."""
    return CHAT_CONTEXT.build(chat, question, prev, em, settings)


# ───────────────────────── Устойчивый разбор JSON модели ─────────────────────────

# ───────────────────────── Проверка ответа по первоисточникам ─────────────────────────
from core.answer_verification import AnswerVerifier, AnswerVerificationManager  # noqa: E402

ANSWER_VERIFIER = AnswerVerifier(
    oll=oll,
    acquire_ollama=lambda: _acquire_ollama(background=True),
    release_ollama=OLLAMA_LOCK.release,
    json_object_from_text=_json_object_from_text,
    logger=logging,
)
ANSWER_VERIFICATION = AnswerVerificationManager(ANSWER_VERIFIER, query=q, logger=logging)

# Legacy aliases retained for callers which inspected the former registry directly.
VERIFY_ACTIVE = ANSWER_VERIFICATION.active
_VERIFY_THREADS = ANSWER_VERIFICATION.threads
_VERIFY_THREADS_LOCK = ANSWER_VERIFICATION.lock


def wait_for_verifications():
    """Совместимый интерфейс ожидания фоновых проверок."""
    return ANSWER_VERIFICATION.wait_for_idle()


def verify_answer(answer, sources, settings):
    """Совместимый интерфейс проверки ответа для существующих вызовов."""
    return ANSWER_VERIFIER.verify(answer, sources, settings)


def _verify_job(mid, answer, src, settings):
    """Совместимый адаптер старой точки входа фоновой проверки."""
    return ANSWER_VERIFICATION._run(mid, answer, src, settings)

def fix_stats(mid, raw):
    """Совместимый адаптер; реализация находится в AnswerVerificationManager."""
    return ANSWER_VERIFICATION.fix_stats(mid, raw)

# ───────────────────────── HTTP ─────────────────────────
from core.http_server import (  # noqa: E402
    ClientGone, RouteRegistry, make_server as _make_server, serialize_by_key,
)

ROUTES = RouteRegistry()
R = ROUTES.routes  # legacy alias
route = ROUTES.route
serialized_chat = serialize_by_key(lambda _handler, match, _query: int(match[1]))

def delete_documents(ids):
    """Совместимый адаптер; реализация находится в DocumentProcessor."""
    return PROCESSOR.delete_documents(ids)

H = ROUTES.create_handler(MAX_JSON_BYTES, logger=logging)




def _analysis_chat(prompt, settings):
    """Совместимый адаптер; реализация находится в core.document_analysis."""
    return analysis_chat(prompt, settings, oll=oll,
                         acquire_ollama=lambda: _acquire_ollama(False),
                         release_ollama=OLLAMA_LOCK.release)

from core.document_analysis import DocumentAnalyzer, analysis_chat  # noqa: E402

ANALYZER = DocumentAnalyzer(
    query=q, settings=S, chat=_analysis_chat,
    pages_from_fulltext=pages_from_fulltext,
)
ANALYSIS_LOCK = ANALYZER.lock
ANALYSIS_ACTIVE = ANALYZER.active

from core.settings_service import SettingsUpdateService  # noqa: E402

SETTINGS_UPDATE_SERVICE = SettingsUpdateService(
    settings=S,
    defaults=DEF,
    query=q,
    jobs=JOBS,
    bump=bump,
    meta_set=meta_set,
    state_lock=_STATE_LOCK,
    save=save_settings,
    find_finecmd=abbyy.find_finecmd,
    ollama_url_validator=_ollama_url_ok,
)

from core.runtime import RuntimeContext  # noqa: E402

# Единый контекст ссылается на уже созданные объекты движка.
RUNTIME = RuntimeContext(
    settings_store=SETTINGS,
    settings_update_service=SETTINGS_UPDATE_SERVICE,
    settings=S,
    database=DATABASE,
    ollama_client=OLLAMA_CLIENT,
    knowledge_service=KNOWLEDGE,
    knowledge_retriever=RETRIEVER,
    document_extractor=EXTRACTOR,
    document_processor=PROCESSOR,
    chat_context_builder=CHAT_CONTEXT,
    answer_verifier=ANSWER_VERIFIER,
    answer_verification_manager=ANSWER_VERIFICATION,
    document_analyzer=ANALYZER,
)


def create_runtime_context():
    """Возвращает единый контекст без создания дублирующих объектов."""
    return RUNTIME

def _analysis_update(run_id, **fields):
    return ANALYZER.update(run_id, **fields)

def _run_document_analysis(run_id, doc_id, project_id):
    return ANALYZER.run(run_id, doc_id, project_id)

def start_document_analysis(doc_id, project_id):
    return ANALYZER.start(doc_id, project_id)


from core.http_routes import (register_settings_routes, register_static_routes,
                              register_project_chat_routes, register_document_read_routes,
                              register_diagnostics_routes)  # noqa: E402

register_diagnostics_routes(ROUTES, diagnostics=DIAGNOSTICS)

register_settings_routes(ROUTES, service=SETTINGS_UPDATE_SERVICE)
register_project_chat_routes(
    ROUTES, query=q, database=DATABASE, active_project_id=active_project_id,
    default_project_id=default_project_id, meta_set=meta_set,
    delete_documents=delete_documents, bump=bump, fix_stats=fix_stats,
)
register_document_read_routes(ROUTES, query=q, active_project_id=active_project_id,
                              files_dir=os.path.join(DATA, "files"))

from core.chat import ChatService  # noqa: E402

CHAT_SERVICE = ChatService(
    query=q, database=DATABASE, context_builder=CHAT_CONTEXT, calibration=CALIBRATION, oll=oll,
    acquire_ollama=lambda: _acquire_ollama(False), release_ollama=OLLAMA_LOCK.release,
    verification=ANSWER_VERIFICATION, client_gone=ClientGone, logger=logging,
    diagnostics=DIAGNOSTICS,
)

from core.http_routes import (  # noqa: E402
    register_status_routes, register_document_write_routes, register_knowledge_routes,
    register_message_routes, register_chat_send_route,
)

register_status_routes(
    ROUTES, settings=S, query=q, meta_get=meta_get, ollama=OLLAMA_CLIENT, processor=PROCESSOR,
    extractor=EXTRACTOR, knowledge_service=KNOWLEDGE, version=APP_VERSION,
    capabilities={"pdf": fitz is not None, "xlsx": openpyxl is not None, "numpy": np is not None, "pil": HAS_PIL},
)
register_document_write_routes(
    ROUTES, query=q, active_project_id=active_project_id, processor=PROCESSOR, settings=S,
    files_dir=os.path.join(DATA, "files"), supported_extensions=EXT,
    start_document_analysis=start_document_analysis,
)
register_knowledge_routes(ROUTES, query=q, active_project_id=active_project_id)
register_message_routes(ROUTES, query=q, active_project_id=active_project_id, fix_stats=fix_stats)
register_chat_send_route(
    ROUTES, query=q, active_project_id=active_project_id, chat_service=CHAT_SERVICE,
    settings=S, serialize=serialized_chat,
)

# ───────────────────────── Интерфейс ─────────────────────────
# Интерфейс вынесен в отдельные файлы web/templates и web/static.
from core.http_routes import HtmlTemplate, register_static_routes  # noqa: E402

_HTML_TEMPLATE = HtmlTemplate(os.path.join(BASE, "web", "templates", "index.html"))


def load_html():
    """Ленивая загрузка HTML-шаблона: импорт движка не читает web-ресурсы."""
    return _HTML_TEMPLATE.load()


register_static_routes(ROUTES, load_html=load_html, web_root=os.path.join(BASE, "web"))

_INSTANCE_LOCK = SingleInstanceLock(os.path.join(DATA, "app.lock"))


def acquire_single_instance():
    """Защита от второго экземпляра: два процесса на одной БД запускали бы по воркеру и портили очередь."""
    return _INSTANCE_LOCK.acquire()

def _backup_db():
    return DATABASE.backup()

def make_server():
    """Порт из QWEN_PORT или PORT; если занят — пробуем следующие 10."""
    return _make_server(H, PORT)

def release_single_instance():
    """Освобождает межпроцессную блокировку после завершения сервера."""
    _INSTANCE_LOCK.release()


def main():
    """Обратная совместимость для старого импорта core.engine.main."""
    from core.application import run
    return run(__import__(__name__, fromlist=["*"]))
