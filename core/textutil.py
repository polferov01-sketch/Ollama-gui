"""Чистые функции обработки текста: нормализация, разбиение на чанки, якоря/идентификаторы, эвристики OCR.
Не зависят от БД, настроек и Ollama — поэтому их легко тестировать (см. tests/)."""
import json
import math
import re

def _strip_think(text):
    """Удаляет think-блоки, включая незакрытый блок в конце ответа Qwen."""
    t = str(text or "")
    t = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", t, flags=re.I | re.S)
    # Незакрытый think трактуем как начало служебного хвоста и отбрасываем до конца.
    t = re.sub(r"<think\b[^>]*>[\s\S]*$", "", t, flags=re.I)
    return t.strip()

_STOP = {"это", "как", "для", "или", "при", "что", "где", "когда", "если", "также", "какой", "какая", "какие", "какое", "есть", "про", "над", "под", "его", "ее", "её", "их",
         "the", "and", "with", "from", "that", "this", "what", "how", "for"}

_RU_SUFFIX = re.compile(
    r"(?:иями|ями|ами|ого|его|ому|ему|ыми|ими|иях|иям|ией|ием|ость|ости|"
    r"ов|ев|ей|ам|ям|ах|ях|ом|ем|ую|юю|ая|яя|ое|ее|ые|ие|ой|ий|ый|"
    r"а|я|о|е|у|ю|ы|и|ь)$"
)

def _stem(w):
    """Морфологическое отсечение окончаний с сохранением полной основы (минимум 4 символа)."""
    if len(w) <= 3 or not w.isalpha():
        return w
    s = _RU_SUFFIX.sub("", w)
    if len(s) >= 4:
        return s
    return w[:-1] if len(w) >= 4 and w[-1] in "аяоеуюыиь" else w

def _terms(text):
    out = set()
    for tok in re.findall(r"\w+(?:[-/.]\w+)*", text.lower()):
        parts = re.split(r"[-/.]", tok)
        if len(parts) > 1: out.add(tok)
        for p in parts:
            if len(p) >= 2 and p not in _STOP: out.add(_stem(p))
    return out

def _extract_anchors(text):
    """Выделяет якорные токены: шифры/коды (с цифрами, дефисами, слэшами) и аббревиатуры в верхнем регистре.
    Если запрос набран целиком ЗАГЛАВНЫМИ (caps lock), аббревиатуры не выделяются — иначе якорем стало бы каждое слово."""
    if not text:
        return []
    anchors = []
    seen = set()
    # 1. Коды и идентификаторы с дефисом/слэшем/точкой или цифрами: КПС-04, М12х1.5-8.8, НС-399, 10/20, 380В
    for m in re.findall(r"\b[а-яА-ЯёЁa-zA-Z0-9]+(?:[-/.][а-яА-ЯёЁa-zA-Z0-9]+)+\b|\b(?=[а-яА-ЯёЁa-zA-Z0-9]*\d)[а-яА-ЯёЁa-zA-Z0-9]{2,}\b", text):
        if re.fullmatch(r"\d{1,4}", m):
            # Одиночные небольшие числа (номера страниц/пунктов) не считаем уникальным шифром, если нет букв/разделителей
            continue
        low = m.lower()
        if low not in seen:
            seen.add(low)
            anchors.append(m)
    # 2. Аббревиатуры в верхнем регистре (ПТТ, ГОСТ, АСУ, PWM, GPU) — только если запрос не набран капсом
    letters = [ch for ch in text if ch.isalpha()]
    mostly_upper = len(letters) >= 12 and sum(ch.isupper() for ch in letters) / len(letters) > 0.6
    if not mostly_upper:
        abbr = 0
        for m in re.findall(r"\b[А-ЯЁA-Z]{2,12}\b", text):
            low = m.lower()
            if low not in _STOP and low not in seen:
                seen.add(low)
                anchors.append(m)
                abbr += 1
                if abbr >= 6:
                    break
    return anchors[:12]

def _anchor_is_strong(anchor):
    """Сильный якорь — шифр с цифрой/разделителем; слабый — просто аббревиатура."""
    return bool(re.search(r"[\d\-/.]", anchor or ""))

_IDENTIFIER_RE = re.compile(
    r"(?<![\w])(?=[А-Яа-яЁёA-Za-z0-9./-]*\d)"
    r"[А-Яа-яЁёA-Za-z0-9]+(?:[./-][А-Яа-яЁёA-Za-z0-9]+)*(?![\w])",
    re.UNICODE
)

_DASH_TRANSLATION = str.maketrans({"–": "-", "—": "-", "−": "-", "‑": "-", "﹘": "-", "﹣": "-"})

def _normalize_identifier(value):
    """Нормализация только для поиска; исходная строка хранится отдельно."""
    import unicodedata
    value = unicodedata.normalize("NFKC", str(value or "")).translate(_DASH_TRANSLATION)
    value = re.sub(r"\s+", "", value).casefold()
    return value.strip(" .")

def _extract_identifiers(text):
    """Извлекает обозначения с цифрами, включая коды с точками и обрезанные префиксы."""
    if not text:
        return []
    found, seen = [], set()
    for m in _IDENTIFIER_RE.finditer(str(text)):
        original = m.group(0).strip(".,;:()[]{}")
        if not original:
            continue
        # Не засоряем индекс обычными десятичными числами вроде 12.5.
        has_letter = bool(re.search(r"[А-Яа-яЁёA-Za-z]", original))
        digit_groups = re.findall(r"\d+", original)
        has_separators = bool(re.search(r"[./-]", original))
        simple_decimal = bool(re.fullmatch(r"\d+\.\d+", original))
        if not has_letter and (simple_decimal or not (len(original) >= 5 or (has_separators and len(digit_groups) >= 2))):
            continue
        normalized = _normalize_identifier(original)
        if len(normalized) < 3 or normalized in seen:
            continue
        seen.add(normalized)
        found.append((original, normalized))
    return found

def _query_identifiers(*texts):
    """Объединяет коды из исходного и переписанного запроса без лимита в 12 штук."""
    out, seen = [], set()
    for text in texts:
        for original, normalized in _extract_identifiers(text or ""):
            if normalized not in seen:
                seen.add(normalized)
                out.append((original, normalized))
    return out

def _hf_sig(text):
    """Нормализует текст колонтитула (заменяя числа на #) для поиска повторяющихся верхних/нижних строк."""
    s = re.sub(r"\d+", "#", (text or "").strip().lower())
    return re.sub(r"\s+", " ", s)

def _is_broken_text_layer(t):
    """Определяет «битый» текстовый слой PDF (неверная кодировка, кракозябры или мусорные символы).
    Точечные заполнители оглавления, разделители таблиц (|) и линии из подчёркиваний не считаются мусором."""
    if not t:
        return False
    if t.count("\ufffd") >= 5 or (len(t) >= 30 and t.count("\ufffd") / len(t) > 0.02):
        return True
    compact = re.sub(r"\s+", "", t)
    # заполнители оглавления/форм и разделители таблиц — не признак битой кодировки
    compact = re.sub(r"[._…·\-–—=*]{4,}", "", compact).replace("|", "")
    if len(compact) < 10:
        return False
    # Типичная битая кодировка CP1251/Latin1 (чередование Р/С с кириллицей)
    if re.search(r"(?:[РС][А-Яа-я]){4,}", t):
        return True
    alnum = len(re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]", compact))
    if alnum / len(compact) < 0.60:
        return True
    non_num_punct = re.sub(r"[0-9.,:;!?()\[\]{}\-–—+/\\=%№«»'°±×÷|<>\"]", "", compact)
    if len(non_num_punct) >= 10:
        letters = len(re.findall(r"[а-яА-ЯёЁa-zA-Z]", non_num_punct))
        if letters / len(non_num_punct) < 0.60:
            return True
    return False


def tesseract_tsv_paragraphs(tsv):
    """Строго разбирает TSV Tesseract и возвращает абзацы.

    Принимаются только строки уровня word (level=5) с полной стандартной
    схемой из 12 колонок. Служебные строки page/block/paragraph/line никогда
    не становятся текстом. Некорректный TSV не интерпретируется как plain text.
    Возвращает список (верхняя_координата, левая_координата, текст_абзаца).
    """
    import csv, io
    required = ["level", "page_num", "block_num", "par_num", "line_num",
                "word_num", "left", "top", "width", "height", "conf", "text"]
    if not isinstance(tsv, str) or not tsv.strip():
        return []
    try:
        reader = csv.reader(io.StringIO(tsv.lstrip("\ufeff")), delimiter="\t", strict=True)
        header = next(reader, None)
        if not header or [x.strip().lstrip("\ufeff") for x in header] != required:
            return []
        groups = {}
        for row in reader:
            # Не пытаемся угадывать смещённые/обрезанные колонки: это опасно,
            # поскольку координаты могут попасть в текстовый столбец.
            if len(row) != len(required):
                continue
            rec = dict(zip(required, row))
            if rec["level"].strip() != "5":
                continue
            word = rec["text"].strip()
            if not word:
                continue
            try:
                conf = float(rec["conf"])
                page = int(rec["page_num"]); block = int(rec["block_num"])
                par = int(rec["par_num"]); line = int(rec["line_num"])
                word_no = int(rec["word_num"]); top = int(rec["top"]); left = int(rec["left"])
                int(rec["width"]); int(rec["height"])
            except (TypeError, ValueError):
                continue
            if conf < 0 or page < 1 or block < 1 or par < 1 or line < 1 or word_no < 1:
                continue
            key = (page, block, par, line)
            item = groups.setdefault(key, {"top": top, "left": left, "words": []})
            item["top"] = min(item["top"], top)
            item["left"] = min(item["left"], left)
            item["words"].append((word_no, left, word))
    except (csv.Error, StopIteration, TypeError):
        return []

    lines = {}
    for (page, block, par, line), item in groups.items():
        text = " ".join(x[2] for x in sorted(item["words"], key=lambda x: (x[0], x[1])))
        if text:
            key = (page, block, par)
            entry = lines.setdefault(key, {"top": item["top"], "left": item["left"], "lines": []})
            entry["top"] = min(entry["top"], item["top"])
            entry["left"] = min(entry["left"], item["left"])
            entry["lines"].append((item["top"], item["left"], line, text))
    result = []
    for item in lines.values():
        text = " ".join(x[3] for x in sorted(item["lines"], key=lambda x: (x[0], x[1], x[2])))
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            result.append((item["top"], item["left"], text))
    return sorted(result, key=lambda x: (x[0], x[1]))

# Начертания, которые OCR и клавиатурная раскладка путают (кириллица ↔ латиница, О ↔ 0, З ↔ 3, Б ↔ 6, 1 ↔ l ↔ I).
# «Скелет» строки используется ТОЛЬКО для сравнения строк при слиянии; в индекс попадает исходный текст.
_HOMOGLYPHS = str.maketrans({
    "а": "a", "в": "b", "е": "e", "ё": "e", "к": "k", "м": "m", "н": "h", "р": "p", "с": "c", "т": "t", "у": "y", "х": "x",
    "о": "o", "0": "o", "з": "3", "б": "6", "1": "l", "і": "l", "i": "l", "|": "l", "!": "l",
})
_SKEL_MIN = 6   # короче — строку не отбрасываем: «А», «12», «44.ова» могут быть значимы

def _skel(text):
    import unicodedata
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", str(text or "")).casefold().translate(_HOMOGLYPHS))

def merge_ocr_text(layer, ocr_text):
    """Объединяет текстовый слой и OCR без потери новых данных и без дублей-искажений.

    Строка OCR отбрасывается, если она:
      * совпадает со строкой слоя после нормализации пробелов и регистра, ИЛИ
      * целиком содержится в тексте слоя с точностью до пробелов, знаков препинания и одинаково выглядящих
        символов (кириллица/латиница, О/0, З/3, Б/6): `DN5О PN1б` при слое `DN50 PN16` — это одна и та же строка,
        искажённый вариант в индекс попадать не должен. Проверка идёт по тексту слоя целиком, поэтому
        разный перенос строк у слоя и OCR дублей не порождает.
    Строка, в которой есть хоть что-то новое (число, код, слово), сохраняется. Короткие строки (< 6 знаков) не
    отбрасываются никогда: «А», «12», «МПа», «44.ова» могут быть единственным обозначением.
    """
    layer = (layer or "").strip()
    ocr_text = (ocr_text or "").strip()
    if not ocr_text:
        return layer, False
    if not layer:
        return ocr_text, True

    def norm(line):
        # Пунктуацию сохраняем: точка/дефис/слэш могут быть частью техобозначения.
        return re.sub(r"\s+", " ", line.casefold()).strip()

    known = {norm(line) for line in layer.splitlines() if norm(line)}
    stream = _skel(layer)
    extra = []
    for line in ocr_text.splitlines():
        line = line.strip()
        if not line:
            continue
        key = norm(line)
        if key and key in known:
            continue
        sk = _skel(line)
        if len(sk) >= _SKEL_MIN and sk in stream:
            known.add(key)
            continue
        if key:
            known.add(key)
        extra.append(line)
    if not extra:
        return layer, False
    return layer + "\n\n[OCR страницы]\n" + "\n".join(extra), True

def choose_abbyy_text(layer, abbyy_text, keep_layer=False):
    """Текст страницы из текстового слоя PDF и результата ABBYY → (текст, участвовал_ли_ABBYY).

    keep_layer=False (скан, слоя нет или он плохой): результат ABBYY ЗАМЕНЯЕТ слой.
    keep_layer=True (страница с хорошим слоем, но с растровыми вставками — штамп, таблица-картинка, схема):
    слой сохраняется как есть (точные обозначения), а из результата ABBYY добавляется только то, чего в слое нет
    (merge_ocr_text отбрасывает строки-дубли, в том числе искажённые).
    Если ABBYY не вернул текста, остаётся слой.
    """
    layer = (layer or "").strip()
    a = (abbyy_text or "").strip()
    if len(re.sub(r"\s+", "", a)) < 12:
        return layer, False
    if keep_layer:
        return merge_ocr_text(layer, a)[0], True
    return a, True


_LIST_OR_HDR_LINE = re.compile(
    r"^(?:#{1,4}\s+|[-*•–—]\s+|\d+[.)]\s+|[а-яА-Яa-zA-Z][.)]\s+|\[\d+\]\s+|"
    r"(?:раздел|глава|часть|приложение|таблица|схема|лист:|section|chapter)\b)",
    re.I
)

_LABEL_CAPS = {"ПРИМЕЧАНИЕ", "ПРИМЕЧАНИЯ", "ВНИМАНИЕ", "ПРЕДУПРЕЖДЕНИЕ", "ОСТОРОЖНО", "ПРИМЕР", "ПРИМЕРЫ", "NOTE", "NOTES", "WARNING", "CAUTION", "ВАЖНО"}
_IMPERATIVE_WORD = re.compile(r"^(?:\w+(?:ите|йте|ьте)|\w*[аеиоуыя]ть|\w*[аеиоуыя]ться)$", re.I)

def _is_heading(line):
    """Определяет, является ли строка заголовком раздела/главы для контекстной разметки чанков.
    Шаги инструкций («1. Откройте крышку», «2.1 Проверьте давление») и подписи вроде «ПРИМЕЧАНИЕ» заголовками не считаются."""
    s = (line or "").strip()
    if not s or len(s) > 110 or "|" in s:
        return False
    if re.match(r"^#{1,4}\s+\S", s):
        return True
    if re.match(r"^(?:раздел|глава|часть|приложение|лист:|section|chapter|appendix)\s+\S+", s, re.I):
        return True
    m = re.match(r"^\d+(?:\.\d+){0,3}\.?\s+([А-ЯЁA-Z][^.?!;]{2,95})$", s)
    if m and not s.endswith((",", ":")):
        if re.match(r"^\d+[.)]\s", s):          # «3. Откройте крышку» — пункт списка/шаг
            return False
        first = re.match(r"\S+", m.group(1)).group(0).strip(",")
        return not _IMPERATIVE_WORD.match(first)  # «2.1 Проверьте …» — шаг, «2.1 Общие сведения» — заголовок
    if len(s) <= 80 and sum(c.isalpha() for c in s) >= 4 and s == s.upper() and not s.endswith((".", ",", ";", ":")):
        return s.strip(" :").upper() not in _LABEL_CAPS
    return False

def _clean_text(text):
    """Склеивает переносы слов по дефису и одиночные визуальные переносы строк внутри абзацев,
    сохраняя границы абзацев (\n\n), строки таблиц (|), пункты списков и заголовки."""
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    # Склеиваем переносы слов через дефис на границе строки: «напря-\nжение» -> «напряжение»
    t = re.sub(r"([а-яёa-zA-Z0-9])-\s*\n\s*([а-яёa-z])", r"\1\2", t)
    raw_paras = re.split(r"\n\s*\n", t)
    cleaned_paras = []
    for rp in raw_paras:
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in rp.split("\n")]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue
        merged_lines = []
        for ln in lines:
            if not merged_lines:
                merged_lines.append(ln)
                continue
            prev = merged_lines[-1]
            # Сохраняем перенос строки для таблиц (|), списков и заголовков
            if "|" in ln or "|" in prev or _LIST_OR_HDR_LINE.match(ln) or _is_heading(ln) or _is_heading(prev):
                merged_lines.append(ln)
            else:
                merged_lines[-1] = prev + " " + ln
        cleaned_paras.append("\n".join(merged_lines))
    return "\n\n".join(cleaned_paras)

def _split_table_block(block, size):
    """Разбивает большую таблицу (строки с « | ») на фрагменты <= size с дублированием шапки таблицы."""
    rows = [r.strip() for r in block.split("\n") if r.strip()]
    if len(rows) <= 2:
        return [block]
    hdr_lines = [rows[0]]
    start_idx = 1
    if len(rows) > 2 and re.fullmatch(r"[\s|:-]+", rows[1]):
        hdr_lines.append(rows[1])
        start_idx = 2
    header = "\n".join(hdr_lines)
    if len(header) >= size - 60:
        header = ""
        start_idx = 0
    chunks = []
    cur = header
    for row in rows[start_idx:]:
        prefix = (header + "\n") if header else ""
        if not cur:
            cur = prefix + row
            continue
        if len(cur) + 1 + len(row) <= size:
            cur = cur + "\n" + row
        else:
            if cur.strip():
                chunks.append(cur.strip())
            cur = prefix + row
    if cur.strip():
        chunks.append(cur.strip())
    return chunks or [block]

def split_rich(text, size=500, overlap=100, initial_heading=""):
    """Разбивает текст по абзацам, сохраняя заголовки разделов и дублируя шапки больших таблиц.
    → [(текст_чанка, текущий_заголовок)]"""
    size = max(200, int(size)); overlap = max(0, min(int(overlap), size // 2))
    cleaned = _clean_text(text)
    paragraphs = [x.strip() for x in re.split(r"\n\s*\n", cleaned) if x.strip()]
    cur_heading = initial_heading
    units = []  # [(unit_text, heading, is_table_part)]
    for para in paragraphs:
        if _is_heading(para):
            cur_heading = re.sub(r"^#{1,4}\s+", "", para).strip()
            units.append((para, cur_heading, False))
            continue
        if len(para) <= size:
            units.append((para, cur_heading, False))
            continue
        # Большая таблица с разделителем « | »: режем построчно с сохранением шапки столбцов
        if para.count("|") >= 2 and "\n" in para:
            for tpart in _split_table_block(para, size):
                if len(tpart) <= size:
                    units.append((tpart, cur_heading, True))
                else:
                    for i in range(0, len(tpart), size):
                        units.append((tpart[i:i + size].strip(), cur_heading, True))
            continue
        # Для длинных абзацев разрезаем по предложениям, затем по словам
        sentences = re.split(r"(?<=[.!?;])\s+", para)
        cur = ""
        for sentence in sentences:
            while len(sentence) > size:
                cut = sentence.rfind(" ", 0, size)
                if cut < size // 2: cut = size
                piece, sentence = sentence[:cut].strip(), sentence[cut:].strip()
                if piece: units.append((piece, cur_heading, False))
            if cur and len(cur) + len(sentence) + 1 > size:
                units.append((cur, cur_heading, False)); cur = ""
            cur = (cur + " " + sentence).strip()
        if cur: units.append((cur, cur_heading, False))

    out = []
    cur = ""
    chunk_heading = initial_heading
    for unit, u_heading, is_tbl in units:
        if is_tbl:
            if cur:
                out.append((cur, chunk_heading))
                cur = ""
            out.append((unit, u_heading))
            chunk_heading = u_heading
            continue
        if cur and len(cur) + len(unit) + 2 > size:
            out.append((cur, chunk_heading))
            # Перекрытие не должно выводить фрагмент за size: раньше хвост добавлялся поверх лимита (до size + overlap),
            # что ломало оценки длины для эмбеддингов и реранкера. Слишком короткий хвост не нужен.
            keep = min(overlap, max(0, size - len(unit) - 2))
            tail = cur[-keep:] if keep and keep >= min(40, overlap) else ""
            sp = tail.find(" ")
            cur = tail[sp + 1:] if sp >= 0 else tail
            chunk_heading = u_heading
        if not cur:
            chunk_heading = u_heading
        cur = (cur + "\n\n" + unit).strip() if cur else unit
    if cur:
        out.append((cur, chunk_heading))
    return out

_PAGE_MARK = re.compile(r"(?m)^\[стр\. (\d+)\]\n")

def pages_from_fulltext(full):
    """Восстанавливает [(страница|None, текст)] из сохранённого полного текста документа (формат «[стр. N]\\n…», страницы
    разделены пустой строкой), чтобы переразбить документ на фрагменты без повторного извлечения текста и OCR."""
    full = full or ""
    marks = list(_PAGE_MARK.finditer(full))
    if not marks:
        return [(None, full)] if full.strip() else []
    pages = []
    lead = full[:marks[0].start()].strip()
    if lead:
        pages.append((None, lead))
    for k, m in enumerate(marks):
        last = k + 1 == len(marks)
        txt = full[m.end(): len(full) if last else marks[k + 1].start()]
        if not last and txt.endswith("\n\n"):
            txt = txt[:-2]
        pages.append((int(m.group(1)), txt))
    return pages

def split(text, size=500, overlap=100):
    """Обратно-совместимая обёртка над split_rich → [текст_чанка]."""
    return [c for c, _ in split_rich(text, size=size, overlap=overlap)]

def make_doc_summary(pages, max_chars=900):
    """Формирует компактную карточку документа (оглавление/заголовки + начало текста) для обзорных вопросов."""
    headings = []
    seen_h = set()
    intro_parts = []
    intro_len = 0
    for _, raw_t in pages:
        cleaned = _clean_text(raw_t or "")
        for para in re.split(r"\n\s*\n", cleaned):
            p = para.strip()
            if not p:
                continue
            if _is_heading(p):
                h = re.sub(r"^#{1,4}\s+", "", p).strip()
                hl = h.lower()
                if hl not in seen_h and len(headings) < 15:
                    seen_h.add(hl)
                    headings.append(h)
            elif intro_len < 550 and "|" not in p:
                take = p[:550 - intro_len]
                intro_parts.append(take)
                intro_len += len(take)
    parts = []
    if headings:
        parts.append("Разделы: " + "; ".join(headings))
    if intro_parts:
        parts.append("Начало: " + " ".join(intro_parts))
    res = re.sub(r"\s+", " ", " | ".join(parts)).strip()
    return res[:max_chars]

def _merge_texts(prev_text, curr_text, max_ov=250):
    """Склеивает два соседних чанка одного документа, удаляя дублирующееся перекрытие."""
    if not prev_text:
        return curr_text
    if not curr_text:
        return prev_text
    tail = prev_text[-max_ov:]
    head = curr_text[:max_ov]
    # Ищем максимальное совпадение конца prev_text и начала curr_text (от 20 символов)
    best = 0
    lim = min(len(tail), len(head))
    for k in range(lim, 19, -1):
        if tail[-k:] == head[:k]:
            best = k
            break
    if best >= 20:
        return prev_text + curr_text[best:]
    return prev_text.rstrip() + "\n" + curr_text.lstrip()

def _merge_adjacent_chunks(items, overlap=100):
    """Сортирует отобранные чанки по (doc_id, page, id) и объединяет идущие подряд фрагменты одного документа."""
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (x["doc_id"], x["page"] if x["page"] is not None else 0, x["id"]))
    merged = []
    max_ov = max(120, int(overlap) + 80)
    for it in ordered:
        if merged and merged[-1]["doc_id"] == it["doc_id"] and it["id"] == merged[-1]["last_id"] + 1:
            g = merged[-1]
            g["text"] = _merge_texts(g["text"], it["text"], max_ov=max_ov)
            g["last_id"] = it["id"]
            if it["page"] is not None:
                if g["page"] is None:
                    g["page"] = it["page"]
                g["page_end"] = it["page"]
            if it["score"] is not None:
                g["score"] = it["score"] if g["score"] is None else max(g["score"], it["score"])
            g["lex"] = max(g["lex"], it["lex"])
            g["nb"] = g["nb"] and it["nb"]
            if it.get("edge"):
                g["edge"] = it["edge"] if not g.get("edge") or g.get("edge") == it["edge"] else "both"
        else:
            merged.append({
                "id": it["id"],
                "last_id": it["id"],
                "doc_id": it["doc_id"],
                "name": it["name"],
                "page": it["page"],
                "page_end": it["page"],
                "heading": it.get("heading") or "",
                "text": it["text"],
                "score": it["score"],
                "lex": it["lex"],
                "nb": it["nb"],
                "edge": it.get("edge"),
            })
    return merged

def _json_object_from_text(raw):
    """Извлекает первый сбалансированный JSON-объект, не путая скобки внутри строк."""
    text = _strip_think(str(raw or "")).strip()
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I).strip()
    # Сначала пробуем весь ответ: это самый строгий и предпочтительный вариант.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict): return obj
    except Exception:
        pass
    start = text.find("{")
    if start < 0: raise ValueError("В ответе модели нет JSON-объекта")
    depth = 0; quoted = False; escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if quoted:
            if escaped: escaped = False
            elif ch == "\\": escaped = True
            elif ch == '"': quoted = False
            continue
        if ch == '"': quoted = True
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = text[start:i + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict): return obj
                except Exception as e:
                    # Безопасная косметическая коррекция частой ошибки модели: запятая перед } или ].
                    repaired = re.sub(r",\s*([}\]])", r"\1", candidate)
                    obj = json.loads(repaired)
                    if isinstance(obj, dict): return obj
                    raise e
    raise ValueError("JSON-объект в ответе модели обрезан или не закрыт")


def compact_sources(src, limit=600):
    """Для хранения и показа: текст источника режется до превью (целые документы и длинные чанки не раздувают БД)."""
    out = []
    for s in src or []:
        d = dict(s); t = str(d.get("text") or "")
        d["text"] = t if len(t) <= limit else t[:limit].rstrip() + "…"
        out.append(d)
    return out


def normalize_vector(v):
    """L2-нормализация вектора эмбеддинга (нулевой вектор не делится на ноль)."""
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]
