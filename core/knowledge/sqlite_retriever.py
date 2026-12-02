# -*- coding: utf-8 -*-
"""SQLite-backed hybrid retrieval: vector index, FTS5, anchors and identifier lookup.

The module owns one in-memory index per retriever instance. It does not alter
the SQLite schema or persist a second copy of user data.
"""
import logging
import re
import sqlite3
import threading
from array import array


class SQLiteHybridRetriever:
    """Гибридный поиск поверх существующей SQLite-базы и векторных эмбеддингов."""

    def __init__(
        self,
        database,
        *,
        numpy_module,
        has_fts5,
        terms,
        extract_anchors,
        anchor_is_strong,
        stem,
        stop_words,
        query_identifiers,
    ):
        self.database = database
        self.numpy = numpy_module
        self._has_fts5 = has_fts5 if callable(has_fts5) else lambda: bool(has_fts5)
        self.terms = terms
        self.extract_anchors = extract_anchors
        self.anchor_is_strong = anchor_is_strong
        self.stem = stem
        self.stop_words = stop_words
        self.query_identifiers = query_identifiers

        self._index_cache = {
            "v": -1, "ids": [], "docs": [], "darr": None,
            "id2pos": {}, "m": None,
        }
        self._version = [0]
        self._index_lock = threading.Lock()
        self._version_guard = threading.Lock()
        self._dirty_docs = set()
        self._full_rebuild = [True]

    def fts5_enabled(self):
        """Читает актуальное состояние FTS5 у владельца БД."""
        return bool(self._has_fts5())


    def bump(self, *doc_ids):
        """Атомарно помечает индекс эмбеддингов устаревшим.
        С id документов — при следующем поиске будут перечитаны только они; без аргументов — полная пересборка."""
        with self._version_guard:
            self._version[0] += 1
            if doc_ids:
                self._dirty_docs.update(int(x) for x in doc_ids)
            else:
                self._full_rebuild[0] = True


    # Индекс технических обозначений. Оригинал никогда не переписывается;
    # normalized используется только как дополнительный поисковый ключ.


    def _identifier_search(self, query_ids, allowed=None):
        """Возвращает точные и префиксные совпадения по chunk_id (только в разрешённых документах).
        Префиксный поиск — диапазон по индексу (normalized >= X AND normalized < X+max), а не LIKE: так используется индекс."""
        exact_hits, prefix_hits = {}, {}
        if not query_ids:
            return exact_hits, prefix_hits
        c = self.database.connect(timeout=60)
        try:
            c.execute("PRAGMA busy_timeout=60000")
            for _original, normalized in query_ids:
                rows = c.execute(
                    "SELECT chunk_id, doc_id, normalized FROM identifier_index WHERE normalized>=? AND normalized<?",
                    (normalized, normalized + "\U0010ffff")
                ).fetchall()
                for cid, did, stored in rows:
                    if allowed is not None and did not in allowed:
                        continue
                    target = exact_hits if stored == normalized else prefix_hits
                    target[int(cid)] = target.get(int(cid), 0) + 1
            return exact_hits, prefix_hits
        finally:
            c.close()

    def _anchor_weights(self, anchors):
        """Вес якоря: шифр с цифрой/разделителем — 1.0, простая аббревиатура — 0.4."""
        w = {a: (1.0 if self.anchor_is_strong(a) else 0.4) for a in anchors}
        return w, sum(w.values()), any(self.anchor_is_strong(a) for a in anchors)

    def _fts_search(self, query_text, anchors, allowed=None, limit=250):
        """Лексический поиск по SQLite FTS5 (BM25) + прямой поиск якорных кодов и аббревиатур.
        Поиск ограничивается разрешёнными документами ПРЯМО В ЗАПРОСЕ: чанки других проектов не вытесняют нужные из топа.
        Возвращает (bm25_scores: {chunk_id: positive_bm25}, anchor_ratios: {chunk_id: 0..1})."""
        if not self.fts5_enabled():
            return {}, {}
        if allowed is not None and not allowed:
            return {}, {}
        c = self.database.connect(timeout=60)
        try:
            c.execute("PRAGMA busy_timeout=60000")
            flt = ""
            if allowed is not None:
                c.execute("CREATE TEMP TABLE _allowed(id INTEGER PRIMARY KEY)")
                c.executemany("INSERT OR IGNORE INTO _allowed(id) VALUES(?)", [(int(x),) for x in allowed])
                flt = " AND doc_id IN (SELECT id FROM _allowed)"
            bm25_scores = {}
            # Формируем безопасный OR-запрос из основ слов и составных кодов
            fts_tokens = []
            seen_tok = set()
            for tok in re.findall(r"\w+(?:[-/.]\w+)*", (query_text or "").lower()):
                parts = [p for p in re.split(r"[-/.]", tok) if len(p) >= 2 and p not in self.stop_words]
                if len(parts) > 1:
                    phrase = " ".join(f'"{p}"' for p in parts)
                    if phrase not in seen_tok:
                        seen_tok.add(phrase)
                        fts_tokens.append(f"({phrase})")
                for p in parts:
                    st = self.stem(p)
                    qtok = f'"{st}"*' if len(st) >= 3 and st.isalpha() else f'"{p}"'
                    if qtok not in seen_tok:
                        seen_tok.add(qtok)
                        fts_tokens.append(qtok)
            if fts_tokens:
                fts_q = " OR ".join(fts_tokens[:24])
                try:
                    rows = c.execute(
                        f"SELECT chunk_id, bm25(chunks_fts) AS sc FROM chunks_fts WHERE chunks_fts MATCH ?{flt} ORDER BY sc ASC LIMIT ?",
                        (fts_q, limit)
                    ).fetchall()
                    for cid, sc in rows:
                        # В FTS5 bm25() возвращает отрицательные числа (чем меньше, тем релевантнее)
                        bm25_scores[int(cid)] = max(1e-6, -float(sc))
                except sqlite3.OperationalError:
                    pass

            anchor_ratios = {}
            if anchors:
                wts, total_w, has_strong = self._anchor_weights(anchors)
                hits = {}
                for anc in anchors:
                    parts = [p.lower() for p in re.findall(r"[а-яА-ЯёЁa-zA-Z0-9]+", anc) if p]
                    if not parts:
                        continue
                    aq = " ".join(f'"{p}"' for p in parts)
                    try:
                        # ORDER BY bm25: при лимите берём лучшие совпадения, а не произвольные
                        rows = c.execute(
                            f"SELECT chunk_id, text FROM chunks_fts WHERE chunks_fts MATCH ?{flt} ORDER BY bm25(chunks_fts) LIMIT ?",
                            (aq, max(60, limit // 2))
                        ).fetchall()
                        anc_low = anc.lower()
                        for cid, txt in rows:
                            # Для составных кодов (КПС-04, 10/20) проверяем точное присутствие в тексте
                            if len(parts) > 1 and anc_low not in (txt or "").lower():
                                continue
                            hits[int(cid)] = hits.get(int(cid), 0.0) + wts[anc]
                    except sqlite3.OperationalError:
                        pass
                # Только аббревиатуры (без шифров) — слабый сигнал: потолок 0.5
                scale = 1.0 if has_strong else 0.5
                anchor_ratios = {cid: min(1.0, v / total_w) * scale for cid, v in hits.items()} if total_w else {}
            return bm25_scores, anchor_ratios
        finally:
            c.close()

    _IDX_SQL = "SELECT c.id,c.doc_id,c.emb FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'"

    def _load_rows(self, cur, total, dim=None):
        """Потоково читает (chunk_id, doc_id, emb) сразу в матрицу float32: без промежуточного списка BLOB-ов
        (раньше пик памяти был вдвое больше самого индекса). → (ids, docs, matrix, пропущено)."""
        ids, docs, skipped, m = [], [], 0, None
        for cid, did, emb in cur:
            if not emb or len(emb) % 4:
                skipped += 1; continue
            n = len(emb) // 4
            if dim is None: dim = n
            if n != dim:
                skipped += 1; continue
            vec = self.numpy.frombuffer(emb, dtype=self.numpy.float32) if self.numpy is not None else None
            if self.numpy is not None:
                if m is None: m = self.numpy.empty((self._with_spare(total), dim), dtype=self.numpy.float32)
                if len(ids) == m.shape[0]:   # строки могли добавиться между COUNT и SELECT
                    grown = self.numpy.empty((m.shape[0] * 2, dim), dtype=self.numpy.float32); grown[:len(ids)] = m; m = grown
                m[len(ids)] = vec
            else:
                if m is None: m = []
                a = array("f"); a.frombytes(emb); m.append(a)
            ids.append(cid); docs.append(did)
        buf = m
        if self.numpy is not None and m is not None: m = m[:len(ids)]
        return ids, docs, m, skipped, buf

    def _with_spare(self, n):
        """Ёмкость буфера с запасом ≈10 %: новые документы дописываются на месте, без копирования всей матрицы."""
        return max(int(n), 0) + max(1024, int(n) // 10)

    def _pack_index(self, ids, docs, m, buf=None):
        return {"ids": ids, "docs": docs, "darr": (self.numpy.asarray(docs, dtype=self.numpy.int64) if (self.numpy is not None and len(ids)) else None),
                "id2pos": {cid: n for n, cid in enumerate(ids)}, "m": m if len(ids) else (None if self.numpy is not None else []), "buf": buf}

    def _index_full(self):
        c = self.database.connect(timeout=60)
        try:
            c.execute("PRAGMA busy_timeout=60000")
            total = c.execute("SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'").fetchone()[0]
            ids, docs, m, skipped, buf = self._load_rows(c.execute(self._IDX_SQL + " ORDER BY c.id"), total)   # ORDER BY: порядок строк не зависит от плана запроса
        finally:
            c.close()
        if skipped:
            logging.warning("Индекс: пропущено %s векторов (пустые или другой размерности)", skipped)
        return self._pack_index(ids, docs, m, buf)

    def _order_by_id(self, ids, docs, m):
        """Строки индекса идут по возрастанию chunk_id (как при полной сборке): порядок влияет на разрешение ничьих в ранжировании."""
        arr = self.numpy.asarray(ids, dtype=self.numpy.int64)
        if arr.size < 2 or bool((arr[1:] >= arr[:-1]).all()):
            return ids, docs, m
        o = self.numpy.argsort(arr, kind="stable")
        return [ids[i] for i in o.tolist()], [docs[i] for i in o.tolist()], m[o]

    def _index_patch(self, old, dirty):
        """Пересобирает только строки изменённых документов: остальная матрица остаётся в памяти и из БД не читается.
        Новые строки дописываются в запас ёмкости буфера на месте (старые версии индекса видят только свои первые n строк,
        поэтому идущий параллельно поиск не затрагивается); удаление строк — одно уплотнение матрицы.
        None — инкрементальное обновление невозможно (другая размерность векторов), нужна полная сборка."""
        if self.numpy is None:
            return None
        old_ids, old_docs, old_m = old["ids"], old["docs"], old["m"]
        have = old_m is not None and len(old_ids) > 0
        dim = int(old_m.shape[1]) if have else None
        dirty_list = sorted(dirty)
        new_ids, new_docs, parts, skipped = [], [], [], 0
        c = self.database.connect(timeout=60)
        try:
            c.execute("PRAGMA busy_timeout=60000")
            for k in range(0, len(dirty_list), 400):   # лимит числа параметров SQLite
                batch = dirty_list[k:k + 400]; ph = ",".join("?" * len(batch))
                total = c.execute(f"SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready' AND c.doc_id IN ({ph})", batch).fetchone()[0]
                ids, docs, m, sk, _buf = self._load_rows(c.execute(self._IDX_SQL + f" AND c.doc_id IN ({ph}) ORDER BY c.id", batch), total, dim)
                skipped += sk
                if ids:
                    if dim is None: dim = int(m.shape[1])
                    new_ids += ids; new_docs += docs; parts.append(m)
        finally:
            c.close()
        if skipped:
            return None   # векторы другой размерности: пусть полная сборка решит, какая размерность «главная»
        k_new = len(new_ids)
        new_rows = (parts[0] if len(parts) == 1 else self.numpy.concatenate(parts)) if parts else None
        if have:
            keep = ~self.numpy.isin(old["darr"], self.numpy.asarray(dirty_list, dtype=self.numpy.int64))
            if bool(keep.all()) and not k_new:
                return {k: old.get(k) for k in ("ids", "docs", "darr", "id2pos", "m", "buf")}   # изменений для индекса нет
            n_old = len(old_ids)
            if bool(keep.all()):
                need, buf = n_old + k_new, old.get("buf")
                if buf is None or buf.shape[0] < need or buf.shape[1] != dim:
                    grown = self.numpy.empty((int(need * 1.25) + 1024, dim), dtype=self.numpy.float32); grown[:n_old] = old_m; buf = grown
                buf[n_old:need] = new_rows             # на месте: строки за пределами n у старых версий индекса не читаются
                ids, docs = old_ids + new_ids, old_docs + new_docs
                darr = self.numpy.concatenate([old["darr"], self.numpy.asarray(new_docs, dtype=self.numpy.int64)])
                m = buf[:need]
            else:
                kept = self.numpy.flatnonzero(keep); n_kept = int(kept.size); need = n_kept + k_new
                buf = self.numpy.empty((self._with_spare(need), dim), dtype=self.numpy.float32)
                self.numpy.take(old_m, kept, axis=0, out=buf[:n_kept], mode="clip")
                if k_new: buf[n_kept:need] = new_rows
                kl = kept.tolist()
                ids = [old_ids[i] for i in kl] + new_ids
                docs = [old_docs[i] for i in kl] + new_docs
                darr = self.numpy.concatenate([old["darr"][kept], self.numpy.asarray(new_docs, dtype=self.numpy.int64)])
                m = buf[:need]
            if need == 0:
                return self._pack_index([], [], None)
            # порядок строк — по возрастанию chunk_id, как при полной сборке (влияет на разрешение ничьих в ранжировании)
            arr = self.numpy.asarray(ids, dtype=self.numpy.int64)
            if arr.size > 1 and not bool((arr[1:] >= arr[:-1]).all()):
                ids, docs, m = self._order_by_id(ids, docs, m); darr = self.numpy.asarray(docs, dtype=self.numpy.int64); buf = None
            return {"ids": ids, "docs": docs, "darr": darr, "id2pos": {cid: n for n, cid in enumerate(ids)}, "m": m, "buf": buf}
        if not k_new:
            return self._pack_index([], [], None)
        buf = self.numpy.empty((self._with_spare(k_new), dim), dtype=self.numpy.float32); buf[:k_new] = new_rows
        ids, docs, m = self._order_by_id(new_ids, new_docs, buf[:k_new])
        return self._pack_index(ids, docs, m, buf if m.base is buf or m is buf[:k_new] else None)

    def index(self):
        """Индекс эмбеддингов. Полная сборка — только первый раз или после смены модели/размерности;
        обычные изменения (документ обработан, удалён, заменён) перечитывают только затронутые документы."""

        with self._index_lock:
            with self._version_guard:
                ver = self._version[0]
                if self._index_cache["v"] == ver:
                    return self._index_cache
                # Пометки снимаем ДО чтения БД: bump() во время сборки попадёт в новый набор и обработается следующим вызовом.
                full = self._full_rebuild[0] or self._index_cache["v"] < 0 or self.numpy is None
                dirty = set(self._dirty_docs); self._dirty_docs.clear(); self._full_rebuild[0] = False
            try:
                new = None if full else self._index_patch(self._index_cache, dirty)
                if new is None:
                    new = self._index_full()
            except BaseException:
                with self._version_guard:   # не теряем пометки, если сборка не удалась
                    self._dirty_docs.update(dirty)
                    if full: self._full_rebuild[0] = True
                raise
            new["v"] = ver
            self._index_cache = new
            return self._index_cache

    def _sem_candidates(self, ix, pos, sem_arr, lex_ids, min_score, cap, full_scan=False):
        """Строки, которые вообще могут попасть в выдачу: (индексы строк по возрастанию, их косинусы).
        В итог ранжирования попадают только топ-`cap` по семантике и строки с лексическим/якорным/идентификаторным сигналом;
        остальные отбрасывались бы дальше всё равно, поэтому их не нужно гонять через Python-цикл (раньше он шёл по всей базе).
        Результат совпадает с полным перебором, включая порядок при равных оценках (стабильная сортировка по номеру строки).
        full_scan=True — полный перебор (эталон для тестов)."""
        n = int(sem_arr.shape[0])
        rows = self.numpy.arange(ix["m"].shape[0]) if pos is None else pos      # номер строки индекса для каждого элемента sem_arr
        if full_scan:
            return rows.tolist(), sem_arr.tolist()
        id2pos = ix["id2pos"]
        lex_rows = self.numpy.asarray(sorted({id2pos[c] for c in lex_ids if c in id2pos}), dtype=self.numpy.int64)
        mask = ~(sem_arr < min_score)       # как `raw < min_score` в полном переборе (NaN не отсекается)
        if lex_rows.size:
            j = lex_rows if pos is None else self.numpy.searchsorted(pos, lex_rows)
            ok = j < n
            ok[ok] = rows[j[ok]] == lex_rows[ok]
            j = j[ok]
            mask[j] = False                 # лексические строки обрабатываются отдельно (их допуск зависит от lx/anc/id)
        else:
            j = self.numpy.empty(0, dtype=self.numpy.int64)
        cand = self.numpy.flatnonzero(mask)
        if cand.size > cap:
            cand = cand[self.numpy.argsort(-sem_arr[cand], kind="stable")[:cap]]
        take = self.numpy.union1d(cand, j)
        return rows[take].tolist(), sem_arr[take].tolist()

    def search(self, qv, allowed, boost, k, min_score, query_text="", fallback_text="", _full_scan=False):
        """Гибрид: семантика BGE-M3 + SQLite FTS5 BM25 + защита якорных кодов/аббревиатур.
        Редкие шифры (КПС-04, М12х1.5-8.8) не размываются в длинных вопросах. → [(cosine, chunk_id, lex)]"""
        ix = self.index()
        if not ix["ids"]: return []
        n_all = len(ix["ids"])
        # Строки индекса, допустимые по фильтру документов (маска numpy вместо перебора всей базы в Python)
        if allowed is None:
            pos = None
        elif self.numpy is not None:
            pos = self.numpy.flatnonzero(self.numpy.isin(ix["darr"], self.numpy.fromiter((int(x) for x in allowed), dtype=self.numpy.int64)))
            if pos.size == 0: return []
        else:
            pos = [i for i, d in enumerate(ix["docs"]) if d in allowed]
            if not pos: return []
        if self.numpy is not None:
            if ix["m"].ndim != 2 or ix["m"].shape[1] != len(qv):
                raise RuntimeError("Размерность запроса не совпадает с индексом. Проверьте embedding-модель и выполните переиндексацию.")
            qv32 = self.numpy.asarray(qv, dtype=self.numpy.float32)
            if pos is None:
                sem_arr = ix["m"] @ qv32
            elif pos.size * 4 >= n_all:
                sem_arr = (ix["m"] @ qv32)[pos]    # доля строк велика: умножить всю матрицу дешевле, чем копировать подматрицу
            else:
                sem_arr = ix["m"][pos] @ qv32
            sem = rows_idx = None                  # кандидаты выбираются ниже, когда известны лексические совпадения
        else:
            if ix["m"] and len(ix["m"][0]) != len(qv):
                raise RuntimeError("Размерность запроса не совпадает с индексом. Выполните переиндексацию.")
            rows_idx = list(range(n_all)) if pos is None else pos
            sem = [sum(a * b for a, b in zip(ix["m"][i], qv)) for i in rows_idx]

        q_for_lex = query_text if self.terms(query_text) else fallback_text
        anchors = list(dict.fromkeys(self.extract_anchors(query_text) + self.extract_anchors(fallback_text)))
        query_ids = self.query_identifiers(query_text, fallback_text)
        cap = max(int(k) * 10, 60)

        bm25_map, anchor_map = self._fts_search(q_for_lex, anchors, allowed, limit=max(cap * 3, 200))
        identifier_exact, identifier_prefix = self._identifier_search(query_ids, allowed)
        # Резервный лексический расчёт, если FTS5 отключён или запрос состоит только из коротких стоп-слов
        if not self.fts5_enabled() and (q_for_lex or anchors):
            q_terms = self.terms(q_for_lex)
            if q_terms or anchors:
                wts, total_w, has_strong = self._anchor_weights(anchors) if anchors else ({}, 0.0, False)
                c = self.database.connect(timeout=60)
                try:
                    for cid, did, txt in c.execute("SELECT c.id, c.doc_id, c.text FROM chunks c JOIN documents d ON d.id=c.doc_id WHERE d.status='ready'").fetchall():
                        if allowed is not None and did not in allowed:
                            continue
                        t_low = (txt or "").lower()
                        if q_terms:
                            ov = len(q_terms & self.terms(t_low))
                            if ov:
                                bm25_map[cid] = ov / len(q_terms)
                        if anchors and total_w:
                            matched = sum(wts[a] for a in anchors if a.lower() in t_low)
                            if matched:
                                anchor_map[cid] = min(1.0, matched / total_w) * (1.0 if has_strong else 0.5)
                finally:
                    c.close()

        if self.numpy is not None:
            rows_idx, sem = self._sem_candidates(ix, pos, sem_arr, set(bm25_map) | set(anchor_map) | set(identifier_exact) | set(identifier_prefix),
                                            min_score, cap, _full_scan)
        max_bm25 = max(bm25_map.values()) if bm25_map else 0.0
        eligible = []
        for i, raw in zip(rows_idx, sem):
            doc_id = ix["docs"][i]
            cid = ix["ids"][i]
            bm = bm25_map.get(cid, 0.0)
            anc = anchor_map.get(cid, 0.0)
            exact_n = identifier_exact.get(cid, 0)
            prefix_n = identifier_prefix.get(cid, 0)
            norm_bm = (bm / max_bm25) if max_bm25 > 0 else 0.0
            id_exact_ratio = exact_n / max(1, len(query_ids))
            id_prefix_ratio = prefix_n / max(1, len(query_ids))
            lx = max(norm_bm, 0.55 + 0.45 * anc if anc > 0 else 0.0,
                     0.72 if exact_n else 0.0, 0.60 if prefix_n else 0.0)
            if raw < min_score and lx < 0.30 and anc == 0.0 and not exact_n and not prefix_n: continue
            eligible.append((i, float(raw), lx, bm, anc, doc_id, exact_n, prefix_n, id_exact_ratio, id_prefix_ratio))

        rank_sem = {x[0]: r for r, x in enumerate(sorted(eligible, key=lambda x: -x[1])[:cap], 1)}
        # Если запрос состоит только из обозначения — точное совпадение важнее префикса.
        # Если есть описательные слова, сначала оцениваем их соответствие содержанию.
        identifier_terms = set()
        for original, _normalized in query_ids:
            identifier_terms.update(self.terms(original))
        has_context_terms = bool(self.terms(q_for_lex) - identifier_terms)
        if has_context_terms:
            lex_key = lambda x: (-x[3], -x[4], -x[6], -x[7], -x[1])
        else:
            lex_key = lambda x: (-x[6], -x[7], -x[3], -x[4], -x[1])
        lex_list = sorted((x for x in eligible if x[3] > 0 or x[4] > 0 or x[6] > 0 or x[7] > 0), key=lex_key)
        rank_lex = {x[0]: r for r, x in enumerate(lex_list[:cap], 1)}

        fused = []
        for i, raw, lx, bm, anc, doc_id, exact_n, prefix_n, exact_ratio, prefix_ratio in eligible:
            rs, rl = rank_sem.get(i), rank_lex.get(i)
            if rs is None and rl is None and anc == 0.0 and not exact_n and not prefix_n: continue
            # Точный код получает сильный бонус; префиксное совпадение слабее. Бонус якоря ≤ 0.02 (шифр) / ≤ 0.01 (аббревиатура):
            # он усиливает, но не перекрывает семантику целиком.
            id_bonus = 0.015 * exact_ratio + 0.006 * prefix_ratio
            f = (0.6 / (60 + rs) if rs else 0.0) + (0.4 / (60 + rl) if rl else 0.0) + (0.02 * anc) + id_bonus + boost.get(doc_id, 0.0)
            fused.append((f, i, raw, lx, anc, exact_n, prefix_n, doc_id))
        fused.sort(reverse=True)
        k = max(1, int(k))

        # Если один идентификатор найден в разных документах, сначала берём лучший
        # фрагмент каждого документа. Так один большой документ не вытесняет все остальные.
        chosen, have, have_docs = [], set(), set()
        if query_ids:
            for x in fused:
                if (x[5] or x[6]) and x[7] not in have_docs:
                    chosen.append(x); have.add(x[1]); have_docs.add(x[7])
                    if len(chosen) >= k: break
        # Затем сохраняем приоритет сильных лексических/якорных совпадений.
        for x in sorted((x for x in fused if x[4] >= 0.5 or x[3] >= 0.5), key=lambda x: (-x[5], -x[6], -x[4], -x[3], -x[0])):
            if len(chosen) >= k: break
            if x[1] not in have: chosen.append(x); have.add(x[1])
        for x in fused:
            if len(chosen) >= k: break
            if x[1] not in have: chosen.append(x); have.add(x[1])
        if query_ids and not has_context_terms:
            chosen.sort(key=lambda x: (-x[5], -x[6], -x[0]))
        else:
            chosen.sort(reverse=True)
        return [(round(raw, 4), ix["ids"][i], round(lx, 3)) for _, i, raw, lx, _, _, _, _ in chosen]


