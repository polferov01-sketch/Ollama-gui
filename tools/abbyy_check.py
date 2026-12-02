#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Проверка связки с ABBYY FineReader на ВАШЕМ файле (запускать на машине, где установлен FineReader).

    python tools/abbyy_check.py "C:\\путь\\к\\файлу.pdf" [--cmd "C:\\Program Files (x86)\\ABBYY FineReader 15\\FineCmd.exe"] [--lang "Russian English"]

Что делает: запускает FineCmd на файле два раза (результат PDF и результат TXT), замеряет время и показывает,
сколько страниц и символов получилось, есть ли текст в PDF-результате, и начало распознанного текста.
Так видно, какой формат результата работает с вашими настройками FineReader, и качество на ваших документах.
"""
import argparse, os, re, shutil, sys, tempfile, time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core import abbyy  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--cmd", default=""); ap.add_argument("--lang", default="Russian English")
    ap.add_argument("--timeout", type=int, default=1200)
    a = ap.parse_args()
    exe = abbyy.find_finecmd(a.cmd)
    if not exe:
        sys.exit("FineCmd.exe не найден. Укажите путь через --cmd.")
    print("FineCmd:", exe)
    langs = abbyy.parse_langs(a.lang)
    for ext in (".pdf", ".txt"):
        td = tempfile.mkdtemp(prefix="abbyy_check_")
        try:
            t0 = time.time()
            try:
                out = abbyy.run_finecmd(exe, a.file, ext, langs, td, timeout=a.timeout,
                                        tick=lambda el, what: print(f"   … {what}, {int(el)} с", end="\r"))
            except Exception as e:  # noqa: BLE001
                print(f"\n[{ext}] ОШИБКА: {e}"); continue
            dt = time.time() - t0
            print(f"\n[{ext}] готово за {dt:.1f} с, файл {os.path.getsize(out)} байт")
            if ext == ".pdf":
                try:
                    import fitz
                except ImportError:
                    print("   PyMuPDF не установлен — текст PDF не проверить"); continue
                d = fitz.open(out); pages = [pg.get_text() for pg in d]; d.close()
            else:
                pages = abbyy.read_txt_pages(out)
            chars = [len(re.sub(r"\s+", "", p)) for p in pages]
            print(f"   страниц: {len(pages)}, символов по страницам: {chars[:20]}{' …' if len(chars) > 20 else ''}")
            if not sum(chars):
                print("   ВНИМАНИЕ: в результате нет текста (для PDF проверьте формат: «Текст под изображением страницы»).")
            sample = next((p for p in pages if p.strip()), "")
            print("   начало текста:\n   " + sample[:500].replace("\n", "\n   "))
        finally:
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    main()
