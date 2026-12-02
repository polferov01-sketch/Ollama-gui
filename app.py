#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Тонкая точка входа автономного GUI Ollama."""
from pathlib import Path
import sys

# Добавляем каталог проекта независимо от текущей рабочей папки.
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

CORE_DIR = PROJECT_DIR / "core"
if not all((CORE_DIR / n).is_file() for n in ("__init__.py", "engine.py", "application.py", "textutil.py")):
    raise SystemExit(
        "Не найдена папка core с необходимыми файлами. "
        "Распакуйте архив целиком, сохранив структуру папок."
    )

from core.application import main

if __name__ == "__main__":
    main()
