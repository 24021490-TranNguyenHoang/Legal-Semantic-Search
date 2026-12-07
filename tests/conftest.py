"""Cấu hình pytest cho bộ test của dự án.

Một số module test import trực tiếp module test khác theo tên trần
(``from test_stage6_points import fixture``). Cách đó chạy được với
``python -m unittest discover -s tests`` nhưng gây ``ModuleNotFoundError`` khi
thu thập bằng pytest. Thêm thư mục ``tests`` và thư mục gốc repo vào
``sys.path`` để cả hai trình chạy cùng hoạt động, không đổi nội dung test.
"""
from __future__ import annotations

import sys
from pathlib import Path

_TESTS = Path(__file__).resolve().parent
_ROOT = _TESTS.parent
for _p in (str(_TESTS), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
