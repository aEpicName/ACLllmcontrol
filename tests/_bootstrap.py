# -*- coding: utf-8 -*-
"""测试目录引导助手：从任意工作目录运行 tests/selftest_*.py 时自动挂载 src/* 路径。"""
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parent.parent
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))

from src._paths import (  # noqa: E402, F401
    ARTIFACTS_DIR,
    CONFIG_DIR,
    EXPERIMENTS_ROOT,
    H4_ROOT,
    PROJECT_ROOT,
    RUNS_DIR,
    SRC_DIR,
    bootstrap,
    find_config_file,
    find_src_file,
)

bootstrap()
