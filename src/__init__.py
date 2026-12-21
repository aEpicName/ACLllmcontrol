# -*- coding: utf-8 -*-
"""H4 源码分层包自动引导模块。"""
from ._paths import (  # noqa: F401
    ARTIFACTS_DIR,
    CONFIG_DIR,
    DOCS_DIR,
    EXPERIMENTS_ROOT,
    H4_ROOT,
    PROJECT_ROOT,
    RUNS_DIR,
    SRC_DIR,
    SRC_SUBDIRS,
    TESTS_DIR,
    bootstrap,
    find_config_file,
    find_src_file,
)

bootstrap()
