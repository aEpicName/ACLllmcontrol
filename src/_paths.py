# -*- coding: utf-8 -*-
"""H4 统一路径解析与模块搜索路径挂载（零外部依赖）。

无论从 scripts/（launch_h4.py / run_tests.py）、src/* 子目录还是 tests/ 直接运行脚本，
调用 `bootstrap()` 即可将全部源码与脚本目录注入 `sys.path`，并统一解析 H4_ROOT / CONFIG_DIR /
SCRIPTS_DIR / ARTIFACTS_DIR / RUNS_DIR / EXPERIMENTS_ROOT / PROJECT_ROOT。
"""
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
H4_ROOT = SRC_DIR.parent
CONFIG_DIR = H4_ROOT / "config"
DOCS_DIR = H4_ROOT / "docs"
SCRIPTS_DIR = H4_ROOT / "scripts"
ARTIFACTS_DIR = H4_ROOT / "artifacts"
RUNS_DIR = H4_ROOT / "runs"
TESTS_DIR = H4_ROOT / "tests"

# 上级工作区目录（当位于 项目1/experiments/results/H4 时解析到历史依赖根；独立克隆时同样安全）
_PARENTS = list(H4_ROOT.parents)
EXPERIMENTS_ROOT = _PARENTS[1] if len(_PARENTS) > 1 else H4_ROOT
PROJECT_ROOT = _PARENTS[2] if len(_PARENTS) > 2 else EXPERIMENTS_ROOT

SRC_SUBDIRS = (
    SRC_DIR / "core",
    SRC_DIR / "procedures",
    SRC_DIR / "workflow",
    SRC_DIR / "governance",
    SRC_DIR / "audit",
)


def bootstrap():
    """将 H4 根目录、scripts/ 与 src/* 分层目录幂等地注入 sys.path。"""
    wanted = [str(H4_ROOT), str(SCRIPTS_DIR), str(SRC_DIR)] + [str(d) for d in SRC_SUBDIRS]
    for p in reversed(wanted):
        if p not in sys.path:
            sys.path.insert(0, p)
    return H4_ROOT


def find_src_file(name):
    """按文件名在 src/* 分层目录或根目录中查找源码文件。"""
    fname = Path(name).name
    for d in SRC_SUBDIRS + (SRC_DIR, H4_ROOT):
        cand = d / fname
        if cand.is_file():
            return cand
    return H4_ROOT / fname


def find_config_file(name):
    """按文件名优先在 H4 根目录查找（兼容本地密钥配置），再在 config/ 下查找。"""
    fname = Path(name).name
    for d in (H4_ROOT, CONFIG_DIR):
        cand = d / fname
        if cand.is_file():
            return cand
    return CONFIG_DIR / fname
