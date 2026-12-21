# -*- coding: utf-8 -*-
"""H4 一键离线全量自检与静态检查入口（零外网 API 调用）。

用法：
    python scripts/run_tests.py
    python scripts/run_tests.py --only selftest_h4_innovations.py
    python scripts/run_tests.py --compile-only
"""
import argparse
import ast
import os
import py_compile
import subprocess
import sys
from pathlib import Path

H4_ROOT = Path(__file__).resolve().parent.parent
if str(H4_ROOT) not in sys.path:
    sys.path.insert(0, str(H4_ROOT))

from src._paths import SCRIPTS_DIR, SRC_SUBDIRS, TESTS_DIR, bootstrap  # noqa: E402

bootstrap()

TEST_ORDER = (
    "selftest_h4_innovations.py",
    "selftest_review5.py",
    "selftest_h3.py",
    "selftest_h5.py",
    "selftest_h6.py",
    "selftest_exec.py",
    "selftest_guard.py",
    "selftest_pause.py",
    "selftest_procedure.py",
    "selftest_r5_regression.py",
    "selftest_review.py",
    "selftest_review3.py",
    "selftest_review4.py",
    "selftest_survey.py",
    "selftest_warn.py",
)


def run_static_checks(include_tests=False):
    py_files = [H4_ROOT / "src" / "_paths.py"]
    if SCRIPTS_DIR.is_dir():
        py_files.extend(sorted(SCRIPTS_DIR.glob("*.py")))
    for d in SRC_SUBDIRS:
        if d.is_dir():
            py_files.extend(sorted(d.glob("*.py")))
    if include_tests and TESTS_DIR.is_dir():
        py_files.extend(sorted(TESTS_DIR.glob("*.py")))
    errs = []
    for p in py_files:
        if not p.is_file():
            continue
        try:
            py_compile.compile(str(p), doraise=True)
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except Exception as exc:
            errs.append((str(p.relative_to(H4_ROOT)), str(exc)))
    return len(py_files), errs


def main(argv=None):
    ap = argparse.ArgumentParser(description="H4 一键静态编译与离线自测套件运行器")
    ap.add_argument("--only", default=None, help="仅运行指定的单个测试脚本名")
    ap.add_argument("--compile-only", action="store_true",
                    help="仅执行全量源码与测试文件的静态编译与 AST 语法检查（适用于无 MuJoCo 场景的 CI）")
    args = ap.parse_args(argv)

    env = dict(os.environ)
    env["DSH_R5_ALLOW_API"] = "0"

    n_py, s_errs = run_static_checks(include_tests=args.compile_only)
    print("[STATIC] %d .py files checked, errors=%d" % (n_py, len(s_errs)))
    for fn, e in s_errs:
        print("  STATIC ERR:", fn, e)
    if args.compile_only:
        if s_errs:
            return 1
        print("STATIC CHECKS PASSED!")
        return 0

    targets = [args.only] if args.only else list(TEST_ORDER)
    fails = []
    for t in targets:
        tp = TESTS_DIR / t
        if not tp.is_file():
            print("  [MISS    ] %-28s" % t)
            continue
        r = subprocess.run([sys.executable, str(tp)], cwd=str(H4_ROOT), env=env,
                           capture_output=True, text=True, timeout=180)
        last = (r.stdout.strip().splitlines() or [""])[-1]
        tag = "PASS" if r.returncode == 0 else ("SKIP" if r.returncode == 3 else "FAIL(%d)" % r.returncode)
        print("  [%-8s] %-28s | %s" % (tag, t, last[:96]))
        if r.returncode not in (0, 3):
            fails.append((t, r.returncode, r.stdout[-800:], r.stderr[-800:]))

    if s_errs or fails:
        for t, rc, so, se in fails:
            print("\n=== FAIL %s (rc=%d) ===\nSTDOUT:\n%s\nSTDERR:\n%s" % (t, rc, so, se))
        return 1
    print("\nALL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
