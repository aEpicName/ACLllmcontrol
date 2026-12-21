# -*- coding: utf-8 -*-
"""把现有 R5 运行目录登记为"只读产物"：记下 manifest 的 sha 与文件数。

不改动任何运行目录内容，只写一份 runs/_frozen.json。之后
`h5_audit verify --against-frozen` 用它检查归档有没有被后续写入改动过。
"""
import hashlib
import json
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import H4_ROOT as ROOT, RUNS_DIR as RUNS  # noqa: E402
OUT = RUNS / "_frozen.json"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    rows = {}
    for d in sorted(RUNS.glob("r5_*")):
        man = d / "manifest.json"
        if not man.is_file():
            continue
        m = json.loads(man.read_text(encoding="utf-8"))
        rows[d.name] = {"manifest_sha256": sha(man.read_bytes()),
                        "n_files": m.get("n_files"),
                        "n_attempts": m.get("n_attempts"),
                        "schema": m.get("schema")}
    body = {"note": "R5 归档冻结口径；运行目录不得复用同名 run_id",
            "runs": rows, "n_runs": len(rows)}
    OUT.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"ok": True, "n_runs": len(rows), "out": str(OUT)},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
