# -*- coding: utf-8 -*-
"""离线渲染：把一次运行记录的状态还原成视频。

为什么不边跑边录：渲染一帧 960×720 要几百毫秒，会把墙钟配速的循环拖垮，
规则替身的请求因此超时（实测 23 帧、运行直接停在 ALIGN）。
所以运行只写 `states.jsonl`（每 50 ms 一行，纯文本，几乎不占时间），
渲染放到跑完之后，两者互不影响。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def load_states(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="运行目录（含 states.jsonl）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=20.0)
    ap.add_argument("--cam", default="fixed_b")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args(argv)

    run = Path(a.run)
    states_p = run / "states.jsonl"
    if not states_p.is_file():
        print(json.dumps({"ok": False, "error": "没有 states.jsonl"}, ensure_ascii=False))
        return 2
    cfg_p = run / "config.json"
    cfg = json.loads(cfg_p.read_text(encoding="utf-8")) if cfg_p.is_file() else {}

    import h3_core as C
    import mujoco
    import cv2

    scene = C.Scene(pose=cfg.get("pose", "poseA_Q0"), tag="render",
                    cams=tuple((cfg.get("gate") or {}).get("cams")
                               or ("fixed_a", "fixed_b", "fixed_c")),
                    width=int((cfg.get("gate") or {}).get("width", 1280)),
                    height=int((cfg.get("gate") or {}).get("height", 960)))
    rows = load_states(states_p)
    if not rows:
        print(json.dumps({"ok": False, "error": "states.jsonl 为空"}, ensure_ascii=False))
        return 2

    out = Path(a.out or (run / "video.mp4"))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"),
                             float(a.fps), (a.width, a.height))
    r = mujoco.Renderer(scene.model, height=a.height, width=a.width)
    kb = scene.knee_bid
    for i, st in enumerate(rows):
        try:
            scene.data.qpos[:] = np.asarray(st["qpos"], float)[:scene.model.nq]
            scene.model.body_pos[kb] = np.asarray(st["knee_pos"], float)
            scene.model.body_quat[kb] = np.asarray(st["knee_quat"], float)
            mujoco.mj_forward(scene.model, scene.data)
            r.update_scene(scene.data, camera=a.cam)
            img = r.render()
            writer.write(np.ascontiguousarray(img[:, :, ::-1]))
        except Exception as exc:
            print(json.dumps({"ok": False, "frame": i,
                              "error": "%s: %s" % (type(exc).__name__, exc)},
                             ensure_ascii=False))
            break
    writer.release()
    r.close()
    print(json.dumps({"ok": True, "out": str(out), "frames": len(rows),
                      "fps": a.fps, "cam": a.cam,
                      "size": [a.width, a.height],
                      "duration_s": round(len(rows) / max(a.fps, 1e-6), 2)},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
