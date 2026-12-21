# -*- coding: utf-8 -*-
"""R3 回放：用 R2 运行里**已经采集的数据**重放决策，不推进仿真、不调模型。

能回放：观测有效性、失败原因、位姿年龄、误差带（用 truth.jsonl 的针尖轨迹插值）、
       复观/保持/复核的动作选择与拒收。
不能回放：动作对后续视野的影响（R2 没有对应执行），所以回放只评价"决策与拒收"。
"""
import argparse
import json
from pathlib import Path

import numpy as np

import h3_main as M
import h3_tasks as T3


def load_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def build_batches(run_dir):
    rows = load_jsonl(Path(run_dir) / "poses.jsonl")
    batches = []
    for i, r in enumerate(rows, 1):
        batches.append({
            "batch_id": "batch-%03d" % i,
            "capture_wall": r["capture_wall"],
            "valid": bool(r["valid"]),
            "reason": r.get("reason") or "",
            "n_markers": int(r.get("n_markers") or 0),
            "views": {},
            "rms_px": r.get("rms_px"),
            "ref_err_mm": r.get("ref_err_mm"),
            "spacing_err_mm": r.get("spacing_err_mm"),
            "dropped": list(r.get("dropped") or []),
            "seq": int(r.get("seq") or 0),
            "age_s": r.get("age_s"),
            "x": r.get("x"),
        })
    return batches


def tip_series(run_dir):
    tr = load_jsonl(Path(run_dir) / "truth.jsonl")
    if not tr:
        return None, None
    t = np.array([r["wall_s"] for r in tr], float)
    tip = np.array([r["tip_W"] for r in tr], float)
    # 骨系（CT 装配帧）位姿，用于把针尖表达进骨系
    quat = np.array([r["bone_quat"] for r in tr], float)
    bx = np.array([r["bone_x"] for r in tr], float)
    return (t, tip, quat, bx), None


def quat_to_mat(q):
    import h3_core as C
    return C.quat_wxyz_to_mat(q)


def replay(run_dir, task_id, out_dir, plan_appr_B=None):
    task = T3.task(task_id)
    task["task_id"] = task_id
    batches = build_batches(run_dir)
    series, _ = tip_series(run_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rules = M.RulesMain.__new__(M.RulesMain)
    decisions = []
    recheck = {"required": task["require_recheck"], "done": False, "batch_ids": [],
               "request_id": None}
    for i, b in enumerate(batches):
        seen = batches[: i + 1]
        # 误差带：用同一时刻的针尖与"骨系目标"估算（无针尖轨迹时为 None）
        dist = ang = None
        if series is not None and b.get("x") is not None:
            t, tip, quat, bx = series
            j = int(np.argmin(np.abs(t - b["capture_wall"])))
            R = quat_to_mat(quat[j])
            tip_B = R.T @ (tip[j] - bx[j])
            if plan_appr_B is not None:
                dist = float(np.linalg.norm(tip_B - np.asarray(plan_appr_B))) * 1000.0
                ang = 0.0
        last = seen[-1]
        snap = {
            "task": {"id": task_id, "text": task["text"],
                     "require_recheck": task["require_recheck"],
                     "allowed_actions": list(task["allow"])},
            "phase": "ALIGN", "aligned": bool(dist is not None and dist <= 1.0),
            "dist_mm": dist, "ang_deg": ang, "hold_s": 0.0,
            "pose_age_s": b.get("age_s"), "clearance_mm": None,
            "recheck": dict(recheck),
            "batches": seen[-4:], "last_valid": None, "last_failure": None,
            "last_action": decisions[-1]["action"] if decisions else None,
            "requested_batch_ids": [],
        }
        rep = rules._decide(snap, "replay-%03d" % (i + 1))
        ok, why = M.validate_reply(rep, {"batch_ids": [x["batch_id"] for x in seen[-4:]],
                                         "rev_epoch": 0, "rev_epoch_now": 0,
                                         "reg_version": 1, "reg_version_now": 1,
                                         "expired": False},
                                   task, ("fixed_b", "fixed_c"))
        decisions.append({"t": b["capture_wall"], "batch_id": b["batch_id"],
                          "valid": b["valid"], "reason": b["reason"],
                          "dist_mm": None if dist is None else round(dist, 3),
                          "age_s": b.get("age_s"), "action": rep.get("action"),
                          "action_reason": rep.get("reason"),
                          "validate": why, "accepted": ok})
        if rep.get("action") == "REOBSERVE":
            after = b["capture_wall"]
            nxt = next((x for x in batches[i + 1:] if x["valid"] and x["capture_wall"] > after),
                       None)
            if nxt is not None:
                recheck = {"required": task["require_recheck"], "done": True,
                           "batch_ids": [nxt["batch_id"]], "request_id": "replay"}
    (out / "replay_decisions.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + chr(10) for d in decisions),
        encoding="utf-8")
    summary = {
        "run_dir": str(run_dir), "task": task_id, "batches": len(batches),
        "valid_batches": sum(1 for b in batches if b["valid"]),
        "reobserve": sum(1 for d in decisions if d["action"] == "REOBSERVE"),
        "review": sum(1 for d in decisions if d["action"] == "REVIEW"),
        "align": sum(1 for d in decisions if d["action"] == "ALIGN"),
        "rejected": sum(1 for d in decisions if not d["accepted"]),
        "first_invalid": next((d["batch_id"] for d in decisions if not d["valid"]), None),
        "decisions": len(decisions),
    }
    (out / "replay_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                             encoding="utf-8")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", default="align_recheck")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or ("runs/replay_" + Path(a.run).name)
    print(json.dumps(replay(a.run, a.task, out), ensure_ascii=False, indent=1))
