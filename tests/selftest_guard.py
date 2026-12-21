# -*- coding: utf-8 -*-
"""过程性硬闸的回归：横向偏差必须在段与段之间拦住，不是等做完再判。

背景：设计书把骨内风险交给三条判据（横向偏差 / 深度容差 / 入口复核），
但改造前 `r_mm` 只出现在日志和终态 `terminal()` 里；穿透类动作又不走
骨外间隙约束（否则永远进不去）。也就是说——**骨内没有过程性判据**。
这份文件把这条缺口钉住。
"""
import sys

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
        print("  ok   %s" % name)
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))
        print("  FAIL %s %s" % (name, extra))


def head(t):
    print("== %s" % t)


class _Log(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(kw, event=event))

    def count(self, event):
        return sum(1 for r in self.rows if r["event"] == event)


class _Clock(object):
    t = 0.0

    def wall(self):
        return self.t


class _Lim(object):
    # 朝向判据的容差与 follow 同源（复审第四轮 §3）
    follow_tol_deg = 5.0
    lateral_tol_mm = 1.0
    depth_tol_mm = 0.5
    feed_brake_margin_mm = 2.0
    feed_seg_mm = 10.0
    withdraw_tol_mm = 2.0


class _Cfg(object):
    limits = _Lim()


class _Pose(object):
    R = "R"          # 只要非 None
    x = [0.0, 0.0, 0.0]


class _Execu(object):
    """针尖与器械轴读数。默认与 `dir_B` 同向（朝向合格），用例可改。"""
    def __init__(self, axis=(0.0, 0.0, 1.0)):
        self._axis = np.asarray(axis, float)

    def tip(self):
        return np.zeros(3)

    def tip_axis(self):
        return self._axis


class _RT(object):
    def __init__(self, st):
        self.cfg = _Cfg()
        self.log = _Log()
        self.pose = _Pose()
        self._st = st
        self.reached_target = False
        self.entry_proof = None
        self.n_submit = 0
        self.case = type("Case", (), {"approach_m": 0.15})()
        self.execu = _Execu()

    def track_state(self):
        return self._st

    # 与真实 Runtime 同一条契约：世界系方向 → 基座系方向（单位阵时恒等）
    def dir_world_to_base(self, d):
        v = np.asarray(d, float).reshape(3)
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n < 1e-9:
            return None, "AXIS_DEGENERATE"
        return v / n, ""

    def _submit_and_run(self, *a, **kw):
        self.n_submit += 1
        return {"completed": True}


import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h4_bus as B
import h4_controller as H4C


def _ctl(st, grant=False):
    rt = _RT(st)
    c = H4C.H4Controller.__new__(H4C.H4Controller)
    c.rt = rt
    c.bus = B.Bus(rt.log, _Clock())
    c.paused = False
    c._hold = lambda now, why: None
    c._ensure_grant = lambda now, phase: grant
    return c


head("进给段：横向偏差超限即拒")

_st_bad = {"s_mm": -50.0, "plan_mm": 77.6, "r_mm": 3.0,
           "entry_B": [0, 0, 0], "dir_B": [0, 0, 1]}
c = _ctl(_st_bad)
c._feed_step(10.0)
ck("G01 偏差超限时不提交任何段", c.rt.n_submit == 0, c.rt.n_submit)
ck("G02 超限留独立事件（带数值与门限）",
   c.rt.log.count("FEED_LATERAL_ABORT") == 1
   and any(r.get("tol_mm") == 1.0 and r.get("r_mm") == 3.0
           for r in c.rt.log.rows if r["event"] == "FEED_LATERAL_ABORT"),
   c.rt.log.rows[-1])
ck("G03 超限会开一张 blocking 告警单",
   [(w["kind"], w["severity"]) for w in c.bus.open_warns()]
   == [("LATERAL_DEVIATION", "blocking")], c.bus.open_warns())

c._feed_step(11.0)
ck("G04 同一次偏差复发只涨计数不换单",
   len(c.bus.open_warns()) == 1 and c.bus.open_warns()[0]["n"] == 2,
   c.bus.open_warns())

c5 = _ctl(_st_bad)
c5._feed_step(10.0)
ck("G05 已结单后再犯算新单", c5.bus.stats()["n_warn"] == 1)

head("进给段：偏差合格时正常往下走")

_st_ok = dict(_st_bad, r_mm=0.2)
c2 = _ctl(_st_ok)
c2._feed_step(10.0)
ck("G06 偏差合格不触发闸门", c2.rt.log.count("FEED_LATERAL_ABORT") == 0)
ck("G07 合格时不警告", c2.bus.open_warns() == [])

head("已到靶优先：不再动，也就不必报警")

_st_done = dict(_st_bad, s_mm=77.5, r_mm=3.0)
c3 = _ctl(_st_done)
c3._feed_step(10.0)
ck("G08a 到达深度但横向超限：**不算达靶**（审查 P0-05）",
   c3.rt.reached_target is False
   and c3.rt.log.count("FEED_TARGET_REACHED") == 0
   and c3.rt.log.count("FEED_OFF_AXIS_AT_TARGET") == 1,
   (c3.rt.reached_target, c3.rt.log.count("FEED_OFF_AXIS_AT_TARGET")))

# 超深：比计划深 10 mm，即使横向合格也不能记成功
_st_over = dict(_st_bad, s_mm=87.611, r_mm=0.2)
c3b = _ctl(_st_over)
c3b._feed_step(10.0)
ck("G08b 超深不算达靶，且留独立事件",
   c3b.rt.reached_target is False
   and c3b.rt.log.count("FEED_TARGET_REACHED") == 0
   and c3b.rt.log.count("FEED_OVER_DEPTH") == 1, c3b.rt.reached_target)

# 双项合格：深度在双边容差内且横向合格，才是真达靶
_st_good = dict(_st_bad, s_mm=77.400, r_mm=0.3)
c3c = _ctl(_st_good)
c3c._feed_step(10.0)
ck("G08c 深度与横偏同时合格才记达靶",
   c3c.rt.reached_target is True
   and c3c.rt.log.count("FEED_TARGET_REACHED") == 1, c3c.rt.reached_target)

head("边界：偏差恰等于门限不算超限")

_st_eq = dict(_st_bad, r_mm=1.0)
c4 = _ctl(_st_eq)
c4._feed_step(10.0)
ck("G09 r == tol 时不算越界（用 > 而不是 >=）",
   c4.rt.log.count("FEED_LATERAL_ABORT") == 0, c4.rt.log.names() if hasattr(c4.rt.log,"names") else "")

head("这条闸门的告警属于本地几何事实，不能被模型的 NONE 顺手销掉")

import h3_main as M

_st_bad2 = dict(_st_bad, r_mm=2.5)
c6 = _ctl(_st_bad2)
c6._feed_step(10.0)
_w = c6.bus.open_warns()
ck("G10 告警来源是 control（不是 executor）",
   len(_w) == 1 and _w[0]["kind"] == "LATERAL_DEVIATION", _w)

# 模型这一轮报 NONE：只该销 executor 的单，不该碰 control 的单
c6._handle_anomaly(11.0, {"anomaly": {"level": "NONE"}})
ck("G11 模型报 NONE 不销本地几何告警", len(c6.bus.open_warns()) == 1,
   c6.bus.open_warns())

# 回到容差内：本地自己销账
c6.rt._st = dict(_st_bad2, r_mm=0.3)
c6._feed_step(12.0)
ck("G12 偏差回到容差内即销账（不等超时）",
   c6.bus.open_warns() == [] and
   any(r["event"] == "R4_WARN_CLOSED" and r.get("reason") == "LATERAL_OK"
       for r in c6.rt.log.rows), c6.rt.log.rows[-3:])

head("快照几何：隧道阶段不能继续发对齐语义的字段")

_tun = dict(_st_ok, s_mm=-40.0, r_mm=0.02, plan_mm=77.6)
c7 = _ctl(_tun)
c7.proc = type("P", (), {"mode": "tunnel_sim"})()
snap = {"dist_mm": 82.0, "ang_deg": 0.1, "aligned": False}
out = c7._snapshot_geometry(dict(snap))
ck("G13 隧道阶段 dist/ang/aligned 被置 null（不是删掉）",
   out["dist_mm"] is None and out["ang_deg"] is None and out["aligned"] is None, out)
ck("G14 隧道阶段给出 tunnel 块与说明",
   out.get("tunnel", {}).get("s_mm") == -40.0
   and out["tunnel"]["remaining_mm"] == 117.6
   and "tunnel.s_mm" in out.get("geometry_note", ""), out.get("tunnel"))

c8 = _ctl(_tun)
c8.proc = type("P", (), {"mode": "align_recheck"})()
out2 = c8._snapshot_geometry(dict(snap))
ck("G15 对齐阶段保持原样（不误伤）",
   out2["dist_mm"] == 82.0 and "tunnel" not in out2, out2)

head("结果")
print("=" * 56)
print("ALL PASS（%d 条断言）" % N["ok"] if not N["bad"]
      else "FAIL %d / PASS %d" % (N["bad"], N["ok"]))
if FAILS:
    for f in FAILS:
        print("  - %s" % f)
    sys.exit(1)
