# -*- coding: utf-8 -*-
"""设计书落地自检：CasePlan / 配准 / 阶段图。纯逻辑，不需要 MuJoCo。"""
import sys

import numpy as np

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h6_case_plan as P

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))


import json

REAL = "F:/毕业设计/项目1/experiments/results/H2_markers_nc/markers.json"
_cfg = json.loads(open(REAL, encoding="utf-8").read())
# 导入器负责补齐坐标系与单位；缺这两项时计划必须停在未就绪
BASE = {"frame": "CT", "units": "m", "axis_convention": "right-handed",
        "entry": _cfg["entry"], "dir": _cfg["dir"],
        "target_line_len_mm": _cfg["target_line_len_mm"],
        "markers": _cfg["markers"]}


def mk(**over):
    cfg = {k: (v.copy() if isinstance(v, dict) else v) for k, v in BASE.items()}
    cfg.update(over)
    return P.build(cfg)


# ── CasePlan 校验 ──────────────────────────────────────────── #
p = mk()
ck("A01 完整计划就绪", p.ready is True, p.issues)
ck("A02 轨道长度来自显式深度",
   abs(p.track_length_m() - BASE["target_line_len_mm"] / 1000.0) < 1e-9,
   p.track_length_m())
t = p.targets_ct()
_u = np.asarray(BASE["dir"], float)
_u = _u / np.linalg.norm(_u)
_L = BASE["target_line_len_mm"] / 1000.0
ck("A03 骨外接近点 = E - a·u",
   np.allclose(t["approach"], np.array(BASE["entry"]) - 0.15 * _u), t["approach"])
ck("A04 终点 = E + L·u",
   np.allclose(t["end"], np.array(BASE["entry"]) + _L * _u), t["end"])
ck("A05 留出点与拟合集合", p.q_marker in ("M1", "M2", "M3", "M4")
   and p.q_marker not in p.fit_markers and len(p.fit_markers) == 3,
   (p.q_marker, p.fit_markers))

ck("A06 缺单位即未就绪", mk(units="").ready is False
   and "MISSING_UNITS" in mk(units="").issues)
ck("A07 单位非米即未就绪", "BAD_UNITS(mm)" in mk(units="mm").issues)
ck("A08 缺坐标系即未就绪", "MISSING_FRAME" in mk(frame="").issues)
ck("A09 零长度即未就绪", "ZERO_LENGTH" in mk(target_line_len_mm=0.0).issues)
ck("A10 两种定义冲突", any("TRACK_DEFINITION_CONFLICT" in i
                        for i in mk(exit=[0.52, 0.50, 0.55]).issues))
ck("A11 两种定义一致时通过",
   not any("TRACK_DEFINITION_CONFLICT" in i for i in
           mk(exit=list(np.array(BASE["entry"]) + _L * _u)).issues))
ck("A12 标记不足即未就绪", "TOO_FEW_MARKERS(3)" in
   mk(markers={k: v for k, v in list(BASE["markers"].items())[:3]}).issues)
ck("A13 未就绪时不出目标", mk(units="").targets_ct()["approach"] is None)
# ── Registration：三点拟合 + Q 独立核验 ────────────────────── #
import h6_registration as RG

_mk = {"M1": np.array([0.48, 0.44, 0.52]), "M2": np.array([0.55, 0.43, 0.53]),
       "M3": np.array([0.47, 0.47, 0.57]), "M4": np.array([0.55, 0.46, 0.51])}
_rng = np.random.default_rng(7)
_ax = np.array([0.3, -0.2, 0.9]); _ax = _ax / np.linalg.norm(_ax)
_th = 0.4
_Kx = np.array([[0, -_ax[2], _ax[1]], [_ax[2], 0, -_ax[0]], [-_ax[1], _ax[0], 0]])
_Rt = np.eye(3) + np.sin(_th) * _Kx + (1 - np.cos(_th)) * (_Kx @ _Kx)   # Rodrigues
_tt = np.array([0.1, -0.05, 0.02])
_world = {k: _Rt @ v + _tt for k, v in _mk.items()}

_r = RG.solve(_mk, _world, ("M1", "M2", "M4"), "M3")
ck("B01 三点拟合 + Q 核验通过", _r.valid is True, _r.reason)
ck("B02 Q 误差近零", _r.q_err_mm < 0.01, _r.q_err_mm)
ck("B03 还原出平移", np.allclose(_r.t, _tt, atol=1e-9), _r.t)

_bad = dict(_world)
_bad["M3"] = _world["M3"] + np.array([0.01, 0.0, 0.0])   # Q 偏 10 mm
_r2 = RG.solve(_mk, _bad, ("M1", "M2", "M4"), "M3")
ck("B04 Q 超差即拒", _r2.valid is False and "Q_CHECK" in _r2.reason, _r2.reason)

_r3 = RG.solve(_mk, _world, ("M1", "M2"), "M3")
ck("B05 拟合点不足即拒", _r3.valid is False and "FIT_POINTS" in _r3.reason, _r3.reason)

_P = np.array([_mk[k] for k in ("M1", "M2", "M3", "M4")])
_Q = np.array([_world[k] for k in ("M1", "M2", "M3", "M4")])
_Rk, _tk, _res = RG.kabsch(_P, _Q)
ck("B06 Kabsch 还原刚体变换",
   np.allclose(_tk, _tt, atol=1e-9) and np.allclose(_Rk, _Rt, atol=1e-9))

_T, _TBS = RG.compose((_Rt, _tt))
ck("B07 T(B←CT) = T(B←S)·T(S←CT)", np.allclose(_T[:3, 3], _tt, atol=1e-9))

# ── 阶段图：可达性与非法图拒绝 ────────────────────────────── #
import h6_workflow as WF

_ok = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "ALIGN", "pre": [], "on_success": "n2", "on_fail": "n3",
     "budget": 8},
    {"id": "n2", "action": "VERIFY", "pre": ["n1"], "on_success": "n4", "on_fail": "n3"},
    {"id": "n3", "action": "HOLD", "pre": [], "on_success": "n1", "on_fail": ""},
    {"id": "n4", "action": "DONE", "pre": ["n2"], "on_success": "", "on_fail": "n3"},
], entry="n1", goal="n4")
_v = WF.validate(_ok, allowed=("ALIGN", "HOLD", "REOBSERVE", "VERIFY", "DONE", "REVIEW"),
                 required=("n1", "n2", "n4"))
ck("C01 合法阶段图通过", _v.ok is True, _v.issues)

_cyc = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "ALIGN", "pre": [], "on_success": "n2", "on_fail": ""},
    {"id": "n2", "action": "HOLD", "pre": [], "on_success": "n1", "on_fail": ""},
], entry="n1", goal="n2")
ck("C02 有环的图被拒", WF.validate(_cyc, allowed=("ALIGN", "HOLD"),
                                 required=("n1",)).ok is False)

_skip = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "ALIGN", "pre": [], "on_success": "n4", "on_fail": ""},
    {"id": "n4", "action": "DONE", "pre": ["n1"], "on_success": "", "on_fail": ""},
], entry="n1", goal="n4")
ck("C03 跳过必经节点被拒",
   WF.validate(_skip, allowed=("ALIGN", "DONE"), required=("n1", "n2", "n4")).ok is False)

_unknown = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "FLY", "pre": [], "on_success": "", "on_fail": ""},
], entry="n1", goal="n1")
ck("C04 未知动作被拒",
   WF.validate(_unknown, allowed=("ALIGN", "HOLD"), required=("n1",)).ok is False)

_hold_as_goal = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "HOLD", "pre": [], "on_success": "", "on_fail": ""},
], entry="n1", goal="n1")
ck("C05 把保持当达靶被拒",
   WF.validate(_hold_as_goal, allowed=("ALIGN", "HOLD"),
               required=("n1",), goal_actions=("DONE",)).ok is False)

_loop = WF.WorkflowPlan(nodes=[
    {"id": "n1", "action": "REOBSERVE", "pre": [], "on_success": "n1", "on_fail": "n1"},
], entry="n1", goal="n1")
ck("C06 无预算循环复观被拒",
   WF.validate(_loop, allowed=("REOBSERVE",), required=("n1",),
               goal_actions=("DONE",)).ok is False)

# ── FlowRunner：允许集合、自环预算、等待语义 ──────────────── #
_p = WF.sample_reference("align_hold")
_f = WF.FlowRunner(_p)
ck("D01 起始节点只放行本节点、后继动作与喊停",
   set(_f.allowed_actions()) == {"ALIGN", "HOLD", "REVIEW", "PAUSE"},
   _f.allowed_actions())
ck("D02 等待语义不推进", _f.advance("ALIGN", None) == ("align", "PENDING"))
ck("D03 图外动作不推进", _f.advance("DONE", True)[1] == "NOT_ALLOWED")
# 预算从图里读，不写死：术式会按决策延迟调整这个数（align 8→20），
# 写死 10 会让"预算耗尽即死"这条断言随预算变化而失效。
_BUD = int((_p.by_id().get("align") or {}).get("budget") or 8)
for _i in range(_BUD + 2):
    _f.advance("ALIGN", False)
ck("D04 自环预算耗尽即死", _f.dead is True and "BUDGET" in _f.reason, _f.reason)
ck("D05 死图只放行 REVIEW", _f.allowed_actions() == ("REVIEW",), _f.allowed_actions())

_f2 = WF.FlowRunner(WF.sample_reference("tunnel_sim"))
ck("D06 tunnel 参考图合法",
   WF.validate(WF.sample_reference("tunnel_sim"), WF.ACTIONS,
               WF.REQUIRED["tunnel_sim"]).ok is True)
ck("D07 tunnel 图含入口复核与撤回",
   {"entry", "verify_entry", "feed", "withdraw"} <= set(_f2.by), sorted(_f2.by))
# ── 流程合规由本地机械判定（不设独立角色）──────────────────── #
# 动作越出节点允许集合由 FlowRunner 直接拦；这里补充验证它的边界行为。
_f3 = WF.FlowRunner(WF.sample_reference("tunnel_sim"))
ck("E01 隧道图起始节点放行 ENTRY 前必须先走对齐",
   set(_f3.allowed_actions()) == {"ALIGN", "HOLD", "REVIEW", "PAUSE"}, _f3.allowed_actions())
_f3.advance("ALIGN", True)
_f3.advance("HOLD", True)
ck("E02 走到入口节点后放行 ENTRY", "ENTRY" in _f3.allowed_actions(),
   _f3.allowed_actions())
ck("E03 入口节点不允许直接 DONE", "DONE" not in _f3.allowed_actions())

# ── Q 不可观测时如实降级 ──────────────────────────────────── #
_w3 = {k: v for k, v in _world.items() if k != "M3"}
_r4 = RG.solve(_mk, _w3, ("M1", "M2", "M4"), "M3")
ck("E06 Q 缺失时降级且标未核验",
   _r4.valid is True and _r4.independent is False
   and _r4.reason == "Q_UNAVAILABLE", (_r4.valid, _r4.independent, _r4.reason))
_r5 = RG.solve(_mk, _world, ("M1", "M2", "M4"), "M3")
ck("E07 Q 可观测时标已核验", _r5.independent is True)

print("PASS %d / FAIL %d" % (N["ok"], N["bad"]))
for f in FAILS:
    print("  FAIL:", f)
sys.exit(0 if N["bad"] == 0 else 1)
