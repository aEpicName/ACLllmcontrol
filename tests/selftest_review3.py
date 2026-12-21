# -*- coding: utf-8 -*-
"""第三轮外部审查（ACL_H3v1_代码审查.md）里 P0/P1/P2 的回归。

只覆盖本轮修掉的五处；未修项（撤回分段、病例几何同源、坐标契约、病例方向矛盾、
指标字段）不在这里造假通过，见审查答复。
"""
import json
import sys
import tempfile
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


# ─────────── P1-09 规划器：节点名对、动作错 ─────────── #
head("P1-09 规划器必须核对 节点 id → 动作")

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h6_planner as PL
import procedure_acl as PA

_ref = PA.reference_flow(1, "tunnel_sim")


def _plan_text(mutate=None):
    nodes = [dict(n) for n in _ref.nodes]
    if mutate:
        for n in nodes:
            if n["id"] == mutate[0]:
                n["action"] = mutate[1]
    return json.dumps({"entry": _ref.entry, "goal": _ref.goal, "nodes": nodes},
                      ensure_ascii=False)


def _run_plan(text):
    return PL.plan(None, {"task_id": "tunnel_sim", "text": "", "require_recheck": True},
                   None, None, PA.MODE_ACTIONS["tunnel_sim"],
                   required=PA.REQUIRED["tunnel_sim"], ref_plan=_ref,
                   send=lambda body, **kw: ({"_raw_text": text}, {}))


_p, _m, _e = _run_plan(_plan_text())
ck("R01 原样参考图应被接受", _p is not None, _e)

_p2, _m2, _e2 = _run_plan(_plan_text(("verify_entry", "HOLD")))
ck("R02 只把 verify_entry 的动作改成 HOLD，必须整份拒收",
   _p2 is None and "NODE_ACTION_MISMATCH" in str(_e2), _e2)

# ─────────── P2-13 重放：缺调用不能报成功 ─────────── #
head("P2-13 声明了调用、盘上没有，重放不能 ok")

import h5_replay as R

_tmp = Path(tempfile.mkdtemp(prefix="replay_"))
(_tmp / "manifest.json").write_text(
    json.dumps({"calls": ["calls/mreq-orchestrator-001/a01/meta.json",
                          "calls/mreq-orchestrator-002/a01/meta.json"]}),
    encoding="utf-8")
_rc = R.main(["--run", str(_tmp)])
ck("R03 缺全部调用时退出码非 0", _rc != 0, _rc)
ck("R04 声明的尝试数被识别", R._declared_attempts(_tmp) == 2,
   R._declared_attempts(_tmp))

# ─────────── P1-06 授权阶段不匹配要换授权 ─────────── #
head("P1-06 拿 feed 授权去提交撤回")

import h4_controller as R4C


class _Grant(object):
    phase = "FEED"
    grant_id = 7


class _Auth(object):
    def __init__(self):
        self.grant = _Grant()
        self.reg_version = 1
        self.released = []
        self.decisions = []

    def release(self, why, now, **kw):
        self.released.append(why)
        self.grant = None
        return True

    def new_decision(self, intent, now, pose, wall):
        self.decisions.append(intent)
        self.grant = type("G", (), {"phase": intent["phase"], "grant_id": 8})()
        return {"ok": True, "grant": self.grant}


_c = R4C.H4Controller.__new__(R4C.H4Controller)
_c.rt = type("RT", (), {})()
_c.rt.log = _Log()
_c.rt.auth = _Auth()
_c.rt.pose = None
_c.rt.last_capture_wall = 0.0
_c.paused = False
_c.decisions = []
_ok = _c._ensure_grant(10.0, "WITHDRAW")
ck("R05 阶段不匹配时归还旧授权并重新申请",
   _ok is True and _c.rt.auth.released
   and _c.rt.auth.decisions and _c.rt.auth.decisions[0]["phase"] == "WITHDRAW",
   (_ok, _c.rt.auth.released, _c.rt.auth.decisions))

# ─────────── P0-04 凭证必须绑定配准版本 ─────────── #
head("P0-04 换配准后旧入口凭证失效")

import numpy as np


class _Lim(object):
    # 朝向判据的容差与 follow 同源（复审第四轮 §3）
    follow_tol_deg = 5.0
    lateral_tol_mm = 1.0
    depth_tol_mm = 0.5
    feed_brake_margin_mm = 2.0
    feed_seg_mm = 10.0
    withdraw_tol_mm = 2.0


class _RT2(object):
    def __init__(self, ver=2):
        self.log = _Log()
        self.cfg = type("C", (), {"limits": _Lim()})()
        self.pose = type("P", (), {"R": "R"})()
        self.auth = type("A", (), {"reg_version": ver})()
        self.entry_proof = {"request_id": "r1", "consumed": True,
                            "reg_version": 1, "evidence_capture_wall": 1.0,
                            "last_motion_end_wall": 0.5}
        self.reached_target = False
        self.n_submit = 0

    def track_state(self):
        return {"s_mm": -10.0, "r_mm": 0.05, "plan_mm": 77.6,
                "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}

    def dir_world_to_base(self, d):
        v = np.asarray(d, float).reshape(3)
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n < 1e-9:
            return None, "AXIS_DEGENERATE"
        return v / n, ""

    def _submit_and_run(self, *a, **kw):
        self.n_submit += 1
        return {"completed": True}


_c2 = R4C.H4Controller.__new__(R4C.H4Controller)
_c2.rt = _RT2(ver=2)
_c2.rt.execu = type("E", (), {"tip_axis": lambda self=None: np.array([0.0, 0.0, 1.0])})()
_c2.paused = False
_c2.bus = type("B", (), {"warn": lambda *a, **k: None,
                         "resolve_where": lambda *a, **k: 0})()
_c2._hold = lambda now, why: None
_c2._ensure_grant = lambda now, phase: True
_c2._feed_step(10.0)
ck("R06 版本不符的凭证拒绝进给且不提交段",
   _c2.rt.n_submit == 0
   and any(r.get("reason") == "STALE_ENTRY_PROOF" for r in _c2.rt.log.rows),
   _c2.rt.log.rows[-1])

# ─────────── P0-01 归档失败不能吞掉停机 ─────────── #
head("P0-01 帧归档出错时停机仍要落地")


class _Buf(object):
    def save(self, *a, **kw):
        raise OSError("frames dir not creatable")


class _Out(object):
    def __truediv__(self, other):
        return Path(tempfile.gettempdir()) / "nope" / other


_c3 = R4C.H4Controller.__new__(R4C.H4Controller)
_c3.rt = type("RT", (), {})()
_c3.rt.log = _Log()
_c3.rt.out = _Out()
_c3.buffer = _Buf()
_c3.vision_manifests = []
_c3.consult = None
_c3.stops = []


def _stop(now, reason, source):
    _c3.stops.append(reason)
    return True


_c3._request_stop = _stop
_c3._vision_apply("STOP_REQUEST", {"reason": "画面被挡"}, 10.0, picks=[{"x": 1}])
ck("R07 归档抛异常时停机依然被记录",
   len(_c3.stops) == 1 and _c3.rt.log.count("VISION_ARCHIVE_FAILED") == 1,
   (_c3.stops, _c3.rt.log.rows))

# ─────────── P1-07 撤回必须分段 ─────────── #
head("P1-07 撤回逐段走，不再一把梭到接近点")


class _Lim2(object):
    withdraw_seg_mm = 10.0
    withdraw_speed_mm_s = 20.0
    withdraw_tol_mm = 2.0
    feed_seg_mm = 10.0


class _RT3(object):
    # 段长补偿入口：这里给"不补偿"的实现，等价于旧行为
    def compensated_step_mm(self, kind, nominal_mm, remain_mm):
        return min(float(nominal_mm), float(remain_mm)), "OFF"

    def seg_rate(self, kind):
        return 1.0

    def __init__(self, depth_mm):
        self.log = _Log()
        self.pose = type("P", (), {"R": np.eye(3), "x": np.zeros(3)})()
        self.cfg = type("C", (), {"limits": _Lim2()})()
        self.case = type("Case", (), {
            "targets_ct": lambda self=None: {
                "entry": np.array([0.0, 0.0, 0.0]),
                "approach": np.array([0.0, 0.0, -0.150]),
                "dir": np.array([0.0, 0.0, 1.0])}})()
        self._tip = np.array([0.0, 0.0, depth_mm / 1000.0])
        self.sent = []
        self.auth = type("A", (), {"reg_version": 1})()

    def bone_to_base(self, R, x):
        return np.eye(4)

    def world_to_base(self, p):
        return np.asarray(p, float)

    def track_state(self):
        return {"s_mm": float(self._tip[2]) * 1000.0, "r_mm": 0.0,
                "plan_mm": 77.6, "entry_B": np.zeros(3),
                "dir_B": np.array([0.0, 0.0, 1.0])}

    class execu(object):
        pass


def _ctl3(depth_mm):
    rt = _RT3(depth_mm)

    def _d2b(d):
        v = np.asarray(d, float).reshape(3)
        n = float(np.linalg.norm(v))
        if not np.isfinite(n) or n < 1e-9:
            return None, "AXIS_DEGENERATE"
        return v / n, ""

    rt.dir_world_to_base = _d2b
    rt.execu = type("E", (), {"tip": lambda self=None: rt._tip.copy(),
                              "tip_axis": lambda self=None: np.array([0.0, 0.0, 1.0])})()
    c = R4C.H4Controller.__new__(R4C.H4Controller)
    c.rt = rt
    c.paused = False
    c._ensure_grant = lambda now, phase: True
    c._hold = lambda now, why: None
    # 段是由 **Runtime** 提交的（rt._submit_and_run），不是控制器
    rt._submit_and_run = lambda p, d, pose, now, **kw: rt.sent.append(
        (np.asarray(p, float), np.asarray(d, float), kw))
    return c


_c4 = _ctl3(60.0)                     # 深 60 mm，离接近点还远
_c4._withdraw_step(10.0)
ck("R08 撤回只提交一个段，且步长不超过 withdraw_seg_mm",
   len(_c4.rt.sent) == 1
   and abs(np.linalg.norm(_c4.rt.sent[0][0] - _c4.rt._tip) - 0.010) < 1e-6,
   [float(np.linalg.norm(x[0] - _c4.rt._tip)) for x in _c4.rt.sent])
ck("R09 撤回方向仍是 +dir（器械朝前）",
   len(_c4.rt.sent) == 1 and float(_c4.rt.sent[0][1][2]) > 0.99, _c4.rt.sent)
ck("R10 撤回速度显式传出",
   _c4.rt.sent and _c4.rt.sent[0][2].get("speed_mm_s") == 20.0,
   _c4.rt.sent[0][2] if _c4.rt.sent else None)

_c5 = _ctl3(-149.95)                  # 已几乎到位（差 0.05 mm）
_c5._withdraw_step(10.0)
ck("R11 已经到位就不再提交空段", _c5.rt.sent == [], len(_c5.rt.sent))

# ─────────── P1-12 病例方向与终点矛盾 ─────────── #
head("P1-12 方向与终点相反必须报出来")

import h6_case_plan as CP

_cfg = {"frame": "CT", "units": "m",
        "entry": [0.0, 0.0, 0.0], "exit": [0.0, 0.0, 0.0776],
        "dir": [0.0, 0.0, -1.0], "depth_m": 0.0776, "markers": {}}
_plan = CP.build(_cfg, plan_id="t")
ck("R12 反向 dir 与 exit 冲突被登记",
   any(str(x).startswith("DIR_END_CONFLICT") for x in _plan.issues), _plan.issues)

_cfg2 = dict(_cfg, dir=[0.0, 0.0, 1.0])
_plan2 = CP.build(_cfg2, plan_id="t")
ck("R13 方向一致时不误报",
   not any(str(x).startswith("DIR_END_CONFLICT") for x in _plan2.issues),
   _plan2.issues)

# ─────────── P2-14 达靶深度与撤回位置分开 ─────────── #
head("P2-14 达靶深度、撤回位置、计划深度分别报")

import procedure_acl as PA2

_rtm = _RT3(60.0)
_rtm.reached_snapshot = {"s_mm": 77.202, "r_mm": 0.018, "plan_mm": 77.611,
                         "wall": 412.5}
_rtm.entry_proof = {"request_id": "r1", "consumed": True}
_rtm.reached_target = True
_rtm._tip = np.array([0.0, 0.0, -0.148969])
_cm = type("Ctl", (), {"mode": "tunnel_sim", "rt": _rtm})()
_mt = PA2.metrics(_cm)["tunnel"]
ck("R14 达靶深度与最终轴向坐标分开报",
   _mt.get("reached_depth_mm") == 77.202
   and abs(float(_mt.get("withdraw_final_mm")) + 148.969) < 1e-3,
   (_mt.get("reached_depth_mm"), _mt.get("withdraw_final_mm")))

# ─────────── 失帧 ≠ 进给中止 ─────────── #
head("失帧断档不该把进给阶段锁死")


def _auth_feed():
    import h3_auth as A2
    a = A2.Authority(_Log(), max_pose_age_s=9.0, grant_ttl_s=3.0,
                     max_frame_age_s=1.0)
    a.phase = "FEED"
    a.grant = type("G", (), {"grant_id": 3, "expires_wall": 99.0, "phase": "FEED"})()
    return a


_a1 = _auth_feed()
_r = _a1.watchdog(20.0, 10.0)          # 帧龄 10 s，远超 1.0 s 上限；无在途段
ck("R15 失帧撤销后仍停在 FEED（只是不签新授权）",
   _r == "FRAME_STARVED" and _a1.phase == "FEED", (_r, _a1.phase))

_a2 = _auth_feed()
_a2.pending = type("S", (), {"seg_id": 9})()   # 有段在走
_a2.watchdog(20.0, 10.0)
ck("R16 有在途段时失帧仍按中止处理（锁死）", _a2.phase == "LOCKED", _a2.phase)

# ─────────── P0-3 段在跑 ≠ 段间到期 ─────────── #
head("P0-3 段执行中途授权到期，按中止处理并要求复核")


def _auth_running():
    import h3_auth as A3
    a = A3.Authority(_Log(), max_pose_age_s=9.0, grant_ttl_s=3.0)
    a.phase = "FEED"
    a.grant = type("G", (), {"grant_id": 5, "expires_wall": 10.0, "phase": "FEED"})()
    a.pending = type("S", (), {"seg_id": 42})()
    a.pop(10.0)                       # 段开始执行：pending → running
    return a


_a3 = _auth_running()
ck("R17 pop 之后段被记为'正在执行'", _a3.running is not None and _a3.pending is None,
   (_a3.running, _a3.pending))
_r = _a3.watchdog(11.0, None)         # 到期发生在段执行期间
ck("R18 执行中到期按中止处理（锁死 + 阶段不再是 FEED）",
   _r in ("GRANT_EXPIRED", "FRAME_STARVED") and _a3.phase == "LOCKED", (_r, _a3.phase))

_a4 = _auth_running()
_a4.finish_segment(None, 10.5)        # 执行器归还
_r2 = _a4.watchdog(11.0, None)
ck("R19 归还在跑标记后，到期回到'自然到期'（不锁死）",
   _r2 == "GRANT_EXPIRED" and _a4.phase == "FEED", (_r2, _a4.phase))

# ─────────── P1-5 基座坐标必须取逆 ─────────── #
head("P1-5 基座变换：从基座回世界要取逆")

import numpy as _np
import h3_run as R3

_T = _np.eye(4)
_T[:3, 3] = [0.1, 0.0, 0.0]
_rt5 = R3.Runtime.__new__(R3.Runtime)
_rt5.scene = type("S", (), {"base_in_S": _T})()
_pB = _np.array([0.300, 0.0, 0.0])
_pW = _rt5.base_to_world(_pB)
ck("R20 CT 目标 0.300 m、基座平移 +0.1 m ⇒ 世界坐标 0.200 m（旧实现给出 0.400）",
   abs(float(_pW[0]) - 0.200) < 1e-9, _pW)
_back = _rt5.world_to_base(_rt5.base_to_world(_pB + 0.05, _np.array([0.0, 0.0, 1.0]))[0])
ck("R21 坐标往返无损", _np.allclose(_back, _pB + 0.05, atol=1e-9), _back)

# ─────────── P1-9 无清单时的回放结论 ─────────── #
head("P1-9 既没清单也没调用，不能报通过")

_tmp2 = Path(tempfile.mkdtemp(prefix="replay2_"))
(_tmp2 / "events.jsonl").write_text('{"event":"RUN_END"}' + chr(10), encoding="utf-8")
_rc2 = R.main(["--run", str(_tmp2)])
ck("R22 无清单且无调用 → 非 0 退出", _rc2 != 0, _rc2)

# ─────────── P1-6 评分几何必须来自病例 ─────────── #
head("P1-6 评分几何取当前病例，不回落场景参考")


class _CaseA(object):
    approach_m = 0.15

    def targets_ct(self):
        return {"entry": np.array([0.010, 0.0, 0.0]),
                "approach": np.array([0.010, 0.0, -0.150]),
                "dir": np.array([0.0, 0.0, 1.0])}


class _RT6(object):
    plan = {"p_appr_B": np.zeros(3), "p_entry_B": np.zeros(3),
            "d_B": np.array([0.0, 0.0, 1.0])}
    case = _CaseA()
    scene = type("S", (), {"R_true": np.eye(3), "t_true": np.zeros(3)})()


_pa, _pe, _d, _src, _multi = R3._scoring_geometry(_RT6())
ck("R23 单目标病例：来源是 case，入口用病例的 10 mm 平移",
   _src == "case" and abs(float(_pe[0]) - 0.010) < 1e-9 and _multi is False,
   (_src, _pe.tolist()))


class _CaseB(_CaseA):
    def n_targets(self):
        return 3


_RT6.case = _CaseB()
_pa2, _pe2, _d2, _src2, _multi2 = R3._scoring_geometry(_RT6())
ck("R24 多目标病例：同样来源 case，并标出多目标",
   _src2 == "case" and _multi2 is True, (_src2, _multi2))

head("结果")
print("=" * 56)
print("ALL PASS（%d 条断言）" % N["ok"] if not N["bad"]
      else "FAIL %d / PASS %d" % (N["bad"], N["ok"]))
if FAILS:
    for f in FAILS:
        print("  - %s" % f)
    sys.exit(1)
