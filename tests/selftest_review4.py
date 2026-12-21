# -*- coding: utf-8 -*-
"""复审（ACL_H3v1_v3_复审报告）七条的回归。

与前三份 review 自测的分工：
  * `selftest_review`  —— 第二轮 14 条（分层、坐标、死锁）
  * `selftest_review3` —— 第三轮 11 条（授权边界、评分几何、重放）
  * 这里 —— 第四轮 5 + 2 条，重点在**段中到期**与**没做实的前置判断**。

原则同前：能构造状态机的就真跑状态机，不写"源码里有这个字符串"充数；
只有"接线顺序"这类纯结构事实才用源码断言，并在标签里写明是结构断言。
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h3_core            # noqa: F401  （先把 H1_V3 接进 sys.path）
import h3_auth as A
import h3_run as R
import h4_controller as R4C
import h6_workflow as WF
import h6_planner as PL
import h5_replay as H5R
import h5_audit as H5A

N = {"ok": 0, "bad": 0}
FAILS = []


def head(t):
    print("")
    print("== %s" % t)


def ck(label, cond, detail=None):
    if cond:
        N["ok"] += 1
        print("  ok   %s" % label)
    else:
        N["bad"] += 1
        FAILS.append(label)
        print("  FAIL %s   %s" % (label, "" if detail is None else detail))


class _Log(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(kw, event=event))

    def count(self, event):
        return sum(1 for r in self.rows if r["event"] == event)

    def pick(self, event):
        return [r for r in self.rows if r["event"] == event]


class _Pose(object):
    """带版本戳的位姿：授权层要核对它自己的配准/标定版本（§4）。"""
    valid = True
    age_s = 0.05
    seq = 1
    reg_version = 1
    calib_rev = None

    def __init__(self, capture_wall=0.0, reg_version=None, calib_rev=None,
                 valid=True):
        self.capture_wall = float(capture_wall)
        self.capture_wall = max(0.0, self.capture_wall)
        self.valid = valid
        if reg_version is not None:
            self.reg_version = int(reg_version)
        if calib_rev is not None:
            self.calib_rev = int(calib_rev)


def _seg_maker(kind):
    def _mk(sid, g, p, now):
        return A.Segment(seg_id=sid, grant_id=g.grant_id, rev_epoch=g.rev_epoch,
                         q_from=[0.0] * 6, q_to=[0.0] * 6,
                         target_W=[0.0, 0.0, 0.0], dir_W=[0.0, 0.0, 1.0],
                         pose_seq=getattr(p, "seq", 1),
                         pose_age_s=getattr(p, "age_s", 0.0) or 0.0,
                         created_wall=float(now), kind=kind)
    return _mk


# ───────────── §1 段中到期：下一段不许接着跑 ───────────── #
def t_partial_expiry():
    head("§1 进给段跑到一半到期，下一段不许再获批")

    # 完整走一遍「提交 → 执行中被判停 → 交回归还 → 看门狗 → 下一次决策」
    au = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=0.05)
    p0 = _Pose(capture_wall=0.0)
    r = au.new_decision({"intent_id": "i1", "phase": "FEED"}, 0.0, p0, 0.0)
    ck("R01 首段拿到授权", r["ok"], r.get("reason"))
    _sub = au.submit(_seg_maker("feed"), p0, 0.005)
    ck("R02a 首段提交成功", _sub["ok"], _sub.get("reason"))
    seg = au.pop(0.01)
    ck("R02 pop 之后 running 不为空（授权层知道有段在跑）",
       au.running is not None and au.running is seg)
    # 每子步 0.02 s，第 3 步已越过 0.05 s 的期限
    step_reason = None
    for k in range(3):
        _now = 0.02 * (k + 1)
        ok, why = au.segment_ok(seg, p0, _now, age_ref=0.0)
        if not ok:
            step_reason = why
            break
    ck("R03 段中被判停，原因是授权到期", step_reason == "GRANT_EXPIRED", step_reason)
    # 执行器收尾：把结局一起交回来（旧实现只清 running）
    au.finish_segment(seg, 0.06, completed=False, reason=step_reason, n_steps=3)
    ck("R04 部分执行被记下来", len(au.partial_aborts) == 1
       and au.partial_aborts[0]["n_steps"] == 3, au.partial_aborts)
    ck("R05 跑了一半的进给 ⇒ 阶段转为 LOCKED（不是留在 FEED）",
       au.phase == "LOCKED", au.phase)
    ck("R06 留痕写的是 PARTIAL，不是自然到期",
       au.log.count("SEGMENT_PARTIAL") == 1, au.log.rows[-1:])
    wd = au.watchdog(0.07, 0.0)
    ck("R07 看门狗不再把它当段间空闲（不会写成 GRANT_LAPSED）",
       au.log.count("GRANT_LAPSED") == 0, (wd, au.log.pick("GRANT_LAPSED")))
    nxt = au.new_decision({"intent_id": "i2", "phase": "FEED"}, 0.08,
                          _Pose(capture_wall=0.07), 0.07)
    ck("R08 下一段决策被拒", not nxt["ok"], nxt.get("reason"))
    _n0 = au.n_submit_ok
    sub = au.submit(_seg_maker("feed"), _Pose(capture_wall=0.07), 0.08)
    ck("R09 同一入口凭证也提交不出第二段",
       (not sub["ok"]) and au.n_submit_ok == _n0,
       (sub.get("reason"), _n0, au.n_submit_ok))

    # 对照：正常走完的段，段间空闲到期仍可续签（不能一律锁死）
    au2 = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=0.05)
    au2.new_decision({"intent_id": "j1", "phase": "FEED"}, 0.0, p0, 0.0)
    au2.submit(_seg_maker("feed"), p0, 0.005)
    s2 = au2.pop(0.01)
    au2.finish_segment(s2, 0.04, completed=True, reason="", n_steps=2)
    ck("R10 走完的段不算部分执行", len(au2.partial_aborts) == 0
       and au2.phase == "FEED", (au2.partial_aborts, au2.phase))
    au2.watchdog(0.06, 0.0)
    ck("R11 段间空闲到期按 lapse 处理（阶段不变、不记撤销）",
       au2.phase == "FEED" and au2.log.count("GRANT_LAPSED") == 1,
       (au2.phase, au2.log.count("GRANT_LAPSED")))

    # 一步没走就被拒：等价于没动
    au3 = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=0.05)
    au3.new_decision({"intent_id": "k1", "phase": "FEED"}, 0.0, p0, 0.0)
    au3.submit(_seg_maker("feed"), p0, 0.005)
    s3 = au3.pop(0.01)
    au3.finish_segment(s3, 0.02, completed=False, reason="POSE_TOO_OLD", n_steps=0)
    ck("R12 一步没走的不算部分执行", len(au3.partial_aborts) == 0
       and au3.phase == "FEED", (au3.partial_aborts, au3.phase))

    # 撤回被停在中途：不锁死（继续沿同一轴线退出比原地停更安全）
    au4 = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=5.0)
    au4.phase = "WITHDRAW"
    au4.new_decision({"intent_id": "w1", "phase": "WITHDRAW"}, 0.0, p0, 0.0)
    au4.submit(_seg_maker("withdraw"), p0, 0.005)
    s4 = au4.pop(0.01)
    au4.finish_segment(s4, 0.02, completed=False, reason="JOINT_LIMIT", n_steps=2)
    ck("R13 撤回中途被停只留痕、不锁死", len(au4.partial_aborts) == 1
       and au4.phase == "WITHDRAW", (au4.partial_aborts, au4.phase))

    # 暂停：在跑的段也要算"被中止"，否则 resume 会把进给放回去
    au5 = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=5.0)
    au5.new_decision({"intent_id": "p1", "phase": "FEED"}, 0.0, p0, 0.0)
    au5.submit(_seg_maker("feed"), p0, 0.005)
    au5.pop(0.01)                      # 段已出队，pending 为空、running 非空
    au5.pause("看片子", 0.02)
    ev = au5.log.pick("AUTH_PAUSED")[-1]
    ck("R14 暂停时在跑的段算被中止（seg_aborted 为真）",
       ev.get("seg_aborted") is True, ev)
    ck("R15 这种情况下不许 resume", au5.resume(0.03) is False
       and au5.phase == "LOCKED", au5.phase)


# ───────────── §2 保持失败，不许进入口 ───────────── #
def t_fail_edge():
    head("§2 保持失败后仍能进入入口定位")

    # ① 装载期：失败边指向"前置已不可能成立"的节点
    nodes = [
        {"id": "align", "action": "ALIGN", "pre": [], "on_success": "hold",
         "on_fail": "align", "budget": 20},
        {"id": "hold", "action": "HOLD", "pre": ["align"], "on_success": "entry",
         "on_fail": "entry"},                      # ← 失败却直奔入口
        {"id": "entry", "action": "ENTRY", "pre": ["hold"],
         "on_success": "entry", "on_fail": "entry", "budget": 4},
    ]
    bad = WF.WorkflowPlan(nodes=nodes, entry="align", goal="entry",
                          flow_version=1, source="model")
    v = WF.validate(bad, ("ALIGN", "HOLD", "ENTRY"), required=("align", "hold", "entry"))
    ck("R16 失败边跳进 pre 未成立的入口节点 ⇒ 整份图拒收",
       (not v.ok) and any("FAIL_EDGE_INTO_UNMET_PRE" in x for x in v.issues),
       v.issues)

    # ② 参考图不能被这条新校验误伤
    import procedure_acl
    for mode in procedure_acl.MODES:
        ref = procedure_acl.reference_flow(1, mode)
        _allowed = procedure_acl.MODE_ACTIONS[mode]
        _req = procedure_acl.REQUIRED[mode]
        v2 = WF.validate(ref, _allowed, required=_req)
        ck("R17 参考图 %s 仍然合法" % mode, v2.ok, v2.issues)

    # ③ 分派期：前置没成功过，运动动作不许执行
    class _Flow(object):
        def __init__(self, node, succeeded):
            self._n = node
            self.succeeded = set(succeeded)
            self.cur = node.get("id")

        def node(self):
            return self._n

    c = object.__new__(R4C.H4Controller)
    c.flow = _Flow({"id": "entry", "action": "ENTRY", "pre": ["hold"]}, []) 
    ok, miss = c._prereq_ok("ENTRY")
    ck("R18 hold 没成功过 ⇒ 前置判定为不成立", (ok is False) and miss == ["hold"], miss)
    c.flow.succeeded = {"align"}
    ck("R19 只成功过 align 仍然不成立", c._prereq_ok("ENTRY")[0] is False)
    c.flow.succeeded = {"align", "hold"}
    ck("R20 hold 真的成功后放行", c._prereq_ok("ENTRY")[0] is True)
    ck("R21 观察类动作不受这条约束（否则无法自愈）",
       c._prereq_ok("REOBSERVE")[0] is True)
    c.flow = _Flow({"id": "hold", "action": "HOLD", "pre": ["align"]}, [])
    ck("R22 pre 为空/为空的节点不拦", c._prereq_ok("HOLD")[0] is True)

    # ④ 接线：守卫必须在 actions.run 之前（结构断言，明确标注）
    src = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    _i_guard = src.find("_pre_ok, _pre_miss = self._prereq_ok(action)")
    _i_run = src.find("_found, _ret = self.actions.run(action, now, rep)")
    ck("R23 结构：前置守卫写在分派之前", 0 <= _i_guard < _i_run,
       (_i_guard, _i_run))


# ───────────── §3 基座旋转 / 无效轴读数 ───────────── #
def _rt_base(theta_deg=0.0, trans=(0.0, 0.0, 0.0)):
    """只带坐标系换算的 Runtime 外壳。"""
    th = np.radians(float(theta_deg))
    T = np.eye(4)
    T[:3, :3] = np.array([[np.cos(th), -np.sin(th), 0.0],
                          [np.sin(th), np.cos(th), 0.0],
                          [0.0, 0.0, 1.0]])
    T[:3, 3] = np.asarray(trans, float)
    rt = object.__new__(R.Runtime)
    rt.scene = type("S", (), {"base_in_S": T})()
    return rt


def t_base_rotation():
    head("§3 基座旋转不许反转朝向判定，无效轴读数不许跳过判据")

    rt0 = _rt_base(0.0)
    d_w = np.array([0.0, 1.0, 0.0])
    v0, w0 = rt0.dir_world_to_base(d_w)
    ck("R24 单位基座：世界方向即基座方向", w0 == "" and np.allclose(v0, d_w),
       (v0, w0))

    # 基座绕 Z 转 +45°，世界系里的 +Y 落到基座系的 -45° 方向
    rt45 = _rt_base(45.0)
    v45, w45 = rt45.dir_world_to_base(d_w)
    Rm = rt45.base_T()[:3, :3]
    ck("R25 旋转基座：用 R@d（正向），不是 R.T@d",
       w45 == "" and np.allclose(v45, Rm @ d_w), v45)
    ck("R26 R.T@d 会给出镜像方向（旧实现的错法）",
       not np.allclose(Rm @ d_w, Rm.T @ d_w), (Rm @ d_w, Rm.T @ d_w))

    z, wz = rt0.dir_world_to_base(np.zeros(3))
    ck("R27 零向量 ⇒ 明确判为不可用", (z is None) and wz == "AXIS_DEGENERATE", wz)
    n, wn = rt0.dir_world_to_base(np.array([0.0, np.nan, 1.0]))
    ck("R28 含 NaN ⇒ 明确判为不可用", (n is None) and wn == "AXIS_NOT_FINITE", wn)

    # 控制器：同一份几何、同一台器械，只改基座
    class _Execu(object):
        def __init__(self, axis):
            self._a = np.asarray(axis, float)

        def tip(self):
            return np.zeros(3)

        def tip_axis(self):
            return self._a

    def _mk_ctl(rt, st, axis, reached=False):
        rt.cfg = type("C", (), {"limits": type("L", (), {
            "follow_tol_deg": 5.0, "lateral_tol_mm": 1.0, "depth_tol_mm": 0.5,
            "feed_brake_margin_mm": 2.0, "feed_seg_mm": 10.0})()})()
        rt.execu = _Execu(axis)
        rt.log = _Log()
        rt.pose = type("P", (), {"R": np.eye(3), "x": np.zeros(3), "valid": True,
                                 "seq": 1, "age_s": 0.0, "capture_wall": 0.0})()
        rt.track_state = lambda: st
        rt.reached_target = reached
        rt.reached_snapshot = None
        rt.entry_proof = {"request_id": "r1", "consumed": True}
        rt.auth = type("A", (), {"reg_version": 1})()
        rt.n_submit = 0
        rt._submit_and_run = lambda *a, **k: rt.__dict__.__setitem__(
            "n_submit", rt.n_submit + 1) or {"completed": True}
        c = object.__new__(R4C.H4Controller)
        c.rt = rt
        c.paused = False
        c.bus = type("B", (), {"warn": lambda *a, **k: None,
                               "resolve_where": lambda *a, **k: 0})()
        c._hold = lambda now, why: setattr(c, "held", why)
        c._ensure_grant = lambda now, phase: True
        c.held = None
        return c

    # 基座转 45°、器械世界朝向 = R@计划轴：应当**放行**（旧实现在这里误拒）
    # ★ 计划轴必须用**垂直于旋转轴**的方向：绕 Z 转 45° 对 [0,0,1] 是恒等变换，
    #   拿它做用例，R@d 与 R.T@d 恰好相同，什么也测不出来（第一版就是这么写的）。
    _uB = np.array([0.0, 1.0, 0.0])
    st = {"s_mm": -50.0, "r_mm": 0.1, "plan_mm": 77.6,
          "entry_B": np.zeros(3), "dir_B": _uB}
    rt = _rt_base(45.0)
    Rm = rt.base_T()[:3, :3]
    c = _mk_ctl(rt, st, Rm.T @ _uB)          # 世界系读数：基座系里正好等于计划轴
    c._feed_step(10.0)
    ck("R29 旋转基座 + 真正对齐 ⇒ 放行（旧实现会误拒）",
       c.rt.n_submit == 1, (c.rt.n_submit, c.held, c.rt.log.rows[-2:]))

    # 基座转 45°、器械世界朝向 = R.T@计划轴（真实偏差 90°）：应当**拒绝**
    rt2 = _rt_base(45.0)
    Rm2 = rt2.base_T()[:3, :3]
    # 基座系里与计划轴垂直 90°（世界系里就是 R.T @ [1,0,0]）
    c2 = _mk_ctl(rt2, st, Rm2.T @ np.array([1.0, 0.0, 0.0]))
    c2._feed_step(10.0)
    ck("R30 旋转基座 + 实际偏 90° ⇒ 拒绝提交",
       c2.rt.n_submit == 0 and c2.rt.log.count("FEED_AXIS_ABORT") == 1,
       (c2.rt.n_submit, [r.get("axis_deg") for r in
                         c2.rt.log.pick("FEED_AXIS_ABORT")]))

    # 零向量 / NaN：旧实现整段跳过判据，现在必须拒绝
    for tag, axis in (("零向量", np.zeros(3)),
                      ("含 NaN", np.array([0.0, np.nan, 1.0]))):
        rtx = _rt_base(0.0)
        cx = _mk_ctl(rtx, st, axis)
        cx._feed_step(10.0)
        ck("R31 %s 的轴读数 ⇒ 拒绝提交而不是跳过判据" % tag,
           cx.rt.n_submit == 0 and cx.rt.log.count("FEED_AXIS_ABORT") == 1,
           (cx.rt.n_submit, cx.rt.log.rows[-1]))

    # 达靶标志：针尖在计划终点但朝向偏 90°，不许写达靶
    st_done = dict(st)
    st_done["s_mm"] = 77.6                   # 沿 dir_B 进到计划深度（不是撤回后的负值）
    rtd = _rt_base(0.0)
    cd = _mk_ctl(rtd, st_done, np.array([1.0, 0.0, 0.0]))   # 与 [0,1,0] 差 90°
    cd._feed_step(10.0)
    ck("R32 到深度但朝向偏 90° ⇒ 不写 FEED_TARGET_REACHED",
       (rtd.reached_target is False)
       and rtd.log.count("FEED_TARGET_REACHED") == 0
       and rtd.log.count("FEED_AXIS_AT_TARGET") == 1,
       (rtd.reached_target, [r["event"] for r in rtd.log.rows]))
    rtd2 = _rt_base(0.0)
    cd2 = _mk_ctl(rtd2, st_done, np.array([0.0, 1.0, 0.0]))  # 与计划轴同向
    cd2._feed_step(10.0)
    ck("R33 到深度且朝向合格 ⇒ 正常写达靶，并把实测夹角留档",
       rtd2.reached_target is True
       and (rtd2.reached_snapshot or {}).get("axis_deg") is not None,
       rtd2.reached_snapshot)


# ───────────── §4 换版之后旧位姿不许再签运动 ───────────── #
def t_reg_version_binding():
    head("§4 配准升到 v2 之后，v1 位姿不许再提交运动")

    def _au(reg=2, calib=1):
        au = A.Authority(_Log(), max_pose_age_s=5.0, grant_ttl_s=30.0)
        au.reg_version = int(reg)
        au.calib_rev = int(calib)
        return au

    old = _Pose(capture_wall=0.0, reg_version=1)
    au = _au()
    r = au.new_decision({"intent_id": "v1", "phase": "ENTRY"}, 0.0, old, 0.0)
    ck("R34 旧位姿签不出 ENTRY 授权",
       (not r["ok"]) and "POSE_REG_1" in str(r.get("reason")), r.get("reason"))

    fresh = _Pose(capture_wall=0.0, reg_version=2)
    au2 = _au()
    ck("R35 版本一致的位姿能签授权",
       au2.new_decision({"intent_id": "v2", "phase": "ENTRY"}, 0.0, fresh, 0.0)["ok"])
    sub_old = au2.submit(_seg_maker("entry"), old, 0.1)
    ck("R36 提交时仍按位姿自己的版本拦",
       (not sub_old["ok"]) and "POSE_REG_1" in str(sub_old.get("reason")),
       sub_old.get("reason"))

    _sub_ok = au2.submit(_seg_maker("entry"), fresh, 0.105)
    ck("R36a 新位姿的段能提交", _sub_ok["ok"], _sub_ok.get("reason"))
    seg = au2.pop(0.11)
    ck("R36b pop 拿到的是刚提交的段", seg is not None)
    ok_seg, why_seg = au2.segment_ok(seg, old, 0.12, age_ref=0.0)
    ck("R37 段内逐子步复核也拦旧位姿", (not ok_seg) and "POSE_REG_1" in why_seg,
       why_seg)
    ok_ok, why_ok = au2.segment_ok(seg, fresh, 0.12, age_ref=0.0)
    ck("R38 同一段用新位姿复核通过（不是一刀切）", ok_ok, why_ok)

    au3 = _au(reg=2, calib=2)
    r3 = au3.new_decision({"intent_id": "c1", "phase": "FEED"}, 0.0,
                          _Pose(capture_wall=0.0, reg_version=2, calib_rev=1), 0.0)
    ck("R39 标定版本也参与绑定",
       (not r3["ok"]) and "POSE_CALIB" in str(r3.get("reason")), r3.get("reason"))

    # 换版入口：一条路径统一作废旧核验与旧凭证
    log = _Log()

    class _Scene(object):
        calib_rev = 1

        def bump_calib_rev(self, reason=""):
            self.calib_rev += 1
            return self.calib_rev

    rt = object.__new__(R.Runtime)
    rt.log = log
    rt.scene = _Scene()
    rt.nav = type("N", (), {"calib_rev_in": 1, "reg_version_in": 1})()
    rt.auth = A.Authority(log, max_pose_age_s=5.0, grant_ttl_s=30.0)
    rt.auth.calib_rev = 1
    rt.recheck = {"pending": False, "done": True,
                  "verified": {"request_id": "req-1", "reg_version": 1}}
    rt.entry_proof = {"request_id": "req-1", "consumed": True}
    rt.prereg_done = True
    rt.travel_pending = False
    rt.travel_active = False
    R.Runtime._reg_bump(rt, 1.0, reason="TEST_BUMP", source="test")
    ck("R40 换版后独立核验作废", rt.recheck.get("verified") is None
       and rt.recheck.get("done") is False, rt.recheck)
    ck("R41 换版后入口凭证注销", rt.entry_proof is None)
    ck("R42 换版号 +1 且两侧同号", rt.auth.reg_version == 2
       and rt.nav.reg_version_in == 2, (rt.auth.reg_version, rt.nav.reg_version_in))
    ck("R43 作废动作留痕（不许静默）",
       log.count("RECHECK_INVALIDATED_BY_BUMP") == 1
       and log.count("ENTRY_PROOF_INVALIDATED_BY_BUMP") == 1,
       [r["event"] for r in log.rows])
    # 换版之后再拿旧位姿签授权：仍然被拒
    r_after = rt.auth.new_decision({"intent_id": "after", "phase": "FEED"},
                                   2.0, _Pose(capture_wall=1.9, reg_version=1), 1.9)
    ck("R44 换版后旧位姿依然签不出授权", not r_after["ok"], r_after.get("reason"))

    src = _H4B.find_src_file("h3_run.py").read_text(encoding="utf-8")
    _i_fn = src.find("def _reg_bump")
    _i_next = src.find("    def ", _i_fn + 10)
    _body = src[_i_fn:_i_next]
    ck("R45 结构：版本号只在 _reg_bump 里 +1，两条触发路径都调它",
       _body.count("self.auth.reg_version += 1") == 1
       and src.count("self.auth.reg_version += 1") == 1
       and src.count("self._reg_bump(") >= 2,
       (_body.count("self.auth.reg_version += 1"),
        src.count("self.auth.reg_version += 1"),
        src.count("self._reg_bump(")))


# ───────────── §5 逆解不合格不许建段 ───────────── #
def t_ik_gate():
    head("§5 逆运动学未收敛 / 反向，不许提交运动段")

    rt = object.__new__(R.Runtime)
    rt.log = _Log()
    rt.IK_TOL = R.Runtime.IK_TOL

    ok, why = rt._ik_verdict("feed", {"hit_limit": True, "converged": False,
                                      "dist_mm": 12.0, "ang_deg": 15.0})
    ck("R46 触限位且未收敛 ⇒ 不许建 fed 段",
       (not ok) and "IK_NOT_CONVERGED_HIT_LIMIT" in why, why)
    ok, why = rt._ik_verdict("feed", {"hit_limit": False, "converged": True,
                                      "dist_mm": 0.02, "ang_deg": 0.01})
    ck("R47 残差合格 ⇒ 放行", ok, why)
    ok, why = rt._ik_verdict("feed", {"hit_limit": False, "converged": True,
                                      "dist_mm": float("nan"), "ang_deg": 0.0})
    ck("R48 残差非有限 ⇒ 拒", (not ok) and "NOT_FINITE" in why, why)
    ok, why = rt._ik_verdict("align", {"hit_limit": False, "converged": True,
                                       "dist_mm": 4.0, "ang_deg": 4.0})
    ck("R49 对齐阶段的分步逼近允许更大单步残差", ok, why)
    ok, why = rt._ik_verdict("feed", {"hit_limit": False, "converged": True,
                                      "dist_mm": 4.0, "ang_deg": 0.1})
    ck("R50 进给阶段 4 mm 残差超限 ⇒ 拒", (not ok) and "RESIDUAL_TOO_LARGE" in why, why)
    ok, why = rt._ik_verdict("feed", {"hit_limit": False, "converged": False,
                                      "antiparallel": True,
                                      "dist_mm": 0.1, "ang_deg": 180.0})
    ck("R51 结果方向反向 ⇒ 拒", (not ok) and "IK_ANTIPARALLEL" in why, why)

    # 对齐的进展条件：连续三步不靠近就不许继续
    rt._align_prev_mm = None
    rt._align_stall = 0
    _seq = [(20.0, True), (15.0, True), (15.2, True), (15.3, True), (15.4, False)]
    _last = None
    for d, want_ok in _seq:
        _o, _w = rt._align_progress(d, 0.0)
        _last = (d, _o, _w)
    ck("R52 连续三步没靠近 ⇒ 判为没有进展",
       _last[1] is False and "ALIGN_NO_PROGRESS" in _last[2], _last)

    # 求解器本身：反向时不能"叉积为零 ⇒ 第 1 次迭代就退出"
    import mujoco
    arm = ('<mujoco><compiler angle="radian"/><worldbody><body name="b0">'
           '<joint name="j0" type="hinge" axis="0 0 1"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.01"/>'
           '<body name="b1" pos="0 0 0.12"><joint name="j1" type="hinge" axis="1 0 0"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.01"/>'
           '<body name="b2" pos="0 0 0.12"><joint name="j2" type="hinge" axis="0 1 0"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.12" size="0.01"/>'
           '<body name="b3" pos="0 0 0.12"><joint name="j3" type="hinge" axis="1 0 0"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.1" size="0.01"/>'
           '<body name="b4" pos="0 0 0.1"><joint name="j4" type="hinge" axis="0 1 0"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.01"/>'
           '<body name="b5" pos="0 0 0.08"><joint name="j5" type="hinge" axis="0 0 1"/>'
           '<geom type="capsule" fromto="0 0 0 0 0 0.05" size="0.008"/>'
           '<site name="needle_tip" pos="0 0 0.05" size="0.001"/>'
           '</body></body></body></body></body></body></worldbody></mujoco>')
    m = mujoco.MjSpec.from_string(arm).compile()
    d = mujoco.MjData(m)
    sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
    q0 = np.full(6, 0.3)
    d.qpos[:6] = q0
    mujoco.mj_forward(m, d)
    tip = d.site_xpos[sid].copy()
    axis = d.site_xmat[sid].reshape(3, 3)[:, 2].copy()
    lim = [np.full(6, -3.14).tolist(), np.full(6, 3.14).tolist()]
    import h3_exec as X
    _q, info = X.solve_dls(m, d, q0, tip, -axis, lim)
    ck("R53 反向目标：求解器真的尝试转过去（不是第 1 次迭代就退出）",
       info["iters"] > 1 and info["was_antiparallel"] is True, info["iters"])
    ck("R54 反向目标：夹角不再停留在 180°",
       float(info["ang_deg"]) < 179.0, round(float(info["ang_deg"]), 2))
    ck("R55 反向目标：结果仍记为未收敛，不会自报成功",
       info["converged"] is False, info)

    # 建段入口：坏解不许走到 auth.submit
    class _Auth(object):
        def __init__(self):
            self.n = 0

        def submit(self, *a, **k):
            self.n += 1
            return {"ok": True}

        phase = "FEED"

        def pop(self, now):
            raise AssertionError("坏解不该走到 pop")

    rt2 = object.__new__(R.Runtime)
    rt2.log = _Log()
    rt2.IK_TOL = R.Runtime.IK_TOL
    rt2.scene = type("S", (), {"base_in_S": np.eye(4), "model": None, "data": None})()
    rt2.execu = type("E", (), {"q_measured": lambda self=None: np.zeros(6),
                               "tip": lambda self=None: np.zeros(3)})()
    rt2.limits = [np.full(6, -3.14).tolist(), np.full(6, 3.14).tolist()]
    rt2.auth = _Auth()
    rt2.phase = "FEED"
    rt2.last_seg_reject = None
    rt2._ik_tol_backup = None
    _orig = R.X.solve_dls
    R.X.solve_dls = lambda *a, **k: (np.zeros(6),
                                     {"dist_mm": 12.0, "ang_deg": 15.0,
                                      "hit_limit": True, "converged": False,
                                      "antiparallel": False,
                                      "residual_finite": True})
    try:
        res = R.Runtime._submit_and_run(rt2, np.zeros(3), np.array([0.0, 0.0, 1.0]),
                                        _Pose(), 1.0, kind="feed")
    finally:
        R.X.solve_dls = _orig
    ck("R56 坏解返回 None，且没有提交任何段",
       res is None and rt2.auth.n == 0, (res, rt2.auth.n))
    ck("R57 坏解留痕写的是 SEGMENT_IK_REJECTED",
       rt2.log.count("SEGMENT_IK_REJECTED") == 1,
       [r["event"] for r in rt2.log.rows])


# ───────────── §6 收尾监督超时不能算完成 ───────────── #
def t_drain_timeout():
    head("§6 收尾时在途监督没落地，不许保留完成结论")
    import threading

    log = _Log()
    rt = object.__new__(R.Runtime)
    rt.log = log
    rt.clock = type("K", (), {"wall": lambda self=None: 9.0})()
    rt.outcome = None
    rt.auth = A.Authority(log, max_pose_age_s=5.0, grant_ttl_s=5.0)
    rt.auth.phase = "DONE"

    class _H4(object):
        outcome = "done"
        supervision_incomplete = False

    rt.h4 = _H4()

    c = object.__new__(R4C.H4Controller)
    c.rt = rt
    c.vision_inflight = {"vrid": "v-1", "level": "NORMAL", "done": threading.Event()}
    c.supervision_incomplete = False
    c._vision_collect = lambda now: None
    res = c.drain_inflight(timeout_s=0.01)
    ck("R58 超时返回结构化结果（不再静默返回 None）",
       isinstance(res, dict) and res.get("timeout") is True
       and res.get("drained") is False, res)
    ck("R59 超时会把 supervision_incomplete 置真", c.supervision_incomplete is True)
    ck("R60 超时事件写明监督结论是 UNKNOWN",
       any(r.get("supervision_outcome") == "UNKNOWN"
           for r in log.pick("VISION_DRAIN_TIMEOUT")), log.pick("VISION_DRAIN_TIMEOUT"))

    ck("R61 收尾降级把 done 改成 review", R.Runtime._degrade_on_drain(rt, res) is True
       and rt.h4.outcome == "review" and rt.auth.phase == "LOCKED",
       (rt.h4.outcome, rt.auth.phase))
    ck("R62 降级留痕", log.count("DONE_DEGRADED_VISION_INCOMPLETE") == 1)
    ck("R63 非超时的收尾不改结论",
       R.Runtime._degrade_on_drain(rt, {"timeout": False}) is False
       and rt.h4.outcome == "review")
    rt.h4.outcome = "stopped"
    ck("R64 已经是 stopped 的不重复降级",
       R.Runtime._degrade_on_drain(rt, {"timeout": True}) is False)
    src = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    ck("R65 结构：指标里看得见 supervision_complete",
       '"supervision_complete": not bool(self.supervision_incomplete)' in src)


# ───────────── §7 提案里的空节点 ───────────── #
def t_planner_null_node():
    head("§7 提案里的空节点不许把规划器打断")

    for bad, tag in (({"nodes": [None]}, "null 节点"),
                     ({"nodes": [{"action": "ALIGN"}]}, "缺 id 的节点"),
                     ({"nodes": ["x"]}, "字符串节点")):
        try:
            PL.parse(json.dumps(dict(bad, entry="a", goal="b")))
            raised = None
        except ValueError as exc:
            raised = "ValueError:%s" % exc
        except Exception as exc:                     # noqa: BLE001
            raised = "%s:%s" % (type(exc).__name__, exc)
        ck("R66 %s ⇒ 结构化解析错误（ValueError），不是 TypeError" % tag,
           raised is not None and raised.startswith("ValueError"), raised)

    class _Case(object):
        plan_id = "c1"
        version = 1
        approach_m = 0.05
        q_marker = "Q"
        ready = True

        def track_length_m(self):
            return 0.0776

    class _Reg(object):
        valid = True
        independent = True
        q_err_mm = 0.1
        reg_version = 1
        calib_rev = 1

    task = {"task_id": "tunnel_sim", "text": "t", "require_recheck": True}
    bad_json = json.dumps({"entry": "align", "goal": "done",
                           "nodes": [None, {"id": "align", "action": "ALIGN"}]})
    p, meta, err = PL.plan(None, task, _Case(), _Reg(), ("ALIGN", "HOLD", "DONE"),
                           required=("align", "hold", "done"),
                           send=lambda body, **k: ({"_raw_text": bad_json}, {}))
    ck("R68 空节点提案 ⇒ 退回参考图，不抛异常",
       p is None and str(err).startswith("PLAN_PARSE"), (p, err))


# ───────────── §7b 扰动延迟必须绑对事件 ───────────── #
def t_latency_binding():
    head("§7b 撤销延迟要绑到这次扰动引起的那次撤销")
    ev = [
        {"event": "MOTION_START", "wall_s": 2.0},
        {"event": "REVOKED", "wall_s": 5.0, "reason": "REOBSERVE_ROUTINE"},
        {"event": "REVOKED", "wall_s": 8.0, "reason": "POSE_JUMP_IN_FEED(3.2mm)"},
        {"event": "STOP_REQUESTED", "wall_s": 8.1},
    ]
    r = R.latency_link(ev, 2.0, 3.0)
    ck("R77 3 s 检测到扰动、5 s 例行撤销、8 s 真撤销 ⇒ 报 6 s 而不是 3 s",
       r["latency_revoke_s"] == 6.0, r)
    ck("R78 被排除的例行撤销计入 n_revokes_not_linked",
       r["n_revokes_not_linked"] == 1 and r["n_revokes_considered"] == 2, r)
    ck("R79 撤销理由要指向真正那次",
       str(r["revoke_reason"]).startswith("POSE_JUMP"), r.get("revoke_reason"))
    ck("R80 停机请求同样绑到检测之后", r["latency_stop_request_s"] == 6.1, r)

    r2 = R.latency_link([{"event": "MOTION_START", "wall_s": 2.0},
                         {"event": "REVOKED", "wall_s": 5.0, "reason": "ROUTINE"}],
                        2.0, 3.0)
    ck("R81 只有例行撤销（成因不符）⇒ 留空并写明原因",
       r2["latency_revoke_s"] is None and "不可计算" in str(r2.get("latency_note")),
       r2)
    r3 = R.latency_link([{"event": "MOTION_START", "wall_s": 2.0}], 2.0, None)
    ck("R82 扰动没被检出 ⇒ 三项延迟全空",
       r3["latency_revoke_s"] is None and "没有" in str(r3.get("latency_note")), r3)


# ───────────── §8 重放与索引的自证能力 ───────────── #
def _mk_run(root, manifest=None, raw_manifest=None, calls=None):
    d = Path(root) / "r1"
    d.mkdir(parents=True, exist_ok=True)
    if raw_manifest is not None:
        (d / "manifest.json").write_text(raw_manifest, encoding="utf-8")
    elif manifest is not None:
        (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for rid, aid in (calls or []):
        ad = d / "calls" / rid / aid
        ad.mkdir(parents=True, exist_ok=True)
        (ad / "meta.json").write_text(json.dumps({"role": "main"}), encoding="utf-8")
    return d


def t_replay_and_index():
    head("§8 重放不许把读不出的清单当成零次调用")

    tmp = tempfile.mkdtemp(prefix="r4_")
    d0 = _mk_run(Path(tmp) / "empty_obj", manifest={})
    out = H5R.main(["--run", str(d0)])
    ck("R69 空对象清单 ⇒ 非 0 退出（读不出声明）", out == 1, out)
    d1 = _mk_run(Path(tmp) / "trunc", raw_manifest='{"n_attempts": 3, "files": [')
    out = H5R.main(["--run", str(d1)])
    ck("R70 截断的清单 ⇒ 非 0 退出", out == 1, out)
    d2 = _mk_run(Path(tmp) / "zero", manifest={"n_attempts": 0, "files": []})
    _n, _how = H5R._manifest_decl(d2)
    ck("R71 显式零次才认作零次", (_n == 0) and _how in ("n_attempts", "explicit_zero"),
       (_n, _how))
    d3 = _mk_run(Path(tmp) / "decl2", manifest={"n_attempts": 2, "files": []})
    out = H5R.main(["--run", str(d3)])
    ck("R72 声明 2 次却一次都找不到 ⇒ 非 0 退出", out == 1, out)
    d4 = _mk_run(Path(tmp) / "decl0_calls", manifest={"n_attempts": 0, "files": []},
                 calls=[("req-1", "a01")])
    out = H5R.main(["--run", str(d4)])
    ck("R73 声明零次却找到调用 ⇒ 非 0 退出", out == 1, out)

    # 索引：自测落盘不该被算成一次实验
    root = Path(tmp) / "runs"
    selftest = root / "_selftest"
    selftest.mkdir(parents=True, exist_ok=True)
    (selftest / "events.jsonl").write_text(
        json.dumps({"event": "BATCH"}) + "\n", encoding="utf-8")
    real = root / "tun_x"
    real.mkdir(parents=True, exist_ok=True)
    (real / "events.jsonl").write_text(
        json.dumps({"event": "RUN_START"}) + "\n" + json.dumps({"event": "RUN_END"}) + "\n",
        encoding="utf-8")
    (real / "metrics.json").write_text(json.dumps({"outcome": "done"}), encoding="utf-8")
    idx = H5A.index(str(root), str(Path(tmp) / "out"))
    ck("R74 只有事件流片段 ⇒ 标为 selftest",
       H5A._run_kind(selftest, {}, {}, {}) == "selftest",
       H5A._run_kind(selftest, {}, {}, {}))
    ck("R75 有起止事件与终态产物 ⇒ 标为 run",
       H5A._run_kind(real, {"outcome": "done"}, {}, {}) == "run")
    ck("R76 索引按类型计数，实验次数取 kind=run",
       idx.get("n_run") == 1 and idx.get("by_kind", {}).get("selftest") == 1,
       idx)


# ───────────── §9 静态场景的"帧相同"不是异常 ───────────── #
def t_static_frames():
    head("§9 冻结判据：静态场景下帧相同是预期，不是告警")
    import h4_vision_client as V
    import h4_bus as B

    ck("R83 静态场景 ⇒ 帧相同是预期",
       V.scene_context("static")["identical_frames_expected"] is True,
       V.scene_context("static"))
    ck("R84 动态场景 ⇒ 帧相同值得报警",
       V.scene_context("translate")["identical_frames_expected"] is False)
    ck("R85 未声明场景 ⇒ 按'应该会动'处理（不静默放宽）",
       V.scene_context(None)["identical_frames_expected"] is False
       and V.scene_context("")["identical_frames_expected"] is False)
    ck("R86 系统提示词写明这条规则",
       "identical_frames_expected" in V.SYSTEM and "DUP_STREAM" in V.SYSTEM)

    class _B(object):
        def __init__(self):
            self.items = []

        def pick(self, now, window=0.0):
            return []

        def get(self, *a, **k):
            return None

    class _Batch(dict):
        def __init__(self):
            dict.__init__(self, batch_id="batch-001", capture_wall=1.0,
                          valid=True, n_markers=4)

    picks = [{"batch": _Batch(), "t": 1.0, "times": {"fixed_b": 1.0},
              "cams": {"fixed_b": None}}]
    text, images, assets = V.build_request(("fixed_b",), picks,
                                           {"motion_kind": "static",
                                            "identical_frames_expected": True})
    ck("R87 请求正文声明了场景与该批次是否允许相同",
       "motion.kind=static" in text and "预期" in text, text[:160])

    def _ctl(motion_kind, dup_words=True):
        rt = object.__new__(R.Runtime)
        rt.log = _Log()
        rt.cfg = type("C", (), {"motion": type("M", (), {"kind": motion_kind})()})()
        rt.batches = []
        c = object.__new__(R4C.H4Controller)
        c.rt = rt
        c.bus = B.Bus(rt.log, type("K", (), {"wall": lambda self=None: 0.0})())
        c.vision_dup_expected = 0
        c.consult = None
        c.vision_manifests = []
        return c

    dup_reply = {"level": "WARN", "evidence_ids": [],
                 "reason": "三路相机在 216.1–219.9 s 出现完全重复帧，疑似采集停滞",
                 "findings": [{"code": "DUP_STREAM"}]}
    c = _ctl("static")
    c._vision_apply("WARN", dict(dup_reply), 10.0, None)
    ck("R88 静态 + 帧重复告警 ⇒ 不开单", len(c.bus.open_warns()) == 0,
       c.bus.open_warns())
    ck("R89 驳回要留痕（不许静默丢掉）",
       c.rt.log.count("DUP_STREAM_EXPECTED_STATIC") == 1
       and c.vision_dup_expected == 1, c.rt.log.count("DUP_STREAM_EXPECTED_STATIC"))

    occ = {"level": "WARN", "evidence_ids": [],
           "reason": "fixed_c 关键交互区被底边裁切，覆盖不足",
           "findings": [{"code": "FRAMING"}]}
    c2 = _ctl("static")
    c2._vision_apply("WARN", dict(occ), 11.0, None)
    ck("R90 静态场景里的构图问题照常开单（不是一律放宽）",
       len(c2.bus.open_warns()) == 1, c2.bus.open_warns())

    c3 = _ctl("translate")
    c3._vision_apply("WARN", dict(dup_reply), 12.0, None)
    ck("R91 动态场景里帧相同仍要报警", len(c3.bus.open_warns()) == 1
       and c3.vision_dup_expected == 0, c3.bus.open_warns())

    # 总控自报的 WATCH 异常走同一判据
    c4 = _ctl("static")
    rep = {"anomaly": {"level": "WATCH", "kind": "VISION_DUP_STREAM",
                       "detail": "batch-114/120/125 三机位图像哈希全同"}}
    c4._handle_anomaly(13.0, rep)
    ck("R92 总控自报的 WATCH 重复流异常同样被本地驳回",
       len(c4.bus.open_warns()) == 0 and c4.vision_dup_expected == 1,
       c4.bus.open_warns())

    # ALARM 级：驳回但不锁停
    c5 = _ctl("static")
    c5._request_stop = lambda *a, **k: setattr(c5, "_stopped", True)
    c5._on_locked = lambda now: setattr(c5, "_locked", True)
    handled = c5._handle_anomaly(14.0, {"anomaly": {
        "level": "ALARM", "kind": "VISION_DUP_STREAM",
        "detail": "全部三路逐字节重复，视觉通道疑似冻结"}})
    ck("R93 ALARM 级的重复流声称在静态场景被驳回，不锁停",
       handled is False and not getattr(c5, "_stopped", False),
       (handled, getattr(c5, "_stopped", None)))
    ck("R94 驳回理由写的是本地事实",
       any("static-scene-identical-frames-expected" in str(r.get("local"))
           for r in c5.rt.log.pick("R4_ANOMALY_CLAIM_REJECTED")),
       c5.rt.log.pick("R4_ANOMALY_CLAIM_REJECTED"))

    # 实测 api5 的形态：findings 是**自由文本**而不是 {"code":...}
    strf = {"level": "WARN", "evidence_ids": [],
            "reason": "三路逐字节重复", "findings": ["fixed_c 覆盖不足", "DUP_STREAM"]}
    c7 = _ctl("static")
    c7._vision_apply("WARN", dict(strf), 16.0, None)
    ck("R96 findings 是自由文本时也不许抛（api5 的真实形态）",
       c7.vision_dup_expected == 1 and len(c7.bus.open_warns()) == 0,
       (c7.vision_dup_expected, c7.bus.open_warns()))
    c8 = _ctl("static")
    bad_obj = {"level": "WARN", "findings": 123, "reason": None}
    c8._vision_apply("WARN", bad_obj, 17.0, None)
    ck("R97 判据自身出错时回退到旧行为（开单），并留痕",
       len(c8.bus.open_warns()) == 1
       and c8.rt.log.count("DUP_CHECK_FAILED") == 1,
       (c8.bus.open_warns(), c8.rt.log.count("DUP_CHECK_FAILED")))

    c6 = _ctl("translate")
    c6._handle_anomaly(15.0, {"anomaly": {"level": "WATCH",
                                          "kind": "VISION_DUP_STREAM",
                                          "detail": "逐字节重复"}})
    ck("R95 动态场景下同一条 WATCH 照常进收件箱",
       len(c6.bus.open_warns()) == 1, c6.bus.open_warns())


# ───────────── §10 段长补偿：按实测达成率 ───────────── #
def t_step_compensation():
    head("§10 段长补偿：让实走落到名义段长上")
    import h3_config as CFG

    class _Lim(object):
        seg_comp_apply = ("withdraw",)
        seg_comp_max_factor = 1.35
        seg_comp_min_rate = 0.50
        seg_comp_alpha = 0.40
        seg_comp_warmup = 2

    class _Execu(object):
        def __init__(self):
            self.tipv = np.zeros(3)

        def tip(self):
            return self.tipv.copy()

    def _rt():
        rt = object.__new__(R.Runtime)
        rt.log = _Log()
        rt.auth = type("A", (), {"phase": "WITHDRAW"})()
        rt.cfg = type("C", (), {"limits": _Lim()})()
        rt.execu = _Execu()
        rt._seg_rate = {}
        rt._seg_rate_n = {}
        return rt

    rt = _rt()
    # `_note_seg_progress` 在调用那一刻读 tip()，所以先摆好"段末"位置
    for _ in range(2):
        rt.execu.tipv = np.array([0.00847, 0.0, 0.0])
        rt._note_seg_progress("withdraw", 10.0, np.zeros(3),
                              np.array([1.0, 0.0, 0.0]))
    ck("R98 达成率被量出来（8.47/10 → EWMA≈0.85）",
       abs(rt.seg_rate("withdraw") - 0.847) < 1e-3, rt.seg_rate("withdraw"))
    ck("R99 每次测量都留痕", rt.log.count("SEG_PROGRESS") == 2)

    cmd, why = rt.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R100 达成率 0.85 ⇒ 命令放大到约 11.8 mm",
       abs(cmd - 10.0 / 0.847) < 0.05 and why.startswith("OK"), (cmd, why))

    cmd, why = rt.compensated_step_mm("withdraw", 10.0, 11.0)
    ck("R101 剩余距离不足时命令不超过剩余量", abs(cmd - 11.0) < 1e-9, (cmd, why))
    cmd, why = rt.compensated_step_mm("withdraw", 10.0, 5.0)
    ck("R102 剩余只有 5 mm ⇒ 命令就是 5 mm", abs(cmd - 5.0) < 1e-9, cmd)

    # 上限
    rt2 = _rt()
    for _ in range(3):
        rt2.execu.tipv = np.array([0.006, 0.0, 0.0])       # 只走 60%（在下限之上）
        rt2._note_seg_progress("withdraw", 10.0, np.zeros(3), np.array([1.0, 0, 0]))
    cmd, why = rt2.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R103 达成率 0.6 ⇒ 放大被 1.35× 硬上限截住，不按 1/rate 补",
       abs(cmd - 13.5) < 1e-9 and why.startswith("CLAMPED"), (cmd, why))

    rt3 = _rt()
    for _ in range(3):
        rt3.execu.tipv = np.array([0.003, 0.0, 0.0])       # 只走 30%
        rt3._note_seg_progress("withdraw", 10.0, np.zeros(3), np.array([1.0, 0, 0]))
    cmd, why = rt3.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R104 达成率低于下限 ⇒ 放弃补偿并按机器问题留痕",
       abs(cmd - 10.0) < 1e-9 and why.startswith("RATE_TOO_LOW"), (cmd, why))

    rt4 = _rt()
    cmd, why = rt4.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R105 样本不足（未预热）⇒ 照名义值", abs(cmd - 10.0) < 1e-9
       and why.startswith("WARMUP"), (cmd, why))

    # 撤回是沿 −u 走：命令方向按"目标−起点"，投影必须为正
    rt8 = _rt()
    for _ in range(2):
        rt8.execu.tipv = np.array([-0.00847, 0.0, 0.0])     # 反向走 8.47 mm
        rt8._note_seg_progress("withdraw", 10.0, np.zeros(3),
                               np.array([-1.0, 0.0, 0.0]))  # 命令方向是 −x
    ck("R108 反向运动也能量出达成率（按命令方向投影）",
       abs(rt8.seg_rate("withdraw") - 0.847) < 1e-3, rt8.seg_rate("withdraw"))
    cmd, why = rt8.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R109 反向段的补偿同样生效", abs(cmd - 10.0 / 0.847) < 0.05, (cmd, why))

    rt5 = _rt()
    cmd, why = rt5.compensated_step_mm("feed", 10.0, 1000.0)
    ck("R106 进给默认不参与补偿", abs(cmd - 10.0) < 1e-9 and why == "OFF", why)

    rt6 = _rt()
    for _ in range(3):
        rt6.execu.tipv = np.array([0.0099, 0.0, 0.0])      # 99%
        rt6._note_seg_progress("withdraw", 10.0, np.zeros(3), np.array([1.0, 0, 0]))
    cmd, why = rt6.compensated_step_mm("withdraw", 10.0, 1000.0)
    ck("R107 几乎没有亏欠时不动段长（避免无谓放大）",
       abs(cmd - 10.0) < 1e-9 and why.startswith("NO_DEFICIT"), (cmd, why))


# ───────────── §11 授权剩余寿命不够跑完一段时必须续签 ───────────── #
def t_grant_ttl_guard():
    head("§11 临期授权不许拿去跑段")
    import h3_auth as A2

    class _Lim(object):
        pass

    def _ctl(left_s, phase="WITHDRAW", seg_max=6.0):
        log = _Log()
        rt = object.__new__(R.Runtime)
        rt.log = log
        rt.cfg = type("C", (), {"segment_max_s": seg_max,
                                "motion": type("M", (), {"kind": "static"})()})()
        rt.auth = A2.Authority(log, max_pose_age_s=5.0, grant_ttl_s=30.0)
        rt.auth.reg_version = 1
        rt.auth.calib_rev = 1
        rt.auth.phase = phase
        rt.auth.new_decision({"intent_id": "i-1", "phase": phase}, 0.0,
                             _Pose(capture_wall=0.0, reg_version=1), 0.0)
        _g = rt.auth.grant
        # 把这张纸的到期时刻改到 now+left
        rt.auth.grant = A2.Grant(**dict(_g.to_dict(),
                                        expires_wall=float(_g.issued_wall) + 0.0 + left_s))
        rt.pose = _Pose(capture_wall=0.0, reg_version=1)
        rt.last_capture_wall = 0.0
        c = object.__new__(R4C.H4Controller)
        c.rt = rt
        c.paused = False
        c.decisions = []
        return c, rt

    c, rt = _ctl(left_s=20.0)
    ok = c._ensure_grant(0.0, "WITHDRAW")
    ck("R110 剩余 20 s（> 6×1.2=7.2 s）⇒ 直接复用，不重签",
       ok and rt.log.count("GRANT_TOO_SHORT") == 0
       and rt.auth.grant.grant_id == 1, rt.auth.grant.grant_id)

    c2, rt2 = _ctl(left_s=2.0)
    ok2 = c2._ensure_grant(0.0, "WITHDRAW")
    ck("R111 剩余 2 s（不够跑完一段）⇒ 续签，不许硬用",
       ok2 and rt2.log.count("GRANT_TOO_SHORT") == 1
       and rt2.auth.grant.grant_id == 2,
       (rt2.auth.grant.grant_id, rt2.log.pick("GRANT_TOO_SHORT")))
    ck("R112 续签的理由写明剩余与所需",
       any(r.get("left_s") == 2.0 and r.get("need_s") == 7.2
           for r in rt2.log.pick("GRANT_TOO_SHORT")),
       rt2.log.pick("GRANT_TOO_SHORT"))


# ───────────── §12 快照语义按阶段换 + 不再"对告警开告警" ───────────── #
def t_snapshot_and_meta():
    head("§12 撤回期快照换义；关于告警的告警不再开单")
    import h4_bus as B

    class _Flow(object):
        def __init__(self, nid):
            self.nid = nid

        def node(self):
            return {"id": self.nid}

    def _ctl(node="feed", phase="FEED", reached=False):
        rt = object.__new__(R.Runtime)
        rt.log = _Log()
        rt.cfg = type("C", (), {
            "motion": type("M", (), {"kind": "static"})(),
            "limits": type("L", (), {"lateral_tol_mm": 1.0, "depth_tol_mm": 0.5,
                                     "withdraw_tol_mm": 2.0})()})()
        rt.auth = type("A", (), {"phase": phase})()
        rt.case = type("Case", (), {"approach_m": 0.15})()
        rt.reached_target = bool(reached)
        rt.reached_snapshot = ({"s_mm": 77.2, "r_mm": 0.02, "plan_mm": 77.611,
                                "wall": 410.9} if reached else None)
        rt.batches = []
        rt._st = {"s_mm": -82.703, "r_mm": 0.051, "plan_mm": 77.611,
                  "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}
        rt.track_state = lambda: rt._st
        c = object.__new__(R4C.H4Controller)
        c.rt = rt
        c.flow = _Flow(node)
        c.proc = type("P", (), {"mode": "tunnel_sim"})()
        c.bus = B.Bus(rt.log, type("K", (), {"wall": lambda self=None: 0.0})())
        c.vision_dup_expected = 0
        c.anomaly_meta_ignored = 0
        return c

    # 撤回期：remaining_mm 置空，改给 to_approach_mm
    c = _ctl("withdraw", "WITHDRAW", reached=True)
    out = c._snapshot_geometry({"phase": "WITHDRAW"})
    t = out["tunnel"]
    ck("R98 撤回期 remaining_mm 置 null（它此刻没有意义）",
       t["remaining_mm"] is None, t)
    ck("R99 撤回期给 to_approach_mm = s − approach（正数=还需退出多少）",
       t["to_approach_mm"] == round(-82.703 - (-150.0), 3), t.get("to_approach_mm"))
    ck("R100 达靶改成历史字段并带时刻",
       t["reached_at_depth"] is True and t["reached_at_wall"] == 410.9
       and "reached" not in t, t)
    ck("R101 说明文字随阶段换（撤回期指向 to_approach_mm）",
       "to_approach_mm" in out["geometry_note"]
       and "不适用" in out["geometry_note"], out["geometry_note"][:80])

    # 进给期：保持原语义
    c2 = _ctl("feed", "FEED")
    out2 = c2._snapshot_geometry({"phase": "FEED"})
    t2 = out2["tunnel"]
    ck("R102 进给期 remaining_mm 仍是距计划深度",
       t2["remaining_mm"] == round(77.611 - (-82.703), 3)
       and t2["to_approach_mm"] is None, t2)
    ck("R103 进给期说明指向 remaining_mm",
       "remaining_mm" in out2["geometry_note"], out2["geometry_note"][:80])

    # B：关于告警的告警不开单，也不锁停
    for kind in ("advisory_warnings_open", "advisory_recurrence", "warnings_open"):
        c3 = _ctl()
        rep = {"anomaly": {"level": "WATCH", "kind": kind,
                           "detail": "warn-008/009 仍以 advisory 开着"}}
        c3._handle_anomaly(10.0, rep)
        ck("R104 WATCH/%s ⇒ 不开单" % kind,
           len(c3.bus.open_warns()) == 0 and c3.anomaly_meta_ignored == 1,
           (c3.bus.open_warns(), c3.anomaly_meta_ignored))

    c4 = _ctl()
    c4._request_stop = lambda *a, **k: setattr(c4, "_stopped", True)
    c4._on_locked = lambda now: setattr(c4, "_locked", True)
    handled = c4._handle_anomaly(11.0, {"anomaly": {
        "level": "ALARM", "kind": "advisory_recurrence",
        "detail": "未闭环 advisory 达 9 条"}})
    ck("R105 ALARM 级的'告警未闭环'也不许停机",
       handled is False and not getattr(c4, "_stopped", False)
       and c4.anomaly_meta_ignored == 1,
       (handled, getattr(c4, "_stopped", None)))

    c5 = _ctl()
    c5._handle_anomaly(12.0, {"anomaly": {
        "level": "WATCH", "kind": "evidence_mismatch",
        "detail": "位姿与批次时刻不一致"}})
    ck("R106 现场类异常照常进收件箱（没有一刀切）",
       len(c5.bus.open_warns()) == 1 and c5.anomaly_meta_ignored == 0,
       c5.bus.open_warns())
    c7 = _ctl()
    c7._handle_anomaly(14.0, {"anomaly": {"level": "WATCH",
                                          "kind": "advisory_warnings_open",
                                          "detail": "x"}})
    _ev7 = c7.rt.log.pick("R4_ANOMALY_META_IGNORED")
    ck("R107 驳回留痕带序号与当前未闭环单数",
       bool(_ev7) and _ev7[-1].get("n") == 1 and _ev7[-1].get("open_warns") == 0,
       _ev7)
    c6 = _ctl()
    c6._handle_anomaly(13.0, {"anomaly": {"level": "WATCH",
                                          "kind": "advisory_warnings_open",
                                          "detail": "x"}})
    ck("R108 驳回事件里写明为什么不开单",
       any("不再开单" in str(r.get("why"))
           for r in c6.rt.log.pick("R4_ANOMALY_META_IGNORED")),
       c6.rt.log.pick("R4_ANOMALY_META_IGNORED"))


def main():
    t_partial_expiry()
    t_fail_edge()
    t_base_rotation()
    t_reg_version_binding()
    t_ik_gate()
    t_drain_timeout()
    t_planner_null_node()
    t_latency_binding()
    t_static_frames()
    t_step_compensation()
    t_grant_ttl_guard()
    t_snapshot_and_meta()
    t_replay_and_index()
    print("")
    print("=" * 56)
    if N["bad"]:
        print("FAILED %d / %d" % (N["bad"], N["ok"] + N["bad"]))
        for f in FAILS:
            print("  - %s" % f)
        return 1
    print("ALL PASS（%d 条断言）" % N["ok"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
