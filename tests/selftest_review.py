# -*- coding: utf-8 -*-
"""针对《ACL H2v3 架构审查与修改建议》逐条反例回归。

这个文件的存在理由很具体：审查文档里每一条断言，都有一种"旧实现会通过、
新实现必须失败"的输入。把这些输入固化成断言，修改才算落地，而不是靠读代码。

覆盖：
  §2.1 间隙测距对象        §2.2 器械长度改半径
  §2.3 预配准与独立核验    §2.4 视觉回包漏收
  §2.5 复观跨批次拼视角    §3   阶段图捷径 / 规划器上下文 / 授权绑动作
  §3   长段占循环          §3   CT 计划两种表示 / 基座变换 / 隧道终止 / 版本贯穿
  §4   配置重复字段 / 语法

不依赖网络，不依赖模型；需要 MuJoCo 的条目在缺库时跳过并明说。
"""
import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import ast
import copy
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

N = {"ok": 0, "bad": 0, "skip": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
        print("  ok   %s" % name)
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))
        print("  FAIL %s %s" % (name, extra))


def skip(name, why):
    N["skip"] += 1
    print("  skip %s（%s）" % (name, why))


def head(t):
    print("== %s" % t)


def _log():
    class _L(object):
        def write(self, *a, **k):
            pass
    return _L()


class _Pose(object):
    valid = True
    seq = 1
    age_s = 0.05
    capture_wall = 0.0
    # 位姿自报版本：授权层在签授权 / 提交段 / 段内复核三处核对（复审第四轮 §4）
    reg_version = 1
    calib_rev = None

    def __init__(self, age_s=None, capture_wall=None):
        if age_s is not None:
            self.age_s = float(age_s)
        if capture_wall is not None:
            self.capture_wall = float(capture_wall)


def _scene_xml():
    return HERE.parents[2] / "11" / "universal_robots_ur5e" / "_acl90s_base.xml"


class _SceneStub(object):
    """只为 bone_clearance_mm 提供它真正用到的字段。"""

    def __init__(self, model, data, gids, shift=None):
        import mujoco
        self.model, self.data = model, data
        self.knee_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "knee")
        self.clearance_gids = list(gids)
        self._shift = np.zeros(3) if shift is None else np.asarray(shift, float)

    def knee_pose_from_ct(self, R, x):
        return np.asarray(R, float), np.asarray(x, float) + self._shift


# ─────────────────────── §2.1 间隙测距对象 ─────────────────────── #
def t_clearance():
    head("§2.1 间隙测距对象")
    import h3_core as C
    try:
        import mujoco
    except Exception as exc:                                   # pragma: no cover
        skip("间隙测距", "没有 mujoco：%s" % exc)
        return
    xml = _scene_xml()
    if not xml.is_file():
        skip("间隙测距", "场景 XML 不在：%s" % xml)
        return
    m, _d = C.H.load_model(str(xml))
    names = C.clearance_geom_names()
    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in names]
    ck("默认场景的四个解剖几何体都解析得到",
       len(names) == 4 and all(g >= 0 for g in gids),
       "names=%s gids=%s" % (list(names), gids))
    ck("没有任何名字以 knee_g 开头（旧前缀筛选命中 0 个）",
       not any(str(n).startswith("knee_g") for n in names))


def t_clearance_unavailable():
    head("§2.1 距离不可用要返回 None，不是 inf")
    import h3_core as C
    import h3_exec as X
    try:
        import mujoco
    except Exception:                                          # pragma: no cover
        skip("间隙不可用", "没有 mujoco")
        return
    xml = _scene_xml()
    if not xml.is_file():
        skip("间隙不可用", "场景 XML 不在")
        return
    m, d = C.H.load_model(str(xml))
    C.H.apply_instrument(m, d)
    C.apply_instrument_shape(m, d, 60.0, radius_mm=C.H.DRILL_D_MM / 2000.0)
    gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
            for n in C.clearance_geom_names()]
    R = np.eye(3)
    x = np.asarray(m.body_pos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "knee")],
                   float)
    v = X.bone_clearance_mm(_SceneStub(m, d, gids), R, x)
    ck("默认场景给出有限距离（旧实现恒为 inf）",
       v is not None and np.isfinite(v), "v=%r" % (v,))
    ck("空名单 ⇒ None（不可用）", X.bone_clearance_mm(_SceneStub(m, d, []), R, x) is None)
    far = _SceneStub(m, d, gids, shift=[50.0, 0.0, 0.0])
    ck("几何体全在测距上限外 ⇒ None（不当作很远）",
       X.bone_clearance_mm(far, R, x) is None)


def t_clearance_startup():
    head("§2.1 启动检查：声明了但解析不到就必须拒绝启动")
    import h3_core as C
    try:
        import mujoco  # noqa: F401
    except Exception:                                          # pragma: no cover
        skip("启动检查", "没有 mujoco")
        return
    xml = _scene_xml()
    if not xml.is_file():
        skip("启动检查", "场景 XML 不在")
        return
    m, d = C.H.load_model(str(xml))

    class _Probe(C.Scene):
        def __init__(self, model, names):                      # 绕开完整构造
            self.model, self.data = model, d
            try:
                self.clearance_gids, self.clearance_report = \
                    self._resolve_clearance_geoms(names)
                self._probe_err = None
            except RuntimeError as exc:
                self.clearance_gids, self.clearance_report = [], None
                self._probe_err = str(exc)

    ok = _Probe(m, C.CLEARANCE_GEOMS)
    ck("四个都在 ⇒ 通过并给出 report",
       ok._probe_err is None and ok.clearance_report["ok"]
       and ok.clearance_report["n"] == 4)
    bad = _Probe(m, ("femur_geom", "no_such_geom"))
    ck("缺一个 ⇒ 拒绝启动并点出缺失名称",
       bad._probe_err is not None and "no_such_geom" in bad._probe_err,
       str(bad._probe_err)[:80])


# ─────────────────────── §2.2 器械形状 ─────────────────────── #
def t_instrument():
    head("§2.2 器械半径不被长度覆盖")
    import h3_core as C
    try:
        import mujoco
    except Exception:                                          # pragma: no cover
        skip("器械形状", "没有 mujoco")
        return
    xml = _scene_xml()
    if not xml.is_file():
        skip("器械形状", "场景 XML 不在")
        return
    m, d = C.H.load_model(str(xml))
    C.H.apply_instrument(m, d)
    info = C.apply_instrument_shape(m, d, 60.0, radius_mm=C.H.DRILL_D_MM / 2000.0)
    chk = C.instrument_consistency(m, d, 60.0, C.H.DRILL_D_MM / 2.0)
    ck("改长度后半径保持申请值", abs(info["radius_mm"] - C.H.DRILL_D_MM / 2.0) < 1e-6,
       "r=%s" % info["radius_mm"])
    ck("几何远端落在针尖上（tip_err≈0）", chk["tip_err_mm"] <= 0.01,
       "tip_err=%s" % chk["tip_err_mm"])
    ck("自检通过", bool(chk["ok"]))

    m2, d2 = C.H.load_model(str(xml))
    C.H.apply_instrument(m2, d2)
    gid = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_GEOM, "needle_geom")
    sid = mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_SITE, "needle_tip")
    m2.geom_size[gid] = [0.03, 0.0, 0.0]
    m2.site_pos[sid] = [0.0, 0.0, 0.06]
    mujoco.mj_forward(m2, d2)
    bad = C.instrument_consistency(m2, d2, 60.0, C.H.DRILL_D_MM / 2.0)
    ck("旧实现（半径 30 mm / 半高 0）被自检判失败",
       (not bad["ok"]) and abs(bad["radius_mm"] - 30.0) < 1e-6,
       "ok=%s r=%s" % (bad["ok"], bad["radius_mm"]))


# ─────────────────────── §2.3 预配准 ─────────────────────── #
def t_prereg_gate():
    head("§2.3 Q 缺失时不得放行首次接近")
    import h6_registration as RG
    reg = RG.Registration(reg_version=1, calib_rev=1)
    reg.valid = True
    reg.independent = False
    reg.reason = "Q_UNAVAILABLE"
    ck("valid=True 但 independent=False 是可能的（这正是漏洞来源）",
       bool(reg.valid) and not bool(reg.independent))
    src = _H4B.find_src_file("h3_run.py").read_text(encoding="utf-8")
    ck("h3_run 里 prereg_done 只在 independent 为真时置位",
       '_indep = bool(getattr(_reg, "independent", False))' in src
       and "if not _indep:" in src)
    ck("Q 缺失时 q_err_mm 记 null（不是 0.0）",
       "q_err_mm=(None if _qerr is None" in src)
    ck("预定位被推迟到独立核验之后",
       "PREPOSITION_DEFERRED" in src and "self._begin_preposition(est)" in src)
    au = _H4B.find_src_file("h3_auth.py").read_text(encoding="utf-8")
    ck("预定位走同一个授权入口",
       'phase": "PREPOSITION"' in src and "KIND_FOR_PHASE" in au)


# ─────────────────────── §2.4 视觉回包 ─────────────────────── #
def t_vision_collect():
    head("§2.4 先收已有结果，再决定要不要发新的")
    import threading
    import h4_controller as R4
    src = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    i = src.find("def _vision_poll")
    j = src.find("def _vision_collect", i)
    body = src[i:j] if i >= 0 and j > i else ""
    ck("_vision_poll 里先调 _vision_collect",
       body.find("self._vision_collect(now)") >= 0
       and body.find("self._vision_collect(now)")
       < body.find("if self.vision_inflight is not None"))
    ck("点名只在真正发出后才清除",
       "self.vision_wanted = False" in body
       and body.rfind("self.vision_wanted = False") > body.find("_vision_start"))

    class _Sup(object):
        mode = "vision"
        period_s = 5.0
        next_at = 0.0
        n_ticks = 0

        def due(self, now):
            return False                     # 冷却：本轮不该发新请求

        def record(self, level, reply, now, ctx):
            self.recorded = (level, reply)

    class _Stub(object):
        pass

    c = _Stub()
    c.rt = _Stub()
    c.rt.cfg = _Stub()
    c.rt.cfg.vision_on_demand = True
    c.rt.busy = {"exec": False}
    c.rt.auth = _Stub()
    c.rt.auth.phase = "ALIGN"
    c.rt.log = _log()
    c.supervisor = _Sup()
    c.vision_wanted = False                # 没人点名
    ev = threading.Event()
    ev.set()
    c.vision_inflight = {"vrid": "req-vision-001", "ctx": {}, "picks": [],
                         "done": ev, "level": "WARN",
                         "reply": {"level": "WARN", "reason": "冻结帧"},
                         "error": None, "meta": None, "raw": None,
                         "sent_wall": 1.0}
    c.round_got = set()
    c._vision_apply = lambda level, reply, now, picks: setattr(c, "applied", level)
    c._vision_collect = lambda now: R4.H4Controller._vision_collect(c, now)
    c._trace_end = lambda *a, **k: None
    R4.H4Controller._vision_poll(c, 2.0)
    ck("冷却中且没人点名时，已返回的 WARN 仍被收下",
       getattr(c, "applied", None) == "WARN" and c.vision_inflight is None,
       "applied=%r inflight=%r" % (getattr(c, "applied", None), c.vision_inflight))


# ─────────────────────── §2.5 复观证据 ─────────────────────── #
def t_recheck_single_batch():
    head("§2.5 两个无效批次不能拼出一次复核通过")
    import h4_controller as R4

    class _Auth(object):
        reg_version = 1

    class _RT(object):
        pass

    inst = object.__new__(R4.H4Controller)
    inst.rt = _RT()
    inst.rt.auth = _Auth()
    inst.rt.log = _log()
    inst.last_recheck_req = {"request_id": "req-recheck-001", "after_wall": 10.0,
                             "cams": ["fixed_a", "fixed_b", "fixed_c"],
                             "reg_version": 1}
    snap = {"batches": [
        {"batch_id": "batch-001", "valid": False, "reason": "仅 A/B 两视角",
         "capture_wall": 9.0, "reg_version": 1,
         "cams_seen": ["fixed_a", "fixed_b"], "n_markers": 3, "q_independent": False},
        {"batch_id": "batch-002", "valid": False, "reason": "仅 C 一视角",
         "capture_wall": 11.0, "reg_version": 1,
         "cams_seen": ["fixed_c"], "n_markers": 2, "q_independent": False},
    ]}
    rec = {"recheck_parent": "req-recheck-001", "reg_version": 1,
           "recheck_after_wall": 10.0,
           "recheck_cams": ["fixed_a", "fixed_b", "fixed_c"]}
    out = R4.H4Controller._bind_recheck(
        inst, {"status": "VERIFIED", "evidence_ids": ["batch-001", "batch-002"]},
        rec, snap)
    ck("并集不再被当成三视角齐全", not out["evidence_single_batch_ok"],
       "cams=%s cap=%s" % (out["cams_seen"], out["evidence_capture_wall"]))
    ck("没有单批合格时 cams_seen 为空", out["cams_seen"] == [])
    ck("没有单批合格时采集时刻为 None（不留合成的新鲜数）",
       out["evidence_capture_wall"] is None)
    ck("逐批缺陷都记账", len(out["evidence_batches"]) == 2
       and all(not r["ok"] for r in out["evidence_batches"]))

    good = {"batches": [{"batch_id": "batch-003", "valid": True, "reason": "",
                         "capture_wall": 12.0, "reg_version": 1,
                         "cams_seen": ["fixed_a", "fixed_b", "fixed_c"],
                         "n_markers": 4, "q_independent": True}]}
    out2 = R4.H4Controller._bind_recheck(
        inst, {"status": "VERIFIED", "evidence_ids": ["batch-003"]}, rec, good)
    ck("一份合格的新批次能通过", out2["evidence_single_batch_ok"]
       and out2["evidence_capture_wall"] == 12.0)


# ─────────────────────── §3 阶段图 ─────────────────────── #
def t_workflow():
    head("§3 阶段图：捷径与按名跳转")
    import h6_workflow as WF
    plan = WF.sample_reference("align_recheck")
    v = WF.validate(plan, WF.ACTIONS, WF.REQUIRED["align_recheck"])
    ck("参考图本身合法", v.ok, str(v.issues[:3]))

    bad = copy.deepcopy(plan)
    for n in bad.nodes:
        if n["id"] == "align":
            n["on_success"] = "done"
    vb = WF.validate(bad, WF.ACTIONS, WF.REQUIRED["align_recheck"])
    ck("节点齐全但有 align→done 捷径 ⇒ 拒收",
       (not vb.ok) and any("SHORTCUT_PATH" in i for i in vb.issues),
       str(vb.issues[:3]))

    r = WF.FlowRunner(plan)
    r.cur = "hold"
    node, why = r.advance("REOBSERVE", False)      # on_success->verify, on_fail->reob
    ck("HOLD 节点上 REOBSERVE 报失败 ⇒ 只能走 on_fail",
       why.upper() == "ON_FAIL" and node == "reob", "%s %s" % (node, why))
    r2 = WF.FlowRunner(plan)
    r2.cur = "hold"
    node2, why2 = r2.advance("HOLD", False)
    ck("HOLD 报失败 ⇒ 走 on_fail(reob)", node2 == "reob" and why2 == "FAIL")
    ck("失败不计入 succeeded", r2.succeeded == set())

    r3 = WF.FlowRunner(plan)
    r3.advance("ALIGN", True)
    ck("ALIGN 成功后记入 succeeded", "align" in r3.succeeded and r3.cur == "hold")
    miss = r3.completed(WF.REQUIRED["align_recheck"])
    ck("完成判据会点出还没走完的阶段",
       set(miss) == {"hold", "verify"}, str(miss))

    r4 = WF.FlowRunner(plan)
    r4.cur = "hold"
    node4, why4 = r4.advance("REOBSERVE", None)
    ck("进行中的动作不移动游标", node4 == "hold" and why4 == "PENDING")


def t_task_actions():
    head("§3 规划器上下文：任务级动作集合")
    import h6_workflow as WF
    a_recheck = WF.task_actions("align_recheck")
    ck("align_recheck 的动作集合不含 FEED/ENTRY/WITHDRAW",
       not ({"FEED", "ENTRY", "WITHDRAW"} & set(a_recheck)), str(a_recheck))
    ck("align_recheck 的动作集合含 ALIGN/HOLD/REOBSERVE/DONE",
       {"ALIGN", "HOLD", "REOBSERVE", "DONE"} <= set(a_recheck), str(a_recheck))
    a_tunnel = WF.task_actions("tunnel_sim")
    ck("tunnel_sim 的动作集合含 FEED/ENTRY/WITHDRAW",
       {"FEED", "ENTRY", "WITHDRAW"} <= set(a_tunnel), str(a_tunnel))
    ck("全局 ACTIONS 与任务动作集合不是同一个东西",
       set(WF.ACTIONS) != set(a_recheck))


# ─────────────────────── §3 授权 ─────────────────────── #
def t_auth_kind():
    head("§3 授权绑定动作类型 / 凭证消费时机")
    import h3_auth as A
    au = A.Authority(_log(), max_pose_age_s=5.0, grant_ttl_s=30.0)
    r = au.new_decision({"intent_id": "i-align", "phase": "ALIGN"}, 0.0, _Pose(), 0.0)
    ck("ALIGN 意图拿到授权", r["ok"])
    bad = au.submit(lambda sid, g, p, now: A.Segment(
        sid, g.grant_id, g.rev_epoch, [0] * 6, [0] * 6, [0, 0, 0], [0, 0, 1],
        p.seq, p.age_s, now, kind="entry"), _Pose(), 0.1)
    ck("ALIGN 授权不接受 entry 类型的段",
       (not bad["ok"]) and "KIND_PHASE_MISMATCH" in str(bad.get("reason")),
       str(bad.get("reason")))
    ck("被拒的提交不消耗凭证", "i-align" not in au.consumed)
    ok = au.submit(lambda sid, g, p, now: A.Segment(
        sid, g.grant_id, g.rev_epoch, [0] * 6, [0] * 6, [0, 0, 0], [0, 0, 1],
        p.seq, p.age_s, now, kind="align"), _Pose(), 0.2)
    ck("正确类型的段提交成功", ok["ok"])
    ck("首次提交成功才写进 consumed", "i-align" in au.consumed)
    ck("同一意图再决策被去重",
       not au.new_decision({"intent_id": "i-align", "phase": "ALIGN"},
                           0.3, _Pose(), 0.3)["ok"])

    au2 = A.Authority(_log(), max_pose_age_s=5.0, grant_ttl_s=30.0)
    au2.new_decision({"intent_id": "i-feed", "phase": "FEED"}, 0.0, _Pose(), 0.0)
    au2.submit(lambda *a: None, _Pose(capture_wall=-99.0), 0.1)   # 位姿过旧 ⇒ 拒
    ck("首段被拒后凭证没被烧掉", "i-feed" not in au2.consumed)
    ok2 = au2.submit(lambda sid, g, p, now: A.Segment(
        sid, g.grant_id, g.rev_epoch, [0] * 6, [0] * 6, [0, 0, 0], [0, 0, 1],
        p.seq, p.age_s, now, kind="feed"), _Pose(), 0.2)
    ck("重试提交能成功", ok2["ok"])


# ─────────────────────── §3 长段 ─────────────────────── #
def t_segment_budget():
    head("§3 长段：段内交还控制权 + 墙钟上限")
    src = _H4B.find_src_file("h3_exec.py").read_text(encoding="utf-8")
    ck("run_segment 支持 on_yield", "on_yield" in src and "on_yield(now, seg)" in src)
    ck("段有墙钟上限并会中止", "SEGMENT_BUDGET" in src)
    ck("记录段的让开延迟", "stop_to_abort_s" in src)
    src2 = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    ck("段内只回收、不发起新请求", "def pump_inside_segment" in src2)
    src3 = _H4B.find_src_file("h3_run.py").read_text(encoding="utf-8")
    ck("执行器拿到 on_yield 与 max_s",
       "on_yield=self._segment_yield" in src3 and "segment_max_s" in src3)


# ─────────────────────── §3 CT 计划 ─────────────────────── #
def t_case_plan():
    head("§3 CT 计划：两种表示等价 / 坏输入不就绪")
    import json
    import h6_case_plan as CP
    mk = HERE.parents[1] / "markers_acl90s.json"
    if mk.is_file():
        cfg = json.loads(mk.read_text(encoding="utf-8"))
        cfg = {"frame": cfg.get("frame", "CT"), "units": cfg.get("units", "m"),
               "entry": cfg["entry"], "dir": cfg["dir"],
               "target_line_len_mm": cfg["target_line_len_mm"],
               "markers": cfg["markers"]}
    else:
        cfg = {"frame": "CT", "units": "m",
               "entry": [0.470081, 0.381446, 0.442076],
               "dir": [-0.773404, 0.439617, 0.456709],
               "target_line_len_mm": 77.6108,
               "markers": {"M1": [0.426, 0.438, 0.447], "M2": [0.430, 0.445, 0.452],
                           "M3": [0.421, 0.441, 0.449], "M4": [0.428, 0.437, 0.443]}}
    e = np.asarray(cfg["entry"], float)
    u = np.asarray(cfg["dir"], float)
    u = u / np.linalg.norm(u)
    Ln = float(cfg["target_line_len_mm"]) / 1000.0
    ex = e + u * Ln

    a = copy.deepcopy(cfg)
    a.pop("dir", None)
    a.pop("target_line_len_mm", None)
    a["exit"] = ex.tolist()
    a["depth_m"] = Ln
    pa = CP.build(a)
    ta = pa.targets_ct()
    ck("只给入口+终点也能就绪", pa.ready, str(pa.issues))

    b = copy.deepcopy(cfg)
    b.pop("target_line_len_mm", None)
    b["depth_m"] = Ln
    pb = CP.build(b)
    tb = pb.targets_ct()
    ck("入口+方向+深度也能就绪", pb.ready, str(pb.issues))
    ck("两种写法推出同一个方向/终点/接近点",
       np.linalg.norm(pa.dir_ct - pb.dir_ct) < 1e-9
       and np.linalg.norm(ta["end"] - tb["end"]) < 1e-9
       and np.linalg.norm(ta["approach"] - tb["approach"]) < 1e-9)

    c = copy.deepcopy(cfg)
    c["dir"] = [0, 0, 0]
    c.pop("target_line_len_mm", None)
    c["depth_m"] = Ln
    pc = CP.build(c)
    ck("正深度配零方向 ⇒ 未就绪", (not pc.ready) and "ZERO_DIRECTION" in pc.issues)

    pd = CP.build(copy.deepcopy(cfg), approach_m=float("nan"))
    ck("非有限退距 ⇒ 未就绪", (not pd.ready) and "BAD_APPROACH" in pd.issues)

    pe = CP.build(copy.deepcopy(cfg), approach_m=float("inf"))
    ck("无限退距 ⇒ 未就绪", (not pe.ready) and "BAD_APPROACH" in pe.issues)

    f = copy.deepcopy(cfg)
    f.pop("dir", None)
    f.pop("target_line_len_mm", None)
    f["exit"] = f["entry"]
    pf = CP.build(f)
    ck("入口==终点 ⇒ 未就绪", (not pf.ready) and "ENTRY_EQUALS_EXIT" in pf.issues)

    g = copy.deepcopy(cfg)
    g.pop("target_line_len_mm", None)
    g["depth_m"] = 0.0
    pg = CP.build(g)
    ck("零长度 ⇒ 未就绪", (not pg.ready) and "ZERO_LENGTH" in pg.issues)
    ck("未就绪时目标全为 None", all(v is None for v in pc.targets_ct().values()))


def t_base_frame():
    head("§3 基座变换：目标/轨道/撤回同一个变换")
    src = _H4B.find_src_file("h3_run.py").read_text(encoding="utf-8")
    ck("统一入口 bone_to_base 存在", "def bone_to_base" in src)
    i_p = src.find("def target_now")
    i_t = src.find("def track_state")
    ck("target_now 走 bone_to_base",
       "T_B_CT = self.bone_to_base(R, x)" in src[i_p:i_p + 2500])
    ck("track_state 走 bone_to_base",
       "T_B_CT = self.bone_to_base(pose.R, pose.x)" in src[i_t:i_t + 1200])
    h4 = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    i_w = h4.find("def _withdraw_step")
    ck("撤回走 bone_to_base",
       "T_B_CT = rt.bone_to_base(pose.R, pose.x)" in h4[i_w:i_w + 1200])

    import h3_run as R3

    class _Case(object):
        def targets_ct(self):
            return {"entry": np.array([0.02, -0.02, -0.06]),
                    "end": np.array([0.01, 0.0, 0.0]),
                    "approach": np.array([0.1, 0.0, 0.0]),
                    "dir": np.array([-1.0, 0.0, 0.0])}

    rt = type("RT", (), {})()
    rt.cfg = type("C", (), {"limits": type("L", (), {"follow_tol_mm": 1.5,
                                                      "follow_tol_deg": 1.0,
                                                      "max_pose_age_s": 2.0})(),
                            "target_update": "follow"})()
    rt.case = _Case()
    rt.plan = {"p_appr_B": np.array([0.1, 0.0, 0.0]),
               "d_B": np.array([-1.0, 0.0, 0.0]),
               "R0": np.eye(3), "x0": np.zeros(3)}
    rt.scene = type("S", (), {"base_in_S": np.eye(4)})()
    rt.T0_est = None
    rt.log = _log()
    rt.auth = type("A", (), {"phase": "ALIGN"})()
    rt._truth_fallback_logged = True
    pose = type("P", (), {"R": np.eye(3), "x": np.zeros(3)})()
    rt.bone_to_base = lambda R, x: R3.Runtime.bone_to_base(rt, R, x)
    p0, _d0 = R3.Runtime.target_now(rt, pose)
    rt.scene.base_in_S = np.eye(4)
    rt.scene.base_in_S[:3, 3] = [0.1, 0.0, 0.0]
    p1, _d1 = R3.Runtime.target_now(rt, pose)
    ck("基座平移 100 mm ⇒ 目标同步平移 100 mm",
       abs(np.linalg.norm(p1 - p0) - 0.1) < 1e-9,
       "delta=%.4f" % np.linalg.norm(p1 - p0))


def t_tunnel_terms():
    head("§3 隧道：制动区可结束 / 撤回不改朝向")
    h4 = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
    ck("制动区内有收尾转移（不再空转）",
       "FEED_BRAKE_ZONE" in h4 and "FINAL_MOVE_IN_BRAKE_ZONE" in h4)
    ck("空转会留痕而不是静默返回", "FEED_STALL" in h4)
    i_w = h4.find("def _withdraw_step")
    seg = h4[i_w:i_w + 1600]
    # 撤回分段后变量改名成 d_B，但"用 +dir 而不是 -dir"这条不变
    ck("撤回目标轴保持朝前（不是反向）",
       'R_B_CT @ t["dir"]' in seg and '-(R_B_CT @ t["dir"])' not in seg)


def t_version():
    head("§3 版本贯穿")
    src = _H4B.find_src_file("h3_run.py").read_text(encoding="utf-8")
    ck("导航侧版本与授权侧同源（不再写 0）",
       "self.nav.reg_version_in = self.auth.reg_version" in src)
    ck("批次记录取估计自带的版本",
       '_rv = getattr(getattr(est, "reg", None), "reg_version", None)' in src)
    ck("版本不一致会留痕", "BATCH_VERSION_MISMATCH" in src)
    ck("--calib-bump-at 有消费点",
       "_bump_calibration" in src and "CALIB_REV_CHANGED" in src)
    au = _H4B.find_src_file("h3_auth.py").read_text(encoding="utf-8")
    ck("授权侧保留配置原值以便报告", "max_frame_age_cfg" in au)


# ─────────────────────── §4 可复现性 ─────────────────────── #
def t_package():
    head("§4 交付包可复现性")
    import dataclasses
    import h3_config as C
    flds = [f.name for f in dataclasses.fields(C.Limits)]
    ck("Limits 没有重复字段", len(flds) == len(set(flds)))
    ck("r5 预设的有效 feed_seg_mm 明确为 10 mm",
       abs(float(C.preset("r5").limits.feed_seg_mm) - 10.0) < 1e-9)

    base_src = (HERE.parents[1] / "base.py").read_text(encoding="utf-8")
    ck("base.py 不再写死盘符路径",
       'P1 = Path(os.environ.get("P1_ROOT")' in base_src
       and "sys.path.insert(0, str(P1))" in base_src)
    ck("base.py 的旧 env_m1 是可选依赖", "env_m1 = None" in base_src)
    vk = (HERE.parents[1] / "viewkit.py").read_text(encoding="utf-8")
    ck("viewkit.py 不再写死项目2 路径",
       "PROJ2_DIR" in vk and 'sys.path.insert(0, r"F:' not in vk)
    ck("viewkit.py 缺 render_views 时能 import 且用时报错",
       "render_views = None" in vk and "需要项目2 的 render_views" in vk)
    h1 = HERE.parents[1] / "results" / "H1_V3" / "h1_v3.py"
    h1txt = h1.read_text(encoding="utf-8")
    ck("h1_v3 不再无条件覆盖 V2_XML_OUT",
       'if not os.environ.get("V2_XML_OUT"):' in h1txt)
    ek = (HERE.parents[1] / "expkit.py").read_text(encoding="utf-8")
    ck("expkit 密钥改为调用时读取", "def api_key()" in ek and 'KEY = ""' in ek)
    lm = (HERE.parents[1] / "llm.py").read_text(encoding="utf-8")
    ck("llm 密钥改为调用时读取", "def api_key()" in lm and 'API_KEY = ""' in lm)

    av = HERE.parents[1] / "analysis" / "analyze_v4.py"
    try:
        ast.parse(av.read_text(encoding="utf-8"))
        ast_ok = True
    except SyntaxError:
        ast_ok = False
    ck("analyze_v4.py 语法正确（原来两条赋值挤在一行）", ast_ok)

    # 仓库里没有 requirements.txt，交付包根有；两处都找一遍再判。
    req = None
    for up in (HERE.parents[2], HERE.parents[3] if len(HERE.parents) > 3 else HERE.parents[2]):
        cand = up / "requirements.txt"
        if cand.is_file():
            req = cand
            break
    if req is not None:
        txt = req.read_text(encoding="utf-8").lower()
        ck("requirements 覆盖活动链路的第三方依赖",
           all(k in txt for k in ("mujoco", "numpy", "pillow", "matplotlib",
                                  "scipy", "httpx")), txt[:120].replace("\n", " "))
    else:
        skip("requirements 覆盖检查", "这里没有 requirements.txt（在包根）")


DATA = {
    "clearance": t_clearance,
    "clearance_unavailable": t_clearance_unavailable,
    "clearance_startup": t_clearance_startup,
    "instrument": t_instrument,
    "prereg": t_prereg_gate,
    "vision": t_vision_collect,
    "recheck": t_recheck_single_batch,
    "workflow": t_workflow,
    "task_actions": t_task_actions,
    "auth": t_auth_kind,
    "segment": t_segment_budget,
    "case_plan": t_case_plan,
    "base_frame": t_base_frame,
    "tunnel": t_tunnel_terms,
    "version": t_version,
    "package": t_package,
}


def main():
    only = sys.argv[1:] or list(DATA)
    for key in only:
        fn = DATA.get(key)
        if fn is None:
            print("未知分组 %s" % key)
            continue
        try:
            fn()
        except Exception as exc:
            import traceback
            N["bad"] += 1
            FAILS.append("%s 抛异常 %s: %s" % (key, type(exc).__name__, exc))
            print("  FAIL %s 抛异常" % key)
            traceback.print_exc()
    print("=" * 56)
    if N["bad"]:
        print("FAILED %d / %d（跳过 %d）" % (N["bad"], N["ok"] + N["bad"], N["skip"]))
        for f in FAILS:
            print("  - %s" % f)
        return 1
    print("ALL PASS（%d 条断言，跳过 %d）" % (N["ok"], N["skip"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
