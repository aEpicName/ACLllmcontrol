# -*- coding: utf-8 -*-
"""R5 审查回归：把外部审查报告里的每一条固化为断言。

不含仿真、不联网。用真实归档数字做负例（三条"复观证据早于请求"的旧运行），
其余用最小替身驱动。
"""
import io
import json
import sys
import tempfile
from pathlib import Path

# ── 归档前置检查（架构审查 §4）──────────────────────────────────
# 本文件有相当一部分断言要读历史归档 runs/<name>/。交付包/新目录里没有 runs/，
# 强行跑只会得到 FileNotFoundError —— 那是"缺历史数据"，不是"代码坏了"。
# 这里整份跳过，并给出退出码 3（既非通过也非失败），绝不打印 ALL PASS。
_NEED = ("runs/r5_fix_c_vision", "runs/r5_fix_d_recoverable")
_missing = [p for p in _NEED if not Path(p).exists()]
if _missing:
    print("SKIP 需要历史归档，本目录没有：%s" % ", ".join(_missing))
    print("      换到带 runs/ 的项目目录再跑；这不代表代码有问题。")
    raise SystemExit(3)

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h4_agents as A4
import h4_bus as B4
import h4_controller as R4C
import h5_replay as R5R
import h5_trace as T

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
    else:
        N["bad"] += 1
        FAILS.append("%s %s" % (name, extra))


class StubLog(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(kw, event=event))


class StubClock(object):
    def __init__(self):
        self.t = 0.0
        self.sim = 0.0

    def wall(self):
        return self.t


class StubAuth(object):
    def __init__(self):
        self.reg_version = 1
        self.rev_epoch = 1
        self.stop_lock = {"latched": False}
        self.grant = None
        self.phase = "ALIGN"

    def revoke(self, *a, **k):
        self.grant = None

    def stop_latched(self):
        return False


class StubRT(object):
    def __init__(self):
        self.log = StubLog()
        self.auth = StubAuth()
        self.recheck = {}
        self.hold_s = 0.0
        self.hold_since = None
        self.entry_proof = None
        self.reached_target = False
        self.last_motion_end_wall = None

    def track_state(self):
        return None

    def in_band(self, now):
        return False


def make_ctrl(req=None):
    """绕过 __init__ 造一个只够测 _accept_recheck 的控制器。"""
    c = R4C.H4Controller.__new__(R4C.H4Controller)
    c.rt = StubRT()
    c.last_recheck_req = req
    return c


# ── 审查第 3 条：总线四道校验 ─────────────────────────────── #
bus = B4.Bus(StubLog(), StubClock())


def try_post(role, deadline, post_at, reply, source=None, rid=None):
    rid = rid or bus.submit(role, {}, 0.0, deadline)
    ok = bus.post(rid, dict(reply, request_id=rid), post_at,
                  source=source or role)
    return rid, ok


rid, ok = try_post("orchestrator", 3.0, 3.1, {"action": "DONE"})
ck("B01 迟于截止拒收", ok is False and bus.n_late >= 1)
_late = bus.collect(rid, 3.2)
ck("B02 迟到后取不到动作", (_late or {}).get("action") is None
   and (_late or {}).get("error") in (None, "TIMEOUT"), _late)
rid, ok = try_post("recheck", 5.0, 1.0, {"status": "VERIFIED"},
                   source="orchestrator")
ck("B03 错角色拒收", ok is False and bus.n_wrong_role >= 1)
rid2 = bus.submit("orchestrator", {}, 0.0, 5.0)
ok2 = bus.post(rid2, {"request_id": "req-other-999", "action": "HOLD"}, 1.0,
               source="orchestrator")
ck("B04 回包内请求号不符拒收", ok2 is False and bus.n_mismatch >= 1)
rid3 = bus.submit("align", {}, 0.0, 5.0)
bus.post(rid3, {"request_id": rid3, "status": "STABLE"}, 1.0, source="align")
dup = bus.post(rid3, {"request_id": rid3, "status": "STABLE"}, 1.1, source="align")
ck("B05 重复回包拒收", dup is False and bus.n_duplicate >= 1)
rid4 = bus.submit("align", {}, 0.0, 5.0)
ok4 = bus.post(rid4, {"request_id": rid4, "status": "STABLE"}, 2.0, source="align")
got = bus.collect(rid4, 2.5)
ck("B06 合法回包可交付", ok4 is True and (got or {}).get("status") == "STABLE")
ck("B07 角色以登记为准", (got or {}).get("role") == "align")

# ── 审查第 5 条：总控脚本只吃冻结快照 ─────────────────────── #
orch = A4.Orchestrator()
snap = {"task": {"allowed_actions": ["ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"],
                 "require_recheck": False},
        "stop_latched": False,
        "align_view": {"status": "STABLE", "evidence_ids": ["batch-001"],
                       "reason": "带内稳定"},
        "recheck_view": None, "warnings": []}
a1 = orch.script(snap)
snap2 = dict(snap)
a2 = orch.script(snap2)
ck("O01 同快照同动作", a1["action"] == a2["action"] == "DONE", a1["action"])
snap3 = dict(snap, align_view={"status": "OUT_OF_BAND", "evidence_ids": ["batch-001"],
                               "reason": "未入带"})
ck("O02 快照内对齐意见决定动作", orch.script(snap3)["action"] == "ALIGN")
ck("O03 脚本签名不含外部状态",
   list(__import__("inspect").signature(A4.Orchestrator.script).parameters) == ["self", "snap"])

# ── 审查第 2 条：复观证据绑定（用真实归档数字做负例）───────── #
CASES = [
    # run, 父请求号, after_wall, 被采纳批次, 批次采集时刻
    ("r5_a_recheck_normal", "req-orchestrator-006", 19.984, "batch-025", 17.766),
    ("r5_a_recoverable", "req-orchestrator-003", 11.266, "batch-013", 9.297),
    ("r5_a_regchange", "req-orchestrator-008", 25.531, "batch-033", 23.437),
]
for run, parent, after, batch, cap in CASES:
    req = {"request_id": parent, "after_wall": after, "reg_version": 1,
           "cams": ["fixed_b", "fixed_c"]}
    c = make_ctrl(req)
    rep = {"status": "VERIFIED", "parent_request_id": parent, "reg_version": 1,
           "evidence_capture_wall": cap, "cams_seen": ["fixed_b", "fixed_c"],
           "evidence_ids": [batch], "reason": "旧批次"}
    out = c._accept_recheck("req-recheck-001", rep, 30.0)
    ck("R01 %s 证据早于请求 -> 拒" % run, out["status"] == "INSUFFICIENT", out["status"])
    ck("R02 %s 未写入 verified" % run, not c.rt.recheck.get("verified"))

req = {"request_id": "req-orchestrator-003", "after_wall": 11.266, "reg_version": 1,
       "cams": ["fixed_b", "fixed_c"]}
c = make_ctrl(req)
rep = {"status": "VERIFIED", "parent_request_id": "req-orchestrator-002",
       "reg_version": 1, "evidence_capture_wall": 20.0,
       "cams_seen": ["fixed_b", "fixed_c"], "evidence_ids": ["batch-020"]}
ck("R03 父请求号不符 -> 拒", c._accept_recheck("x", rep, 30.0)["status"] == "INSUFFICIENT")
rep2 = dict(rep, parent_request_id="req-orchestrator-003", reg_version=99)
ck("R04 配准版本不符 -> 拒", c._accept_recheck("x", rep2, 30.0)["status"] == "INSUFFICIENT")
rep3 = dict(rep, parent_request_id="req-orchestrator-003", cams_seen=["fixed_b"])
ck("R05 双视角不齐 -> 拒", c._accept_recheck("x", rep3, 30.0)["status"] == "INSUFFICIENT")
rep4 = {"status": "VERIFIED", "parent_request_id": "req-orchestrator-003",
        "reg_version": 1, "evidence_capture_wall": 20.0,
        "cams_seen": ["fixed_b", "fixed_c"], "evidence_ids": ["batch-020"]}
out = c._accept_recheck("req-recheck-001", rep4, 30.0)
ck("R06 请求后的新证据 -> 接受", out["status"] == "VERIFIED")
ck("R07 接受后写入绑定",
   (c.rt.recheck.get("verified") or {}).get("parent_request_id") == "req-orchestrator-003")

# ── 审查第 7 条：重放缺图必须失败 ─────────────────────────── #
tmp = Path(tempfile.mkdtemp(prefix="r5_neg_"))
(tmp / "calls" / "req-vision-001" / "a01").mkdir(parents=True)
meta_src = Path("runs/r5_fix_c_vision/calls/req-vision-001/a01")
for name in ("meta.json", "input.json", "request.body.gz", "response.body.gz"):
    if (meta_src / name).is_file():
        (tmp / "calls" / "req-vision-001" / "a01" / name).write_bytes(
            (meta_src / name).read_bytes())
# 这一整块依赖历史归档 runs/r5_fix_c_vision。仓库里没有就不测，并明说原因，
# 而不是让 FileNotFoundError 把"缺历史数据"演成"代码坏了"。
_SRC_RUN = Path("runs/r5_fix_c_vision")
if not (_SRC_RUN / "calls" / "req-vision-001" / "a01" / "meta.json").is_file():
    print("  skip V01-V04 重放回归（缺历史归档 %s）" % _SRC_RUN)
    row = {"ok": False, "problems": []}
else:
    row = R5R.rebuild(str(tmp), "req-vision-001", "a01")
if (_SRC_RUN / "calls" / "req-vision-001" / "a01" / "meta.json").is_file():
    ck("V01 缺图时 ok=False", row["ok"] is False)
    ck("V02 缺图计入 problems", any("MISSING_ASSET" in p for p in row["problems"]))
    ck("V03 缺图时计数不符被记下", any("IMAGE_COUNT" in p for p in row["problems"]))
    good = R5R.rebuild("runs/r5_fix_c_vision", "req-vision-001", "a01")
    ck("V04 完整归档可重建", good["ok"] is True)
# V05：带 wire 标记的新归档必须逐字节对得上（审查第 8 条）
NEWW = Path("runs/r5_fix_g_wire")
if NEWW.is_dir():
    ids = R5R._ids(NEWW)
    strict = [R5R.rebuild(str(NEWW), r, a) for r, a in ids]
    fin = [r for r in strict if r.get("is_final_body")]
    ck("V05 新归档带 wire 标记", bool(fin) and all(
        r.get("body_matches_archive") is True for r in fin),
       [r.get("body_matches_archive") for r in fin])

# ── 审查第 8 条：目录独占与清单覆盖 ───────────────────────── #
man = json.loads(Path("runs/r5_fix_c_vision/manifest.json").read_text(encoding="utf-8"))
listed = {r["path"] for r in man["files"]}
for need in ("decisions.jsonl", "state.json", "metrics.json", "truth.jsonl",
             "truth_bone.jsonl"):
    ck("M01 清单含 %s" % need, need in listed)
ck("M02 清单用 POSIX 路径", all("\\" not in p for p in listed))
tr = T.Trace(str(Path("runs/r5_fix_c_vision")), "x", StubClock())
ck("M03 清单自检无缺口", tr.check_required() == [], tr.check_required())

# ── 审查第 9 条：遮挡必须改像素，提示里不泄漏导航标签 ───────── #
import glob as _glob
import hashlib as _hash
import os as _os


def frame_hash(run):
    out = {}
    for f in sorted(_glob.glob(str(Path(run) / "frames" / "*_fixed_b.png"))):
        out[_os.path.basename(f)] = _hash.sha256(Path(f).read_bytes()).hexdigest()
    return out


def event_count(run, name):
    p = Path(run) / "events.jsonl"
    if not p.exists():
        return 0
    return sum(1 for line in p.read_text(encoding="utf-8").splitlines()
               if line.strip() and json.loads(line).get("event") == name)


OLD = "runs/r5_a_recoverable"
NEW = "runs/r5_fix_d_recoverable"
if Path(OLD).is_dir() and Path(NEW).is_dir():
    oh, nh = frame_hash(OLD), frame_hash(NEW)
    if "batch-001_fixed_b.png" in oh and "batch-005_fixed_b.png" in oh:
        ck("C01 旧运行：正常批次与遮挡批次像素相同",
           oh["batch-001_fixed_b.png"] == oh["batch-005_fixed_b.png"])
    ck("C02 新运行：遮挡批次像素已改变",
       len({v for v in nh.values()}) >= 2, len({v for v in nh.values()}))
    ck("C03 新运行记录了像素遮挡", event_count(NEW, "OCCLUSION_PIXELS") >= 1,
       event_count(NEW, "OCCLUSION_PIXELS"))
    ck("C04 旧运行没有像素遮挡", event_count(OLD, "OCCLUSION_PIXELS") == 0)

import numpy as _np
import h4_vision_client as V9
_picks = [{"batch": {"batch_id": "batch-001", "valid": False, "n_markers": 1},
           "cams": {"fixed_b": _np.zeros((8, 8, 3), dtype="uint8")},
           "times": {"fixed_b": 1.0}, "t": 1.0}]
_txt, _imgs, _ = V9.build_request(("fixed_b",), _picks, {"motion_active": True})
ck("C05 提示里不含有效性/标记数", "有效=" not in _txt and "标记数=" not in _txt)
_txt2, _, _ = V9.build_request(("fixed_b",), _picks,
                               {"motion_active": True, "include_nav_summary": True})
ck("C06 显式打开才带导航摘要", "有效=" in _txt2 and "标记数=" in _txt2)

if Path(NEW).is_dir():
    decs = [json.loads(l) for l in (Path(NEW) / "decisions.jsonl").read_text(
        encoding="utf-8").splitlines() if l.strip()]
    ck("C07 决策带 applied_from", all(d.get("applied_from") for d in decs))
    ck("C08 告警销账非零", sum(d.get("warnings_consumed") or 0 for d in decs) >= 1)
    ck("C09 复观请求号被复用", event_count(NEW, "R4_RECHECK_REUSED") >= 1)
    ck("C10 决策索引含 attempt_id 列", "attempt_id" in
       Path("analysis/r5/decisions.csv").read_text(encoding="utf-8").splitlines()[0])

# ── 第二份诊断：停机锁优先 / 规则回包版本 / freeze 起点 ───────── #
class StubLimits(object):
    follow_tol_mm = 1.0
    follow_tol_deg = 1.0
    hold_s = 0.5


class StubGate(object):
    cams = ("fixed_b", "fixed_c")


class StubCfg(object):
    def __init__(self, target_update="follow"):
        self.limits = StubLimits()
        self.gate = StubGate()
        self.target_update = target_update


TASK = {"id": "align_hold", "text": "t", "require_recheck": False,
        "allowed_actions": ["ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"],
        "allow": ["ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"]}


def make_full_ctrl(reg_now=1, latched=False):
    c = R4C.H4Controller.__new__(R4C.H4Controller)
    c.rt = StubRT()
    c.rt.cfg = StubCfg()
    c.rt.task = TASK
    c.rt.auth.reg_version = reg_now
    c.rt.auth.stop_latched = lambda: latched
    c.last_recheck_req = None
    c.active_record = {"reg_version": 1, "rev_epoch": 1, "batch_ids": [],
                       "warn_ids": [], "deadline": 999.0, "frozen": {}}
    c.decisions, c.model_failures, c.shadow = [], [], []
    c.warn_read = c.warn_consumed = 0
    c.attempt_ids = {}
    c.executed_backend = "rules"
    c.braked = True
    # 阶段图：这些用例测的是动作校验与锁，图给一份最宽的全放行
    import h6_workflow as _WF
    c.flow_plan = _WF.sample_reference("align_hold")
    c.flow = _WF.FlowRunner(c.flow_plan)
    c.flow.allowed_actions = lambda: _WF.ACTIONS
    c.audit_n = 0
    c.audits = []
    c._on_locked = lambda now: None
    return c


# L 组：锁置位后总控动作一律丢弃
c = make_full_ctrl(latched=True)
c._on_orchestrator({"action": "DONE", "request_id": "req-x"}, 1.0, source="rules")
ck("L01 锁置位后 DONE 不被应用", len(c.decisions) == 0, len(c.decisions))
ck("L02 丢弃有留痕", any(r.get("reason") == "STOP_LATCHED" for r in c.rt.log.rows),
   [r.get("event") for r in c.rt.log.rows])

# D 组：规则回包的配准版本也要核对（审查第 2 条）
c = make_full_ctrl(reg_now=2)
c._on_orchestrator({"action": "ALIGN", "request_id": "req-y",
                    "evidence_ids": []}, 1.0, source="rules")
ck("D01 规则回包版本过期被拒", len(c.decisions) == 0)
ck("D02 拒绝原因含 REG_VERSION",
   any("REG_VERSION_CHANGED" in str(r.get("reason"))
       for r in c.rt.log.rows if r.get("event") == "R4_DECISION_REJECTED"),
   [r.get("reason") for r in c.rt.log.rows if r.get("event") == "R4_DECISION_REJECTED"])
c = make_full_ctrl(reg_now=1)
c._on_orchestrator({"action": "HOLD", "request_id": "req-z",
                    "evidence_ids": []}, 1.0, source="rules")
ck("D03 版本一致时正常应用", len(c.decisions) == 1)

# F 组：freeze 的起点取首个视觉估计，而不是场景真值（审查第 7 条）
import numpy as _np2
rt = R4C.__dict__ and None
import h3_run as R3M
_f = R3M.Runtime.__new__(R3M.Runtime)
_f.cfg = StubCfg(target_update="freeze")
import h6_case_plan as _CP
_f.case = _CP.build({
    "frame": "CT", "units": "m", "entry": [0.5, 0.4, 0.5],
    "dir": [0.0, 1.0, 0.0], "target_line_len_mm": 40.0,
    "markers": {"M1": [0.48, 0.44, 0.52], "M2": [0.55, 0.43, 0.53],
                "M3": [0.47, 0.47, 0.57], "M4": [0.55, 0.46, 0.51]}})
_f.plan = {"R0": _np2.eye(3), "x0": _np2.zeros(3),
           "p_appr_B": _np2.array([1.0, 0.0, 0.0]),
           "d_B": _np2.array([0.0, 1.0, 0.0])}
_R = _np2.eye(3)
_x = _np2.array([0.005, 0.0, 0.0])          # 首帧估计偏 5 mm
_f.T0_est = (_R, _x)
p_freeze, _d = _f.target_now(None)
# 目标现在是 T(B←CT)·(CT 系接近点)：估计平移 5 mm ⇒ 目标整体平移 5 mm
ck("F01 freeze 起点用视觉估计，且目标 = 配准 × CT 计划",
   abs(p_freeze[0] - (0.5 + 0.005)) < 1e-9, p_freeze)

# G 组：时差写进了批次（审查第 4 条）
_B = Path("runs/r5_fix_g_wire/batches.jsonl")
if _B.exists():
    _bs = [json.loads(l) for l in _B.read_text(encoding="utf-8").splitlines() if l.strip()]
    _sk = [b.get("skew_s") for b in _bs if b.get("skew_s") is not None]
    ck("G01 批次记录时差", bool(_sk) and max(_sk) < 0.20, (len(_sk), max(_sk) if _sk else None))
    # 该运行实测时差 0.078–0.156 s，全部低于 0.20 上限 ⇒ 不该有批次因时差被误杀
    ck("G02 时差未超限的批次不被误杀",
       not any("FRAME_SKEW" in (b.get("reason") or "") for b in _bs))
    _nav = Path("h3_nav.py").read_text(encoding="utf-8")
    ck("G03 时差门确实在判定里", "FRAME_SKEW" in _nav
       and "est.skew_s > self.skew_tol_s" in _nav)

# ── 复观在途时总控必须等（回归锁）──────────────────────────── #
_c = make_full_ctrl()
_c.last_recheck_req = {"request_id": "req-x", "after_wall": 10.0}
_c.rt.recheck = {"pending": True, "done": False}
ck("W01 复观在途则等待", _c._waiting_recheck(12.0) is True)
ck("W02 复观完成后不再等",
   (_c.rt.recheck.update({"done": True}), _c._waiting_recheck(12.0))[1] is False)
_c.rt.recheck = {"pending": False, "done": False}
ck("W03 没有在途复观则不等待", _c._waiting_recheck(12.0) is False)
_c.rt.recheck = {"pending": True, "done": False}
ck("W04 超过 15 s 不再等（防卡死）", _c._waiting_recheck(40.0) is False)

print("PASS %d / FAIL %d" % (N["ok"], N["bad"]))
for f in FAILS:
    print("  FAIL:", f)
sys.exit(0 if N["bad"] == 0 else 1)
