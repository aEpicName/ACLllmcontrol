# -*- coding: utf-8 -*-
"""第五轮审查回归自测（零网络、零 API、零 MuJoCo 渲染）。

覆盖本次修复的全部 9 个 Bug + 授权内本地多段续行与专员按阶段门控：
  1. _verify_entry() 几何不满足分支不抛 NameError，记录 ENTRY_PROOF_DENIED_GEOMETRY 并 _hold；
  2. send_body（文本/视觉）在解析失败、非 200、BAD_ENVELOPE、MISMATCHED_RESULT 时异常附带
     meta / visible_text；_trace_end / _collect_model / _collect_role / _vision_collect
     在成功与失败路径均落盘 response.raw.gz、transport.json 与非空 visible_text；
     h6_planner.plan 异常保留 exc.meta；
  3. _collect_model 遇到单次 REPLY_NOT_JSON 自动重试（同 request_id 产生 a01 + a02）并恢复成功；
     遇到 ClientOffline / NO_API_KEY / HTTP 401 立即失败不重试；重试耗尽按原口径转 HOLD + llm_unavailable；
  4. build_body / build_messages 默认不发送 max_tokens，且支持覆盖/省略；
     h5_replay.rebuild 兼容无 max_tokens 的历史归档与带 max_tokens 的新归档；
  5. _entry_step() 在 s_now=+15.0、feed_seg_mm=10.0 时单步退到 +5.0 而非 0.0；
  6. _on_orchestrator 前置未满足时不写入 self.node_exec，且 _flow_autoadvance 不绕过前置；
  7. h4_vision_client.parse_reply 与 h6_planner.parse 对含花括号说明文本的 JSON 正常解析；
  8. _reg_bump 在仅有 auth.running 时正常调用 revoke；
  9. 提示词一致性（orchestrator 尾行含 anomaly/ask_vision、专员透传 *_extra、
     视觉/复观不硬编码双路相机、视觉发送超时 ≥ 45 s）；
 10. 授权内本地续行（ENTRY/WITHDRAW 复用原 grant_id 连续推段，遇余命不足/告警/暂停/锁立即交回）
     与 align 专员在隧道阶段静默（会诊点名时唤醒）。
"""
import gzip
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from unittest import mock

import numpy as np

os.environ["DSH_R5_ALLOW_API"] = "0"

import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import h3_config as CFG
import h3_llm_client as C5
import h3_run as R3
import h4_agents as A4
import h4_bus as B4
import h4_controller as R4
import h4_vision_client as V5
import h5_replay as R5R
import h5_trace as T5
import h6_planner as PL
import h6_workflow as WF
import procedure as PROC
import procedure_acl as PACL

N = {"ok": 0, "bad": 0}
FAILS = []


def ck(name, cond, extra=""):
    if cond:
        N["ok"] += 1
        print("  ok  ", name)
    else:
        N["bad"] += 1
        FAILS.append("%s (%s)" % (name, extra))
        print("  FAIL", name, "|", extra)


def head(title):
    print("\n== %s" % title)


class _Log(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(kw, event=event))

    def has(self, event):
        return any(r.get("event") == event for r in self.rows)

    def of(self, event):
        return [r for r in self.rows if r.get("event") == event]


class _Clock(object):
    def __init__(self, t=10.0):
        self.t = float(t)
        self.sim = float(t)

    def wall(self):
        return self.t


class _FakeResp(object):
    def __init__(self, status_code=200, text="", json_obj=None, json_exc=None):
        self.status_code = status_code
        self.text = text
        self._json_obj = json_obj
        self._json_exc = json_exc

    def json(self):
        if self._json_exc is not None:
            raise self._json_exc
        return self._json_obj


def _make_stub_ctrl(tmp_dir=None, allow_api=True):
    c = R4.H4Controller.__new__(R4.H4Controller)
    log = _Log()
    clk = _Clock(10.0)
    cfg = CFG.preset("r5")
    cfg.allow_api = allow_api
    cfg.model_max_retries = 2
    cfg.model_timeout_s = 20.0
    cfg.vision_timeout_s = 45.0
    rt = type("RT", (), {})()
    rt.cfg = cfg
    rt.log = log
    rt.clock = clk
    rt.auth = type("A", (), {
        "phase": "ALIGN", "reg_version": 1, "rev_epoch": 1,
        "grant": None, "pending": None, "running": None,
        "max_pose_age_s": 1.6,
        "stop_latched": lambda self=None: False,
        "revoke": lambda self=None, *a, **k: setattr(rt.auth, "grant", None),
        "release": lambda self=None, *a, **k: setattr(rt.auth, "grant", None),
    })()
    rt.recheck = {"done": False, "pending": False, "verified": None}
    rt.entry_proof = None
    rt.last_motion_end_wall = None
    rt.pose = type("P", (), {"R": np.eye(3), "x": np.zeros(3),
                             "valid": True, "age_s": 0.1})()
    rt.task = {"id": "tunnel_sim", "allow": PACL.MODE_ACTIONS["tunnel_sim"]}
    rt.last_seg_reject = None
    rt.dir_world_to_base = lambda v: (np.asarray(v, float) / (np.linalg.norm(v) or 1.0), "")
    rt.scene = type("S", (), {"calib_rev": 1})()
    rt.execu = type("E", (), {"tip_axis": lambda self=None: np.array([0.0, 0.0, 1.0])})()
    c.rt = rt
    c.mode = "tunnel_sim"
    c.proc = PACL.build("tunnel_sim")
    c.flow_plan = c.proc.reference_flow(1)
    c.flow = WF.FlowRunner(c.flow_plan)
    c.bus = B4.Bus(log, clk)
    c.trace = T5.Trace(tmp_dir, "selftest_r5", clk) if tmp_dir else None
    c.trace_recs = {}
    c.attempt_ids = {}
    c.step_n = 1
    c.executed_backend = "llm"
    c.main_mode = "llm"
    c.r5_mode = "active"
    c.outcome = None
    c.paused = False
    c.consult = None
    c.latest = {"align": {"status": "STABLE"}, "recheck": None}
    c.round_got = set()
    c.model_n = 0
    c.model_rid = None
    c.model_requests = {}
    c.model_jobs = {}
    c.model_failures = []
    c.shadow = []
    c.records = {}
    c.role_jobs = {}
    c.role_records = {}
    c.role_n = {"align": 0, "recheck": 0}
    c.decisions = []
    c.warnings = []
    c.warn_read = 0
    c.warn_consumed = 0
    c.node_exec = {}
    c.active_record = None
    c.last_recheck_req = None
    c.audits = []
    c.audit_n = 0
    c._grant_segs_run = 0
    c._grant_continue_id = None
    c._grant_continue_phase = None
    c.vision_inflight = None
    c.vision_wanted = False
    c.vision_n = 0
    c.supervisor = type("S", (), {
        "cams": ("fixed_a", "fixed_b", "fixed_c"),
        "period_s": 5.0, "mode": "vision",
        "record": lambda *a, **k: None,
    })()
    return c


# ══════════════════════════════════════════════════════════════════ #
# 1. Bug 1: _verify_entry() 几何不满足分支不抛 NameError
# ══════════════════════════════════════════════════════════════════ #
head("Bug 1: _verify_entry() 几何拒签不抛 NameError")

c1 = _make_stub_ctrl()
c1.rt.recheck = {
    "done": True,
    "verified": {"request_id": "req-rc-1", "evidence_capture_wall": 12.0,
                 "reg_version": 1, "calib_rev": 1},
}
c1.rt.last_motion_end_wall = 10.0
# 1a: 横向偏差超限（r_mm=2.5 > lateral_tol_mm=1.0）
c1.rt.track_state = lambda: {
    "s_mm": 0.0, "r_mm": 2.5, "plan_mm": 77.6,
    "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0]),
}
_holds = []
c1._hold = lambda now, why: _holds.append(why)
try:
    c1._verify_entry(12.5)
    _no_err = True
except Exception as exc:
    _no_err = False
    _exc_str = "%s: %s" % (type(exc).__name__, exc)
ck("R5-01 横偏超限不抛 NameError", _no_err, "" if _no_err else _exc_str)
_ev = c1.rt.log.of("ENTRY_PROOF_DENIED_GEOMETRY")
ck("R5-02 记录 ENTRY_PROOF_DENIED_GEOMETRY 且含几何字段",
   len(_ev) == 1 and _ev[0].get("lateral_mm") == 2.5 and "LATERAL" in str(_ev[0].get("reason")),
   _ev)
ck("R5-03 几何拒签后触发 _hold 且未签出 entry_proof",
   len(_holds) == 1 and c1.rt.entry_proof is None, (_holds, c1.rt.entry_proof))

# 1b: NO_TRACK_STATE 分支同样不抛 NameError
c1b = _make_stub_ctrl()
c1b.rt.recheck = c1.rt.recheck
c1b.rt.last_motion_end_wall = 10.0
c1b.rt.track_state = lambda: None
_holds_b = []
c1b._hold = lambda now, why: _holds_b.append(why)
c1b._verify_entry(12.5)
ck("R5-04 NO_TRACK_STATE 分支正常记录并 _hold",
   c1b.rt.log.has("ENTRY_PROOF_DENIED_GEOMETRY") and len(_holds_b) == 1
   and c1b.rt.entry_proof is None)


# ══════════════════════════════════════════════════════════════════ #
# 2. Bug 2b & 2c: ClientError 保留 meta/visible_text + _trace_end 落盘 + max_tokens
# ══════════════════════════════════════════════════════════════════ #
head("Bug 2b/2c: 文本与视觉客户端异常留痕、_trace_end、max_tokens 与重放兼容")

_SNAP = {"task": {"id": "tunnel_sim"}, "phase": "WITHDRAW", "batches": []}
_b_txt = C5.build_body("SYS", _SNAP)
ck("R5-05 文本 build_body 默认不发送 max_tokens",
   "max_tokens" not in _b_txt, _b_txt.get("max_tokens"))
ck("R5-06 文本 build_body 支持显式覆盖与 None 省略",
   C5.build_body("SYS", _SNAP, max_tokens=2048).get("max_tokens") == 2048
   and "max_tokens" not in C5.build_body("SYS", _SNAP, max_tokens=None))

_img = np.zeros((16, 16, 3), dtype=np.uint8)
_picks = [{"batch": {"batch_id": "batch-001", "valid": True},
           "cams": {"fixed_a": _img}, "times": {"fixed_a": 1.0}, "t": 1.0}]
_b_vis, _ = V5.build_messages(("fixed_a",), _picks, {"motion_active": False})
ck("R5-07 视觉 build_messages 默认不发送 max_tokens",
   "max_tokens" not in _b_vis, _b_vis.get("max_tokens"))
ck("R5-08 视觉 build_messages 支持 None 省略",
   "max_tokens" not in V5.build_messages(("fixed_a",), _picks, {}, max_tokens=None)[0])

# 文本 send_body：解析失败与非 200 附带 meta / visible_text
_bad_env = {
    "id": "resp-txt-1", "model": "deepseek-flash",
    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    "choices": [{"message": {"content": "不好意思我截断了未闭合 JSON",
                             "reasoning_content": "thinking..."}}],
}
with mock.patch("h3_llm_client.resolve_key", return_value="sk-test"), \
     mock.patch("httpx.post", return_value=_FakeResp(200, json_obj=_bad_env)):
    try:
        C5.send_body(_b_txt, allow_api=True, request_id="mreq-orchestrator-073")
        _e_parse = None
    except C5.ClientError as exc:
        _e_parse = exc
ck("R5-09 文本 REPLY_NOT_JSON 附带 meta 与 visible_text",
   _e_parse is not None and "REPLY_NOT_JSON" in str(_e_parse)
   and isinstance(_e_parse.meta, dict) and _e_parse.meta.get("response_id") == "resp-txt-1"
   and "raw_text" in _e_parse.meta
   and _e_parse.visible_text == "不好意思我截断了未闭合 JSON",
   (_e_parse, getattr(_e_parse, "meta", None), getattr(_e_parse, "visible_text", None)))

with mock.patch("h3_llm_client.resolve_key", return_value="sk-test"), \
     mock.patch("httpx.post", return_value=_FakeResp(502, text="Bad Gateway body")):
    try:
        C5.send_body(_b_txt, allow_api=True, request_id="mreq-orchestrator-074")
        _e_502 = None
    except C5.ClientError as exc:
        _e_502 = exc
ck("R5-10 文本 HTTP 502 附带 meta(http_status+raw_text)",
   _e_502 is not None and isinstance(_e_502.meta, dict)
   and _e_502.meta.get("http_status") == 502
   and "Bad Gateway" in (_e_502.meta.get("raw_text") or ""),
   getattr(_e_502, "meta", None))

# 视觉 send_body：解析失败与非 200 附带 meta / visible_text
_bad_vis_env = {
    "id": "resp-vis-1", "model": "deepseek-flash",
    "usage": {"prompt_tokens": 100, "completion_tokens": 12},
    "choices": [{"message": {"content": "画面正常，但我忘了输出 JSON"}}],
}
with mock.patch("h3_llm_client.resolve_key", return_value="sk-test"), \
     mock.patch("httpx.post", return_value=_FakeResp(200, json_obj=_bad_vis_env)):
    try:
        V5.send_body(_b_vis, allow_api=True)
        _ev_parse = None
    except V5.ClientError as exc:
        _ev_parse = exc
ck("R5-11 视觉 REPLY_NOT_JSON 附带 meta 与 visible_text",
   _ev_parse is not None and isinstance(_ev_parse.meta, dict)
   and _ev_parse.meta.get("response_id") == "resp-vis-1"
   and _ev_parse.visible_text == "画面正常，但我忘了输出 JSON",
   (_ev_parse, getattr(_ev_parse, "meta", None), getattr(_ev_parse, "visible_text", None)))

with mock.patch("h3_llm_client.resolve_key", return_value="sk-test"), \
     mock.patch("httpx.post", return_value=_FakeResp(503, text="Service Unavailable")):
    try:
        V5.send_body(_b_vis, allow_api=True)
        _ev_503 = None
    except V5.ClientError as exc:
        _ev_503 = exc
ck("R5-12 视觉 HTTP 503 附带 meta(http_status+raw_text)",
   _ev_503 is not None and isinstance(_ev_503.meta, dict)
   and _ev_503.meta.get("http_status") == 503
   and "Service Unavailable" in (_ev_503.meta.get("raw_text") or ""),
   getattr(_ev_503, "meta", None))

# _trace_end 在失败与成功路径都落盘 response.raw.gz、transport.json 与非空 visible_text
_tmp_trace = tempfile.mkdtemp(prefix="r5_trace_chk_")
ct = _make_stub_ctrl(tmp_dir=_tmp_trace)
ct._trace_begin("orchestrator", "mreq-orchestrator-001", _SNAP, system="SYS",
                body=_b_txt, backend="llm", model="deepseek-flash")
ct._trace_end("mreq-orchestrator-001",
              {"request_id": "mreq-orchestrator-001", "error": "ClientError: REPLY_NOT_JSON"},
              error="ClientError: REPLY_NOT_JSON",
              raw=_e_parse.meta["raw_text"], transport=_e_parse.meta,
              visible_text=_e_parse.visible_text)
_a01 = Path(_tmp_trace) / "calls" / "mreq-orchestrator-001" / "a01"
_res01 = json.loads((_a01 / "result.json").read_text(encoding="utf-8"))
ck("R5-13 失败路径落盘 response.raw.gz / transport.json / 非空 visible_text",
   (_a01 / "response.raw.gz").is_file() and (_a01 / "transport.json").is_file()
   and _res01.get("visible_text") == "不好意思我截断了未闭合 JSON",
   (_a01.exists(), _res01.get("visible_text")))

# 成功路径自动取 reply._raw_text 写入 visible_text，且 h5_replay 可按字节复算带 max_tokens 的新归档
ct._trace_begin("orchestrator", "mreq-orchestrator-002", _SNAP, system="SYS",
                body=_b_txt, backend="llm", model="deepseek-flash")
ct._trace_end("mreq-orchestrator-002",
              {"action": "HOLD", "evidence_ids": [], "_raw_text": '{"action":"HOLD"}'},
              raw='{"choices":[]}', transport={"http_status": 200})
_a02 = Path(_tmp_trace) / "calls" / "mreq-orchestrator-002" / "a01"
_res02 = json.loads((_a02 / "result.json").read_text(encoding="utf-8"))
ck("R5-14 成功路径自动写入非空 visible_text",
   _res02.get("visible_text") == '{"action":"HOLD"}', _res02.get("visible_text"))

# 归档重放：同时兼容“无 max_tokens 的历史归档”与“带 max_tokens 的新归档”
_tmp_rb = tempfile.mkdtemp(prefix="r5_replay_mt_")
_tr_rb = T5.Trace(_tmp_rb, "rb_test", _Clock(1.0))
_b_old = C5.build_body("SYS_FIXED", _SNAP, model="deepseek-flash", max_tokens=None)
_b_new = C5.build_body("SYS_FIXED", _SNAP, model="deepseek-flash", max_tokens=4096)
_a_old, _rec_old = _tr_rb.begin("orchestrator", "req-old",
                                {"system_prompt": "SYS_FIXED", "snapshot": _SNAP},
                                snapshot=_SNAP, body=_b_old, backend="llm", model="deepseek-flash")
_tr_rb.finish(_rec_old, result={"action": "HOLD"})
_a_new, _rec_new = _tr_rb.begin("orchestrator", "req-new",
                                {"system_prompt": "SYS_FIXED", "snapshot": _SNAP},
                                snapshot=_SNAP, body=_b_new, backend="llm", model="deepseek-flash")
_tr_rb.finish(_rec_new, result={"action": "HOLD"})
_rb_old = R5R.rebuild(_tmp_rb, "req-old", _a_old)
_rb_new = R5R.rebuild(_tmp_rb, "req-new", _a_new)
ck("R5-15 h5_replay 同时按字节匹配无 max_tokens 旧归档与带 max_tokens 新归档",
   _rb_old.get("ok") is True and _rb_old.get("body_matches_archive") is True
   and _rb_new.get("ok") is True and _rb_new.get("body_matches_archive") is True,
   (_rb_old.get("problems"), _rb_new.get("problems")))

# h6_planner.plan 异常时保留 exc.meta
_pl_meta = {"http_status": 500, "raw_text": "server boom"}


def _bad_plan_send(body, timeout_s=40.0, allow_api=None):
    raise C5.ClientError("HTTP_500:server boom", meta=_pl_meta)


_p_res, _p_meta, _p_err = PL.plan(
    None, {"task_id": "align_hold"}, None, None,
    ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"),
    required=("align", "hold", "done"), send=_bad_plan_send)
ck("R5-16 h6_planner.plan 异常时保留 meta",
   _p_res is None and _p_meta.get("http_status") == 500 and "HTTP_500" in _p_err,
   (_p_meta, _p_err))


# ══════════════════════════════════════════════════════════════════ #
# 3. Bug 2a: _collect_model 可恢复错误重试 (a01 -> a02) 与确定性错误立败
# ══════════════════════════════════════════════════════════════════ #
head("Bug 2a: _collect_model 重试策略（可恢复重试 a01+a02，离线/无key 立即失败）")

_tmp_retry = tempfile.mkdtemp(prefix="r5_retry_chk_")
cr = _make_stub_ctrl(tmp_dir=_tmp_retry, allow_api=True)
cr.rt.cfg.model_max_retries = 2
_applied = []
cr._on_orchestrator = lambda rep, now, source=None: _applied.append((rep, source))
_mrid = "mreq-orchestrator-001"
_rec = {"frozen": _SNAP, "issued": 10.0, "deadline": 30.0,
        "reg_version": 1, "rev_epoch": 1, "batch_ids": [], "warn_ids": [], "expired": False}
cr.active_record = _rec
cr.model_rid = _mrid
cr.model_requests[_mrid] = {
    "role": "orchestrator", "snap": _SNAP, "record": _rec, "deadline": 30.0,
    "system": "SYS", "body": _b_txt, "timeout_s": 20.0, "retries": 0,
}
cr._trace_begin("orchestrator", _mrid, _SNAP, system="SYS", body=_b_txt,
                backend="llm", model="deepseek-flash")
_j1 = {"event": threading.Event(), "reply": None,
       "meta": {"http_status": 200, "raw_text": '{"raw":"bad"}'},
       "error": "ClientError: REPLY_NOT_JSON",
       "exc": C5.ClientError("REPLY_NOT_JSON",
                             meta={"http_status": 200, "raw_text": '{"raw":"bad"}'},
                             visible_text="not json"),
       "visible_text": "not json", "body": _b_txt, "timeout_s": 20.0}
_j1["event"].set()
cr.model_jobs[_mrid] = _j1

_send_calls = []


def _ok_retry_send(body, allow_api=None, request_id=None, timeout_s=20.0):
    _send_calls.append(request_id)
    return ({"action": "HOLD", "evidence_ids": [], "focus": None,
             "reason": "重试成功", "request_id": request_id,
             "_raw_text": '{"action":"HOLD","evidence_ids":[],"focus":null,"reason":"重试成功"}'},
            {"http_status": 200, "raw_text": '{"choices":[{"message":{"content":"ok"}}]}'})


with mock.patch("h3_llm_client.send_body", side_effect=_ok_retry_send):
    _r1 = cr._collect_model(11.0)
    ck("R5-17 首次 REPLY_NOT_JSON 触发重试且未置 llm_unavailable",
       _r1 is False and cr.outcome is None and cr.model_rid == _mrid
       and cr.rt.log.has("R4_MODEL_RETRY"),
       (_r1, cr.outcome, cr.model_rid))
    _j2 = cr.model_jobs[_mrid]
    _j2["event"].wait(timeout=3.0)
    _r2 = cr._collect_model(12.0)

_dir_m = Path(_tmp_retry) / "calls" / _mrid
ck("R5-18 同 request_id 下生成 a01 + a02 且最终恢复成功",
   _r2 is True and cr.outcome is None and len(_applied) == 1
   and _applied[0][0].get("action") == "HOLD"
   and (_dir_m / "a01" / "result.json").is_file()
   and (_dir_m / "a02" / "result.json").is_file()
   and (_dir_m / "a01" / "response.raw.gz").is_file()
   and (_dir_m / "a01" / "transport.json").is_file()
   and json.loads((_dir_m / "a01" / "result.json").read_text(encoding="utf-8")).get("visible_text") == "not json"
   and json.loads((_dir_m / "a02" / "result.json").read_text(encoding="utf-8")).get("visible_text") is not None,
   (_r2, cr.outcome, len(_applied), _send_calls))

# 确定性错误：ClientOffline / NO_API_KEY 立即失败不重试
for _tag, _exc_obj, _err_txt in (
    ("ClientOffline", C5.ClientOffline("DSH_R5_ALLOW_API != 1"),
     "ClientOffline: DSH_R5_ALLOW_API != 1"),
    ("NO_API_KEY", C5.ClientError("NO_API_KEY(api_key.txt)"),
     "ClientError: NO_API_KEY(api_key.txt)"),
    ("HTTP_401", C5.ClientError("HTTP_401:unauthorized", meta={"http_status": 401}),
     "ClientError: HTTP_401:unauthorized"),
):
    cf = _make_stub_ctrl(tmp_dir=tempfile.mkdtemp(prefix="r5_fatal_"), allow_api=False)
    cf.rt.cfg.model_max_retries = 2
    _fholds = []
    cf._hold = lambda now, why: _fholds.append(why)
    _fid = "mreq-orchestrator-009"
    cf.model_rid = _fid
    cf.model_requests[_fid] = {
        "role": "orchestrator", "snap": _SNAP, "record": dict(_rec),
        "deadline": 30.0, "system": "SYS", "body": _b_txt, "timeout_s": 20.0, "retries": 0,
    }
    cf._trace_begin("orchestrator", _fid, _SNAP, system="SYS", body=_b_txt, backend="llm")
    _jf = {"event": threading.Event(), "reply": None,
           "meta": getattr(_exc_obj, "meta", None), "error": _err_txt,
           "exc": _exc_obj, "visible_text": None, "body": _b_txt, "timeout_s": 20.0}
    _jf["event"].set()
    cf.model_jobs[_fid] = _jf
    with mock.patch("h3_llm_client.send_body",
                    side_effect=AssertionError("确定性错误不应重试")) as _m_send:
        _res_f = cf._collect_model(11.0)
        ck("R5-19 %s 立即失败不重试并转 llm_unavailable" % _tag,
           _res_f is True and cf.outcome == "llm_unavailable"
           and not cf.rt.log.has("R4_MODEL_RETRY") and _m_send.call_count == 0
           and len(_fholds) == 1,
           (_res_f, cf.outcome, _m_send.call_count))


# ══════════════════════════════════════════════════════════════════ #
# 4. Bug 3: _entry_step() 正向回退不发生非对称步长过冲
# ══════════════════════════════════════════════════════════════════ #
head("Bug 3: _entry_step() 正向回退步长对称性")

ce = _make_stub_ctrl()
ce.rt.cfg.limits.feed_seg_mm = 10.0
ce.rt.cfg.limits.depth_tol_mm = 0.5
ce._ensure_grant = lambda now, phase: True
ce.rt.track_state = lambda: {
    "s_mm": 15.0, "r_mm": 0.1, "plan_mm": 77.6,
    "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0]),
}
_sent_e = []
ce.rt._submit_and_run = lambda p, d, pose, now, **kw: _sent_e.append((np.asarray(p, float), kw))
ce._entry_step(10.0)
_to_mm = ce.rt.log.of("ENTRY_SEGMENT")[0]["to_mm"] if ce.rt.log.of("ENTRY_SEGMENT") else None
ck("R5-20 s_now=+15.0、feed_seg_mm=10.0 时单步退到 +5.0 而非 0.0",
   _to_mm == 5.0 and len(_sent_e) == 1 and abs(_sent_e[0][0][2] - 0.005) < 1e-9,
   (_to_mm, _sent_e))


# ══════════════════════════════════════════════════════════════════ #
# 5. Bug 4: 前置未满足时不写 node_exec，且 _flow_autoadvance 不绕过前置
# ══════════════════════════════════════════════════════════════════ #
head("Bug 4: 前置未满足不污染 node_exec，且 _flow_autoadvance 复核前置")

cp = _make_stub_ctrl()
cp.flow.cur = "entry"          # entry.pre == ["hold"]，但 succeeded 为空
cp.flow.succeeded = set()
cp.active_record = {"reg_version": 1, "rev_epoch": 1, "batch_ids": [],
                    "warn_ids": [], "deadline": 999.0, "frozen": {}}
cp._handle_anomaly = lambda now, rep: False
cp._compliance_check = lambda now, action, rep: None
cp._hold = lambda now, why: None
cp.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: (True, None),
    "success": lambda self, act, now, rep=None: True,
    "get": lambda self, act: type("B", (), {"spec": type("S", (), {"exec_required": True})()})(),
})()
cp._on_orchestrator({"action": "ENTRY", "request_id": "req-p1", "evidence_ids": []},
                    10.0, source="rules")
ck("R5-21 前置未满足时不写入 self.node_exec",
   "entry" not in cp.node_exec and cp.rt.log.has("R4_PREREQ_UNMET"),
   (cp.node_exec, cp.rt.log.of("R4_PREREQ_UNMET")))

# 即使强行把 flow.cur 停在 entry 且 actions.success 返回 True，_flow_autoadvance 也不得绕过前置
cp.flow.cur = "entry"
cp.flow.succeeded = set()
cp.node_exec["entry"] = "ENTRY"
cp._sync_barrier = lambda now, where: False
cp._flow_autoadvance(11.0)
ck("R5-22 _flow_autoadvance 不会绕过未满足的 pre",
   cp.flow.cur == "entry" and "entry" not in cp.flow.succeeded,
   (cp.flow.cur, cp.flow.succeeded))


# ══════════════════════════════════════════════════════════════════ #
# 6. Bug 5: 视觉客户端与规划客户端平衡花括号 JSON 提取
# ══════════════════════════════════════════════════════════════════ #
head("Bug 5: h4_vision_client.parse_reply 与 h6_planner.parse 括号配平提取")

_vis_noisy = '说明：注意 {相机视野} 正常。结论如下：{"level":"NORMAL","evidence_ids":["batch-001"],"focus":null,"reason":"无遮挡"} 备注：{仅供参考}'
_v_lv, _v_rep = V5.parse_reply(_vis_noisy)
ck("R5-23 视觉 parse_reply 正确提取前后含花括号的 JSON",
   _v_lv == "NORMAL" and _v_rep["evidence_ids"] == ["batch-001"], (_v_lv, _v_rep))

_pl_noisy = (
    '前置说明 {无需解析}：'
    '{"entry":"align","goal":"done","nodes":['
    '{"id":"align","action":"ALIGN","pre":[],"on_success":"done","on_fail":"align","budget":5},'
    '{"id":"done","action":"DONE","pre":["align"],"on_success":"","on_fail":"done","budget":2}'
    ']} 尾部补充 {非 JSON 文本}'
)
_pl_obj = PL.parse(_pl_noisy)
ck("R5-24 规划 parse 正确提取前后含花括号的 JSON",
   _pl_obj.entry == "align" and _pl_obj.goal == "done" and len(_pl_obj.nodes) == 2,
   (_pl_obj.entry, _pl_obj.goal, len(_pl_obj.nodes)))


# ══════════════════════════════════════════════════════════════════ #
# 7. Bug 6: _reg_bump 在仅有 auth.running 时调用 revoke
# ══════════════════════════════════════════════════════════════════ #
head("Bug 6: _reg_bump 漏判 auth.running 修复")

_rb_revokes = []
_rt_rb = R3.Runtime.__new__(R3.Runtime)
_rt_rb.scene = type("S", (), {"calib_rev": 1, "bump_calib_rev": lambda self, r: 2})()
_rt_rb.nav = type("N", (), {"calib_rev_in": 1, "reg_version_in": 1})()
_rt_rb.auth = type("A", (), {
    "reg_version": 1, "calib_rev": 1, "phase": "FEED",
    "grant": None, "pending": None, "running": {"seg_id": 7},
    "revoke": lambda self, why, now, source="": _rb_revokes.append((why, now, source)),
})()
_rt_rb.recheck = {"verified": None, "done": False}
_rt_rb.entry_proof = None
_rt_rb.log = _Log()
R3.Runtime._reg_bump(_rt_rb, 15.0, reason="TEST_RUNNING", source="test")
ck("R5-25 仅有 auth.running 时 _reg_bump 正常调用 revoke",
   len(_rb_revokes) == 1 and "REG_VERSION(TEST_RUNNING)" in _rb_revokes[0][0],
   _rb_revokes)


# ══════════════════════════════════════════════════════════════════ #
# 8. Bug 7/8/9: 提示词一致性、专员 *_extra、三路相机泛化、视觉超时 >= 45 s
# ══════════════════════════════════════════════════════════════════ #
head("Bug 7/8/9: 提示词与配置一致性")

_orch_tail = A4.PROMPTS["orchestrator"].splitlines()[-3:]
_orch_tail_s = "\n".join(_orch_tail)
ck("R5-26 总控尾行 JSON 模板含 anomaly 与 ask_vision",
   '"anomaly"' in _orch_tail_s and '"ask_vision"' in _orch_tail_s, _orch_tail_s)

ck("R5-27 视觉与复观提示词不再写死 fixed_b/fixed_c 或 两路相机",
   "fixed_b/fixed_c" not in V5.SYSTEM
   and "fixed_b/fixed_c" not in A4.PROMPTS["vision"]
   and "两路相机" not in A4.PROMPTS["recheck"])

_h4_src = _H4B.find_src_file("h4_controller.py").read_text(encoding="utf-8")
ck("R5-28 专员 system_for 透传 proc.roles[role + '_extra']",
   'extra=(self.proc.roles or {}).get(role + "_extra")' in _h4_src)

# 视觉发送超时在 model_timeout_s=20 时至少 45 s
cv = _make_stub_ctrl(tmp_dir=tempfile.mkdtemp(prefix="r5_vis_to_"), allow_api=True)
cv.rt.cfg.model_timeout_s = 20.0
cv.rt.cfg.vision_timeout_s = None
cv.rt.cfg.model_max_retries = 0
_seen_vto = []


def _fake_vis_send(body, allow_api=None, timeout_s=30.0):
    _seen_vto.append(timeout_s)
    raise V5.ClientError("REPLY_NOT_JSON",
                         meta={"http_status": 200, "raw_text": '{"choices":[]}'},
                         visible_text="vis raw bad")


with mock.patch("h4_vision_client.send_body", side_effect=_fake_vis_send):
    _vj = cv._vision_start("req-vision-001", {"motion_active": False, "phase": "ALIGN"},
                           _picks, 10.0)
    _vj["done"].wait(timeout=3.0)
    cv.vision_inflight = _vj
    cv._vision_collect(10.5)
ck("R5-29 视觉发送超时在 model_timeout_s=20 时自动提升至 >= 45 s",
   len(_seen_vto) == 1 and _seen_vto[0] >= 45.0, _seen_vto)
_va = Path(cv.trace.dir) / "calls" / "req-vision-001" / "a01"
_vres = json.loads((_va / "result.json").read_text(encoding="utf-8"))
ck("R5-30 视觉失败路径同样落盘 response.raw.gz / transport.json / visible_text",
   (_va / "response.raw.gz").is_file() and (_va / "transport.json").is_file()
   and _vres.get("visible_text") == "vis raw bad",
   (_va.exists(), _vres.get("visible_text")))


# ══════════════════════════════════════════════════════════════════ #
# 9. 流程优化回归：授权内本地续行 + align 专员阶段门控
# ══════════════════════════════════════════════════════════════════ #
head("流程优化: 授权内本地多段续行与 align 专员按阶段门控")

ca = _make_stub_ctrl()
ca.flow.cur = "withdraw"
ca.flow.succeeded = {"align", "hold", "entry", "verify_entry", "feed", "withdraw_intra"}
ca.rt.auth.grant = type("G", (), {"phase": "WITHDRAW", "grant_id": "g-wd-1",
                                  "expires_wall": 40.0})()
ca.rt.cfg.auto_continue_phases = ("ENTRY", "WITHDRAW")
ca.rt.cfg.auto_continue_max_segs = 4
ca._grant_segs_run = 1
ca._grant_continue_id = "g-wd-1"
ca._grant_continue_phase = "WITHDRAW"
_wd_runs = []
ca.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: (_wd_runs.append((act, now)), (True, None))[1],
    "success": lambda self, act, now, rep=None: len(_wd_runs) >= 2,
})()
_c_res1 = ca._maybe_auto_continue(11.0)
ck("R5-31 WITHDRAW 授权内本地续行执行第 2 段并记录 R4_LOCAL_CONTINUE",
   _c_res1 is True and len(_wd_runs) == 1 and ca._grant_segs_run == 2
   and ca.rt.log.has("R4_LOCAL_CONTINUE"),
   (_c_res1, _wd_runs, ca._grant_segs_run))

# 阻塞告警一出现，立即停止续行交回总控
ca.bus.warn({"kind": "LATERAL_DEVIATION", "reason": "横偏超限", "evidence_ids": []},
            11.5, source="control", fingerprint="control|LAT", severity="blocking")
_c_res2 = ca._maybe_auto_continue(12.0)
ck("R5-32 出现告警立即中止本地续行交回总控",
   _c_res2 is False and ca._grant_segs_run == 0, (_c_res2, ca._grant_segs_run))

# align 专员在隧道阶段静默，在 ALIGN/HOLD 和会诊点名时出动
ca.flow.cur = "withdraw"
ca.latest["align"] = {"status": "STABLE"}
ca.consult = None
ck("R5-33 隧道阶段 withdraw 不再重复调用 align 专员",
   ca._align_role_needed() is False)
ca.consult = {"id": "c-1", "closed": False, "roles": ["align"]}
ck("R5-34 会诊点名 align 时正常唤醒",
   ca._align_role_needed() is True)
ca.consult = None
ca.flow.cur = "align"
ck("R5-35 骨外对齐阶段正常调用 align 专员",
   ca._align_role_needed() is True)

# 授权余命不足（< 1.2 * segment_max_s）时绝不本地续签，立刻交回总控
ca2 = _make_stub_ctrl()
ca2.flow.cur = "withdraw"
ca2.flow.succeeded = {"align", "hold", "entry", "verify_entry", "feed", "withdraw_intra"}
ca2.rt.cfg.segment_max_s = 6.0
ca2.rt.cfg.auto_continue_phases = ("ENTRY", "WITHDRAW")
ca2.rt.cfg.auto_continue_max_segs = 8
ca2.rt.auth.grant = type("G", (), {"phase": "WITHDRAW", "grant_id": "g-short",
                                   "expires_wall": 15.0})()   # left = 5.0 < 7.2
ca2._grant_segs_run = 1
ca2._grant_continue_id = "g-short"
ca2._grant_continue_phase = "WITHDRAW"
ca2.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: (True, None),
    "success": lambda self, act, now, rep=None: False,
})()
ck("R5-36 授权余命不足 1.2×segment_max_s 时不本地续签，交回总控",
   ca2._maybe_auto_continue(10.0) is False and ca2._grant_segs_run == 0)

# 模拟完整 23 段撤回（无节点 max_segs 限制时按 cfg=8 需 3 次高层决策）
ca3 = _make_stub_ctrl()
ca3.flow.by["withdraw"]["max_segs"] = 8
ca3.flow.cur = "withdraw"
ca3.flow.succeeded = {"align", "hold", "entry", "verify_entry", "feed", "withdraw_intra"}
ca3.rt.cfg.auto_continue_phases = ("ENTRY", "WITHDRAW")
ca3.rt.cfg.auto_continue_max_segs = 8
ca3.rt.cfg.segment_max_s = 6.0
_sim_segs = [0]
_sim_decs = [0]
ca3.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: (_sim_segs.__setitem__(0, _sim_segs[0] + 1), (True, None))[1],
    "success": lambda self, act, now, rep=None: _sim_segs[0] >= 23,
    "get": lambda self, act: type("B", (), {"spec": type("S", (), {"exec_required": False})()})(),
})()
ca3._sync_barrier = lambda now, where: False
_now_sim = 10.0
while ca3.flow.cur == "withdraw" and _sim_decs[0] < 30:
    if not ca3._maybe_auto_continue(_now_sim):
        if ca3.flow.cur != "withdraw":
            break
        # 模拟一次高层总控批准 WITHDRAW 并下发首段
        _sim_decs[0] += 1
        _gid = "g-wd-%d" % _sim_decs[0]
        ca3.rt.auth.grant = type("G", (), {"phase": "WITHDRAW", "grant_id": _gid,
                                           "expires_wall": _now_sim + 30.0})()
        ca3.actions.run("WITHDRAW", _now_sim, {"action": "WITHDRAW"})
        if ca3.actions.success("WITHDRAW", _now_sim) is True:
            ca3._flow_autoadvance(_now_sim)
            ca3._reset_grant_continue()
        else:
            ca3._grant_segs_run = 1
            ca3._grant_continue_id = _gid
            ca3._grant_continue_phase = "WITHDRAW"
    _now_sim += 0.5
ck("R5-37 23 段完整撤回仅需 3 次高层决策即到达 done（而非 23 次）",
   _sim_segs[0] == 23 and _sim_decs[0] == 3 and ca3.flow.cur == "done"
   and ca3.rt.auth.grant is None,
   (_sim_segs[0], _sim_decs[0], ca3.flow.cur, ca3.rt.auth.grant))


# ══════════════════════════════════════════════════════════════════ #
# 10. 策划者自主划分骨内 / 骨外阶段 + 静态安全包络校验 + 运行期纵深防御
# ══════════════════════════════════════════════════════════════════ #
head("策划者骨内/骨外风险分区规划与安全包络校验")

_ref_tun = PACL.reference_flow(1, "tunnel_sim")
_lim_default = CFG.Limits()
_pl_prompt = PL.build_prompt(
    {"task_id": "tunnel_sim", "text": "acl", "require_recheck": True},
    None, None, PACL.MODE_ACTIONS["tunnel_sim"],
    required=PACL.REQUIRED["tunnel_sim"], ref_plan=_ref_tun, limits=_lim_default)
ck("R5-38 规划器提示包含 safety_envelope（含骨内/骨外步长硬上限）",
   isinstance(_pl_prompt.get("safety_envelope"), dict)
   and _pl_prompt["safety_envelope"].get("intra_bone_seg_max_mm") == 10.0
   and _pl_prompt["safety_envelope"].get("extra_bone_seg_max_mm") == 25.0
   and _pl_prompt["safety_envelope"].get("feed_must_be_intra_bone") is True,
   _pl_prompt.get("safety_envelope"))

# 正例：策划者提交骨内/骨外拆分的完整阶段图应通过校验
_p_split, _m_split, _e_split = PL.plan(
    None, {"task_id": "tunnel_sim", "text": "acl", "require_recheck": True},
    None, None, PACL.MODE_ACTIONS["tunnel_sim"],
    required=PACL.REQUIRED["tunnel_sim"], ref_plan=_ref_tun,
    send=lambda body, **kw: ({"_raw_text": json.dumps(_ref_tun.to_dict(), ensure_ascii=False)}, {}))
ck("R5-39 策划者提交骨内/骨外两段撤回图通过校验",
   _p_split is not None and _e_split is None
   and "withdraw_intra" in _p_split.by_id()
   and _p_split.by_id()["withdraw_intra"].get("stop_at_s_mm") == 0.0,
   (_e_split, list(_p_split.by_id()) if _p_split else None))


def _mutate_plan(mutator):
    d = _ref_tun.to_dict()
    nodes = [dict(n) for n in d["nodes"]]
    mutator(nodes)
    return WF.WorkflowPlan(nodes=nodes, entry=d["entry"], goal=d["goal"],
                           flow_version=1, source="model")


# 反例 1：把 FEED 标成 extra_bone 必须被静态校验器整份拒收
_v_bad_zone = WF.validate(
    _mutate_plan(lambda ns: [n.update(zone="extra_bone") for n in ns if n["id"] == "feed"]),
    PACL.MODE_ACTIONS["tunnel_sim"], required=PACL.REQUIRED["tunnel_sim"], limits=_lim_default)
ck("R5-40 FEED 标成 extra_bone 被静态校验拒收（UNSAFE_ZONE）",
   (not _v_bad_zone.ok) and any("UNSAFE_ZONE" in x for x in _v_bad_zone.issues),
   _v_bad_zone.issues)

# 反例 2：FEED 或 VERIFY 尝试开启 auto_continue 必须拒收
_v_bad_ac1 = WF.validate(
    _mutate_plan(lambda ns: [n.update(auto_continue=True) for n in ns if n["id"] == "feed"]),
    PACL.MODE_ACTIONS["tunnel_sim"], required=PACL.REQUIRED["tunnel_sim"], limits=_lim_default)
_v_bad_ac2 = WF.validate(
    _mutate_plan(lambda ns: [n.update(auto_continue=True) for n in ns if n["id"] == "verify_entry"]),
    PACL.MODE_ACTIONS["tunnel_sim"], required=PACL.REQUIRED["tunnel_sim"], limits=_lim_default)
ck("R5-41 FEED 与 VERIFY 开启 auto_continue 被拒收（UNSAFE_AUTO_CONTINUE）",
   (not _v_bad_ac1.ok) and any("UNSAFE_AUTO_CONTINUE" in x for x in _v_bad_ac1.issues)
   and (not _v_bad_ac2.ok) and any("UNSAFE_AUTO_CONTINUE" in x for x in _v_bad_ac2.issues),
   (_v_bad_ac1.issues, _v_bad_ac2.issues))

# 反例 3：骨内节点超 10 mm 或骨外节点超 25 mm 必须拒收
_v_bad_in = WF.validate(
    _mutate_plan(lambda ns: [n.update(seg_mm=15.0) for n in ns if n["id"] == "withdraw_intra"]),
    PACL.MODE_ACTIONS["tunnel_sim"], required=PACL.REQUIRED["tunnel_sim"], limits=_lim_default)
_v_bad_ex = WF.validate(
    _mutate_plan(lambda ns: [n.update(seg_mm=40.0) for n in ns if n["id"] == "withdraw"]),
    PACL.MODE_ACTIONS["tunnel_sim"], required=PACL.REQUIRED["tunnel_sim"], limits=_lim_default)
ck("R5-42 骨内>10mm 或骨外>25mm 均被拒收（SEG_LIMIT_EXCEEDED）",
   (not _v_bad_in.ok) and any("SEG_LIMIT_EXCEEDED" in x for x in _v_bad_in.issues)
   and (not _v_bad_ex.ok) and any("SEG_LIMIT_EXCEEDED" in x for x in _v_bad_ex.issues),
   (_v_bad_in.issues, _v_bad_ex.issues))

# 运行期 _entry_step：骨外（s=-150）采用节点 seg_mm=20；过冲进骨（s=+15）强制夹紧到 10
cz_e = _make_stub_ctrl()
cz_e.flow.cur = "entry"
cz_e._ensure_grant = lambda now, phase: True
_es_sent = []
cz_e.rt._submit_and_run = lambda p, d, pose, now, **kw: _es_sent.append(float(np.asarray(p, float)[2]) * 1000.0)
cz_e.rt.track_state = lambda: {"s_mm": -150.0, "r_mm": 0.1, "plan_mm": 77.6,
                               "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}
cz_e._entry_step(10.0)
cz_e.rt.track_state = lambda: {"s_mm": 15.0, "r_mm": 0.1, "plan_mm": 77.6,
                               "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}
cz_e._entry_step(11.0)
ck("R5-43 ENTRY 骨外走 20 mm(-150→-130)，误入骨内时强制夹紧 10 mm(+15→+5)",
   len(_es_sent) == 2 and abs(_es_sent[0] - (-130.0)) < 1e-6 and abs(_es_sent[1] - 5.0) < 1e-6,
   _es_sent)

# 运行期 _withdraw_step：骨内边界截断 + 物理纵深防御 + 骨外 20 mm
cz_w = _make_stub_ctrl()
cz_w._ensure_grant = lambda now, phase: True
cz_w.rt.case = type("C", (), {
    "approach_m": 0.15,
    "targets_ct": lambda self=None: {
        "entry": np.zeros(3), "approach": np.array([0.0, 0.0, -0.15]),
        "end": np.array([0.0, 0.0, 0.0776]), "dir": np.array([0.0, 0.0, 1.0]),
    },
})()
cz_w.rt.bone_to_base = lambda R, x: np.eye(4)
cz_w.rt.world_to_base = lambda p: np.asarray(p, float)
cz_w.rt.compensated_step_mm = lambda kind, nom, rem: (min(float(nom), float(rem)), "OFF")
cz_w.rt.seg_rate = lambda kind: 1.0
_ws_sent = []
cz_w.rt._submit_and_run = lambda p, d, pose, now, **kw: _ws_sent.append(float(np.asarray(p, float)[2]) * 1000.0)

# (a) withdraw_intra 在 s=+4 mm 处只退到骨面 0.0 mm，不越界
cz_w.flow.cur = "withdraw_intra"
cz_w.rt.execu = type("E", (), {"tip": lambda self=None: np.array([0.0, 0.0, 0.004])})()
cz_w._withdraw_step(10.0)
# (b) withdraw(extra_bone, seg_mm=20) 若针尖物理上仍在骨内(s=+30)，纵深防御强夹到 10 mm(→+20)
cz_w.flow.cur = "withdraw"
cz_w.rt.execu = type("E", (), {"tip": lambda self=None: np.array([0.0, 0.0, 0.030])})()
cz_w._withdraw_step(11.0)
# (c) withdraw(extra_bone, seg_mm=20) 针尖物理上已在骨外(s=-20)，放行 20 mm(→-40)
cz_w.rt.execu = type("E", (), {"tip": lambda self=None: np.array([0.0, 0.0, -0.020])})()
cz_w._withdraw_step(12.0)
ck("R5-44 WITHDRAW 骨内止于骨面(4→0)、在骨内纵深夹紧 10mm(30→20)、骨外放行 20mm(-20→-40)",
   len(_ws_sent) == 3
   and abs(_ws_sent[0] - 0.0) < 1e-6
   and abs(_ws_sent[1] - 20.0) < 1e-6
   and abs(_ws_sent[2] - (-40.0)) < 1e-6,
   _ws_sent)

# 端到端模拟骨内(77.2→0, 10mm×8) + 骨面检查点 + 骨外(0→-150, 20mm×8)：仅 16 段 + 2 次高层决策
cz_e2e = _make_stub_ctrl()
cz_e2e.flow.cur = "withdraw_intra"
cz_e2e.flow.succeeded = {"align", "hold", "entry", "verify_entry", "feed"}
cz_e2e.rt.case = cz_w.rt.case
cz_e2e.rt.cfg.segment_max_s = 6.0
_s_pos = [77.2]
cz_e2e.rt.track_state = lambda: {"s_mm": _s_pos[0], "r_mm": 0.1, "plan_mm": 77.6,
                                 "entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0])}
_e2e_segs = [0]
_e2e_decs = []


def _e2e_run(act, now, rep):
    pol = cz_e2e._node_policy(act)
    _seg = float(pol["seg_mm"] or 10.0)
    if _s_pos[0] > 0.0:
        _seg = min(_seg, 10.0)
    _stop = float(pol["stop_at_s_mm"]) if pol["stop_at_s_mm"] is not None else -150.0
    _s_pos[0] = max(_stop, _s_pos[0] - _seg)
    _e2e_segs[0] += 1
    return True, None


cz_e2e.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: _e2e_run(act, now, rep),
    "success": lambda self, act, now, rep=None: cz_e2e._succ_withdraw_reached(now, rep),
    "get": lambda self, act: type("B", (), {"spec": type("S", (), {"exec_required": False})()})(),
})()
cz_e2e._sync_barrier = lambda now, where: False
_t_sim = 10.0
while cz_e2e.flow.cur in ("withdraw_intra", "withdraw") and len(_e2e_decs) < 10:
    if not cz_e2e._maybe_auto_continue(_t_sim):
        if cz_e2e.flow.cur not in ("withdraw_intra", "withdraw"):
            break
        _e2e_decs.append((cz_e2e.flow.cur, round(_s_pos[0], 1)))
        _gid = "g-e2e-%d" % len(_e2e_decs)
        cz_e2e.rt.auth.grant = type("G", (), {"phase": "WITHDRAW", "grant_id": _gid,
                                              "expires_wall": _t_sim + 30.0})()
        cz_e2e.actions.run("WITHDRAW", _t_sim, {"action": "WITHDRAW"})
        if cz_e2e.actions.success("WITHDRAW", _t_sim) is True:
            cz_e2e._flow_autoadvance(_t_sim)
            cz_e2e._reset_grant_continue()
        else:
            cz_e2e._grant_segs_run = 1
            cz_e2e._grant_continue_id = _gid
            cz_e2e._grant_continue_phase = "WITHDRAW"
    _t_sim += 0.5
ck("R5-45 骨内/骨外两段撤回（77.2→0→-150）仅 16 段、2 次高层决策即达 done",
   _e2e_segs[0] == 16 and len(_e2e_decs) == 2
   and _e2e_decs[0][0] == "withdraw_intra" and _e2e_decs[1] == ("withdraw", 0.0)
   and cz_e2e.flow.cur == "done",
   (_e2e_segs[0], _e2e_decs, cz_e2e.flow.cur, _s_pos[0]))

# advisory 分流回归：
#   - 首次视觉 advisory：本轮暂停续行（不清登记），读走后在原授权继续且总控复核累计段数；
#   - 已复发(recurrence=True)或总控自己记的 executor advisory：不打断续行；
#   - 任何阻塞告警（blocking）：立即注销续行登记。
cy = _make_stub_ctrl()
cy.flow.cur = "withdraw"
cy.flow.succeeded = {"align", "hold", "entry", "verify_entry", "feed", "withdraw_intra"}
cy.rt.auth.grant = type("G", (), {"phase": "WITHDRAW", "grant_id": "g-adv",
                                  "expires_wall": 40.0})()
cy._grant_segs_run = 1
cy._grant_continue_id = "g-adv"
cy._grant_continue_phase = "WITHDRAW"
cy.active_record = {"reg_version": 1, "rev_epoch": 1, "batch_ids": [],
                    "warn_ids": [], "deadline": 999.0, "frozen": {}}
cy._handle_anomaly = lambda now, rep: False
cy._compliance_check = lambda now, action, rep: None
cy.actions = type("ACT", (), {
    "run": lambda self, act, now, rep: (True, None),
    "success": lambda self, act, now, rep=None: None,
})()
# 1) 首次视觉 advisory 暂停本轮续行，但不清除原授权登记
cy.bus.warn({"kind": "FRAMING", "reason": "构图 advisory", "evidence_ids": []},
            10.5, source="vision", fingerprint="vision|framing", severity="advisory")
_y1 = cy._maybe_auto_continue(11.0)
_kept_after_y1 = (cy._grant_segs_run == 1 and cy._grant_continue_id == "g-adv")
cy.bus.take_warnings(11.0)
# 2) 总控读完并再次批准同一授权下的 WITHDRAW，累计段数 1 -> 2（不重置为 1）
cy._on_orchestrator({"action": "WITHDRAW", "request_id": "req-adv-1", "evidence_ids": []},
                    11.2, source="model")
_after_orch = cy._grant_segs_run
# 3) 复发视觉 advisory 与 executor 自身 advisory 不打断下一段续行（2 -> 3）
cy.bus.warn({"kind": "FRAMING", "reason": "复发构图 advisory", "evidence_ids": []},
            11.3, source="vision", fingerprint="vision|framing", severity="advisory")
cy.bus.warn({"kind": "WATCH_NOTE", "reason": "总控自记 advisory", "evidence_ids": []},
            11.4, source="executor", fingerprint="executor|WATCH_NOTE", severity="advisory")
_y2 = cy._maybe_auto_continue(11.5)
ck("R5-46 首次视觉 advisory 仅暂停本轮；复核累计段数且复发/自记 advisory 不打断续行",
   _y1 is False and _kept_after_y1 and _after_orch == 2 and _y2 is True
   and cy._grant_segs_run == 3,
   (_y1, _kept_after_y1, _after_orch, _y2, cy._grant_segs_run))
cy.bus.warn({"kind": "SAFETY", "reason": "阻塞", "evidence_ids": []},
            12.0, source="vision", fingerprint="vision|safety", severity="blocking")
_y3 = cy._maybe_auto_continue(12.0)
ck("R5-47 阻塞告警仍立即注销续行登记",
   _y3 is False and cy._grant_segs_run == 0, (_y3, cy._grant_segs_run))


# ══════════════════════════════════════════════════════════════════ #
# 11. api7-api10 实测缺陷回归：畸形外层 JSON、规划器留痕与重试、专员/视觉重试
# ══════════════════════════════════════════════════════════════════ #
head("api7-api10 缺陷回归: 嵌套 JSON 误捞防护 + 规划/专员/视觉留痕与有限重试")

# R5-48: 复现 api8/req-vision-003 畸形外层 JSON 与 api7 截断规划 JSON，绝不误捞内层子对象
_api8_vis_bad = (
    '{"level":"WARN","evidence_ids":["batch-095"],'
    '"findings":[{"code":"FRAMING","camera":"fixed_b","detail":"偏"}],'
    '"focus":{"camera":"fixed_b"},{"camera":"fixed_c"},"reason":"bad"}'
)
try:
    V5.parse_reply(_api8_vis_bad)
    _v_bad_err = None
except V5.ClientError as exc:
    _v_bad_err = str(exc)

_api7_plan_trunc = (
    '{"entry":"align","goal":"done","nodes":['
    '{"id":"align","action":"ALIGN","pre":[],"on_success":"hold","on_fail":"align","budget":20},'
    '{"id":"hold","action":"HOLD"'
)
try:
    PL.parse(_api7_plan_trunc)
    _p_trunc_err = None
except ValueError as exc:
    _p_trunc_err = str(exc)

ck("R5-48 畸形外层/截断 JSON 不误捞内层子对象（报 REPLY_NOT_JSON / NOT_JSON）",
   _v_bad_err == "REPLY_NOT_JSON" and _p_trunc_err == "NOT_JSON",
   (_v_bad_err, _p_trunc_err))

# R5-49: _plan_from_model 留痕（mreq-planner-001 a01+a02）+ 可恢复重试 + h5_replay 字节验证
_tmp_pl = tempfile.mkdtemp(prefix="r5_plan_trace_")
cpl = _make_stub_ctrl(tmp_dir=_tmp_pl, allow_api=True)
cpl.task_actions = PACL.MODE_ACTIONS["tunnel_sim"]
cpl.planner_tries = 1
cpl.planner_meta = {}
cpl.planner_error = None
cpl.planner_source = "reference"
_pl_attempts = [0]
_valid_plan_str = json.dumps(_ref_tun.to_dict(), ensure_ascii=False)


def _pl_flaky_send(body, timeout_s=40.0, allow_api=None):
    _pl_attempts[0] += 1
    if _pl_attempts[0] == 1:
        raise C5.ClientError("EMPTY_REPLY",
                             meta={"http_status": 200, "raw_text": '{"choices":[{"message":{"content":""}}]}'},
                             visible_text="")
    return ({"_raw_text": _valid_plan_str},
            {"http_status": 200, "raw_text": '{"choices":[{"message":{"content":"ok"}}]}'})


with mock.patch("h3_llm_client.send_body", side_effect=_pl_flaky_send):
    cpl._plan_from_model(cpl.rt, ready=True)
_pl_dir = Path(_tmp_pl) / "calls" / "mreq-planner-001"
_rb_pl = R5R.rebuild(_tmp_pl, "mreq-planner-001", "a02")
ck("R5-49 _plan_from_model 首次 EMPTY_REPLY 重试 a02 成功、全链路留痕且 h5_replay 逐字节通过",
   _pl_attempts[0] == 2 and cpl.planner_source == "model" and cpl.planner_error is None
   and cpl.rt.log.has("R4_PLANNER_RETRY")
   and (_pl_dir / "a01" / "response.raw.gz").is_file()
   and (_pl_dir / "a02" / "result.json").is_file()
   and json.loads((_pl_dir / "a02" / "result.json").read_text(encoding="utf-8")).get("visible_text") == _valid_plan_str
   and _rb_pl.get("ok") is True and _rb_pl.get("body_matches_archive") is True
   and _rb_pl.get("snapshot_match") is True,
   (_pl_attempts[0], cpl.planner_source, cpl.planner_error, _rb_pl.get("problems")))

# 规划器遇到确定性离线错误立即失败不重试
cpl_off = _make_stub_ctrl(tmp_dir=tempfile.mkdtemp(prefix="r5_plan_off_"), allow_api=False)
cpl_off.task_actions = PACL.MODE_ACTIONS["tunnel_sim"]
cpl_off.planner_tries = 1
cpl_off.planner_meta = {}
cpl_off.planner_error = None
cpl_off.planner_source = "reference"
cpl_off._plan_from_model(cpl_off.rt, ready=True)
ck("R5-49b 规划器遇 ClientOffline 立即失败不重试并退回 reference",
   cpl_off.planner_source == "reference" and "ClientOffline" in str(cpl_off.planner_error)
   and not cpl_off.rt.log.has("R4_PLANNER_RETRY"),
   (cpl_off.planner_source, cpl_off.planner_error))

# R5-50: 专员 _collect_role 遇单次 EMPTY_REPLY 自动重试 a02 恢复；ClientOffline 立即失败
_tmp_rl = tempfile.mkdtemp(prefix="r5_role_retry_")
crl = _make_stub_ctrl(tmp_dir=_tmp_rl, allow_api=True)
crl.rt.cfg.model_max_retries = 2
_rl_rid = "mreq-align-001"
_rl_rec = {"frozen": _SNAP, "issued": 10.0, "deadline": 30.0,
           "reg_version": 1, "rev_epoch": 1, "batch_ids": [], "expired": False}
crl._trace_begin("align", _rl_rid, _SNAP, system="SYS_ALIGN", body=_b_txt, backend="llm")
_rl_j1 = {"event": threading.Event(), "reply": None,
          "meta": {"http_status": 200, "raw_text": '{"choices":[{"message":{"content":""}}]}'},
          "error": "ClientError: EMPTY_REPLY",
          "exc": C5.ClientError("EMPTY_REPLY", meta={"http_status": 200, "raw_text": "{}"}),
          "visible_text": "", "timeout_s": 20.0, "snap": _SNAP, "body": _b_txt}
_rl_j1["event"].set()
crl.role_jobs["align"] = {"rid": _rl_rid, "job": _rl_j1, "record": _rl_rec,
                          "system": "SYS_ALIGN", "body": _b_txt, "snap": _SNAP,
                          "timeout_s": 20.0, "retries": 0}


def _ok_role_retry(body, allow_api=None, request_id=None, timeout_s=20.0):
    return ({"status": "STABLE", "evidence_ids": [], "reason": "ok",
             "request_id": request_id,
             "_raw_text": '{"status":"STABLE","evidence_ids":[],"reason":"ok"}'},
            {"http_status": 200, "raw_text": '{"choices":[]}'})


with mock.patch("h3_llm_client.send_body", side_effect=_ok_role_retry):
    _rr1 = crl._collect_role("align", 11.0)
    crl.role_jobs["align"]["job"]["event"].wait(timeout=3.0)
    _rr2 = crl._collect_role("align", 12.0)
_rl_dir = Path(_tmp_rl) / "calls" / _rl_rid
ck("R5-50 专员 _collect_role 单次 EMPTY_REPLY 自动重试 a01→a02 并恢复",
   _rr1 is False and _rr2 is True and crl.rt.log.has("R4_ROLE_RETRY")
   and (crl.latest.get("align") or {}).get("status") == "STABLE"
   and (_rl_dir / "a01" / "result.json").is_file()
   and (_rl_dir / "a02" / "result.json").is_file(),
   (_rr1, _rr2, crl.latest.get("align")))

# R5-51: 视觉 _vision_collect 遇单次 EMPTY_REPLY 自动重试 a02 恢复；ClientOffline 立即失败
_tmp_vr = tempfile.mkdtemp(prefix="r5_vis_retry_")
cvr = _make_stub_ctrl(tmp_dir=_tmp_vr, allow_api=True)
cvr.rt.cfg.model_max_retries = 2
cvr._vision_apply = lambda *a, **k: None
_vr_calls = [0]


def _flaky_vis_send(body, allow_api=None, timeout_s=45.0):
    _vr_calls[0] += 1
    if _vr_calls[0] == 1:
        raise V5.ClientError("EMPTY_REPLY",
                             meta={"http_status": 200, "raw_text": '{"choices":[]}'},
                             visible_text="")
    return ("NORMAL", {"level": "NORMAL", "evidence_ids": [], "focus": None,
                       "reason": "清晰", "_raw_text": '{"level":"NORMAL"}'},
            {"http_status": 200, "raw_text": '{"choices":[{"message":{"content":"ok"}}]}'})


with mock.patch("h4_vision_client.send_body", side_effect=_flaky_vis_send):
    _vj1 = cvr._vision_start("req-vision-009", {"motion_active": False, "phase": "ALIGN"},
                             _picks, 10.0)
    _vj1["done"].wait(timeout=3.0)
    cvr.vision_inflight = _vj1
    _vc1 = cvr._vision_collect(10.5)
    cvr.vision_inflight["done"].wait(timeout=3.0)
    _vc2 = cvr._vision_collect(11.0)
_vr_dir = Path(_tmp_vr) / "calls" / "req-vision-009"
ck("R5-51 视觉 _vision_collect 单次 EMPTY_REPLY 复用 body 重试 a01→a02 并恢复",
   _vr_calls[0] == 2 and _vc1 is False and _vc2 is True
   and cvr.rt.log.has("R5_VISION_RETRY")
   and (_vr_dir / "a01" / "result.json").is_file()
   and (_vr_dir / "a02" / "result.json").is_file(),
   (_vr_calls[0], _vc1, _vc2))

# 视觉遇 ClientOffline 立即失败不重试
cvr_off = _make_stub_ctrl(tmp_dir=tempfile.mkdtemp(prefix="r5_vis_off_"), allow_api=False)
cvr_off.rt.cfg.model_max_retries = 2
cvr_off._vision_apply = lambda *a, **k: None
_vj_off = cvr_off._vision_start("req-vision-010", {"motion_active": False, "phase": "ALIGN"},
                                _picks, 10.0)
_vj_off["done"].wait(timeout=3.0)
cvr_off.vision_inflight = _vj_off
_vc_off = cvr_off._vision_collect(10.5)
ck("R5-51b 视觉遇 ClientOffline 立即失败不重试",
   _vc_off is True and cvr_off.vision_inflight is None
   and not cvr_off.rt.log.has("R5_VISION_RETRY"),
   (_vc_off, cvr_off.vision_inflight))

print("\n== 结果")
print("=" * 56)
if N["bad"] == 0:
    print("ALL PASS（%d 条断言）" % N["ok"])
    sys.exit(0)
else:
    print("FAIL %d / PASS %d" % (N["bad"], N["ok"]))
    for f in FAILS:
        print("  -", f)
    sys.exit(1)
