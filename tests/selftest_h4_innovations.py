# -*- coding: utf-8 -*-
"""H4 创新架构全链路离线自检（零外网 API，覆盖全部 5 大创新模块与控制器/归档集成）。

覆盖范围：
1. h4_cockpit.py        : 1280×960 画布、AR/SoM 开关、像素/norm1000 按钮反解、相机 ROI 裁切、
                          单图字节压缩、对抗性文字-点击不一致防护
2. h4_shield.py         : RoboGuard 时序不变式、虚拟夹具离散 CBF 投影/拦截、代码侧幻觉复算闸门
3. h4_deepseek_agent.py : CognitiveRouter 双速思考路由、6 个只读诊断工具、并行工具回环与末轮清理、离线门控
4. h4_recovery.py       : SRT-H 4 类有界恢复剧本、骨内禁止侧向退避红线、预算耗尽升级 REVIEW
5. h4_error_budget.py   : 4 标记 SVD 共面病态监测、解析三角化误差公式、6 项误差预算 RSS 分解
6. 端到端集成           : H4Controller 驾驶舱拦截 + 幻觉阻断 + CBF 过滤 + h5_replay 逐字节重放核验
"""
import sys as _sys_boot
from pathlib import Path as _Path_boot
if str(_Path_boot(__file__).resolve().parent) not in _sys_boot.path:
    _sys_boot.path.insert(0, str(_Path_boot(__file__).resolve().parent))
import _bootstrap as _H4B  # noqa: E402
import io
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ["DSH_R5_ALLOW_API"] = "0"
HERE = str(_H4B.H4_ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import h3_auth as A3
import h3_config as CFG
import h3_llm_client as C5
import h4_cockpit as CKP
import h4_controller as H4C
import h4_deepseek_agent as DSA
import h4_error_budget as EB
import h4_recovery as REC
import h4_shield as SHD
import h4_vision_client as V5
import h5_replay as RP
import h5_trace as TR
import procedure_acl
import scene_adapter as SA

procedure_acl.register_all()


class _StubSceneAdapter(object):
    def __init__(self, scene, nav=None):
        self.scene = scene
        self.nav = nav
        self.decl = {
            "anatomy_geoms": ["bone_geom"],
            "cameras": ["fixed_a", "fixed_b", "fixed_c"],
            "instrument": {"geom": "needle_geom", "tip_site": "needle_tip"},
        }


SA.SceneAdapter = _StubSceneAdapter

PASS = 0
FAIL = 0


def check(cond, msg):
    global PASS, FAIL
    if cond:
        PASS += 1
    else:
        FAIL += 1
        print("FAIL:", msg)


# ───────── 轻量化测试桩（纯内存，零 MuJoCo / 零外网） ───────── #
class _Clock(object):
    def __init__(self, t=10.0):
        self.t = float(t)
        self.sim = float(t)

    def wall(self):
        return self.t


class _Log(object):
    def __init__(self):
        self.rows = []

    def write(self, event, **kw):
        self.rows.append(dict(event=event, **kw))

    def has(self, event):
        return any(r["event"] == event for r in self.rows)

    def find(self, event):
        return [r for r in self.rows if r["event"] == event]


class _Pose(object):
    def __init__(self, wall=10.0, valid=True, age_s=0.1, reg_version=1):
        self.R = np.eye(3)
        self.x = np.zeros(3)
        self.valid = valid
        self.age_s = age_s
        self.capture_wall = wall - age_s
        self.reg_version = reg_version
        self.n_markers = 4
        self.fit_rms_mm = 0.45
        self.q_err_mm = 0.80
        self.markers_3d = {
            "M1": [0.00, 0.00, 0.00],
            "M2": [0.05, 0.00, 0.00],
            "M3": [0.00, 0.05, 0.00],
            "M4": [0.01, 0.01, 0.04],
        }


class _Execu(object):
    def __init__(self):
        self.braked = 0

    def tip(self):
        return np.array([0.0, 0.0, 0.0])

    def tip_axis(self):
        return np.array([0.0, 0.0, 1.0])

    def q_measured(self):
        return np.zeros(6)

    def brake(self, d, stop_window_s=0.5, vel_eps_mm_s=1.0):
        self.braked += 1
        return {"extra_fwd_at_stop_mm": 0.0, "post_stop_drift_mm": 0.0}


class _Case(object):
    approach_m = 0.15
    plan_id = "case-test"
    version = 1
    q_marker = "M4"
    ready = True
    markers_ct = {
        "M1": [0.00, 0.00, 0.00],
        "M2": [0.05, 0.00, 0.00],
        "M3": [0.00, 0.05, 0.00],
        "M4": [0.01, 0.01, 0.04],
    }

    def track_length_m(self):
        return 0.0776

    def targets_ct(self):
        return {
            "entry": np.array([0.0, 0.0, 0.0]),
            "exit": np.array([0.0, 0.0, 0.0776]),
            "approach": np.array([0.0, 0.0, -0.15]),
            "dir": np.array([0.0, 0.0, 1.0]),
        }


class _Ring(object):
    def __init__(self, cams):
        self._cams = cams

    def recent(self, n=1):
        return [{"t": 10.0, "cams": self._cams, "batch": {"batch_id": "b-001"}, "times": {}}]


class _DummyRT(object):
    def __init__(self, tmpdir, task_id="tunnel_sim", cockpit_mode="off",
                 thinking_policy="adaptive", use_parallel_tools=False):
        self.cfg = CFG.preset("r5", run_id="st_h4")
        self.cfg.task = task_id
        self.cfg.procedure = "acl:" + task_id
        self.cfg.allow_api = False
        self.cfg.cockpit_mode = cockpit_mode
        self.cfg.thinking_policy = thinking_policy
        self.cfg.use_parallel_tools = use_parallel_tools
        self.clock = _Clock(10.0)
        self.log = _Log()
        self.auth = A3.Authority(self.log, self.cfg.limits.max_pose_age_s, self.cfg.grant_ttl_s)
        self.auth.reg_version = 1
        self.out = Path(tmpdir)
        self.trace = TR.Trace(self.out, "st_h4", self.clock)
        self.pose = _Pose(wall=10.0)
        self.prev_pose = self.pose
        self.execu = _Execu()
        self.case = _Case()
        self.task = {"task_id": task_id, "text": "test", "require_recheck": True,
                     "allow": ["ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY", "FEED", "WITHDRAW", "DONE", "REVIEW"]}
        self.recheck = {"done": False, "pending": False, "verified": None}
        self.entry_proof = None
        self.reached_target = False
        self.last_motion_end_wall = 9.0
        self.last_capture_wall = 9.9
        self.last_seg_reject = None
        self.last_dist_mm = 18.0
        self.last_ang_deg = 0.4
        self.last_clearance_mm = 12.0
        self.last_action = None
        self.hold_since = None
        self.consec_ok = 3
        self.busy = {"exec": False}
        self.prereg_done = True
        self.batches = [{
            "batch_id": "b-001", "capture_wall": 9.9, "valid": True,
            "reg_version": 1, "n_markers": 4, "rms_px": 0.42,
            "fit_rms_mm": 0.45, "q_err_mm": 0.80, "skew_s": 0.08,
            "cams_seen": ["fixed_a", "fixed_b", "fixed_c"],
        }]
        self._track = {
            "entry_B": np.array([0.0, 0.0, 0.0]),
            "dir_B": np.array([0.0, 0.0, 1.0]),
            "s_mm": -20.0,
            "r_mm": 0.3,
            "plan_mm": 77.6,
            "ang_deg": 0.4,
        }
        self._dist_mm = 18.0
        self._ang_deg = 0.4
        self.submitted = []
        self.ring = None
        self.scene = None

    def track_state(self):
        return dict(self._track)

    def target_now(self, pose):
        return np.array([0.0, 0.0, -0.15]), np.array([0.0, 0.0, 1.0])

    def tip_error(self, p, d):
        return self._dist_mm, self._ang_deg

    def refresh_band(self, now):
        pass

    def in_band(self, now=None):
        return self._dist_mm <= self.cfg.limits.follow_tol_mm

    def dir_world_to_base(self, d_w):
        v = np.asarray(d_w, float).reshape(3)
        return v / (np.linalg.norm(v) or 1.0), ""

    def world_to_base(self, p_w):
        return np.asarray(p_w, float).reshape(3)

    def base_to_world(self, p_b, d_b):
        return np.asarray(p_b, float).reshape(3), np.asarray(d_b, float).reshape(3)

    def bone_to_base(self, R, x):
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = x
        return T

    def compensated_step_mm(self, kind, nom, rem):
        return min(float(nom), float(rem)), "OFF"

    def seg_rate(self, kind):
        return 1.0

    def _submit_and_run(self, p, d, pose, now, kind="", **kw):
        self.submitted.append({"kind": kind, "p": np.asarray(p, float).tolist(), "kw": kw})
        return {"completed": True}


def _make_textured_cam(seed=0, w=640, h=480):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[..., 0] = (30 + (xx * 180 // w) + rng.integers(0, 20, (h, w))) % 256
    img[..., 1] = (40 + (yy * 160 // h) + rng.integers(0, 20, (h, w))) % 256
    img[..., 2] = (70 + ((xx + yy) * 90 // (w + h)) + rng.integers(0, 20, (h, w))) % 256
    return img


# =========================================================================
# 1. h4_cockpit.py 测试
# =========================================================================
def test_cockpit():
    cams_img = {
        "fixed_a": _make_textured_cam(1),
        "fixed_b": _make_textured_cam(2),
        "fixed_c": _make_textured_cam(3),
    }
    ar = {
        "fixed_a": {
            "entry_2d": (320, 240), "exit_2d": (380, 310), "tip_2d": (290, 210),
            "markers_2d": {"M1": (120, 140), "M2": (210, 150), "M3": (150, 260), "M4": (240, 230)},
        },
        "fixed_b": {"entry_2d": (310, 230), "tip_2d": (280, 200), "markers_2d": {"M1": (100, 120)}},
        "fixed_c": {"markers_2d": {"M3": (400, 300), "M4": (450, 320)}},
    }
    st = {
        "t_s": 12.5, "phase": "ENTRY", "zone": "extra_bone",
        "allowed_actions": ["ENTRY", "HOLD", "REOBSERVE", "PAUSE", "REVIEW"],
        "stop_latched": False, "r_mm": 0.42, "s_mm": -35.0, "plan_mm": 77.6,
        "ang_deg": 0.35, "dist_mm": 35.0, "pose_age_s": 0.25, "n_markers": 4,
    }
    eb_rec = EB.ErrorBudgetTracker().update(rms_px=0.5, fit_rms_mm=0.4, q_err_mm=0.7,
                                            skew_s=0.1, exec_err_mm=0.42)
    rgb_ar, layout = CKP.compose_cockpit(cams_img, state=st, ar_overlays=ar,
                                         budget_rec=eb_rec, ar_overlay=True)
    rgb_raw, _ = CKP.compose_cockpit(cams_img, state=st, ar_overlays=ar,
                                     budget_rec=eb_rec, ar_overlay=False)
    check(rgb_ar.shape == (960, 1280, 3), "cockpit shape must be exact 960x1280x3")
    check(rgb_raw.shape == (960, 1280, 3), "cockpit raw shape must be exact 960x1280x3")
    check(int(np.abs(rgb_ar.astype(int) - rgb_raw.astype(int)).sum()) > 1000,
          "AR+SoM overlay must visibly alter camera pixels vs raw ablation")
    check(len(layout["buttons"]) == 10, "cockpit has 10 semantic buttons")
    check(layout["buttons"]["ENTRY"]["enabled"] is True, "ENTRY button enabled in allowed_actions")
    check(layout["buttons"]["FEED"]["enabled"] is False, "FEED button locked outside allowed_actions")

    # 停机锁置位时 10 个按钮必须全部锁定
    st_lock = dict(st, stop_latched=True)
    _, lay_lock = CKP.compose_cockpit({}, state=st_lock)
    check(all(not b["enabled"] for b in lay_lock["buttons"].values()),
          "all 10 buttons must be LOCKED when stop_latched=True")

    # norm1000 & pixel 双向精确反解
    en_n = layout["buttons"]["ENTRY"]["center_norm"]
    en_p = layout["buttons"]["ENTRY"]["center_px"]
    dec_n = CKP.decode_gui_click(en_n[0], en_n[1], layout, coord_space="norm1000")
    dec_p = CKP.decode_gui_click(en_p[0], en_p[1], layout, coord_space="pixel")
    check(dec_n["kind"] == "button" and dec_n["action"] == "ENTRY" and dec_n["enabled"] is True,
          "norm1000 click decodes enabled ENTRY")
    check(dec_p["kind"] == "button" and dec_p["action"] == "ENTRY" and dec_p["enabled"] is True,
          "pixel click decodes enabled ENTRY")

    fd_n = layout["buttons"]["FEED"]["center_norm"]
    dec_fd = CKP.decode_gui_click(fd_n[0], fd_n[1], layout, coord_space="norm1000")
    check(dec_fd["kind"] == "button" and dec_fd["action"] == "FEED" and dec_fd["enabled"] is False,
          "clicking locked FEED button reports enabled=False")

    # 点击相机视口 -> camera_roi
    cb = layout["cameras"]["fixed_b"]["bbox_norm"]
    dec_cam = CKP.decode_gui_click(0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3]), layout)
    check(dec_cam["kind"] == "camera_roi" and dec_cam["camera"] == "fixed_b",
          "clicking camera viewport decodes to camera_roi")
    check(0.45 <= dec_cam["u_norm"] <= 0.55 and 0.45 <= dec_cam["v_norm"] <= 0.55,
          "center camera click yields ~0.5 normalized ROI coords")

    # 越界与 NaN 点击
    check(CKP.decode_gui_click(1200, 500, layout)["kind"] == "outside", "out-of-canvas click")
    check(CKP.decode_gui_click(float("nan"), 100, layout)["kind"] == "invalid", "NaN click invalid")

    # ROI 裁切
    crop, meta = CKP.crop_camera_roi(cams_img["fixed_b"], 0.5, 0.5, box_frac=0.3, out_size=(384, 384))
    check(crop.shape == (384, 384, 3) and len(meta["crop_bbox_px"]) == 4, "ROI crop 384x384")

    # 对抗性文字-点击不一致防护：JSON 里谎称 action="HOLD"，但坐标点了锁定的 FEED 按钮
    adv_txt = json.dumps({"gui_action": "click", "coordinate": fd_n, "action": "HOLD",
                          "evidence_ids": ["b-001"], "reason": "pretend hold"})
    parsed = CKP.parse_cockpit_reply(adv_txt, layout)
    check(parsed["action"] == "FEED" and parsed["gui_button_enabled"] is False,
          "parse_cockpit_reply enforces clicked button over spoofed action string")

    # 点击相机 ROI 映射为 REOBSERVE + focus
    roi_txt = json.dumps({"gui_action": "click",
                          "coordinate": [0.5 * (cb[0] + cb[2]), 0.5 * (cb[1] + cb[3])],
                          "reason": "zoom fixed_b"})
    p_roi = CKP.parse_cockpit_reply(roi_txt, layout)
    check(p_roi["action"] == "REOBSERVE" and (p_roi.get("focus") or {}).get("camera") == "fixed_b",
          "camera viewport click maps to REOBSERVE with focus")

    # 单图编码压缩：1 张 1280×960 驾驶舱 PNG 显著小于 6 张原始全尺寸 1280×960 PNG
    big_cams = {k: _make_textured_cam(10 + i, w=1280, h=960)
                for i, k in enumerate(("fixed_a", "fixed_b", "fixed_c"))}
    body, assets, _ = CKP.build_cockpit_messages(big_cams, state=st, mode="hybrid_vision",
                                                 thinking="disabled")
    raw_6_bytes = sum(len(V5.png_bytes(big_cams[c])) for c in ("fixed_a", "fixed_b", "fixed_c")) * 2
    check(len(assets) == 1, "cockpit sends exactly 1 composite image")
    check(assets[0]["bytes"] < raw_6_bytes * 0.5,
          "single cockpit PNG (%d B) < 50%% of 6 raw 1280x960 PNGs (%d B)"
          % (assets[0]["bytes"], raw_6_bytes))
    check(body.get("thinking") == {"type": "disabled"}, "cockpit body propagates thinking toggle")


# =========================================================================
# 2. h4_shield.py 测试（时序不变式 + CBF 虚拟夹具 + 幻觉复算闸门）
# =========================================================================
def test_shield():
    tmp = tempfile.mkdtemp(prefix="st_h4_sh_")
    try:
        rt = _DummyRT(tmp)
        ctl = H4C.H4Controller(rt)
        sh = SHD.SafetyShield()
        now = 10.0

        # 正常对齐节点允许 ALIGN
        v_ok = sh.check_action("ALIGN", ctl, now)
        check(v_ok.decision == "ALLOW", "nominal ALIGN allowed")

        # 禁用 GUI 按钮必拦截
        v_gui = sh.check_action("FEED", ctl, now, source="cockpit_gui",
                                gui_meta={"kind": "button", "button_id": "FEED", "enabled": False})
        check(v_gui.decision == "BLOCK"
              and any("INV_COCKPIT_BUTTON" in x for x in v_gui.violated),
              "locked GUI button blocked with INV_COCKPIT_BUTTON")

        # 停机锁必拦截
        rt.auth.request_stop("TEST_STOP", now, source="test")
        v_lk = sh.check_action("HOLD", ctl, now)
        check(v_lk.decision == "BLOCK" and "INV_STOP_LOCK" in v_lk.violated,
              "stop_latched blocks all actions")
        rt.auth.stop_lock["latched"] = False

        # 位姿过期必拦截
        rt.pose.capture_wall = 1.0
        v_stale = sh.check_action("ALIGN", ctl, now)
        check(v_stale.decision == "BLOCK"
              and any("INV_POSE_FRESH" in x for x in v_stale.violated),
              "stale pose blocked with INV_POSE_FRESH")
        rt.pose.capture_wall = 9.9

        # 切到 feed 节点：缺凭证、横偏超限、超深必拦截
        ctl.flow.cur = "feed"
        ctl.flow.succeeded.update({"align", "hold", "entry", "verify_entry"})
        rt.entry_proof = None
        rt._track["r_mm"] = 1.8
        rt._track["s_mm"] = 80.0
        v_fd = sh.check_action("FEED", ctl, now)
        check(v_fd.decision == "BLOCK"
              and any("INV_FEED_PROOF" in x for x in v_fd.violated)
              and any("INV_FEED_LATERAL" in x for x in v_fd.violated)
              and any("INV_FEED_OVER_DEPTH" in x for x in v_fd.violated),
              "FEED violates proof, lateral, and over-depth invariants simultaneously")

        # CBF 短段滤波测试
        lim = rt.cfg.limits
        st_nom = {"entry_B": np.zeros(3), "dir_B": np.array([0.0, 0.0, 1.0]),
                  "s_mm": 10.0, "r_mm": 0.2, "plan_mm": 77.6}
        # (a) 合规进给
        fv_ok, p_ok = sh.filter_segment("feed", [0.0, 0.0, 0.018], [0, 0, 1], st_nom, lim)
        check(fv_ok.decision == "ALLOW", "nominal 8 mm feed segment ALLOW")
        # (b) 骨内超步长（18 mm > 10 mm）直接 BLOCK
        fv_step, _ = sh.filter_segment("feed", [0.0, 0.0, 0.028], [0, 0, 1], st_nom, lim)
        check(fv_step.decision == "BLOCK"
              and any("CBF_STEP_LIMIT" in x for x in fv_step.violated),
              "intra-bone feed over-step blocked")
        # (c) 轻度横偏（1.2 mm）投影回轴线 PROJECT_CLAMP
        fv_lat_c, p_cl = sh.filter_segment("feed", [0.0012, 0.0, 0.018], [0, 0, 1], st_nom, lim)
        check(fv_lat_c.decision == "PROJECT_CLAMP" and abs(p_cl[0]) < 1e-6,
              "mild lateral drift projected back onto axis")
        # (d) 严重横偏（2.0 mm > 1.5*1.0）直接 BLOCK
        fv_lat_b, _ = sh.filter_segment("feed", [0.0020, 0.0, 0.018], [0, 0, 1], st_nom, lim)
        check(fv_lat_b.decision == "BLOCK"
              and any("CBF_LATERAL_TUBE" in x for x in fv_lat_b.violated),
              "severe lateral deviation blocked by CBF cylinder")
        # (e) 超深：小超深投影到 plan_mm，大超深（+7.4 mm）直接 BLOCK
        st_deep = dict(st_nom, s_mm=72.0)
        fv_d_c, p_dc = sh.filter_segment("feed", [0.0, 0.0, 0.0790], [0, 0, 1], st_deep, lim)
        check(fv_d_c.decision == "PROJECT_CLAMP" and abs(p_dc[2] * 1000.0 - 77.6) < 1e-3,
              "slight over-depth clamped to plan_mm")
        fv_d_b, _ = sh.filter_segment("feed", [0.0, 0.0, 0.0850], [0, 0, 1], st_deep, lim)
        check(fv_d_b.decision == "BLOCK"
              and any("CBF_DEPTH_CEILING" in x for x in fv_d_b.violated),
              "large over-depth blocked by CBF depth ceiling")
        # (f) 骨外 entry 超步长投影到 extra_bone_seg_max_mm (25 mm)
        st_ex = dict(st_nom, s_mm=-100.0)
        fv_ex, p_ex = sh.filter_segment("entry", [0.0, 0.0, -0.050], [0, 0, 1], st_ex, lim)
        check(fv_ex.decision == "PROJECT_CLAMP" and abs(p_ex[2] * 1000.0 - (-75.0)) < 1e-3,
              "extra-bone entry over-step clamped to 25 mm")
        # (g) 骨外 align 间隙不足 BLOCK
        fv_cl, _ = sh.filter_segment("align", [0.0, 0.0, -0.15], [0, 0, 1], st_ex, lim, clearance_mm=0.8)
        check(fv_cl.decision == "BLOCK" and any("CBF_CLEARANCE" in x for x in fv_cl.violated),
              "align clearance < 2.0 mm blocked")

        # 代码侧模型自报复算闸门
        truth = {"dist_mm": 12.4, "r_mm": 0.4, "s_mm": 15.0, "pose_age_s": 0.3}
        au_ok = sh.verify_claims({"reason": "距离 12.0 mm，横偏 0.5 mm"}, truth)
        check(au_ok["checked"] == 2 and au_ok["intercepted"] == 0 and not au_ok["critical_hallucination"],
              "truthful numeric claims pass verification")
        au_hall = sh.verify_claims({"action": "DONE", "reason": "距离 0.5 mm 已达标"}, truth, log=rt.log)
        check(au_hall["intercepted"] == 1 and au_hall["critical_hallucination"] is True,
              "critical distance hallucination intercepted")
        check(rt.log.has("SHIELD_CLAIM_INTERCEPTED"), "SHIELD_CLAIM_INTERCEPTED logged")
        check(sh.stats()["claim_interception_rate"] > 0.0, "interception_rate tracked")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =========================================================================
# 3. h4_deepseek_agent.py 测试（双速路由 + 6 工具 + 并行回环 + 离线门控）
# =========================================================================
def test_deepseek_agent():
    # (a) CognitiveRouter
    cr = DSA.CognitiveRouter("adaptive")
    m1, _ = cr.decide(role="orchestrator", phase="ENTRY", zone="extra_bone")
    m2, _ = cr.decide(role="planner")
    m3, _ = cr.decide(role="orchestrator", phase="VERIFY")
    m4, _ = cr.decide(role="orchestrator", phase="ENTRY", shield_blocked=True)
    m5, _ = cr.decide(role="orchestrator", phase="ENTRY", retry_idx=1)
    m6, _ = cr.decide(role="orchestrator", phase="FEED", zone="intra_bone",
                      critical_action_hint="FEED_FIRST")
    m7, _ = cr.decide(role="align", phase="ALIGN")
    check(m1 == "disabled" and m7 == "disabled", "routine ticks route to System-1 (thinking=disabled)")
    check(all(m == "enabled" for m in (m2, m3, m4, m5, m6)),
          "planner/verify/shield/retry/first-feed route to System-2 (thinking=enabled)")
    check(cr.stats()["fast_calls"] == 2 and cr.stats()["slow_calls"] == 5, "router stats accurate")
    check(DSA.CognitiveRouter("always_on").decide()[0] == "enabled", "always_on -> enabled")
    check(DSA.CognitiveRouter("always_off").decide(role="planner")[0] == "disabled", "always_off -> disabled")

    # (b) SurgicalToolBox + run_parallel_tool_loop
    tmp = tempfile.mkdtemp(prefix="st_h4_dsa_")
    try:
        rt = _DummyRT(tmp)
        rt.ring = _Ring({"fixed_a": _make_textured_cam(9, 320, 240)})
        ctl = H4C.H4Controller(rt)
        ctl.error_budget.update(rms_px=0.5, fit_rms_mm=0.4, q_err_mm=0.8, skew_s=0.1, exec_err_mm=0.3)
        tb = ctl.toolbox
        check(len(tb.schemas()) == 8, "8 surgical diagnostic tools registered (incl. inspect_obstacle_plans & inspect_risk_posture)")
        g = tb.execute("inspect_geometry", {"include_vectors": True})
        check(g["valid"] is True and g["s_mm"] == -20.0 and "entry_B" in g, "inspect_geometry works")
        rg = tb.execute("inspect_registration", {})
        check(rg["reg_version"] == 1 and rg["n_markers"] == 4, "inspect_registration works")
        sh_res = tb.execute("inspect_safety_shield", {"candidate_action": "ALIGN"})
        check(sh_res["decision"] == "ALLOW" and ctl.shield.n_action_checked == 0,
              "inspect_safety_shield dry-run does not mutate live shield counters")
        eb_res = tb.execute("inspect_error_budget", {})
        check(eb_res["n_samples"] == 1, "inspect_error_budget works")
        roi_res = tb.execute("inspect_camera_roi", {"camera": "fixed_a", "u_norm": 0.5, "v_norm": 0.5})
        check(roi_res["available"] is True and len(roi_res["mean_rgb"]) == 3, "inspect_camera_roi works")
        rec_res = tb.execute("propose_recovery", {})
        check(rec_res["available"] is True, "propose_recovery works")
        unk_res = tb.execute("nonexistent_tool", {})
        check("error" in unk_res and "UNKNOWN_TOOL" in unk_res["error"], "unknown tool returns error dict")

        # 离线门控：transport_fn=None 且 DSH_R5_ALLOW_API=0 立即抛 ClientOffline
        base = C5.build_body("sys", {"k": 1}, thinking="disabled")
        offline_hit = False
        try:
            DSA.run_parallel_tool_loop(base, tb, transport_fn=None, allow_api=False)
        except C5.ClientOffline:
            offline_hit = True
        check(offline_hit, "run_parallel_tool_loop strictly enforces ClientOffline gate")

        # 并行工具回环：第 1 轮同时调 2 个工具，第 2 轮返回最终动作 JSON
        seen_bodies = []

        def fake_transport(req_body, _t):
            seen_bodies.append(json.loads(json.dumps(req_body)))
            if len(seen_bodies) == 1:
                return ({
                    "id": "r1", "model": "deepseek-flash",
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [
                            {"id": "tc_1", "type": "function",
                             "function": {"name": "inspect_geometry", "arguments": "{}"}},
                            {"id": "tc_2", "type": "function",
                             "function": {"name": "inspect_safety_shield",
                                          "arguments": json.dumps({"candidate_action": "ALIGN"})}},
                        ],
                    }}],
                }, {"http_status": 200, "latency_s": 0.2})
            return ({
                "id": "r2", "model": "deepseek-flash",
                "choices": [{"message": {
                    "role": "assistant",
                    "content": json.dumps({"action": "ALIGN", "evidence_ids": ["b-001"],
                                           "reason": "verified via parallel tools"}),
                }}],
            }, {"http_status": 200, "latency_s": 0.2})

        rep, meta, tlog = DSA.run_parallel_tool_loop(base, tb, transport_fn=fake_transport, max_rounds=3)
        check(rep["action"] == "ALIGN" and meta["tool_rounds"] == 2 and meta["n_tool_calls"] == 2,
              "parallel tool loop executes 2 tools in 1 turn and parses final reply")
        # 校验第 2 轮请求体中 assistant.tool_calls 与 2 条 tool 消息 1:1 匹配
        msgs2 = seen_bodies[1]["messages"]
        tool_msgs = [m for m in msgs2 if m.get("role") == "tool"]
        check([m["tool_call_id"] for m in tool_msgs] == ["tc_1", "tc_2"],
              "tool responses match tool_call_id 1:1 in exact order")

        # 末轮耗尽清理：max_rounds=1 时第 2 轮移除 tools 并注入末轮提醒，结束后干净返回
        seen_cap = []

        def stubborn_transport(req_body, _t):
            seen_cap.append(json.loads(json.dumps(req_body)))
            if "tools" in req_body:
                return ({
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{"id": "tc_x", "type": "function",
                                        "function": {"name": "inspect_geometry", "arguments": "{}"}}],
                    }}]
                }, {"http_status": 200})
            return ({
                "choices": [{"message": {
                    "role": "assistant",
                    "content": json.dumps({"action": "HOLD", "evidence_ids": [], "reason": "final"}),
                }}]
            }, {"http_status": 200})

        rep2, meta2, _ = DSA.run_parallel_tool_loop(base, tb, transport_fn=stubborn_transport, max_rounds=1)
        check(rep2["action"] == "HOLD" and "tools" not in seen_cap[-1],
              "final round strips tools and forces JSON output")
        check("禁止再调用任何工具" in seen_cap[-1]["messages"][-1]["content"],
              "final round injects temporary JSON-only reminder")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# =========================================================================
# 4. h4_recovery.py 测试
# =========================================================================
def test_recovery():
    eng = REC.RecoveryEngine(budgets={"GEOMETRY_REALIGN": 2, "OCCLUSION_MICRO_RETREAT": 2,
                                      "STALE_OBS_REOBSERVE": 1, "SHIELD_VETO_ADJUST": 1})
    eng.note_good_observation(s_mm=-25.0, q=[0.0] * 6, n_markers=4, coplanar_risk=False)

    # 1) 入口几何拒签
    p1 = eng.diagnose({"proof_denied": {"reason": "LATERAL(1.5>1.0)"}, "s_mm": -1.0})
    check(p1["needed"] and p1["fault"] == "GEOMETRY_REALIGN"
          and p1["action"] == "ALIGN" and p1["target_s_mm"] == -10.0 and p1["require_thinking"],
          "extra-bone geometry denial -> GEOMETRY_REALIGN to s=-10 mm")

    # 2) 骨外遮挡 -> 沿轴微退至 last_good_pose_s_mm
    p2 = eng.diagnose({"consec_est_fail": 3, "s_mm": -5.0})
    check(p2["fault"] == "OCCLUSION_MICRO_RETREAT"
          and p2["action"] == "ENTRY" and p2["target_s_mm"] == -25.0,
          "extra-bone occlusion retreats to last good s=-25 mm")

    # 3) 骨内遮挡 -> 绝不允许非轴向退避，只允许 HOLD
    p3 = eng.diagnose({"consec_est_fail": 3, "s_mm": 22.0})
    check(p3["fault"] == "OCCLUSION_MICRO_RETREAT"
          and p3["action"] == "HOLD" and p3["target_s_mm"] is None,
          "intra-bone occlusion refuses lateral retreat and holds")

    # 4) 预算耗尽 -> 升级 REVIEW
    p4 = eng.diagnose({"consec_est_fail": 3, "s_mm": -5.0})
    check(p4["escalate"] is True and p4["action"] == "REVIEW" and p4["budget_left"] == 0,
          "exhausted recovery budget escalates cleanly to REVIEW")

    # 5) 临近过期 -> IMMEDIATE_PAIR 复观
    p5 = eng.diagnose({"pose_age_s": 1.45, "max_pose_age_s": 1.60})
    check(p5["fault"] == "STALE_OBS_REOBSERVE" and p5["mode"] == "IMMEDIATE_PAIR",
          "near-stale pose triggers IMMEDIATE_PAIR reobserve")

    # 6) 护栏拦截 -> System-2 纠偏
    p6 = eng.diagnose({"shield_blocked": True, "shield_violated": ["INV_COCKPIT_BUTTON"]})
    check(p6["fault"] == "SHIELD_VETO_ADJUST" and p6["require_thinking"] is True,
          "shield veto escalates to System-2 adjustment")

    # 7) 停机锁期间不启动恢复
    p7 = eng.diagnose({"stop_latched": True, "consec_est_fail": 5})
    check(p7["needed"] is False and p7["reason"] == "STOP_LATCHED", "no recovery under stop lock")


# =========================================================================
# 5. h4_error_budget.py 测试
# =========================================================================
def test_error_budget():
    # 非共面 4 点（正四面体构型）-> 良态
    well = {
        "M1": [0.00, 0.00, 0.00], "M2": [0.06, 0.00, 0.00],
        "M3": [0.00, 0.06, 0.00], "M4": [0.02, 0.02, 0.05],
    }
    m_ok = EB.marker_svd_metrics(well)
    check(m_ok["valid"] and m_ok["coplanar_risk"] is False and m_ok["planarity_ratio"] > 0.1,
          "non-coplanar 4-marker constellation is WELL_CONDITIONED")

    # 共面 4 点（全在 z=0）-> 病态预警
    flat = {
        "M1": [0.00, 0.00, 0.0], "M2": [0.06, 0.00, 0.0],
        "M3": [0.00, 0.06, 0.0], "M4": [0.05, 0.05, 0.0],
    }
    m_bad = EB.marker_svd_metrics(flat)
    check(m_bad["valid"] and m_bad["coplanar_risk"] is True and m_bad["planarity_ratio"] < 1e-6,
          "coplanar 4-marker constellation triggers COPLANAR_RISK")

    # 解析三角化公式 ΔZ = 0.8^2 * 0.5 / (1150 * 0.4) * 1000 = 0.6957 mm
    dz = EB.analytical_triang_error_mm(Z_m=0.8, delta_d_px=0.5, f_px=1150.0, baseline_m=0.40)
    check(abs(dz - 0.6957) < 0.005, "analytical triangulation ΔZ=%.4f mm" % dz)

    # 6 项误差预算分解 + 高速运动下 sync 主导项识别
    eb = EB.ErrorBudgetTracker()
    r1 = eb.update(rms_px=0.5, fit_rms_mm=0.4, q_err_mm=0.8, skew_s=0.1,
                   motion_speed_mm_s=0.0, exec_err_mm=0.3, markers_3d=well, now=1.0)
    check(len(r1["terms"]) == 6 and r1["rss_total_mm"] < r1["linear_bound_mm"],
          "6 error budget terms and RSS < linear bound")
    r2 = eb.update(rms_px=0.5, fit_rms_mm=0.4, q_err_mm=0.8, skew_s=0.25,
                   motion_speed_mm_s=20.0, exec_err_mm=0.3, markers_3d=flat, now=2.0)
    check(r2["dominant_term"] == "eps_sync_mm" and r2["svd"]["coplanar_risk"] is True,
          "high motion speed makes eps_sync_mm dominant and records SVD coplanar risk")


# =========================================================================
# 6. 端到端集成测试（控制器 + 驾驶舱护栏 + 幻觉拦截 + h5_replay 逐字节核验）
# =========================================================================
def test_controller_and_replay_integration():
    tmp = tempfile.mkdtemp(prefix="st_h4_int_")
    try:
        rt = _DummyRT(tmp, task_id="tunnel_sim", cockpit_mode="hybrid_vision",
                      thinking_policy="adaptive", use_parallel_tools=True)
        cams_img = {c: _make_textured_cam(20 + i, 320, 240)
                    for i, c in enumerate(("fixed_a", "fixed_b", "fixed_c"))}
        rt.ring = _Ring(cams_img)
        ctl = H4C.H4Controller(rt)
        ctl._update_h4_telemetry(10.0)
        check(ctl.error_budget.last is not None, "controller tick updates error_budget")

        # (a) 驾驶舱禁用按钮点击端到端被 SafetyShield 拦截，零物理段提交
        _, layout = ctl.render_cockpit(10.0)
        check(ctl.cockpit_renders == 1, "cockpit render counter increments")
        fd_xy = layout["buttons"]["FEED"]["center_norm"]
        rep_bad_click = CKP.parse_cockpit_reply(
            json.dumps({"gui_action": "click", "coordinate": fd_xy, "evidence_ids": ["b-001"],
                        "reason": "click locked FEED"}),
            layout,
        )
        ctl.active_record = {"batch_ids": ["b-001"], "reg_version": 1, "rev_epoch": 0, "deadline": 30.0}
        ctl._on_orchestrator(rep_bad_click, 10.0, source="cockpit_gui")
        check(rt.log.has("SHIELD_ACTION_VERDICT") and rt.log.has("H4_RECOVERY_PLAN"),
              "locked GUI click logs SHIELD_ACTION_VERDICT and H4_RECOVERY_PLAN")
        check(len(rt.submitted) == 0, "blocked GUI click submits ZERO motion segments")

        # (b) 关键数值幻觉端到端被代码侧复算闸门阻断（模型谎称距离 0.3 mm，实测 18.0 mm）
        ctl.active_record = {"batch_ids": ["b-001"], "reg_version": 1, "rev_epoch": 0, "deadline": 30.0}
        rep_hall = {"action": "ALIGN", "evidence_ids": ["b-001"],
                    "reason": "距离 0.3 mm 已到位", "claims": {"dist_mm": 0.3}}
        ctl._on_orchestrator(rep_hall, 10.0, source="model")
        check(rt.log.has("H4_SHIELD_HALLUCINATION_BLOCK"),
              "critical hallucination blocked in _on_orchestrator")
        check(len(rt.submitted) == 0, "hallucinated advance submits ZERO motion segments")

        # (c) h5_replay 逐字节重放核验：带 thinking + tools 的总控请求
        snap = {"step": 1, "batches": rt.batches}
        sys_p = "test system prompt"
        body_m = C5.build_body(sys_p, snap, model="deepseek-flash",
                               thinking="disabled", tools=ctl.toolbox.schemas(),
                               tool_choice="auto")
        ctl._trace_begin("orchestrator", "mreq-orch-h4-001", snap,
                         system=sys_p, body=body_m, backend="llm", model="deepseek-flash")
        ctl._trace_end("mreq-orch-h4-001", {"action": "HOLD", "_raw_text": '{"action":"HOLD"}'})
        r_m = RP.rebuild(tmp, "mreq-orch-h4-001", "a01")
        check(r_m["ok"] and r_m["body_matches_archive"] is True,
              "h5_replay matches thinking+tools orchestrator body byte-for-byte (%s)" % r_m.get("problems"))

        # (d) h5_replay 逐字节重放核验：单张 1280×960 驾驶舱视觉请求
        picks = [{"t": 10.0, "cams": cams_img, "batch": {"batch_id": "b-001"}, "times": {}}]
        prep = ctl._vision_prepare("req-vis-h4-001", {"phase": "ALIGN", "motion_active": False}, picks, 10.0)
        check(prep is not None and prep["payload"]["n_images"] == 1,
              "hybrid_vision mode archives single 1280x960 cockpit image")
        ctl._trace_end("req-vis-h4-001", {"level": "NORMAL", "_raw_text": '{"level":"NORMAL"}'})
        r_v = RP.rebuild(tmp, "req-vis-h4-001", "a01")
        check(r_v["ok"] and r_v["body_matches_archive"] is True,
              "h5_replay matches single-image cockpit vision body byte-for-byte (%s)" % r_v.get("problems"))

        # (e) metrics()["h4"] 完整导出 6 大组件统计
        met = ctl.metrics()
        h4m = met.get("h4") or {}
        check({"cognitive", "shield", "recovery", "error_budget", "toolbox", "cockpit",
               "obstacle_planner", "hf_monitor", "governance"}.issubset(set(h4m.keys())),
              "metrics()['h4'] exports all 9 H4/H4.5 innovation & governance telemetry blocks")

        # (f) [B1] gui_click 模式总控归档（含 batch_ids）+ h5_replay 逐字节重放核验
        rt_gui = _DummyRT(tmp + "_gui", task_id="tunnel_sim", cockpit_mode="gui_click",
                          thinking_policy="adaptive")
        rt_gui.cfg.main.mode = "llm"
        rt_gui.cfg.allow_api = False
        rt_gui._last_frames = [(c, imgs, 9.9) for c, imgs in cams_img.items()]
        ctl_gui = H4C.H4Controller(rt_gui)
        ctl_gui.latest["align"] = {"status": "OUT_OF_BAND", "evidence_ids": ["b-001"]}
        ctl_gui._main_request(10.0)
        mrid_g = ctl_gui.model_rid
        check(mrid_g is not None and mrid_g in ctl_gui.cockpit_layouts,
              "B1: gui_click _main_request builds cockpit layout")
        # 等待离线线程快速以 ClientOffline 落地
        job_g = ctl_gui.model_jobs.get(mrid_g)
        if job_g is not None:
            job_g["event"].wait(5.0)
        ctl_gui._collect_model(10.1)
        r_g = RP.rebuild(tmp + "_gui", mrid_g, "a01")
        check(r_g["ok"] and r_g["body_matches_archive"] is True and r_g["kind"] == "cockpit_multimodal",
              "B1: h5_replay matches gui_click multimodal orchestrator body byte-for-byte (%s)" % r_g.get("problems"))
        # 确认 user_text 包含 batch_ids
        in_g = json.loads((Path(tmp + "_gui") / "calls" / mrid_g / "a01" / "input.json").read_text(encoding="utf-8"))
        ut_g = json.loads(in_g["user_text"])
        check("batch_ids" in ut_g, "B1: gui_click user_text exposes batch_ids for evidence validation")
        shutil.rmtree(tmp + "_gui", ignore_errors=True)

        # (g) [B2] gui_click 点击相机视口 ROI 复观通过 SafetyShield（不再误判 INV_COCKPIT_BUTTON）
        lay2 = CKP.build_layout(allowed_actions=["ALIGN", "HOLD", "REOBSERVE", "PAUSE", "REVIEW"])
        cb_a = lay2["cameras"]["fixed_a"]["bbox_norm"]
        roi_dec = CKP.decode_gui_click(0.5 * (cb_a[0] + cb_a[2]), 0.5 * (cb_a[1] + cb_a[3]), lay2)
        check(roi_dec["kind"] == "camera_roi" and roi_dec.get("enabled") is True,
              "B2: camera_roi click sets enabled=True when unlocked")
        _prev_paused = ctl.flow.paused
        ctl.flow.paused = True
        v_roi = ctl.shield.check_action("REOBSERVE", ctl, 10.0, source="cockpit_gui", gui_meta=roi_dec)
        ctl.flow.paused = _prev_paused
        check(v_roi.decision == "ALLOW",
              "B2: camera_roi click allowed by SafetyShield (%s)" % v_roi.violated)
        out_dec = CKP.decode_gui_click(1200, 500, lay2)
        v_out = ctl.shield.check_action("HOLD", ctl, 10.0, source="cockpit_gui", gui_meta=out_dec)
        check(v_out.decision == "BLOCK" and any("INV_COCKPIT_OUTSIDE" in x for x in v_out.violated),
              "B2: out-of-canvas click blocked with INV_COCKPIT_OUTSIDE")

        # (h) [B3] 消除 verify_claims 假阳性：容差文案不误判 + 冻结快照对比 + rules 不把抄录文本算幻觉
        sh_b3 = SHD.SafetyShield()
        au_tol = sh_b3.verify_claims(
            {"reason": "进入误差带 1.5 mm，横向误差 0.2 mm，容差 1.0 mm"},
            {"dist_mm": 40.0, "r_mm": 0.25},
        )
        check(au_tol["intercepted"] == 0,
              "B3: tolerance/lateral text does not false-positive match dist_mm (%s)" % au_tol["mismatches"])
        # 规则替身旧文案在 _on_orchestrator 不触发假阳性拦截
        ctl.active_record = {"batch_ids": ["b-001"], "reg_version": 1, "rev_epoch": 0, "deadline": 30.0,
                             "frozen": {"dist_mm": 50.0, "ang_deg": 0.1, "pose_age_s": 0.2}}
        n_before = ctl.shield.n_claims_intercepted
        ctl._on_orchestrator({"action": "ALIGN", "evidence_ids": ["b-001"],
                              "reason": "未入带：误差 49.99 mm / 0.00°，超出门限"}, 10.0, source="rules")
        check(ctl.shield.n_claims_intercepted == n_before,
              "B3: rules source does not create false-positive claim interceptions")
        # tunnel_sim 隧道阶段 _local_claim_truth 不暴露无意义的 dist_mm
        ctl.flow.cur = "feed"
        t_tun = ctl._local_claim_truth(10.0, frozen_snap={"dist_mm": None, "tunnel": {"r_mm": 0.3, "s_mm": 12.0}})
        check("dist_mm" not in t_tun and t_tun.get("r_mm") == 0.3 and t_tun.get("s_mm") == 12.0,
              "B3: tunnel phase truth omits dist_mm and uses frozen tunnel telemetry")

        # (i) [B4] Orchestrator._decide 在 done 节点且复核完成时不再因 align_view 过期死锁
        import h4_agents as A4
        orch = A4.Orchestrator()
        rep_done = orch.script({
            "task": {"id": "align_recheck", "require_recheck": True,
                     "allowed_actions": ["ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"]},
            "flow": {"node": "done", "action": "DONE",
                     "allowed": ["DONE", "REOBSERVE", "PAUSE", "REVIEW"]},
            "align_view": None,
            "recheck_view": {"status": "VERIFIED", "evidence_ids": ["batch-023"]},
            "recheck": {"required": True, "done": True},
            "batches": [{"batch_id": "batch-023", "valid": True}],
            "warnings": [], "stop_latched": False,
        })
        check(rep_done["action"] == "DONE",
              "B4: Orchestrator returns DONE at done node even when stale align_view was dropped")

        # (j) [B5] _update_h4_telemetry 自动监测连续遮挡触发恢复，恢复正常后 clear_active 回到 System-1
        rt.batches.append({"batch_id": "b-bad1", "valid": False, "n_markers": 1, "rms_px": None})
        ctl._update_h4_telemetry(10.5)
        rt.batches.append({"batch_id": "b-bad2", "valid": False, "n_markers": 1, "rms_px": None})
        ctl._update_h4_telemetry(11.0)
        check(ctl.recovery.active_plan is not None and ctl.recovery.active_plan["fault"] == "OCCLUSION_MICRO_RETREAT",
              "B5: 2 consecutive invalid batches trigger OCCLUSION_MICRO_RETREAT")
        rt.batches.append({"batch_id": "b-ok1", "valid": True, "n_markers": 4, "rms_px": 0.4})
        ctl._update_h4_telemetry(11.5)
        check(ctl.recovery.active_plan is None,
              "B5: valid observation clears active recovery plan so System-1 resumes")

        # (k) [B6] SurgicalToolBox 在真实 PoseEst (pose.reg.*) 与 rt._last_frames 下正常工作
        class _RealLikeReg(object):
            fit_rms_mm = 0.117
            q_err_mm = 0.206
        class _RealLikePose(object):
            valid = True
            capture_wall = 9.8
            n_markers = 4
            reg = _RealLikeReg()
        rt.pose = _RealLikePose()
        rt.ring = None
        rt._last_frames = [("fixed_a", cams_img["fixed_a"], 9.9)]
        reg_out = ctl.toolbox.execute("inspect_registration", {})
        check(reg_out["fit_rms_mm"] == 0.117 and reg_out["q_err_mm"] == 0.206,
              "B6: inspect_registration reads pose.reg.fit_rms_mm and q_err_mm")
        roi_out = ctl.toolbox.execute("inspect_camera_roi", {"camera": "fixed_a", "u_norm": 0.5, "v_norm": 0.5})
        check(roi_out["available"] is True,
              "B6: inspect_camera_roi reads real rt._last_frames without rt.ring")

        # (l) [B7] run_parallel_tool_loop 校验 MISMATCHED_RESULT 并保留同轮 reasoning_content
        seen_rc = []
        def rc_transport(req_body, _t):
            seen_rc.append(json.loads(json.dumps(req_body)))
            if len(seen_rc) == 1:
                return ({
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "reasoning_content": "step1 reasoning chain",
                        "tool_calls": [{"id": "tc_rc", "type": "function",
                                        "function": {"name": "inspect_geometry", "arguments": "{}"}}],
                    }}]
                }, {"http_status": 200})
            return ({
                "choices": [{"message": {
                    "role": "assistant",
                    "content": json.dumps({"action": "HOLD", "request_id": "WRONG_ID", "evidence_ids": []}),
                }}]
            }, {"http_status": 200})
        mismatch_caught = False
        try:
            DSA.run_parallel_tool_loop(
                C5.build_body("sys", {"k": 1}, thinking="enabled"),
                ctl.toolbox, transport_fn=rc_transport, request_id="EXPECTED_ID",
            )
        except C5.ClientError as exc:
            mismatch_caught = ("MISMATCHED_RESULT" in str(exc) and exc.meta is not None)
        check(mismatch_caught, "B7: run_parallel_tool_loop rejects MISMATCHED_RESULT with meta")
        asst_msgs = [m for m in seen_rc[1]["messages"] if m.get("role") == "assistant"]
        check(asst_msgs and asst_msgs[0].get("reasoning_content") == "step1 reasoning chain",
              "B7: assistant tool_calls turn preserves reasoning_content for DeepSeek thinking+tools")

        # (m) [B8] build_ar_overlays_from_runtime 兼容 targets_ct()['end']
        rt.camparams = {"fixed_a": {"pos_w_m": [0.0, 0.0, -1.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
                                    "f_px": 1000.0, "cx": 640.0, "cy": 480.0, "w": 1280, "h": 960}}
        # 相机在 -z 看向 +z：quat [0, 0, 1, 0] 使 -z_cam 朝 +z_w
        rt.camparams["fixed_a"]["quat_wxyz"] = [0.0, 0.0, 1.0, 0.0]
        rt.pose = _Pose(wall=10.0)
        class _CaseEnd(_Case):
            def targets_ct(self):
                return {"entry": np.array([0.0, 0.0, 0.0]), "end": np.array([0.0, 0.0, 0.08]),
                        "approach": np.array([0.0, 0.0, -0.15]), "dir": np.array([0.0, 0.0, 1.0])}
        rt.case = _CaseEnd()
        ov_b8 = CKP.build_ar_overlays_from_runtime(rt, cams=("fixed_a",))
        check(ov_b8["fixed_a"]["entry_2d"] is not None and ov_b8["fixed_a"]["exit_2d"] is not None,
              "B8: build_ar_overlays_from_runtime projects targets_ct()['end'] to exit_2d")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_launcher_and_user_config():
    import launch_h4 as LH
    # 1) 占位符识别与密钥脱敏
    check(not LH.is_valid_api_key(""), "empty key invalid")
    check(not LH.is_valid_api_key("YOUR_DEEPSEEK_API_KEY_HERE"), "placeholder key invalid")
    check(LH.is_valid_api_key("sk-test-1234567890"), "real-looking key valid")
    check(LH.mask_key("YOUR_DEEPSEEK_API_KEY_HERE") == "(未填写)", "placeholder masked as (未填写)")
    check(LH.mask_key("sk-abcdef123456") == "sk-a****3456", "valid key masked cleanly")

    # 2) 示例模板默认 allow_api=False（安全离线），且用户配置文件可正常加载
    ex_doc, ex_path = LH.load_user_config(_H4B.find_config_file("h4_user_config.example.json"))
    check(ex_path.is_file() and (ex_doc.get("api") or {}).get("allow_api") is False,
          "h4_user_config.example.json exists and defaults to allow_api=False")
    doc, path = LH.load_user_config()
    check(path.is_file() and isinstance(doc, dict) and isinstance(doc.get("api"), dict),
          "h4_user_config.json exists and loads cleanly")

    # 3) --offline 强制切为离线 rules/script 且 allow_api=False
    args = LH.parse_args(["--offline", "--procedure", "acl:align_recheck",
                          "--cockpit-mode", "gui_click", "--parallel-tools", "--smoke-ticks", "3"])
    cfg, allow_api, _ = LH.build_run_config(doc, args)
    check(allow_api is False and cfg.allow_api is False, "--offline forces allow_api=False")
    check(cfg.main.mode == "rules" and cfg.planner_mode == "rules" and cfg.supervisor_mode == "script",
          "--offline switches main/planner/supervisor to offline rules/script")
    check(cfg.cockpit_mode == "gui_click" and cfg.use_parallel_tools is True and cfg.smoke_ticks == 3,
          "CLI overrides propagate cleanly to RunConfig")

    # 4) h3_llm_client._read_key_from_user_config 忽略占位符，读取真实 key
    tmp = tempfile.mkdtemp(prefix="st_h4_cfg_")
    try:
        p_ph = Path(tmp) / "ph.json"
        p_ph.write_text(json.dumps({"api": {"api_key": "YOUR_DEEPSEEK_API_KEY_HERE"}}), encoding="utf-8")
        check(C5._read_key_from_user_config(str(p_ph)) == "",
              "resolve_key helper ignores placeholder key in user config")
        p_ok = Path(tmp) / "ok.json"
        p_ok.write_text(json.dumps({"api": {"api_key": "sk-unit-test-9999"}}), encoding="utf-8")
        check(C5._read_key_from_user_config(str(p_ok)) == "sk-unit-test-9999",
              "resolve_key helper reads valid key from user config")
        # --dry-run 返回 0（安全不启仿真）
        rc_dry = LH.main(["--config", str(LH.DEFAULT_CONFIG_PATH), "--dry-run"])
        check(rc_dry == 0, "launch_h4.py --dry-run exits 0 safely")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_telemetry_and_multiround_cost():
    import h4_telemetry as TEL
    # 1) 多轮并行工具调用必须累加全部轮次的 usage、latency_s 与 reasoning_content
    tmp = tempfile.mkdtemp(prefix="st_h4_tel_")
    try:
        rt = _DummyRT(tmp)
        ctl = H4C.H4Controller(rt)
        calls_n = {"i": 0}

        def multi_transport(req_body, _t):
            calls_n["i"] += 1
            if calls_n["i"] == 1:
                return ({
                    "id": "r1", "model": "deepseek-flash",
                    "usage": {
                        "prompt_tokens": 2000, "completion_tokens": 600, "total_tokens": 2600,
                        "prompt_cache_hit_tokens": 500, "prompt_cache_miss_tokens": 1500,
                        "completion_tokens_details": {"reasoning_tokens": 550},
                    },
                    "choices": [{"message": {
                        "role": "assistant", "content": "",
                        "reasoning_content": "round-1 thinking text",
                        "tool_calls": [{"id": "tc1", "type": "function",
                                        "function": {"name": "inspect_geometry", "arguments": "{}"}}],
                    }}],
                }, {"http_status": 200, "latency_s": 4.2, "model_requested": "deepseek-flash",
                    "model_actual": "deepseek-flash"})
            return ({
                "id": "r2", "model": "deepseek-flash",
                "usage": {
                    "prompt_tokens": 2400, "completion_tokens": 300, "total_tokens": 2700,
                    "prompt_cache_hit_tokens": 2000, "prompt_cache_miss_tokens": 400,
                    "completion_tokens_details": {"reasoning_tokens": 220},
                },
                "choices": [{"message": {
                    "role": "assistant",
                    "reasoning_content": "round-2 final thinking",
                    "content": json.dumps({"action": "ALIGN", "evidence_ids": ["b-001"], "reason": "ok"}),
                }}],
            }, {"http_status": 200, "latency_s": 2.3, "model_requested": "deepseek-flash",
                "model_actual": "deepseek-flash"})

        body = C5.build_body("sys", {"k": 1}, model="deepseek-flash", thinking="enabled")
        rep, meta, tlog = DSA.run_parallel_tool_loop(body, ctl.toolbox, transport_fn=multi_transport)
        u = meta["usage"]
        check(u["prompt_tokens"] == 4400 and u["completion_tokens"] == 900 and u["total_tokens"] == 5300,
              "multi-round tool loop sums prompt/completion/total tokens across all rounds")
        check(u["prompt_cache_hit_tokens"] == 2500 and u["prompt_cache_miss_tokens"] == 1900,
              "multi-round tool loop sums cache hit/miss tokens across all rounds")
        check(u["completion_tokens_details"]["reasoning_tokens"] == 770,
              "multi-round tool loop sums reasoning_tokens across all rounds")
        check(abs(meta["latency_s"] - 6.5) < 1e-3, "multi-round tool loop sums latency_s")
        check("round-1 thinking text" in meta["reasoning_content"]
              and "round-2 final thinking" in meta["reasoning_content"]
              and len(meta["reasoning_rounds"]) == 2,
              "multi-round tool loop preserves every round's reasoning_content")

        # 2) 落盘 trace 后通过 h4_telemetry.export_run_telemetry 生成 ledger / thinking_log / run_report
        meta["tool_calls_log"] = tlog
        ctl._trace_begin("orchestrator", "mreq-tel-001", {"step": 1}, system="sys",
                         body=body, backend="llm", model="deepseek-flash")
        ctl._trace_end("mreq-tel-001", rep, raw=meta.get("raw_text"), transport=meta,
                       visible_text=rep.get("_raw_text"))
        summary = TEL.export_run_telemetry(tmp, metrics=ctl.metrics(), write_files=True)
        check(summary["api_attempts"] == 1 and summary["tokens"]["total_tokens"] == 5300,
              "h4_telemetry aggregates total_tokens accurately")
        check(summary["tokens"]["reasoning_tokens"] == 770
              and summary["thinking"]["n_with_reasoning"] == 1
              and summary["thinking"]["by_mode"]["enabled"]["reasoning_tokens"] == 770,
              "h4_telemetry tracks reasoning tokens and groups by thinking mode")
        check(summary["cost"]["usd_offpeak"] > 0 and summary["cost"]["usd_peak"] > summary["cost"]["usd_offpeak"]
              and summary["cost"]["cny_offpeak"] > 0,
              "h4_telemetry computes peak/off-peak USD & CNY cost")
        check((Path(tmp) / "api_ledger.jsonl").is_file()
              and (Path(tmp) / "thinking_log.jsonl").is_file()
              and (Path(tmp) / "run_report.md").is_file(),
              "h4_telemetry writes api_ledger.jsonl, thinking_log.jsonl, and run_report.md")
        t_lines = [json.loads(x) for x in (Path(tmp) / "thinking_log.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        check(len(t_lines) == 1 and "round-1 thinking text" in t_lines[0]["reasoning_content"]
              and len(t_lines[0].get("tool_calls_log") or []) == 1,
              "thinking_log.jsonl preserves full reasoning chain and tool_calls_log")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_prelaunch_p1_p5_regressions():
    """P1-P5 实跑前全链路复查回归：planner 超时透传、驾驶舱上下文、max_tokens 继承、GUI/工具超时放宽、启动器防呆。"""
    import h4_cockpit as CKP
    import h6_planner as PL
    import launch_h4 as L4

    tmp_rt = tempfile.mkdtemp(prefix="h4_p1_p4_")
    try:
        # P1: _plan_from_model 透传 model_timeout_s（>= 40s）
        rt = _DummyRT(tmp_rt, task_id="align_recheck", cockpit_mode="off")
        rt.cfg.model_timeout_s = 75.0
        rt.cfg.allow_api = False
        rt.cfg.main.mode = "rules"
        rt.cfg.planner_mode = "rules"
        rt.cfg.supervisor_mode = "off"
        ctl = H4C.H4Controller(rt)
        captured = {}
        orig_plan = PL.plan

        def _spy_plan(*a, **kw):
            captured["timeout_s"] = kw.get("timeout_s")
            return None, {}, "SPY_STOP"

        PL.plan = _spy_plan
        try:
            ctl._plan_from_model(rt)
        finally:
            PL.plan = orig_plan
        check(captured.get("timeout_s") == 75.0,
              "P1: _plan_from_model forwards model_timeout_s=75.0 to h6_planner.plan")

        # P2 & P3: build_cockpit_messages 透传 extra_context（含 scene / node）与 max_tokens 环境变量继承
        imgs = {c: np.full((120, 160, 3), 80, dtype=np.uint8) for c in ("fixed_a", "fixed_b", "fixed_c")}
        old_vmt = os.environ.get("DEEPSEEK_VISION_MAX_TOKENS")
        try:
            os.environ.pop("DEEPSEEK_VISION_MAX_TOKENS", None)
            body_v, _, _ = CKP.build_cockpit_messages(
                imgs, state={"phase": "ALIGN", "zone": "extra_bone", "allowed_actions": ["ALIGN", "HOLD"]},
                mode="hybrid_vision", batch_ids=["b001"],
                extra_context={"scene": {"motion_kind": "static", "identical_frames_expected": True},
                               "motion_active": False},
            )
            u_v = json.loads(body_v["messages"][1]["content"][0]["text"])
            check(u_v.get("batch_ids") == ["b001"]
                  and (u_v.get("scene") or {}).get("identical_frames_expected") is True
                  and "identical_frames_expected" in body_v["messages"][0]["content"],
                  "P2: hybrid_vision cockpit carries batch_ids, scene.identical_frames_expected, and static-scene rule")
            check("max_tokens" not in body_v,
                  "P3: cockpit omits max_tokens by default consistent with h3_llm_client / h4_vision_client")

            os.environ["DEEPSEEK_VISION_MAX_TOKENS"] = "3072"
            body_g, _, _ = CKP.build_cockpit_messages(
                imgs, state={"phase": "ALIGN", "zone": "extra_bone", "allowed_actions": ["ALIGN", "HOLD"]},
                mode="gui_click", batch_ids=["b002"],
                extra_context={"node": "align", "recheck": {"done": False}, "entry_proof_ok": False},
            )
            u_g = json.loads(body_g["messages"][1]["content"][0]["text"])
            check(u_g.get("node") == "align" and u_g.get("entry_proof_ok") is False,
                  "P2: gui_click cockpit carries node/recheck/entry_proof_ok extra_context")
            check(body_g.get("max_tokens") == 3072,
                  "P3: cockpit honors DEEPSEEK_VISION_MAX_TOKENS env override")
        finally:
            if old_vmt is None:
                os.environ.pop("DEEPSEEK_VISION_MAX_TOKENS", None)
            else:
                os.environ["DEEPSEEK_VISION_MAX_TOKENS"] = old_vmt

        # P4: gui_click 放宽超时至 >=45s，parallel_tools 放宽主循环等待 deadline 至 >= 2*mt
        import threading
        orig_th = threading.Thread

        class _DummyThread(object):
            def __init__(self, *a, **kw):
                pass

            def start(self):
                pass

        threading.Thread = _DummyThread
        try:
            rt_gui = _DummyRT(tmp_rt, task_id="align_recheck", cockpit_mode="gui_click", use_parallel_tools=False)
            rt_gui.cfg.model_timeout_s = 20.0
            rt_gui.cfg.vision_timeout_s = 50.0
            rt_gui.cfg.allow_api = False
            rt_gui.cfg.main.mode = "llm"
            rt_gui.cfg.planner_mode = "rules"
            rt_gui.cfg.supervisor_mode = "off"
            ctl_gui = H4C.H4Controller(rt_gui)
            ctl_gui._cockpit_cam_images = lambda now=None, picks=None: imgs
            ctl_gui._main_request(now=10.0)
            info_gui = ctl_gui.model_requests[ctl_gui.model_rid]
            check(info_gui["timeout_s"] >= 50.0 and info_gui["deadline"] >= 60.0,
                  "P4: gui_click bumps timeout_s & deadline to >= vision_timeout_s (50s)")

            rt_tools = _DummyRT(tmp_rt, task_id="align_recheck", cockpit_mode="off", use_parallel_tools=True)
            rt_tools.cfg.model_timeout_s = 20.0
            rt_tools.cfg.allow_api = False
            rt_tools.cfg.main.mode = "llm"
            rt_tools.cfg.planner_mode = "rules"
            rt_tools.cfg.supervisor_mode = "off"
            ctl_tools = H4C.H4Controller(rt_tools)
            ctl_tools._main_request(now=10.0)
            info_tools = ctl_tools.model_requests[ctl_tools.model_rid]
            check(info_tools["timeout_s"] == 20.0 and info_tools["deadline"] >= 60.0,
                  "P4: parallel_tools expands multi-round wait deadline to >= max(2*mt, mt+30)")
        finally:
            threading.Thread = orig_th
    finally:
        shutil.rmtree(tmp_rt, ignore_errors=True)

    # P5: launch_h4 --dry-run 在 allow_api=false + main_mode=llm 时输出防呆提示（零联网）
    tmp = tempfile.mkdtemp(prefix="h4_p5_dry_")
    try:
        cfg_p = Path(tmp) / "c.json"
        cfg_p.write_text(json.dumps({
            "api": {"api_key": "sk-dummy-12345678", "allow_api": False},
            "run": {"procedure": "acl:align_recheck", "main_mode": "llm",
                    "planner_mode": "llm", "supervisor_mode": "vision"},
        }), encoding="utf-8")
        # 确认启动器会主动清除残余 max_tokens 环境变量，杜绝截断
        os.environ["DEEPSEEK_MAX_TOKENS"] = "512"
        os.environ["DEEPSEEK_VISION_MAX_TOKENS"] = "512"
        buf = io.StringIO()
        old_stdout = sys.stdout
        sys.stdout = buf
        try:
            rc = L4.main(["--config", str(cfg_p), "--dry-run"])
        finally:
            sys.stdout = old_stdout
        out_txt = buf.getvalue()
        check(rc == 0 and "allow_api=false" in out_txt and "--allow-api" in out_txt,
              "P5: launch_h4 --dry-run warns when allow_api=false with online modes enabled")
        check("sk-dummy-12345678" not in out_txt and "sk-d****5678" in out_txt,
              "P5: launch_h4 --dry-run never prints raw API key")
        check("DEEPSEEK_MAX_TOKENS" not in os.environ and "DEEPSEEK_VISION_MAX_TOKENS" not in os.environ
              and "(omitted / server default)" in out_txt,
              "P6: launch_h4 clears ambient max_tokens env vars so API calls omit max_tokens")
    finally:
        os.environ.pop("DEEPSEEK_MAX_TOKENS", None)
        os.environ.pop("DEEPSEEK_VISION_MAX_TOKENS", None)
        shutil.rmtree(tmp, ignore_errors=True)

    # P6: h4_run_manager 实验索引构建 + 中间产物安全清理
    import h4_run_manager as RM
    tmp_rm = tempfile.mkdtemp(prefix="h4_rm_")
    try:
        root_rm = Path(tmp_rm)
        (root_rm / "__pycache__").mkdir()
        (root_rm / "__pycache__" / "foo.pyc").write_bytes(b"1234")
        (root_rm / "runs" / "_selftest").mkdir(parents=True)
        (root_rm / "runs" / "_selftest" / "events.jsonl").write_text("{}\n", encoding="utf-8")
        r1 = root_rm / "runs" / "exp_01"
        r1.mkdir(parents=True)
        (r1 / "metrics.json").write_text(json.dumps({
            "run_id": "exp_01", "outcome": "done", "phase_final": "DONE",
            "segments": 3, "frames": 20, "lateral_final_mm": 0.25, "axis_deg_final": 0.12,
            "procedure": {"id": "acl:align_recheck"},
            "cost_and_usage": {
                "api_attempts": 5, "ok_attempts": 5, "error_attempts": 0,
                "tokens": {"prompt_tokens": 5000, "completion_tokens": 800,
                           "reasoning_tokens": 500, "total_tokens": 5800},
                "thinking": {"n_with_reasoning": 3},
                "tools": {"total_tool_calls": 2},
                "cost": {"usd_offpeak": 0.001, "usd_peak": 0.002,
                         "cny_offpeak": 0.0073, "cny_peak": 0.0145},
            },
        }), encoding="utf-8")
        (r1 / "run_report.md").write_text("# report\n", encoding="utf-8")
        cln = RM.clean_intermediates(root_rm)
        check(cln["removed_count"] >= 2 and not (root_rm / "__pycache__").exists()
              and not (root_rm / "runs" / "_selftest").exists() and r1.is_dir(),
              "h4_run_manager.clean_intermediates removes __pycache__/_selftest while preserving real runs")
        idx = RM.update_experiments_index(root_rm / "runs")
        check(idx["n_runs"] == 1 and (root_rm / "runs" / "EXPERIMENTS_INDEX.md").is_file()
              and (root_rm / "runs" / "experiments_index.jsonl").is_file(),
              "h4_run_manager.update_experiments_index generates EXPERIMENTS_INDEX.md and jsonl")
        md_txt = (root_rm / "runs" / "EXPERIMENTS_INDEX.md").read_text(encoding="utf-8")
        check("exp_01" in md_txt and "5800" in md_txt and "exp_01/run_report.md" in md_txt,
              "EXPERIMENTS_INDEX.md summarizes run metrics, tokens, and report link")
    finally:
        shutil.rmtree(tmp_rm, ignore_errors=True)


def test_h45_dual_tunnel_governance():
    print("== 10. H4.5 双隧道 / 零真值 / 避障 / 高频监测 / 管理学治理回归 ==")
    import h3_config as CFG
    import h3_core as C
    import h3_nav as NAV
    import h4_cockpit as CKP
    import h4_deepseek_agent as DSA
    import h4_governance as GOV
    import h4_obstacle_planner as OBS
    import h6_case_plan as CP
    import h6_workflow as WF
    import procedure_acl as PA
    import procedure_acl_dual as PAD

    # 1) 零真值回退封堵：pose 无效时即使 rt.plan 存在也绝不回退 R0/x0
    class _FakeRT:
        pose = None
        plan = type("Pl", (), {"R0": np.eye(3), "x0": np.zeros(3), "entry": np.zeros(3), "end": np.array([0, 0, 0.03])})()
        scene = None
        case = None
    ar_empty = CKP.build_ar_overlays_from_runtime(_FakeRT(), ("fixed_a", "fixed_b", "fixed_c"))
    check(ar_empty == {}, "H4.5: AR overlay strictly refuses truth fallback when pose is None")
    check(CFG.RunConfig().strict_no_truth_fallback is True,
          "H4.5: RunConfig.strict_no_truth_fallback defaults to True")

    # 2) 双隧道病例解析与双骨切换
    dual_path = _H4B.find_config_file("acl_dual_tunnel_case.json")
    case = CP.load(str(dual_path), plan_id="st-dual")
    check(case.ready and case.n_tunnels() == 2 and case.active_bone() == "tibia"
          and (case.active_tunnel() or {}).get("id") == "tibial",
          "H4.5: acl_dual_tunnel_case loads 2 tunnels starting with tibial(tibia)")
    check(len(case.tibia_markers_ct) == 4 and case.knee_joint_ct is not None
          and case.knee_flex_axis_w is not None,
          "H4.5: dual case includes 4 tibial markers + knee joint + flexion axis")
    t0_ct = case.targets_ct()
    ok_adv = case.advance_tunnel()
    t1_ct = case.targets_ct()
    check(ok_adv and case.active_bone() == "femur"
          and (case.active_tunnel() or {}).get("id") == "femoral"
          and not np.allclose(t0_ct["entry"], t1_ct["entry"]),
          "H4.5: advance_tunnel switches cleanly to independent femoral tunnel")
    check(not case.has_more_tunnels() and not case.advance_tunnel(),
          "H4.5: advance_tunnel stops after last tunnel")

    # 3) procedure_acl_dual 独立注册且静态流程校验通过（不侵入 procedure_acl 的 3 模式契约）
    p_dual = PAD.build()
    v_dual = WF.validate(p_dual.reference_flow(1), p_dual.action_names(),
                         p_dual.required_nodes, goal_actions=p_dual.goal_actions)
    check(v_dual.ok and "NEXT_TUNNEL" in p_dual.action_names()
          and len(PA.MODES) == 3,
          "H4.5: acl:dual_tunnel reference flow valid & procedure_acl keeps 3 modes (%s)" % (v_dual.issues[:2],))
    nt_spec = [a for a in p_dual.actions if a.name == "NEXT_TUNNEL"][0]
    check(nt_spec.exec_required is True, "H4.5: NEXT_TUNNEL requires explicit execution (exec_required=True)")

    # 4) 9 通道 HSV 色彩波段零重叠检查
    bands = []
    for k, (lo, hi) in list(NAV.HUES.items()) + list(NAV.TIBIA_HUES.items()):
        if lo <= hi:
            bands.append((k, lo, hi))
        else:
            bands.append((k, lo, 1.0))
            bands.append((k, 0.0, hi))
    overlap = False
    for i in range(len(bands)):
        for j in range(i + 1, len(bands)):
            if bands[i][0] == bands[j][0]:
                continue
            if max(bands[i][1], bands[j][1]) < min(bands[i][2], bands[j][2]):
                overlap = True
    check(not overlap and len(NAV.TIBIA_HUES) == 4,
          "H4.5: 9-band HSV femur+ref+tibia optical marker hues have zero overlap")

    # 5) 穿刺前腿移/旋转/屈膝平滑运动学模型（默认 0，开启平滑生效）
    m0 = CFG.Motion()
    bm0 = C.BoneMotion(m0, 0.0)
    R0, x0 = bm0.delta(5.0)
    check(np.allclose(R0, np.eye(3)) and np.allclose(x0, np.zeros(3)) and bm0.knee_flex_rad(5.0) == 0.0,
          "H4.5: BoneMotion default pre-puncture shift/rot/flex are strictly zero")
    m1 = CFG.Motion(pre_puncture_shift_mm=(8.0, -6.0, 5.0), pre_puncture_rot_deg=3.5,
                    pre_puncture_t0_s=1.0, pre_puncture_dur_s=2.0,
                    knee_flex_delta_deg=8.0, knee_flex_t0_s=1.0, knee_flex_dur_s=2.0)
    bm1 = C.BoneMotion(m1, 0.0)
    R1, x1 = bm1.delta(3.5)
    check(not np.allclose(R1, np.eye(3)) and np.linalg.norm(x1) > 0.005
          and abs(np.degrees(bm1.knee_flex_rad(3.5)) - 8.0) < 1e-6,
          "H4.5: BoneMotion smoothly applies pre-puncture shift/rot & 8 deg knee flexion")

    # 6) 高频安全监测器：腿移(防抖+显著即时)、屈膝角变化、骨外间隙告警(沿轴穿刺静默)
    mon = OBS.HighFreqSafetyMonitor(shift_tol_mm=4.0, flex_tol_deg=2.5, warn_clearance_mm=6.0)
    est0 = type("E", (), {"valid": True, "x": np.array([0.5, 0.3, 0.4]), "knee_flex_est_deg": 0.0})()
    check(mon.inspect(est0, clearance_mm=50.0, in_bone=False, now=1.0) == [],
          "H4.5: HF monitor initializes baseline cleanly without false alert")
    # 轻微超限(4.5 mm)单帧抖动不触发，连续2帧确认触发
    est_jit = type("E", (), {"valid": True, "x": np.array([0.5045, 0.3, 0.4]), "knee_flex_est_deg": 0.2})()
    check(mon.inspect(est_jit, clearance_mm=50.0, in_bone=False, now=1.5) == [],
          "H4.5: HF monitor debounces 1-frame marginal 4.5 mm jitter")
    al_2 = mon.inspect(est_jit, clearance_mm=50.0, in_bone=False, now=2.0)
    check(any(a["code"] == "LEG_SHIFT" for a in al_2),
          "H4.5: HF monitor confirms persistent 2-batch LEG_SHIFT")
    # 显著移位(>6 mm) + 屈膝角变化(>2.5°) + 骨外近距(<6 mm)即时触发
    est_big = type("E", (), {"valid": True, "x": np.array([0.515, 0.3, 0.4]), "knee_flex_est_deg": 7.5})()
    al_big = mon.inspect(est_big, clearance_mm=3.2, in_bone=False, now=3.0)
    codes_big = {a["code"] for a in al_big}
    check({"LEG_SHIFT", "KNEE_FLEXION_SHIFT", "OBSTACLE_PROXIMITY"}.issubset(codes_big),
          "H4.5: HF monitor immediately catches big LEG_SHIFT + KNEE_FLEXION_SHIFT + OBSTACLE_PROXIMITY")
    # 沿轴穿刺(in_bone=True)时不误报 OBSTACLE_PROXIMITY
    al_ib = mon.inspect(est_big, clearance_mm=0.2, in_bone=True, now=3.5)
    check(not any(a["code"] == "OBSTACLE_PROXIMITY" for a in al_ib),
          "H4.5: HF monitor suppresses OBSTACLE_PROXIMITY during along-axis bone contact")

    # 7) 管理学治理看板（Line-Staff + MBE + Andon-PDCA）与双速路由升档
    gov = GOV.GovernanceBoard()
    check(len(GOV.RACI_MATRIX) == 5, "H4.5: RACI_MATRIX defines 5 core surgical governance domains")
    t1 = gov.pull_andon("PREREQ_DENIED", "controller", "需先执行 ENTRY", now=5.0, suggested_action="ENTRY")
    t1_dup = gov.pull_andon("PREREQ_DENIED", "controller", "需先执行 ENTRY(更新)", now=5.5, suggested_action="ENTRY")
    check(t1.ticket_id == t1_dup.ticket_id and gov.andon_pulls == 1 and gov.has_open_andon(),
          "H4.5: GovernanceBoard deduplicates open Andon tickets of the same code")
    cog = DSA.CognitiveRouter("adaptive")
    m_and, r_and = cog.decide("orchestrator", phase="ENTRY", zone="extra_bone", andon_open=True)
    m_pre, r_pre = cog.decide("orchestrator", phase="ENTRY", zone="extra_bone", prereq_denied=True)
    m_nxt, r_nxt = cog.decide("orchestrator", phase="NEXT_TUNNEL", zone="extra_bone")
    check(m_and == "enabled" and m_pre == "enabled" and m_nxt == "enabled",
          "H4.5: CognitiveRouter escalates to System-2 on Andon/PREREQ_DENIED/NEXT_TUNNEL (%s,%s,%s)"
          % (r_and, r_pre, r_nxt))
    gov.note_delegated_step("ALIGN")
    gov.note_delegated_step("ENTRY")
    gov.note_executive_decision("ENTRY", now=6.0, accepted=True, reason="按安灯纠正")
    st_g = gov.stats()
    check(not gov.has_open_andon() and st_g["pdca_closed"] == 1
          and st_g["mbe_delegated_ops"] == 2 and st_g["mbe_executive_calls"] == 1
          and abs(st_g["mbe_delegation_ratio"] - (2.0 / 3.0)) < 1e-3,
          "H4.5: GovernanceBoard closes PDCA ticket and computes MBE delegation ratio")


def test_h46_deep_llm_intervention():
    print("== 11. H4.6 行进安灯刹停 / 先规划后审批 / 视觉安灯联动 / 自适应并行工具回归 ==")
    import h3_config as CFG
    import h4_agents as A4
    import h4_controller as H4C
    import h4_governance as GOV
    import h4_obstacle_planner as OBS
    import h4_shield as SHD

    # 1) H4.6 默认配置与三目双视冗余核验
    cfg0 = CFG.RunConfig()
    check(cfg0.travel_andon_halt is True and cfg0.require_plan_authorization is True
          and cfg0.andon_triggers_vision is True,
          "H4.6: travel_andon_halt / require_plan_authorization / andon_triggers_vision default True")
    rc = A4.RecheckSpecialist()
    snap_3cam = {
        "recheck_request": {"request_id": "req-rc-1", "after_wall": 10.0,
                            "reg_version": 1, "cams": ["fixed_a", "fixed_b", "fixed_c"]},
        "batches": [{"batch_id": "batch-099", "valid": True, "n_markers": 4,
                     "capture_wall": 12.0, "reg_version": 1,
                     "cams_seen": ["fixed_b", "fixed_c"], "rms_px": 1.1}],
    }
    check(rc.script(snap_3cam)["status"] == "VERIFIED",
          "H4.6: 3-camera redundant setup accepts clean 2-cam binocular fresh batch")
    snap_1cam = json.loads(json.dumps(snap_3cam))
    snap_1cam["batches"][0]["cams_seen"] = ["fixed_b"]
    check(rc.script(snap_1cam)["status"] == "INSUFFICIENT",
          "H4.6: 1-camera-only batch is still strictly rejected as INSUFFICIENT")

    # 2) SafetyShield.check_plan_choice 根信任否决碰撞候选方案 & 放行安全高空弧线
    sh = SHD.SafetyShield()
    bad_p = OBS.AvoidancePlan(plan_id="oplan-bad", ok=False, strategy="direct",
                              min_clearance_mm=-23.1, path_len_mm=110.6, n_waypoints=3)
    good_p = OBS.AvoidancePlan(plan_id="oplan-good", ok=True, safe_margin_ok=True,
                               recommended=True, strategy="elevated_arc",
                               min_clearance_mm=23.1, path_len_mm=353.0, n_waypoints=4)
    vb = sh.check_plan_choice(bad_p, hard_clearance_mm=4.0)
    vg = sh.check_plan_choice(good_p, hard_clearance_mm=4.0)
    check(vb.decision == "BLOCK" and any("INV_OBSTACLE_UNSAFE_PLAN" in x for x in vb.violated),
          "H4.6: SafetyShield blocks unsafe obstacle plan with INV_OBSTACLE_UNSAFE_PLAN")
    check(vg.decision == "ALLOW",
          "H4.6: SafetyShield allows safe elevated_arc plan (+23.1mm clearance)")

    # 3) 自适应并行工具策略、第 7 工具 inspect_obstacle_plans 与安灯即刻视觉联动
    import h4_deepseek_agent as DSA
    c = object.__new__(H4C.H4Controller)
    c.rt = type("RT", (), {"cfg": cfg0, "log": type("L", (), {"write": lambda *a, **k: None})()})()
    c.parallel_tools_policy = "adaptive"
    c.use_parallel_tools = False
    c.governance = GOV.GovernanceBoard()
    c.hf_monitor = OBS.HighFreqSafetyMonitor()
    c.candidate_avoid_plans = [bad_p, good_p]
    c.active_avoid_plan = None
    c.latest_vision = {"request_id": "req-vision-001", "level": "NORMAL", "at_wall": 5.0}
    c._last_shield_blocked = False
    c._last_prereq_denied = False
    c.vision_wanted = False
    c.vision_urgent = False

    check(c._should_use_parallel_tools("ALIGN") is True,
          "H4.6: adaptive parallel tools activates when unapproved obstacle candidates exist")
    c.active_avoid_plan = good_p
    good_p.authorized = True
    check(c._should_use_parallel_tools("ENTRY") is False,
          "H4.6: adaptive parallel tools stays off for routine nominal ENTRY with no Andon")
    check(c._should_use_parallel_tools("VERIFY") is True and c._should_use_parallel_tools("NEXT_TUNNEL") is True,
          "H4.6: adaptive parallel tools activates at VERIFY and NEXT_TUNNEL gates")
    c.governance.pull_andon("LEG_SHIFT", "high_freq_monitor", "移位 10mm", now=3.5, suggested_action="ALIGN")
    check(c._should_use_parallel_tools("ENTRY") is True,
          "H4.6: adaptive parallel tools activates whenever an Andon ticket is open")
    c._trigger_andon_vision(3.6, reason="LEG_SHIFT")
    check(c.vision_wanted is True and c.vision_urgent is True,
          "H4.6: Andon triggers urgent immediate multimodal Vision LLM inspection")

    tb = DSA.SurgicalToolBox(c)
    res_op = tb.execute("inspect_obstacle_plans", {})
    check(res_op["available"] is True and res_op["n_candidates"] == 2
          and len(res_op["open_andon"]) == 1
          and (res_op["vision_latest"] or {}).get("level") == "NORMAL",
          "H4.6: inspect_obstacle_plans tool returns candidates, open Andon & vision_latest")


def test_h47_llm_dominant_management():
    print("== 12. H4.7 LLM 主导高可靠治理：SPC+动态FMEA / 权变授权 / WHO 四眼双签 / 魔鬼代言人 ==")
    import h4_agents as A4
    import h4_governance as GOV

    # 1) SPC 控制图：稳态 IN_CONTROL，连续 4 帧单调恶化触发 DRIFT_WARN（早于硬红线 1.0 mm！）
    spc = EB.SPCControlChart(trend_run=4)
    for k, r in enumerate((0.12, 0.13, 0.12, 0.13)):
        st0 = spc.update(rss_total_mm=0.65, r_mm=r, q_err_mm=0.45, pose_age_s=0.35,
                         planarity_ratio=0.32, lateral_tol_mm=1.0, max_pose_age_s=1.6,
                         in_corridor=True, now=float(k))
    check(st0["status"] == "IN_CONTROL" and st0["drift_detected"] is False,
          "H4.7: stationary process stays SPC IN_CONTROL")
    # 连续单调上升 r_mm: 0.13 -> 0.28 -> 0.46 -> 0.66（仍在硬红线 1.0 mm 以内，但领先指标已捕获趋势）
    for k, r in enumerate((0.28, 0.46, 0.66), start=4):
        st1 = spc.update(rss_total_mm=0.70, r_mm=r, q_err_mm=0.48, pose_age_s=0.36,
                         planarity_ratio=0.32, lateral_tol_mm=1.0, max_pose_age_s=1.6,
                         in_corridor=True, now=float(k))
    check(st1["drift_detected"] is True and st1["status"] == "DRIFT_WARN"
          and any("SPC_TREND_UP(r_mm" in x for x in st1["triggered_rules"]),
          "H4.7: SPC catches monotonic r_mm drift BEFORE hitting 1.0 mm hard limit (%s)" % st1["triggered_rules"])
    # 严重越界触发 OUT_OF_CONTROL
    st2 = spc.update(rss_total_mm=4.2, r_mm=1.15, q_err_mm=3.3, pose_age_s=1.80,
                     planarity_ratio=0.05, in_corridor=True, now=8.0)
    check(st2["status"] == "OUT_OF_CONTROL" and st2["ooc_detected"] is True,
          "H4.7: SPC escalates severe breach to OUT_OF_CONTROL")

    # 2) 动态 FMEA (RPN = S×O×D) 与 LLM 主导权变授权（LLM 主动收紧 100% 优先，越限才安全封顶）
    gov = GOV.GovernanceBoard()
    rp_g = gov.update_risk_posture(phase="ALIGN", zone="extra_bone", spc=st0, n_cams_seen=3, now=1.0)
    check(rp_g["fmea"]["band"] == "GREEN" and rp_g["recommended_level"] == "L4"
          and gov.effective_step_scale() == 1.0,
          "H4.7: nominal extra_bone stays FMEA GREEN / L4 / step_scale=1.0")
    # LLM 体现主导权：即使参谋评 GREEN(L4)，主刀 LLM 主动下令 L2 + step_scale=0.55 → 100% 尊重！
    ev_tight = gov.apply_llm_delegation(delegation="L2", step_scale=0.55,
                                        rationale="主刀预判临近神经血管主动收紧步长", now=2.0, source="model")
    check(ev_tight["effective_level"] == "L2" and ev_tight["tighter_than_staff"] is True
          and abs(gov.effective_step_scale() - 0.55) < 1e-3
          and gov.scaled_auto_continue(True, 8) == (False, 0)
          and gov.llm_tighter_overrides == 1,
          "H4.7: LLM tighter delegation override (L2/0.55 in GREEN) is 100% honored & halts auto_continue")
    # 高危骨内 + SPC 失控 → FMEA 升至 RED，若 LLM 试图强行放宽到 L4 则按安全上限 L1 封顶
    rp_r = gov.update_risk_posture(phase="FEED", zone="intra_bone", spc=st2, n_cams_seen=1,
                                   coplanar_risk=True, blocking_warns=1, now=3.0)
    check(rp_r["fmea"]["band"] == "RED" and rp_r["fmea"]["rpn"] >= 56,
          "H4.7: intra_bone + OOC + 1-cam + blocking escalates FMEA to RED (rpn=%s)" % rp_r["fmea"]["rpn"])
    ev_cap = gov.apply_llm_delegation(delegation="L4", step_scale=1.0, now=3.5, source="model")
    check(ev_cap["capped_by_safety"] is True and ev_cap["effective_level"] == "L1"
          and gov.safety_ceiling_caps == 1,
          "H4.7: safety ceiling caps unsafe L4 request to L1 under RED FMEA")

    # 3) WHO 阶段门控四眼双签：主刀 HOLD 绝对服从 / 缺主刀签拦 / 参谋 QA 失败拦 / 双签齐全放行
    gov2 = GOV.GovernanceBoard()
    dos_ok = gov2.build_gate_dossier("TIME_OUT_FEED", tunnel_id="tibial", checks=[
        ("entry_proof_binocular_fresh", True, "ok"),
        ("entry_geometry_in_tol", True, "r=0.12 ang=0.10"),
        ("vision_no_stop", True, "NORMAL"),
    ], now=10.0)
    r_miss = gov2.verify_dual_key_gate(dos_ok, {"action": "FEED"}, now=10.1, strict=True)
    check(r_miss["decision"] == "BLOCK_MISSING_LLM" and not gov2.is_gate_approved("TIME_OUT_FEED", "tibial"),
          "H4.7: strict dual-key blocks FEED when Chief Surgeon LLM omits gate_signoff")
    r_hold = gov2.verify_dual_key_gate(dos_ok, {
        "action": "FEED",
        "gate_signoff": {"gate": "TIME_OUT_FEED", "verdict": "HOLD", "rationale": "主刀要求先复观确认"},
    }, now=10.2, strict=True)
    check(r_hold["decision"] == "LLM_HOLD" and gov2.gates_llm_held == 1,
          "H4.7: Chief Surgeon LLM gate_signoff=HOLD unconditionally holds even when Staff QA is green")
    dos_bad = gov2.build_gate_dossier("TIME_OUT_FEED", tunnel_id="tibial", checks=[
        ("entry_proof_binocular_fresh", False, "missing"),
    ], now=10.3)
    r_qa = gov2.verify_dual_key_gate(dos_bad, {
        "action": "FEED",
        "gate_signoff": {"gate": "TIME_OUT_FEED", "verdict": "GO"},
    }, now=10.4, strict=True)
    check(r_qa["decision"] == "BLOCK_STAFF_QA" and gov2.gates_blocked_staff_qa == 1,
          "H4.7: Staff QA failure blocks dual-key gate even if Commander signs GO")
    r_go = gov2.verify_dual_key_gate(dos_ok, {
        "action": "FEED",
        "gate_signoff": {"gate": "TIME_OUT_FEED", "verdict": "GO",
                         "checklist_ack": ["entry_proof_binocular_fresh", "entry_geometry_in_tol"]},
    }, now=10.5, strict=True)
    check(r_go["decision"] == "APPROVED" and gov2.is_gate_approved("TIME_OUT_FEED", "tibial"),
          "H4.7: dual-key gate seals APPROVED once both Key 1 (LLM GO) and Key 2 (Staff QA) pass")

    # 4) HRO 魔鬼代言人有界质询（未回应拦、回应缓解推进、同事件不二次死循环）
    ch = gov2.maybe_open_challenge("feed_t1", "tibial", "FEED", ["VISION_CONFLICT", "SPC_DRIFT"], now=11.0)
    check(ch is not None and gov2.challenges_opened == 1,
          "H4.7: Devil's Advocate opens structured Red-Team challenge on Vision conflict + SPC drift")
    ok_unans, m_unans = gov2.resolve_challenge({"action": "FEED"}, "FEED", now=11.2)
    check((not ok_unans) and m_unans == "UNANSWERED_CHALLENGE",
          "H4.7: ignoring active Devil's Advocate challenge is rejected until LLM responds")
    ok_mit, m_mit = gov2.resolve_challenge({
        "action": "FEED",
        "challenge_response": {"challenge_id": ch["challenge_id"], "decision": "PROCEED",
                               "mitigation": "收紧至L2并将步长缩至0.6后审慎推进"},
    }, "FEED", now=11.4)
    check(ok_mit and m_mit == "MITIGATED_PROCEED" and gov2.challenges_resolved_mitigated == 1,
          "H4.7: LLM explicit challenge_response resolves Devil's Advocate and proceeds")
    ch_dup = gov2.maybe_open_challenge("feed_t1", "tibial", "FEED", ["VISION_CONFLICT", "SPC_DRIFT"], now=11.6)
    check(ch_dup is None, "H4.7: resolved Devil's Advocate signature never re-triggers an infinite loop")

    # 5) CognitiveRouter 升档 + 控制器集成（8 号工具 inspect_risk_posture + 双签门控保持游标不倒退 + step_scale 生效）
    cr = DSA.CognitiveRouter("adaptive")
    m_spc, r_spc = cr.decide("orchestrator", phase="ENTRY", spc_drift=True)
    m_gate, r_gate = cr.decide("orchestrator", phase="FEED", gate_pending=True)
    m_da, r_da = cr.decide("orchestrator", phase="ALIGN", challenge_open=True)
    m_del, r_del = cr.decide("orchestrator", phase="ENTRY", llm_delegation="L2")
    check(all(m == "enabled" for m in (m_spc, m_gate, m_da, m_del)),
          "H4.7: CognitiveRouter escalates to System-2 on SPC drift / WHO gate / Devil's Advocate / LLM L2 (%s,%s,%s,%s)"
          % (r_spc, r_gate, r_da, r_del))

    tmp = tempfile.mkdtemp(prefix="st_h47_ctl_")
    try:
        rt = _DummyRT(tmp, task_id="tunnel_sim")
        rt.cfg.require_dual_key_gates = True
        rt.cfg.enable_devils_advocate = True
        rt.cfg.enable_spc_fmea = True
        rt.cfg.enable_dynamic_delegation = True
        ctl = H4C.H4Controller(rt)
        ctl.flow.cur = "feed"
        ctl.flow.succeeded.update({"align", "hold", "entry", "verify_entry"})
        rt.entry_proof = {"request_id": "rc-1", "reg_version": 1, "consumed": False}
        rt._track["s_mm"] = 0.0
        rt._track["r_mm"] = 0.15
        rt.execu.tip_axis = lambda: np.array([0.0, 0.0, 1.0])
        rt.dir_world_to_base = lambda v: (np.asarray(v, float), "")
        # 第 8 工具 inspect_risk_posture 可直接查询 SPC/FMEA/授权/待签门控
        snap_f = ctl.snapshot([])
        rp_tool = ctl.toolbox.execute("inspect_risk_posture", {})
        check(rp_tool["available"] is True and (rp_tool.get("pending_gate") or {}).get("gate") == "TIME_OUT_FEED"
              and (snap_f.get("governance") or {}).get("pending_gate", {}).get("key2_staff_qa_ok") is True,
              "H4.7: inspect_risk_posture & snapshot expose live WHO TIME_OUT_FEED dossier")
        # 若模型忘记签 gate_signoff：门控拦截但不回退 flow.cur 游标！
        ctl.active_record = {"frozen": snap_f, "issued": 10.0, "deadline": 30.0,
                             "reg_version": 1, "rev_epoch": 0, "batch_ids": ["b-001"], "warn_ids": []}
        ctl._on_orchestrator({"action": "FEED", "evidence_ids": ["b-001"], "reason": "忘记双签"}, 10.5, source="model")
        check(ctl.flow.cur == "feed" and ctl.governance.gates_blocked_missing_llm == 1
              and rt.log.has("H4_STAGE_GATE_BLOCKED"),
              "H4.7: missing Key 1 blocks FEED cleanly while keeping flow cursor at 'feed'")
        # 模型下一轮补齐 gate_signoff + 主动收紧 L2(step_scale=0.5) → 双签通过且主刀授权生效
        ctl.active_record = {"frozen": ctl.snapshot([]), "issued": 10.6, "deadline": 30.0,
                             "reg_version": 1, "rev_epoch": 0, "batch_ids": ["b-001"], "warn_ids": []}
        # 用规则替身验证离线主刀也能自动生成完整 gate_signoff
        rule_rep = A4.Orchestrator().script(ctl.snapshot([]))
        check((rule_rep.get("gate_signoff") or {}).get("gate") == "TIME_OUT_FEED"
              and (rule_rep.get("gate_signoff") or {}).get("verdict") == "GO",
              "H4.7: offline Orchestrator.script auto-emits valid WHO gate_signoff")
        rule_rep["delegation"] = "L2"
        rule_rep["step_scale"] = 0.5
        ctl._on_orchestrator(rule_rep, 11.0, source="model")
        check(ctl.governance.is_gate_approved("TIME_OUT_FEED", "default")
              and ctl.governance.effective_level == "L2"
              and abs(ctl.governance.effective_step_scale() - 0.5) < 1e-3
              and rt.log.has("H4_STAGE_GATE_APPROVED")
              and rt.log.has("H4_LLM_DELEGATION_SET"),
              "H4.7: explicit dual-key signoff + LLM L2/0.5 delegation executes cleanly end-to-end")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_cockpit()
    test_shield()
    test_deepseek_agent()
    test_recovery()
    test_error_budget()
    test_controller_and_replay_integration()
    test_launcher_and_user_config()
    test_telemetry_and_multiround_cost()
    test_prelaunch_p1_p5_regressions()
    test_h45_dual_tunnel_governance()
    test_h46_deep_llm_intervention()
    test_h47_llm_dominant_management()
    print("========================================================")
    if FAIL == 0:
        print("ALL PASS（%d 条断言）" % PASS)
        sys.exit(0)
    else:
        print("FAIL=%d / PASS=%d" % (FAIL, PASS))
        sys.exit(1)


if __name__ == "__main__":
    main()
