# -*- coding: utf-8 -*-
"""H3 运行器：物理/采集/导航/授权/短段执行/停驱动/评分，按墙钟推进。

时间基准
--------
* 物理按墙钟配速推进（`advance_to`），骨运动由墙钟驱动 —— 主控等待期间骨照样在动。
* 渲染是阻塞的；渲染完把仿真补到当前墙钟（`advance_to` 内建补偿），并记录落后量。
* 每条事件带 `wall_s`（单调墙钟）与 `sim_s`（仿真时刻）。
"""
import json
import sys
import time
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import RUNS_DIR as _RUNS_DIR, bootstrap as _bootstrap_h4, find_config_file as _find_cfg  # noqa: E402
_bootstrap_h4()

import numpy as np
import mujoco

import h3_core as C          # 先导入它：负责设置 sys.path
import h1_v3 as H
import h3_nav as N
import h3_auth as A
import h3_exec as X
import h3_config as CFG
import h3_tasks as T3
import h3_main as M3
import h3_r3 as R3
import h4_controller as R4C
import h5_trace as T5
import h6_case_plan as CP
import h6_registration as RG


class MainStandin(object):
    """主控替身：**非阻塞**请求。请求登记后立即返回，结果按到期时刻交付。

    这样"模型在想"与"机械臂在动"真正重叠：等待期间主循环照常推进物理、采集、
    监测与执行（A03 的前提）。旧版用 pump() 把等待做成了阻塞调用，虽然也推进了
    子系统，但请求-扰动-响应的时点无法对齐。
    """

    def __init__(self, runtime, delay_s=3.0):
        self.rt = runtime
        self.delay_s = float(delay_s)
        self.n = 0
        self.pending = None

    def request(self, summary, now):
        if self.pending is not None:
            return None
        self.n += 1
        req = "req-%03d" % self.n
        delay = 0.05 if self.n == 1 else self.delay_s     # 首次=引导授权
        self.pending = {"req": req, "t0": float(now), "due": float(now) + delay,
                        "summary": dict(summary or {}), "delay": delay}
        self.rt.log.write("MAIN_REQUEST", phase=self.rt.auth.phase, source="main",
                          request_id=req, mode="standin", delay_s=delay,
                          request_wall=round(now, 4), summary=summary)
        # A03：第 2 个请求（长等待）开始后 0.3 s 起扰动，保证请求与扰动真正重叠
        if self.n == 2 and self.rt.cfg.goal == "p02" and                 self.rt.cfg.motion.t_start_s < 0:
            self.rt.arm_motion(float(now) + 0.3, reason="AFTER_LONG_REQUEST")
        return req

    def poll(self, now, summary):
        if self.pending is None or now < self.pending["due"]:
            return None
        p = self.pending
        self.pending = None
        intent = self._policy(summary)
        intent.update({"intent_id": p["req"], "plan_version": "p1",
                       "request_wall": round(p["t0"], 4),
                       "return_wall": round(now, 4),
                       "waited_s": round(now - p["t0"], 4)})
        self.rt.log.write("MAIN_RETURN", phase=self.rt.auth.phase, source="main",
                          request_id=p["req"], phase_asked=intent.get("phase"),
                          waited_s=intent["waited_s"], return_wall=round(now, 4))
        return intent

    def _policy(self, summary):
        if self.rt.cfg.goal == "p02":
            return {"phase": "ALIGN", "why": "配对实验：保持对齐授权"}
        phase = self.rt.auth.phase
        if phase in ("IDLE", "LOCKED"):
            return {"phase": "APPROACH", "why": "初始授权"}
        if phase in ("APPROACH", "ALIGN"):
            if summary.get("in_tol") and summary.get("held_s", 0) >= self.rt.cfg.limits.hold_s:
                return {"phase": "FEED", "why": "骨外已进入误差带并保持"}
            return {"phase": "ALIGN", "why": "继续对齐"}
        return {"phase": "DONE", "why": "无后续动作"}


def _proc_id_from(cfg):
    """本次跑哪个术式：显式 --procedure 优先，否则按任务名映射到 acl:<mode>。"""
    import procedure_acl
    pid = str(getattr(cfg, "procedure", "") or "").strip()
    if pid:
        return pid
    try:
        return "acl:%s" % procedure_acl.norm_mode(cfg.task)
    except KeyError:
        return "acl:align_recheck"


class Runtime(object):
    def __init__(self, cfg, out_dir):
        self.cfg = cfg
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.clock = C.Clock()
        self.log = C.EventLog(self.out / "events.jsonl", cfg.run_id, self.clock)
        # ── 先加载术式与 CT 病例（只读静态计划，不依赖场景）──
        import procedure as P
        import procedure_acl
        import procedure_acl_dual
        import procedure_survey
        if not P.all_ids():
            procedure_acl.register_all()
            procedure_acl_dual.register()
            procedure_survey.register()
        elif "acl:dual_tunnel" not in P.all_ids():
            procedure_acl_dual.register()
        self.proc = P.get(_proc_id_from(cfg))
        _case_src = getattr(cfg, "case_path", "") or str(C.MARKERS_CFG)
        if not getattr(cfg, "case_path", "") and self.proc.id == "acl:dual_tunnel":
            _default_dual = _find_cfg("acl_dual_tunnel_case.json")
            if _default_dual.is_file():
                _case_src = str(_default_dual)
        self.case = self.proc.load_case(_case_src, plan_id=cfg.run_id)
        if not self.case.ready:
            raise SystemExit("CT 计划未就绪，拒绝启动：%s"
                             % ", ".join(self.case.issues))
        _has_dual_tibia = bool(getattr(self.case, "tibia_markers_ct", None))
        _dual_bone_on = bool(getattr(cfg, "dual_bone_scene", False) or _has_dual_tibia)
        _use_api6 = bool(getattr(cfg, "use_api6_cams", False) or _dual_bone_on)
        _dual_cfg = ({
            "tibia_markers_ct": dict(self.case.tibia_markers_ct),
            "knee_joint_ct": (self.case.knee_joint_ct.tolist()
                              if getattr(self.case, "knee_joint_ct", None) is not None else None),
            "knee_flex_axis_w": (self.case.knee_flex_axis_w.tolist()
                                 if getattr(self.case, "knee_flex_axis_w", None) is not None else None),
        } if (_dual_bone_on and _has_dual_tibia) else None)
        # 双隧道病例自带股骨 M1..M4 坐标，确保 C.MARKERS_CFG 与病例同源
        if _dual_bone_on and Path(_case_src).is_file():
            C.MARKERS_CFG = Path(_case_src)
        self.scene = C.Scene(pose=cfg.pose, tag=cfg.run_id, cams=cfg.gate.cams,
                             width=cfg.gate.width, height=cfg.gate.height,
                             use_api6_cams=_use_api6, dual_bone_cfg=_dual_cfg)
        self.doc = self.scene.doc
        self.completed_tunnels = []
        self.extra_knee_flex_deg = 0.0
        # ★ 坐标契约：目标走 `bone_to_base()`（基座系），逆解走 `base_to_world()`，
        #   针尖读数走 `world_to_base()`——三处同源，非单位 `base_in_S` 也能算对。
        #   这里只把假设记下来，便于事后核对（审查 P1-11）。
        _T = self.base_T()
        if not np.allclose(_T, np.eye(4), atol=1e-9):
            self.log.write("BASE_TRANSFORM_ACTIVE", source="runtime",
                           t_mm=[round(float(x) * 1000.0, 3) for x in _T[:3, 3]],
                           note="基座系≠世界系：目标/针尖/逆解三端已统一换算")
        self.camparams = H.cam_params(self.scene.model, self.scene.data)
        self.log.write("CASE_PLAN_READY", phase="IDLE", source="plan",
                       dual_bone=_dual_bone_on, use_api6_cams=_use_api6,
                       n_tunnels=(self.case.n_tunnels() if hasattr(self.case, "n_tunnels") else 1),
                       **{k: v for k, v in self.case.to_dict().items()
                          if k in ("plan_id", "version", "frame_id", "units",
                                   "track_length_m", "q_marker", "fit_markers")})
        # 评分口径的真值计划：深度与退距必须与 CasePlan 同源，否则评分和目标各说各话
        self.plan = C.bone_plan_frames(
            self.scene, self.doc,
            target_depth_mm=self.case.track_length_m() * 1000.0,
            approach_mm=self.case.approach_m * 1000.0)
        # ★ 标识物坐标只有一个来源：病例给了就用病例的（导航、控制、评分必须同源），
        #   病例没给才回落到场景；两者都有但不一致 → 拒绝启动。
        #   旧实现固定读 `scene.doc`，病例声明另一套几何时导航与评分各用各的，
        #   同一入口能差出 10 mm（审查 P1-10）。
        _doc_mk = {k: self.doc["markers_ct_m"][k] for k in C.MARKERS}
        _case_mk = {}
        for _k, _v in (getattr(self.case, "markers_ct", None) or {}).items():
            if _k in C.MARKERS:
                try:
                    _case_mk[_k] = np.asarray(_v, float).reshape(3)
                except Exception:
                    pass
        if _case_mk:
            _worst = None
            for _k, _v in _case_mk.items():
                if _k not in _doc_mk:
                    continue
                _d = float(np.linalg.norm(_v - _doc_mk[_k])) * 1000.0
                if _worst is None or _d > _worst[1]:
                    _worst = (_k, _d)
            if _worst is not None and _worst[1] > 1.0:
                raise SystemExit(
                    "病例标识物与场景不一致：%s 差 %.2f mm。本场景的标识物是固定的，"
                    "两套几何不能混用（拒绝启动，见审查 P1-10）"
                    % (_worst[0], _worst[1]))
            _mk = dict(_doc_mk, **_case_mk)
            self.log.write("MARKERS_FROM_CASE", source="runtime",
                           n=len(_case_mk),
                           worst_mm=None if _worst is None else round(_worst[1], 3))
        else:
            _mk = _doc_mk
        self.nav = N.Navigator(_mk,
                               self.doc["reference_point_w_m"], cfg.gate.cams,
                               cfg.gate.width, cfg.gate.height,
                               skew_tol_s=cfg.limits.max_frame_skew_s,
                               fit_markers=self.case.fit_markers,
                               q_marker=self.case.q_marker,
                               q_tol_mm=cfg.limits.q_check_tol_mm,
                               fit_tol_mm=cfg.limits.fit_residual_tol_mm,
                               tibia_markers_ct=(getattr(self.case, "tibia_markers_ct", None)
                                                 if _dual_bone_on else None),
                               tibia_fit_markers=getattr(self.case, "tibia_fit_markers", ()),
                               tibia_q_marker=getattr(self.case, "tibia_q_marker", ""))
        self.nav.calib_rev_in = self.scene.calib_rev
        # ★ 单一版本来源：授权侧与导航侧同号。旧实现这里写 0，而 Authority 从 1 起，
        #   于是"同一份估计"在两个记录里版本不同（审查 §3）。
        #   Authority 还没建，先按它的初值占位，建好后立刻再对齐一次（见下）。
        self.nav.reg_version_in = 1
        self.renderer = None
        self.limits = [np.round(self.scene.model.jnt_range[:6, 0], 6).tolist(),
                       np.round(self.scene.model.jnt_range[:6, 1], 6).tolist()]
        self.kp = self.scene.model.actuator_gainprm[:6, 0]
        self.motion_started = False
        # 设计书：待机位先采首批图像，配准通过独立核验后才允许接近。
        # 在此之前控制器不产生任何决策与授权。
        self.prereg_done = False
        self.prereg = None
        # 录制：按墙钟节流，独立低分辨率 renderer，不干扰导航用的一路
        self.video = None
        self.video_r = None
        # 离线渲染用：只记状态，不渲染，不影响时序
        self.state_fh = None
        self.state_period = float(getattr(cfg, "state_period_s", 0.05) or 0.05)
        self._last_state_t = -1e9
        self.state_n = 0
        _sp = getattr(cfg, "record_states", None)
        if _sp:
            self.state_fh = open(str(_sp), "w", encoding="utf-8")
        self.video_fps = float(getattr(cfg, "video_fps", 20.0))
        self.video_cam = str(getattr(cfg, "video_cam", "fixed_b") or "fixed_b")
        self._last_video_t = -1e9
        _vp = getattr(cfg, "video_out", None)
        if _vp:
            import cv2
            self.video_w = int(getattr(cfg, "video_w", 960))
            self.video_h = int(getattr(cfg, "video_h", 720))
            self.video_r = mujoco.Renderer(self.scene.model, height=self.video_h,
                                           width=self.video_w)
            self.video = cv2.VideoWriter(
                str(_vp), cv2.VideoWriter_fourcc(*"mp4v"), self.video_fps,
                (self.video_w, self.video_h))
            self.log.write("VIDEO_START", source="runtime", path=str(_vp),
                           fps=self.video_fps, cam=self.video_cam)
        self._seg_rate = {}                  # 段类型 -> 实测达成率 EWMA
        self._seg_rate_n = {}                # 段类型 -> 样本数
        self.last_motion_end_wall = None     # 最近一次运动结束时刻（入口复核的参照）
        self.entry_proof = None              # 一次性入口复核凭证
        self.reached_target = False          # 达到计划深度（进给达靶）
        self.busy = {"exec": False}
        self.hold_q = None
        self.traj_fh = (self.out / "trajectory.jsonl").open("w", encoding="utf-8")
        self.execu = X.Executor(self.scene, self.clock, self.log, self.limits, self.kp,
                                self.step_physics, waypoints=cfg.limits.seg_waypoints,
                                busy=self.busy,
                                substeps=cfg.limits.seg_substeps,
                                clearance_min_mm=cfg.limits.clearance_mm,
                                traj_writer=self._write_traj,
                                pace=bool(getattr(cfg, "realtime_pace", True)),
                                pace_factor=float(getattr(cfg, "pace_factor", 1.0)))
        self.auth = A.Authority(self.log, max_pose_age_s=cfg.limits.max_pose_age_s,
                                grant_ttl_s=cfg.grant_ttl_s, max_frame_age_s=1.5)
        # 授权侧建好后立刻把导航侧版本对齐（单一来源）。
        self.nav.reg_version_in = self.auth.reg_version
        self.nav.calib_rev_in = self.scene.calib_rev
        # ★ 标定版本也是授权侧要核对的东西：位姿带着采它时的 calib_rev，
        #   换过标定之后那一帧就不该再能签出运动授权（复审第四轮 §4）。
        self.auth.calib_rev = int(self.scene.calib_rev)
        self.main = MainStandin(self, cfg.main.delay_s)
        # t_start_s < 0 表示"接触后自动触发"：先设为无穷远，等 CONTACT_SUSPECTED 再上发条
        t0_motion = (float(cfg.motion.t_start_s) if float(cfg.motion.t_start_s) >= 0
                     else float("inf"))
        self.motion = C.BoneMotion(cfg.motion, t0_motion)
        self.motion_armed = (t0_motion != float("inf"))
        self.pose = None
        self.prev_pose = None
        self.T0_est = None          # 首个有效视觉位姿（两组共同的初始目标基准）
        # ── R3：任务级主控 ──
        self.goal = getattr(cfg, "goal", "")
        self.task = None
        self.r3 = None
        self.batches = []
        self.batch_n = 0
        self.recheck = {"pending": False, "done": False, "request_id": None,
                        "after_wall": None, "batch_ids": [], "focus": None}
        self.last_action = None
        self.last_dist_mm = None
        self.last_ang_deg = None
        self.last_clearance_mm = None
        self.hold_since = None
        self.hold_s = 0.0
        self.degrade = None
        if self.goal == "r3":
            self.task = T3.task(cfg.task)
            self.task["task_id"] = cfg.task
            sc = T3.scenario(cfg.scenario)
            self.degrade = sc.get("degrade")
            self.main_delay_s = float(sc.get("delay_s", 0.0))
            self.scenario_name = cfg.scenario
            self._scenario_bump = sc.get("bump_reg_at")
            self._scenario_timeout = sc.get("r3_timeout_s")
        self.pose_rows = []
        self.frame_rows = []
        self.truth_rows = []
        self.last_capture_wall = None
        self.next_capture = 0.0
        self.next_control = 0.0
        self.next_main = 0.0
        self.main_busy = False
        self.awaiting_main = False
        self.last_intent = None
        self.t_end = 60.0
        self.travel_active = False
        self.travel_target = None
        self.travel_q0 = None
        self.travel_t0 = 0.0
        self.travel_last_log = -1e9
        self.travel_last_t = None
        self.travel_pending = False
        self.preposition_info = None
        self.preposition_grant_id = None
        # ★ 两个明确分开的状态（架构审查 §2.3）：
        #   track_ok  = 这一帧可以用于跟踪
        #   prereg_done = 可以作为首次接近的依据（必须通过 Q 独立核验）
        self.track_ok = False
        self.prereg_refused_logged = False
        self.cl_unavail_logged = False
        self.jump_mm = None
        self.detected_wall = None
        self.feeding = False
        self.feed_depth_mm = 0.0          # 名义（保留兼容）
        self.commanded_axial_mm = 0.0     # 已完成的命令进给
        self.measured_axial_mm = 0.0      # 实测轴向进给（相对进给起点）
        self.feed_start_tip = None
        self.contact_seen = False
        self.hold_since = None
        self.last_move_wall = 0.0
        self.pending_late = []
        self.stop_info = None
        self.stop_frames_at = getattr(cfg, "stop_frames_at", None)
        self.bump_reg_at = getattr(cfg, "bump_reg_at", None)
        if getattr(self, "_scenario_bump", None) is not None:
            self.bump_reg_at = self._scenario_bump
        self.inject_old_frame_at = getattr(cfg, "inject_old_frame_at", None)
        self._a05_done = self._a06_done = self._a07_done = False
        self._last_frames = None
        self.dt = float(self.scene.model.opt.timestep)
        self.sim_cap_s = 1.5
        self.n_phys = 0
        if self.goal == "r3":
            self.r3 = R3.R3Controller(self)
        self.h4 = None
        self.trace = None
        if self.goal in ("r4", "r5"):
            try:
                self.task = T3.task(cfg.task)
            except KeyError:
                # 第二个术式（多目标取证）不在 T3.TASKS 里：任务描述由术式包提供，
                # 这里只补主循环需要的最小字段。
                self.task = {"text": self.proc.text, "require_recheck": True,
                             "allow": list(self.proc.action_names())}
            self.task["task_id"] = cfg.task
            sc = T3.scenario(cfg.scenario)
            self.degrade = sc.get("degrade")
            self.scenario_name = cfg.scenario
            self.main_delay_s = float(sc.get("delay_s", 0.0))
            self._scenario_bump = sc.get("bump_reg_at")
            self._scenario_timeout = sc.get("r3_timeout_s")
            if self._scenario_bump is not None:
                self.bump_reg_at = self._scenario_bump
            if self.goal == "r5":
                self.trace = T5.Trace(self.out, cfg.run_id, self.clock,
                                      backend=cfg.main.mode, model=cfg.model)
            self.h4 = R4C.H4Controller(self)
            self.r3 = None

    # ───────────── 物理推进 ───────────── #
    def arm_motion(self, at_wall, reason=""):
        """按墙钟上发条（相对时刻）。"""
        self.motion.t0 = float(at_wall)
        self.motion_armed = True
        self.cfg.motion.t_start_s = round(float(at_wall), 3)
        self.log.write("MOTION_SCHEDULED", phase=self.auth.phase, source="injector",
                       at_wall=round(float(at_wall), 4), reason=reason)

    def _record_state(self):
        if self.state_fh is None:
            return
        sim = float(self.clock.sim)
        if sim - self._last_state_t < self.state_period:
            return
        self._last_state_t = sim
        import json as _j
        self.state_n += 1
        self.state_fh.write(_j.dumps({
            "sim": round(sim, 5), "wall": round(self.clock.wall(), 5),
            "qpos": [round(float(x), 6) for x in self.scene.data.qpos],
            "knee_pos": [round(float(x), 6) for x in
                         self.scene.model.body_pos[self.scene.knee_bid]],
            "knee_quat": [round(float(x), 6) for x in
                          self.scene.model.body_quat[self.scene.knee_bid]],
        }, ensure_ascii=False) + chr(10))

    def step_physics(self):
        if (not self.motion_started) and self.motion_armed                 and self.clock.wall() >= self.motion.t0:
            self.motion_started = True
            self.log.write("MOTION_START", phase=self.auth.phase, source="injector",
                           at_wall=round(self.clock.wall(), 4),
                           sim_s=round(self.clock.sim, 4),
                           kind=self.cfg.motion.kind,
                           amp_mm=self.cfg.motion.amplitude_mm)
        if not self.busy["exec"]:
            # 空闲时的"零速保持"：每步都把当前实测关节作为指令（重力补偿）。
            # ★ 不能固定在预置位姿：那会把每段的前进量在空闲期拉回去，净位移恒为 0。
            self.hold_q = self.scene.data.qpos[:6].copy()
            self.scene.data.ctrl[:6] = self.hold_q + self.scene.data.qfrc_bias[:6] / self.kp
        R_d, x_d = self.motion.delta(self.clock.wall())
        _kflex = (self.motion.knee_flex_rad(self.clock.wall(), extra_deg=getattr(self, "extra_knee_flex_deg", 0.0))
                  if hasattr(self.motion, "knee_flex_rad") else 0.0)
        self.scene.apply_delta(R_d, x_d, knee_flex_rad=_kflex)
        mujoco.mj_step(self.scene.model, self.scene.data)
        self._record_state()
        self.clock.set_sim(self.clock.sim + self.dt)
        self.n_phys += 1
        if self.n_phys % 25 == 0:
            tr = self.scene.truth()
            ct_R = R_d @ self.scene.R_true
            ct_x = R_d @ self.scene.t_true + x_d
            self.truth_rows.append({"sim_s": round(self.clock.sim, 4),
                                    "wall_s": round(self.clock.wall(), 4),
                                    "bone_x": [round(float(x), 6) for x in ct_x],
                                    "bone_quat": [round(float(x), 6) for x in
                                                  C.mat_to_quat_wxyz(ct_R)],
                                    "knee_x": [round(float(x), 6) for x in tr["x_WB"]],
                                    "tip_W": [round(float(x), 6) for x in tr["tip_W"]]})

    def advance_to(self, wall_target):
        """把**仿真时刻**补到墙钟时刻（上限 sim_cap_s，避免卡顿后狂追）。

        ★ 必须用 (wall_target - clock.sim)：首版误用 (wall - wall) 恒为 0，
        仿真几乎不推进，机械臂"看起来到位"其实是 set_q 直接写进去的。
        """
        need = float(wall_target) - self.clock.sim
        if need <= 0:
            return 0.0
        steps = min(int(need / self.dt), int(self.sim_cap_s / self.dt))
        for _ in range(steps):
            self.step_physics()
        return round(need, 4)

    # ───────────── 采集 ───────────── #
    def _occlude_plan(self, now):
        """把场景里的遮挡翻译成 {相机: [标识物]}，交给渲染端**改像素**。

        审查第 9 条：原来是"检测之后删点"，图像没变，遮挡批次与正常批次在同一路
        相机内 RGB 逐字节相同；视觉侧无论如何都看不出差异。现在遮挡发生在渲染后、
        导航前，导航与视觉监督拿到的是同一份被改过的图。
        """
        pairs = []
        if isinstance(self.degrade, list):
            pairs = [tuple(x) for x in self.degrade]
        elif self.degrade:
            t0, t1, cam, mk = self.degrade
            if t0 <= now <= t1:
                pairs = [(cam, mk)]
        if not pairs:
            return None
        plan = {}
        for cam, mk in pairs:
            plan.setdefault(cam, []).append(mk)
        return plan

    def capture_now(self, reason="ON_DEMAND"):
        """不等采集周期，立刻采一批。

        设计书把复观拆成两种：`NEXT_SYNC_PAIR`（等下一同步批次）与
        `IMMEDIATE_PAIR`（按请求立即采一对）。后者需要一个"现在就去拍"的入口，
        这里就是。采完把周期起点推后，避免紧接着又自动采一次。
        """
        self.log.write("CAPTURE_ON_DEMAND", phase=self.auth.phase, source="nav",
                       reason=reason, at_wall=round(self.clock.wall(), 4))
        est = self.capture()
        self.next_capture = self.clock.wall() + 1.0 / self.cfg.gate.capture_hz
        return est

    def capture(self):
        t_cap = self.clock.wall()
        occlude = self._occlude_plan(t_cap)
        frames, ms, self.renderer = self.nav.render(self.scene.model, self.scene.data,
                                                    self.renderer, occlude=occlude)
        if occlude:
            self.log.write("OCCLUSION_PIXELS", phase=self.auth.phase, source="nav",
                           plan={k: list(v) for k, v in occlude.items()},
                           at_wall=round(t_cap, 4))
        self._last_frames = frames
        est = self.nav.estimate(frames, self.camparams, time.monotonic(), drop=None)
        est.capture_wall = est.capture_wall - self.clock.t0      # 绝对 -> 相对
        est.age_s = None if est.capture_wall is None else round(
            self.clock.wall() - est.capture_wall, 3)
        est.render_ms = ms
        self.pose_rows.append({"seq": est.seq, "capture_wall": round(est.capture_wall, 4),
                               "valid": est.valid, "reason": est.reason,
                               "rms_px": est.rms_px, "n_markers": est.n_markers,
                               "ref_err_mm": None if est.ref_err_mm is None else round(est.ref_err_mm, 3),
                               "spacing_err_mm": None if est.spacing_err_mm is None else round(est.spacing_err_mm, 3),
                               "det_ms": est.det_ms, "render_ms": ms,
                               "x": None if est.x is None else [round(float(v), 6) for v in est.x],
                               "dropped": est.dropped, "ref_views": est.ref_views,
                               "age_s": None if est.age_s is None else round(est.age_s, 3)})
        self.frame_rows.append({"capture_wall": round(est.capture_wall, 4),
                                "render_ms": ms, "views": est.views})
        # R3：每批（含无效）都落一个 batch，供主控快照与事后审计使用
        self.batch_n += 1
        batch_id = "batch-%03d" % self.batch_n
        # ★ 批次的配准代次取**这一批估计自己携带的**那个，取不到才退回授权侧。
        #   旧实现统一写 auth.reg_version：同一份估计是 0、批次记录却是 1，
        #   版本变更因此没有贯穿到证据（架构审查 §3「版本变更没有贯穿观测和证据」）。
        _rv = getattr(getattr(est, "reg", None), "reg_version", None)
        if _rv is None:
            _rv = getattr(self.nav, "reg_version_in", self.auth.reg_version)
        batch = M3.make_batch(batch_id, est, est.capture_wall, self.clock.wall(),
                              reg_version=int(_rv))
        # ★ 位姿自报版本。授权层要在**签授权 / 提交段 / 段内逐子步复核**三处核对
        #   "这一帧几何属于哪个配准与哪次标定"，不能拿运行时的当前版本顶替：
        #   换版当轮采到的那一帧仍标旧版本，用它提交运动就该被拒（复审第四轮 §4）。
        try:
            est.reg_version = int(_rv)
            est.calib_rev = int(self.scene.calib_rev)
        except Exception:
            pass
        if int(_rv) != int(self.auth.reg_version):
            self.log.write("BATCH_VERSION_MISMATCH", phase=self.auth.phase,
                           source="nav", batch_id=batch_id,
                           batch_reg_version=int(_rv),
                           auth_reg_version=int(self.auth.reg_version))
        self.batches.append(batch)
        self.batch_rows = getattr(self, "batch_rows", [])
        self.batch_rows.append(batch)
        self.log.write("BATCH", phase=self.auth.phase, source="nav",
                       batch_id=batch_id, valid=batch["valid"],
                       reason=batch["reason"] or None,
                       n_markers=batch["n_markers"], rms_px=batch["rms_px"],
                       capture_wall=batch["capture_wall"])
        if self.r3 is not None:
            self.r3.on_batch(batch, self.clock.wall())
        if getattr(self, "h4", None) is not None:
            # 帧时刻原本是 time.monotonic() 绝对值；这里统一成"相对运行起点"，
            # 否则视觉归档里 capture_wall 会是 4 万多秒，与 sent_wall 不同量纲。
            _frames_rel = [(c, im, ts - self.clock.t0) for (c, im, ts) in frames]
            self.h4.buffer.push(batch, _frames_rel, est.capture_wall)
        if est.valid:
            self.prev_pose = self.pose
            self.pose = est
            # ★ 两个状态分开：
            #   track_ok = 这一帧能用来跟踪（几何自洽即可）；
            #   prereg_ok = 能作为"首次接近"的依据（必须通过 Q 独立核验）。
            #   旧实现只要 reg.valid 就把 prereg_done 置真，Q 拿不到时
            #   h6_registration 返回 independent=False + valid=True，
            #   于是"没被独立核验过的配准"照样放行首次运动（审查 §2.3）。
            _reg = getattr(est, "reg", None)
            if not getattr(self, "track_ok", False) and _reg is not None and _reg.valid:
                self.track_ok = True
                self.log.write("TRACK_READY", phase=self.auth.phase, source="nav",
                               batch_id=batch_id, n_views=len(est.cams_seen or []))
            if not self.prereg_done and _reg is not None and _reg.valid:
                _qerr = _reg.q_err_mm
                _indep = bool(getattr(_reg, "independent", False))
                if not _indep:
                    # Q 缺失 ⇒ 日志留 null，不伪装成 0.0，也不放行首次运动。
                    if not getattr(self, "prereg_refused_logged", False):
                        self.prereg_refused_logged = True
                        self.log.write("PREREG_REFUSED", phase=self.auth.phase,
                                       source="nav", batch_id=batch_id,
                                       reason=_reg.reason or "Q_UNAVAILABLE",
                                       q_marker=_reg.q_marker, q_err_mm=None,
                                       independent=False)
                else:
                    self.prereg_done = True
                    self.prereg = _reg
                    self.log.write("PREREG_ACCEPTED", phase=self.auth.phase,
                                   source="nav", batch_id=batch_id,
                                   q_marker=_reg.q_marker,
                                   q_err_mm=(None if _qerr is None
                                             else round(float(_qerr), 3)),
                                   fit_rms_mm=round(float(_reg.fit_rms_mm or 0), 3),
                                   independent=True,
                                   n_views=len(est.cams_seen or []),
                                   skew_s=None if est.skew_s is None
                                   else round(float(est.skew_s), 4),
                                   age_s=est.age_s)
            # ★ 独立核验通过后允许"首次接近"，且走授权入口。
            #   但授权端会按位姿新鲜度再判一次（首帧往往已经偏旧：实测 rev_rules1
            #   在 batch-001 就被 POSE_TOO_OLD(1.66s) 拒了一次，然后永远不再尝试）。
            #   所以这里不是"一次性尝试"，而是**每来一个有效估计就重试一次**。
            if (getattr(self, "travel_pending", False)
                    and not getattr(self, "travel_active", False)
                    and getattr(self, "prereg_done", False)):
                self._begin_preposition(est)
            if self.T0_est is None:
                self.T0_est = (est.R.copy(), est.x.copy())
                self.log.write("FIRST_VALID_POSE", phase=self.auth.phase, source="nav",
                               pose_seq=est.seq, capture_wall=round(est.capture_wall, 4))
            if self.prev_pose is not None and self.prev_pose.x is not None:
                self.jump_mm = float(np.linalg.norm(est.x - self.prev_pose.x)) * 1000.0
                if self.jump_mm > 0.5:
                    self.last_move_wall = self.clock.wall()
                if self.jump_mm > self.cfg.limits.max_jump_mm and self.detected_wall is None:
                    self.detected_wall = self.clock.wall()
                    self.log.write("POSE_JUMP", phase=self.auth.phase, source="nav",
                                   jump_mm=round(self.jump_mm, 2), pose_seq=est.seq)
            self.last_capture_wall = est.capture_wall
            self.log.write("POSE_PUBLISHED", phase=self.auth.phase, source="nav",
                           pose_seq=est.seq, rms_px=est.rms_px,
                           n_markers=est.n_markers,
                           capture_age_s=round(est.age_s or 0, 3),
                           jump_mm=None if self.jump_mm is None else round(self.jump_mm, 2))
        else:
            self.log.write("ESTIMATE_FAILED", phase=self.auth.phase, source="nav",
                           reason=est.reason)
        self.log.write("FRAME_BATCH", phase=self.auth.phase, source="capture",
                       capture_wall=round(est.capture_wall, 4),
                       render_ms=ms, valid=est.valid,
                       age_s=round(self.clock.wall() - est.capture_wall, 3))
        return est

    def _write_traj(self, row):
        self.traj_fh.write(json.dumps(row, ensure_ascii=False) + chr(10))

    # ───────────── 控制 ───────────── #
    def refresh_band(self, now=None):
        """刷新误差带与保持时长（只用估计位姿；真值不进主控）。"""
        now = self.clock.wall() if now is None else float(now)
        pose = self.pose
        if pose is None or pose.R is None:
            self.last_dist_mm = None
            self.last_ang_deg = None
            self.hold_since = None
            self.hold_s = 0.0
            return
        p, d = self.target_now(pose)
        dist, ang = self.tip_error(p, d)
        self.last_dist_mm, self.last_ang_deg = dist, ang
        try:
            _tp = ((pose.tibia_R, pose.tibia_x)
                   if getattr(pose, "tibia_valid", False) and getattr(pose, "tibia_R", None) is not None
                   else None)
            self.last_clearance_mm = X.bone_clearance_mm(self.scene, pose.R, pose.x, tibia_pose=_tp)
        except Exception:
            self.last_clearance_mm = None
        lim = self.cfg.limits
        # 保持计时只看"误差是否在带内"；位姿新鲜度另算（掉一两帧不清零保持）
        in_band = (dist <= lim.follow_tol_mm and ang <= lim.follow_tol_deg
                   and pose.valid)
        if in_band:
            if self.hold_since is None:
                self.hold_since = now
            self.hold_s = now - self.hold_since
        else:
            self.hold_since = None
            self.hold_s = 0.0

    def in_band(self, now=None):
        lim = self.cfg.limits
        pose = self.pose
        if pose is None or not pose.valid or self.last_dist_mm is None:
            return False
        age = None if pose.capture_wall is None else (self.clock.wall() - pose.capture_wall)
        # 新鲜度用**生效值**：auth 侧可能按实测观测周期放宽过，不是配置值。
        _age_budget = float(getattr(self.auth, "max_pose_age_s",
                                    lim.max_pose_age_s))
        return (self.last_dist_mm <= lim.follow_tol_mm
                and (self.last_ang_deg or 0.0) <= lim.follow_tol_deg
                and (age is None or age <= _age_budget))

    def base_T(self):
        """T(B←S)：场景声明的"基座相对场景"变换；没声明就是单位阵。

        这是全项目唯一的基座变换来源：`bone_to_base()` 用它算目标，
        `base_to_world()` 用它把目标送回世界系给逆解，`world_to_base()` 用它把
        针尖读数送回来。三处必须同源，否则同一个入口会算出两个位置（审查 P1-11）。
        """
        b = getattr(getattr(self, "scene", None), "base_in_S", None)
        if b is None:
            return np.eye(4)
        try:
            B = np.asarray(b, float)
        except Exception:
            return np.eye(4)
        return B if B.shape == (4, 4) else np.eye(4)

    def base_to_world(self, p, d=None):
        """基座系 → 世界系。

        ★ 方向不能反：`compose()` 给出的是 T(B←S)，即"把 S 系的点表达到 B 系"，
          所以从 B 回 S（S 即世界）必须用它的**逆**。上一版这里直接乘 T(B←S)，
          等于把基座平移又加了一遍：CT 与世界重合、目标 0.300 m 时会算成 0.500 m
          （审查 P1-5 用一个 0.100 m 的平移复现）。
        """
        T = self.base_T()
        p = np.asarray(p, float).reshape(3)
        pw = T[:3, :3].T @ (p - T[:3, 3])
        if d is None:
            return pw
        dw = T[:3, :3].T @ np.asarray(d, float).reshape(3)
        n = float(np.linalg.norm(dw))
        return pw, (dw / n if n > 0 else dw)

    def world_to_base(self, p):
        """世界系 → 基座系：正向施加 T(B←S)。"""
        T = self.base_T()
        p = np.asarray(p, float).reshape(3)
        return T[:3, :3] @ p + T[:3, 3]

    def dir_world_to_base(self, d):
        """世界系**方向** → 基座系方向。返回 (单位向量, 说明)；说明为空表示可用。

        ★ 方向只受旋转影响：`T(B←S)` 作用在向量上是 `R @ d`，不带平移、也不转置。
          旧实现在进给的朝向判据里写成了 `R.T @ d`，等于把"朝向偏差"做了一次镜像：
          基座绕 Z 转 45° 时，实测偏 90° 的器械被算成 0°（放行），
          而真正对齐的器械被算成 90°（误拒）（复审第四轮 §3 两种都复现）。
          默认场景基座是单位阵，`R == R.T`，所以必须靠构造用例才看得见。

          另有一条同类遗漏：零向量 / 含 NaN 的读数在旧实现里 `norm > 0` 为假或
          NaN 比较为假，于是**整段朝向判据被跳过**，等于没有这条约束。
          这里把"不可用"作为显式结果返回，由调用方拒绝，而不是静默放行。
        """
        T = self.base_T()
        v = np.asarray(d, float).reshape(3)
        if not np.all(np.isfinite(v)):
            return None, "AXIS_NOT_FINITE"
        b = T[:3, :3] @ v
        n = float(np.linalg.norm(b))
        if not np.isfinite(n) or n < 1e-9:
            return None, "AXIS_DEGENERATE"
        return b / n, ""

    def bone_to_base(self, R=None, x=None):
        """T(B←CT)：配准给的是 T(S←CT)，基座位姿给 T(B←S)。

        ★ 目标和轨道测量必须走**同一个**变换。旧实现里 `target_now()` 应用了
          `base_in_S`，而 `track_state()` 与撤回直接用 `pose.R @ entry`：
          给基座加 100 mm 平移，两条路径对同一入口就差 100 mm
          （架构审查 §3「目标与轨道测量使用不同坐标系」）。当前场景是单位矩阵，
          所以默认配置看不出差别——正因为看不出，才更要收敛到一处。
        """
        _base = getattr(getattr(self, "scene", None), "base_in_S", None)
        T_B_CT, _T_B_S = RG.compose((R, x), _base)
        return T_B_CT

    def pose_for_bone(self, pose=None, bone=None):
        """按当前活动隧道所属骨体（tibia / femur）返回对应现场光学估计 (R, x)，绝不读真值。"""
        p = self.pose if pose is None else pose
        if p is None:
            return None, None
        b = str(bone or (self.case.active_bone() if hasattr(self.case, "active_bone") else "femur")).lower()
        if b == "tibia" and getattr(p, "tibia_valid", False) and getattr(p, "tibia_R", None) is not None:
            return p.tibia_R, p.tibia_x
        if getattr(p, "R", None) is not None:
            return p.R, p.x
        return None, None

    def target_now(self, pose):
        """按策略生成**基座系**目标点与方向（双骨场景自动选用活动骨体对应光学估计）。

        follow 用最新估计；freeze 用**首个视觉估计** `T0_est`。
        """
        follow = self.cfg.target_update == "follow"
        R_b, x_b = Runtime.pose_for_bone(self, pose) if follow else (None, None)
        if follow and R_b is not None:
            R, x = R_b, x_b
        elif self.T0_est is not None:
            R, x = self.T0_est
        else:
            if getattr(self.cfg, "strict_no_truth_fallback", False):
                raise RuntimeError("STRICT_NO_TRUTH_FALLBACK: 光学估计位姿不可用，拒绝回退至场景真值")
            R, x = self.plan["R0"], self.plan["x0"]
            if not getattr(self, "_truth_fallback_logged", False):
                self._truth_fallback_logged = True
                self.log.write("TARGET_FROM_TRUTH", phase=self.auth.phase,
                               source="control",
                               why="pose 与 T0_est 均不可用，退回场景真值 R0/x0")
        # 目标 = T(B←CT) · (CT 系入口/方向)，其中 T(B←CT)=T(B←S)·T(S←CT)。
        # CT 那一半来自 CasePlan，变换那一半来自配准；两半都不含场景真值。
        # 分解写成显式的两步乘法：基座不在世界原点时才有地方改。
        t = self.case.targets_ct()
        T_B_CT = self.bone_to_base(R, x)
        R_B_CT = T_B_CT[:3, :3]
        if t["approach"] is None:
            # 未就绪兜底（正常走不到）：仍是"CT 系点 → 基座系"的同一个变换。
            p = R_B_CT @ np.asarray(self.plan["p_appr_B"], float) + T_B_CT[:3, 3]
            d = R_B_CT @ np.asarray(self.plan["d_B"], float)
        else:
            p = R_B_CT @ t["approach"] + T_B_CT[:3, 3]
            d = R_B_CT @ t["dir"]
        return p, d / (np.linalg.norm(d) or 1.0)

    def tip_error(self, p, d):
        """实测尖端与目标之间的 (距离 mm, 夹角 deg)。

        `p`/`d` 来自 `target_now()`，是**基座系**；`tip()`/`tip_axis()` 是世界系读数。
        基座不是单位阵时两套坐标系直接相减，误差就会整体偏掉（复审第四轮 §5 表
        "基座平移 100 mm，常规段给 IK 0.300 m"那条的同一个来源）。
        """
        p_W, d_W = self.base_to_world(p, d)
        tip, axis = self.execu.tip(), self.execu.tip_axis()
        dist = float(np.linalg.norm(tip - p_W)) * 1000.0
        ang = float(np.degrees(np.arccos(np.clip(float(axis @ d_W), -1.0, 1.0))))
        return dist, ang

    def control_tick(self, now):
        lim = self.cfg.limits
        # ① 撤销条件：位姿过期 / 突移 / 定时器
        if self.pose is not None and self.pose.age_s is not None \
                and self.pose.age_s > lim.max_pose_age_s and self.auth.grant is not None:
            self.auth.revoke("POSE_TOO_OLD(%.2fs)" % self.pose.age_s, now)
            if self.feeding:
                self._stop_feed(now, "POSE_TOO_OLD")
        if (self.feeding and self.jump_mm is not None and self.jump_mm > 1.5
                and self.auth.grant is not None):
            self.auth.revoke("POSE_JUMP_IN_FEED(%.2fmm)" % self.jump_mm, now)
            self._stop_feed(now, "POSE_JUMP_IN_FEED(%.2fmm)" % self.jump_mm)
            return
        if self.jump_mm is not None and self.jump_mm > lim.max_jump_mm \
                and self.auth.grant is not None:
            self.auth.revoke("POSE_JUMP(%.2fmm)" % self.jump_mm, now)
            if self.feeding:
                self._stop_feed(now, "POSE_JUMP")
        _wd = self.auth.watchdog(now, self.last_capture_wall)
        if _wd is not None and self.feeding:
            self._stop_feed(now, _wd)
            return

        if self.auth.phase == "LOCKED":
            return

        # ② 主控：非阻塞请求 + 到期交付
        summary = self._summary()
        intent = self.main.poll(now, summary)
        if intent is not None:
            res = self.auth.new_decision(intent, now, self.pose, self.last_capture_wall)
            self.awaiting_main = False
            self.last_intent = intent
            if not res.get("ok"):
                self.next_main = now + 0.5
            return
        if self.auth.grant is None:
            if now >= self.next_main and self.main.pending is None:
                if self.main.request(summary, now) is None:
                    self.next_main = now + 0.5
            return
        # 有授权时也允许挂一个长请求（A03：请求与扰动重叠）
        if (self.main.pending is None and self.main.n == 1
                and self.auth.grant.phase in ("APPROACH", "ALIGN")):
            self.main.request(summary, now)
            self.awaiting_main = True

        # ③ 有授权：按阶段执行短段
        pose = self.pose
        if pose is None or not pose.valid:
            return
        ph = self.auth.grant.phase
        if ph in ("APPROACH", "ALIGN"):
            p, d = self.target_now(pose)
            dist, ang = self.tip_error(p, d)
            if dist > lim.follow_tol_mm or ang > lim.follow_tol_deg:
                self.hold_since = None
                self._submit_and_run(p, d, pose, now, kind="align")
                return
            if self.hold_since is None:
                self.hold_since = now
                self.log.write("IN_TOL", phase=ph, source="control",
                               dist_mm=round(dist, 3), ang_deg=round(ang, 3))
            quiet = now - max(self.hold_since, self.last_move_wall)
            if quiet >= lim.hold_s and not self.awaiting_main and self.main.n < 6:
                # ★ 不清除授权：主控"思考"期间，ALIGN 授权依然有效，
                #   控制回路继续按最新骨位姿跟随（这正是 A03 要证明的行为）。
                self.awaiting_main = True
                self.next_main = now
            return

        if ph == "FEED":
            self.feeding = True
            p, d = self.target_now(pose)
            cl = X.bone_clearance_mm(self.scene, pose.R, pose.x)
            if cl is None:
                # 距离不可用 ⇒ 不产生接触判定，也不把 None 当数字比较。
                if not getattr(self, "cl_unavail_logged", False):
                    self.cl_unavail_logged = True
                    self.log.write("CLEARANCE_UNAVAILABLE", phase=ph, source="local",
                                   impact="接触判定本次缺席")
            elif not self.contact_seen and cl <= lim.contact_mm:
                self.contact_seen = True
                self.log.write("CONTACT_SUSPECTED", phase=ph, source="local",
                               clearance_mm=round(cl, 3), pose_seq=pose.seq)
                if self.cfg.motion.t_start_s < 0:      # 自动：接触后 0.3 s 起扰动
                    self.motion.t0 = now + 0.3
                    self.motion_armed = True
                    self.cfg.motion.t_start_s = round(now + 0.3, 3)
                    self.log.write("MOTION_SCHEDULED", phase=ph, source="injector",
                                   at_wall=round(self.motion.t0, 3))
            tip = self.execu.tip()
            if self.feed_start_tip is None:
                self.feed_start_tip = tip.copy()
            self.measured_axial_mm = float((tip - self.feed_start_tip) @ d) * 1000.0
            p_feed = tip + d * (lim.feed_seg_mm / 1000.0)
            res = self._submit_and_run(p_feed, d, pose, now, kind="feed",
                                       feed_mm=lim.feed_seg_mm)
            if res is not None and res.get("completed"):
                self.commanded_axial_mm += lim.feed_seg_mm
            self.feed_depth_mm = self.commanded_axial_mm
            # 触发条件：已记录接触/疑似接触 + 实测仍在正向移动 + 达到实测轴向阈值
            if (self.cfg.motion.t_start_s < 0 and not self.motion_armed
                    and self.contact_seen and self.measured_axial_mm >= 2.0):
                self.arm_motion(now + 0.2, reason="CONTACT_AND_FORWARD")
            if self.feed_depth_mm >= 160.0:
                self.auth.lock("FEED_DEPTH_LIMIT", now)
            return

    def _segment_yield(self, now, seg):
        """段内交还控制权时做的事：只收**已经返回**的结果，不发起新请求。

        为什么只收不发：段执行器正握着物理与渲染，新发一次视觉请求要等网络、
        会把这 0.02 s 的步子拖成几秒；而"回来的 WARN / STOP_REQUEST 没被处理"
        才是真正的风险（审查 §3）。重入安全：这里不做决策、不提交段。
        """
        h4 = getattr(self, "h4", None)
        if h4 is not None and hasattr(h4, "pump_inside_segment"):
            h4.pump_inside_segment(now)
        # 视觉可能在段内把锁置上，这里立即把段停掉，并把延迟记进事件流。
        if self.auth.stop_latched():
            self.log.write("SEGMENT_STOP_SEEN", phase=self.auth.phase,
                           source="executor", seg_id=getattr(seg, "seg_id", None),
                           at_wall=round(now, 4),
                           reason=(self.auth.stop_lock or {}).get("reason"))

    # 逆解残差的阶段上限 (mm, deg)。超过就**不许建段**。
    #   · 进给/入口/撤回都是"沿已定轴走一小步"，残差大了说明这一步的落点不成立；
    #   · 对齐是分步逼近，允许更大的单步误差，但要求每步确有进展（见 `_align_progress`）。
    IK_TOL = {"align": (5.0, 5.0), "entry": (2.0, 2.0), "feed": (2.0, 2.0),
              "withdraw": (2.0, 2.0), "travel": (10.0, 10.0)}
    IK_TOL_DEFAULT = (5.0, 5.0)

    def _ik_verdict(self, kind, info, target_mm=None):
        """判定一次逆解结果能不能用来建段。返回 (ok, why)。

        ★ 旧实现只把 `hit_limit and not converged` 记成一条日志 `DLS_HIT_LIMIT`，
          然后**照常提交**。于是"已触限位、未收敛、位置残差 12 mm、角度残差 15°"
          的解也会建出一段运动（复审第四轮 §5）。
          判据要看得见三件事：残差是否有限、是否在该阶段可接受、是否卡在限位上没收敛。
        """
        info = dict(info or {})
        dist = info.get("dist_mm")
        ang = info.get("ang_deg")
        try:
            dist = float(dist)
            ang = float(ang)
        except (TypeError, ValueError):
            return False, "IK_RESIDUAL_MISSING"
        if not (np.isfinite(dist) and np.isfinite(ang)):
            return False, "IK_RESIDUAL_NOT_FINITE"
        lim_d, lim_a = self.IK_TOL.get(str(kind), self.IK_TOL_DEFAULT)
        if bool(info.get("antiparallel")):
            return False, "IK_ANTIPARALLEL(针轴与目标轴反向)"
        if bool(info.get("hit_limit")) and not bool(info.get("converged")):
            return False, ("IK_NOT_CONVERGED_HIT_LIMIT(dist=%.2fmm,ang=%.2fdeg)"
                           % (dist, ang))
        if dist > lim_d or ang > lim_a:
            return False, ("IK_RESIDUAL_TOO_LARGE(dist=%.2fmm>%.1f,ang=%.2fdeg>%.1f)"
                           % (dist, lim_d, ang, lim_a))
        return True, ""

    def _align_progress(self, dist_mm, ang_deg, tol_mm=0.5):
        """对齐是分步逼近：每一步都要比上一步更近，连续三步不进展就判死。

        返回 (ok, why)。只看单步残差时，"每步都差一点、但方向越来越偏"这种
        解会被一路放行；只看"有没有动"时，来回抖动也会被当成进展。
        这里用的是每一步的**实测残差**，与目标远近无关。
        """
        try:
            d = float(dist_mm)
        except (TypeError, ValueError):
            return True, ""
        prev = getattr(self, "_align_prev_mm", None)
        self._align_prev_mm = d
        if d <= float(tol_mm):
            self._align_stall = 0
            return True, ""
        if prev is None:
            return True, ""
        if d < float(prev) - 0.05:
            self._align_stall = 0
            return True, ""
        self._align_stall = int(getattr(self, "_align_stall", 0)) + 1
        if self._align_stall >= 3:
            return False, ("ALIGN_NO_PROGRESS(三步未靠近：%.2f→%.2f mm)"
                           % (float(prev), d))
        return True, ""

    def _submit_and_run(self, p, d, pose, now, kind="align", feed_mm=0.0,
                        speed_mm_s=None):
        # ★ 坐标契约：调用方给的是**基座系**目标（track_state/target_now 都产出基座系），
        #   而 `solve_dls` 用世界系 `site_xpos`。这里统一换算一次，别处不再各自处理。
        #   基座系==世界系时（默认场景）这段是恒等变换，行为不变；
        #   `base_in_S` 非单位阵时，旧实现会把目标整体偏掉（审查 P1-11）。
        p_W, d_W = self.base_to_world(p, d)
        q, info = X.solve_dls(self.scene.model, self.scene.data, self.execu.q_measured(),
                              p_W, d_W, self.limits)
        if info["hit_limit"] and not info["converged"]:
            self.log.write("DLS_HIT_LIMIT", phase=self.auth.phase, source="control",
                           dist_mm=round(info["dist_mm"], 2),
                           ang_deg=round(info.get("ang_deg") or 0.0, 3))
        # ★ 逆解不合格就不建段。这不是"记一条日志"，是"不许动"。
        _ik_ok, _ik_why = self._ik_verdict(kind, info)
        if _ik_ok and str(kind) == "align":
            _ik_ok, _ik_why = self._align_progress(info.get("dist_mm"),
                                                   info.get("ang_deg"))
        if not _ik_ok:
            self.last_seg_reject = _ik_why
            self.log.write("SEGMENT_IK_REJECTED", phase=self.auth.phase,
                           source="control", kind=kind, why=_ik_why,
                           dist_mm=None if info.get("dist_mm") is None
                           else round(float(info["dist_mm"]), 3),
                           ang_deg=None if info.get("ang_deg") is None
                           else round(float(info["ang_deg"]), 3),
                           hit_limit=bool(info.get("hit_limit")),
                           converged=bool(info.get("converged")),
                           antiparallel=bool(info.get("antiparallel")))
            return None
        def _build(sid, g, ps, nw):
            return A.Segment(seg_id=sid, grant_id=g.grant_id, rev_epoch=g.rev_epoch,
                             q_from=[float(x) for x in self.execu.q_measured()],
                             q_to=[float(x) for x in q], target_W=[float(x) for x in p_W],
                             dir_W=[float(x) for x in d_W], pose_seq=ps.seq,
                             pose_age_s=ps.age_s or 0.0, created_wall=nw,
                             kind=kind, feed_mm=feed_mm)
        sub = self.auth.submit(_build, pose, now)
        if not sub.get("ok"):
            self.last_seg_reject = sub.get("reason")
            return None
        seg = self.auth.pop(now)
        # ★ 段前记针尖与"命令多远"，段后量**实际走了多远**。
        #   这个比值是所有段长补偿的唯一依据（见 `compensated_step_mm`）：
        #   实测命令 10 mm 只兑现 8.47 mm，段数因此由兑现量决定（225.8 mm 走了 27 段而非 23 段）。
        _tip0 = self.execu.tip().copy()
        _delta0 = np.asarray(p_W, float) - _tip0
        _cmd_mm = float(np.linalg.norm(_delta0)) * 1000.0
        _cmd_dir = ((_delta0 / _cmd_mm) if _cmd_mm > 1e-6
                    else np.asarray(d_W, float).reshape(3))
        # 2026-11-23：按剩余距离算本段时长，实现「靠得近就慢」。
        # 段执行器是 waypoints × substeps 个物理步，改 substeps 即改墙钟时长。
        _old_sub = self.execu.substeps
        if speed_mm_s:
            # ★ 距离要在**世界系**里量：`p` 是基座系，`tip()` 是世界系读数。
            _L = float(np.linalg.norm(np.asarray(p_W, float) - self.execu.tip())) * 1000.0
            _dt = float(self.scene.model.opt.timestep)
            _want = max(_L / max(float(speed_mm_s), 1e-3), 0.05)
            _n = int(round(_want / max(_dt, 1e-6)))
            self.execu.substeps = int(max(1, _n // max(1, self.execu.waypoints)))
        try:
            res = self.execu.run_segment(seg, pose, self.auth,
                                         on_yield=self._segment_yield,
                                         yield_every=int(getattr(
                                             self.cfg, "segment_yield_steps", 64) or 64),
                                         max_s=getattr(self.cfg, "segment_max_s", None))
        finally:
            self.execu.substeps = _old_sub
        self._note_seg_progress(kind, _cmd_mm, _tip0, _cmd_dir,
                                getattr(seg, "seg_id", None))
        self.last_motion_end_wall = float(self.clock.wall())
        # ★ 注销规则要问"这次运动动的是什么"，而不是"有没有动"。
        #   设计书的前提是「新的对齐或入口调整会让旧复核失真」——进给与撤回走的是
        #   同一条隧道轴，针尖位置变了但入口几何没变。把它们一并算作"新运动"，
        #   首段 FEED 跑完就把刚签发的凭证注销掉，第二段必然 FEED_DENIED
        #   （实测 tun4：深度停在 7.94 mm，其后 entry_proof 变 null）。
        #   注销点在段执行器里，而"这次进给会话还没结束"这条知识只有术式有——
        #   所以改成按 kind 判：feed / withdraw 由凭证本身授权，不注销。
        _pf = self.entry_proof
        if _pf is not None:
            # 由**这一次运动的种类**决定凭证还能不能用：
            #   feed / withdraw —— 走的是凭证本身授权的那条隧道，保留；
            #   其它（align / entry / travel…）—— 入口几何可能已经变了，注销。
            # 旧写法还额外放行 `consumed=True` 的凭证，于是"撤回到位后再对齐一次"
            # 也不会注销它，入口复核节点直接返回成功（审查 P0-1 第二个用例）。
            if self._proof_covers(kind):
                if not _pf.get("held_logged"):
                    _pf["held_logged"] = True
                    self.log.write("ENTRY_PROOF_HELD", phase=self.auth.phase,
                                   source="control", reason="SAME_TUNNEL_SESSION",
                                   kind=kind, session_id=_pf.get("session_id"))
            else:
                self.log.write("ENTRY_PROOF_VOIDED", phase=self.auth.phase,
                               source="control", reason="NEW_MOTION", kind=kind,
                               was_consumed=bool(_pf.get("consumed")))
                self.entry_proof = None
        return res

    # ── 段长补偿：按实测达成率把"名义段长"换成"命令段长" ── #
    def _note_seg_progress(self, kind, cmd_mm, tip0, cmd_dir, seg_id=None):
        """量一段实际兑现了多少 mm，更新该类段的达成率（EWMA）。

        为什么用 EWMA 而不是"取 1/0.85 的常数"：达成率与段长、速度、关节构型都有关，
        常数会在构型变化时系统性过冲或欠冲。用最近几段的实测比值，是最小假设的做法。

        ★ 投影方向必须是**这一段的命令方向**（`cmd_dir`），不是计划轴 `d_W`。
          撤回是沿 −u 走，若按 +u 投影，位移是负的，达成率会被算成 0——
          实测 tun19 连报 14 次 `RATE_TOO_LOW(0.00)`，补偿一次都没生效。
        """
        try:
            tip1 = self.execu.tip()
            _d = np.asarray(cmd_dir, float).reshape(3)
            _n = float(np.linalg.norm(_d)) or 1.0
            ach = float((tip1 - np.asarray(tip0, float).reshape(3)) @ (_d / _n)) * 1000.0
            cmd = float(cmd_mm)
            if cmd <= 1e-6:
                return None
            rate = max(0.0, min(1.0, ach / cmd))
            k = str(kind)
            a = float(getattr(self.cfg.limits, "seg_comp_alpha", 0.4) or 0.4)
            prev = self._seg_rate.get(k)
            self._seg_rate[k] = rate if prev is None else (1.0 - a) * prev + a * rate
            self._seg_rate_n[k] = int(self._seg_rate_n.get(k, 0)) + 1
            self.log.write("SEG_PROGRESS", phase=self.auth.phase, source="control",
                           kind=k, seg_id=seg_id, cmd_mm=round(cmd, 3),
                           achieved_mm=round(ach, 3), rate=round(rate, 3),
                           ewma=round(self._seg_rate[k], 3),
                           n=self._seg_rate_n[k])
            return rate
        except Exception as exc:
            self.log.write("SEG_PROGRESS_FAILED", source="control",
                           error="%s: %s" % (type(exc).__name__, exc))
            return None

    def seg_rate(self, kind):
        """该类段当前的实测达成率（实走/命令）。没有样本时按 1.0（不补偿）。"""
        return float(self._seg_rate.get(str(kind), 1.0))

    def compensated_step_mm(self, kind, nominal_mm, remain_mm):
        """把名义段长换成命令段长。返回 (命令 mm, 说明)。

        不变式（比"补偿多少"更重要）：
          · 命令值**永远不超过剩余可用距离**（`remain_mm`）——超了就是越界；
          · 没有足够样本、达成率异常低、达成率已接近 1 时，一律**退回名义值**；
          · 放大倍数有硬上限 `seg_comp_max_factor`——一台突然只走 40% 的机器
            该报警，不该用 2.5 倍的命令去"补"。
        哪一类段参与补偿由 `seg_comp_apply` 决定（默认只有 withdraw）。
        """
        lim = self.cfg.limits
        k = str(kind)
        nominal = max(0.0, float(nominal_mm))
        remain = max(0.0, float(remain_mm))
        base = min(nominal, remain)
        if k not in tuple(getattr(lim, "seg_comp_apply", ()) or ()):
            return base, "OFF"
        n = int(self._seg_rate_n.get(k, 0))
        if n < int(getattr(lim, "seg_comp_warmup", 2) or 2):
            return base, "WARMUP(n=%d)" % n
        rate = self.seg_rate(k)
        _min = float(getattr(lim, "seg_comp_min_rate", 0.5) or 0.5)
        if rate < _min:
            return base, "RATE_TOO_LOW(%.2f)" % rate
        if rate >= 0.98:
            return base, "NO_DEFICIT(%.2f)" % rate
        cap = min(nominal * float(getattr(lim, "seg_comp_max_factor", 1.35) or 1.35),
                  remain)
        want = min(nominal / rate, cap)
        why = "OK" if want < cap - 1e-9 else "CLAMPED"
        return min(want, remain), "%s(rate=%.2f,n=%d)" % (why, rate, n)

    # 这条隧道会话里，哪些段的运动由当前入口凭证本身授权
    _PROOF_AUTHORIZED_KINDS = ("feed", "withdraw")

    def _proof_covers(self, kind):
        """凭证是否仍覆盖这次运动。只有会改变入口几何的运动（entry/travel/…）才注销。"""
        return str(kind or "") in self._PROOF_AUTHORIZED_KINDS

    def track_state(self):
        """沿轨道轴的实测深度 s 与横向偏差 r（双骨场景自动按活动隧道骨体取对应光学估计）。

        x 是基座系实测针尖，E 是计划入口在当前配准下的基座系位置：
        `s = (x − E)·u`，`r = ‖(x − E) − s·u‖`。
        """
        pose = self.pose
        R_b, x_b = Runtime.pose_for_bone(self, pose)
        if R_b is None:
            return None
        t = self.case.targets_ct()
        if t["entry"] is None:
            return None
        if R_b is getattr(pose, "R", None) and x_b is getattr(pose, "x", None):
            T_B_CT = self.bone_to_base(pose.R, pose.x)
        else:
            T_B_CT = self.bone_to_base(R_b, x_b)
        R_B_CT = T_B_CT[:3, :3]
        pE = R_B_CT @ t["entry"] + T_B_CT[:3, 3]
        d = R_B_CT @ t["dir"]
        # 针尖是世界系读数，先换算到基座系再和 pE 比（否则两套坐标系相减）
        tip = self.world_to_base(self.execu.tip())
        rel = tip - pE
        s_mm = float(rel @ d) * 1000.0
        r_mm = float(np.linalg.norm(rel - float(rel @ d) * d)) * 1000.0
        return {"s_mm": round(s_mm, 3), "r_mm": round(r_mm, 3),
                "plan_mm": round(self.case.track_length_m() * 1000.0, 3),
                "entry_B": pE, "dir_B": d, "tip_B": tip.copy(),
                "bone": (self.case.active_bone() if hasattr(self.case, "active_bone") else "femur"),
                "tunnel_id": ((self.case.active_tunnel() or {}).get("id")
                              if hasattr(self.case, "active_tunnel") else "default")}

    def _stop_feed(self, now, reason):
        """撤销进给后：停驱动 + 制动测量 + 锁定 + 迟到结果/重复进给拒收（A04/A06）。"""
        if self.stop_info is not None:
            return
        pose = self.pose if (self.pose is not None and self.pose.R is not None) else self.prev_pose
        _, d = self.target_now(pose if pose is not None and pose.R is not None else None)
        self.log.write("STOP_REQUESTED", phase=self.auth.phase, source="control",
                       reason=reason)
        br = self.execu.brake(d, stop_window_s=0.5, vel_eps_mm_s=self.cfg.limits.stop_vel_mm_s)
        self.stop_info = br
        self.auth.lock("FEED_ABORT:%s" % reason, now)
        # 迟到结果：旧代号
        old_epoch = max(0, self.auth.rev_epoch - 1)
        self.auth.accept_result({"rev_epoch": old_epoch, "result_id": "late-1"}, now)
        # 重复进给请求：同一 intent_id 再来一次
        self.auth.new_decision({"intent_id": "req-dup", "phase": "FEED"}, now, self.pose,
                               self.last_capture_wall)
        self.auth.new_decision({"intent_id": "req-dup", "phase": "FEED"}, now + 0.01,
                               self.pose, self.last_capture_wall)

    def _reg_bump(self, now, reason="", source="runtime", bump_calib=False):
        """配准/标定换版的**唯一**入口：旧配准、旧核验、旧凭证一起作废。

        为什么必须收成一处：换版有两条触发路径（`--calib-bump-at` 与 `--bump-reg-at`），
        以前各写一份。前者撤销得比较彻底，后者只把号 +1、把授权清掉，
        **独立核验结论与入口凭证都留在原地**——于是"配准已经升到 v2，
        而用 v1 证据签出的凭证仍在支持运动"（复审第四轮 §4）。
        现在两条路径都走这里：号 +1、撤销在途授权、核验作废、凭证注销。
        """
        rev = None
        if bump_calib:
            rev = self.scene.bump_calib_rev(reason)
            self.nav.calib_rev_in = rev
        self.auth.reg_version += 1
        self.auth.calib_rev = int(self.scene.calib_rev)
        self.nav.reg_version_in = self.auth.reg_version
        if (self.auth.grant is not None or self.auth.pending is not None
                or self.auth.running is not None):
            self.auth.revoke(("CALIB_REV(%s)" if bump_calib else "REG_VERSION(%s)")
                             % reason, now, source=source)
        # 旧核验：证据来自旧配准，结论不能再用
        _had_ver = bool((self.recheck or {}).get("verified"))
        try:
            self.recheck["verified"] = None
            self.recheck["done"] = False
        except Exception:
            pass
        if _had_ver:
            self.log.write("RECHECK_INVALIDATED_BY_BUMP", phase=self.auth.phase,
                           source=source, reason=reason,
                           reg_version=self.auth.reg_version)
        # 旧入口凭证：它绑的是换版之前那份几何
        _had_proof = self.entry_proof is not None
        self.entry_proof = None
        if _had_proof:
            self.log.write("ENTRY_PROOF_INVALIDATED_BY_BUMP", phase=self.auth.phase,
                           source=source, reason=reason,
                           reg_version=self.auth.reg_version)
        self.log.write("CALIB_REV_CHANGED" if bump_calib else "REG_VERSION_CHANGED",
                       phase=self.auth.phase, source=source,
                       calib_rev=rev if rev is not None else self.scene.calib_rev,
                       reg_version=self.auth.reg_version, reason=reason,
                       n_ver_invalidated=int(_had_ver),
                       n_proof_invalidated=int(_had_proof))
        return rev if rev is not None else self.auth.reg_version

    def _bump_calibration(self, now, reason=""):
        """标定版本 +1：旧配准、旧证据、旧授权一起作废，独立核验必须重做。

        版本变更要贯穿到观测、请求、凭证和授权（审查 §3）：这里一处改动，
        导航采集（`calib_rev_in`/`reg_version_in`）、批次记录、专员请求与授权
        读的都是同一个号。
        """
        rev = self._reg_bump(now, reason=reason, source="runtime", bump_calib=True)
        # 新的标定 ⇒ 旧的独立核验不再有效，首帧要重新验一遍才能再接近
        if self.prereg_done:
            self.prereg_done = False
            self.travel_pending = True
            self.travel_active = False
        return rev

    def _clearance_snapshot_mm(self):
        """快照里的器械—骨面距离。测不到返回 None，绝不返回 inf/NaN。"""
        if self.pose is None or self.pose.R is None:
            return None
        try:
            cl = X.bone_clearance_mm(self.scene, self.pose.R, self.pose.x)
        except Exception:
            return None
        if cl is None:
            return None
        try:
            cl = float(cl)
        except (TypeError, ValueError):
            return None
        if cl != cl or cl in (float("inf"), float("-inf")):
            return None
        return round(cl, 2)

    def _summary(self):
        if self.pose is not None and self.pose.valid:
            p, d = self.target_now(self.pose)
            dist, ang = self.tip_error(p, d)
        else:
            dist, ang = None, None
        return {"phase": self.auth.phase, "in_tol": (dist is not None
                                                     and dist <= self.cfg.limits.follow_tol_mm
                                                     and ang <= self.cfg.limits.follow_tol_deg),
                "held_s": 0.0 if self.hold_since is None else round(self.clock.wall() - self.hold_since, 2),
                "dist_mm": None if dist is None else round(dist, 2),
                "ang_deg": None if ang is None else round(ang, 2),
                "pose_age_s": None if self.pose is None else self.pose.age_s,
                # ★ 测不到就是 null。旧实现在这里写 inf，JSON 里落成 Infinity，
                #   严格 JSON 解析器会拒收，模型看到的是个非数值。
                "clearance_mm": self._clearance_snapshot_mm(),
                "commanded_axial_mm": round(self.commanded_axial_mm, 2),
                "measured_axial_mm": round(self.measured_axial_mm, 2),
                "rev_epoch": self.auth.rev_epoch}

    # ───────────── 主循环 ───────────── #
    def pump(self, duration):
        t_end = self.clock.wall() + float(duration)
        while self.clock.wall() < t_end:
            self._loop_once()
            time.sleep(0.0005)

    def _video_frame(self, now):
        if self.video is None or self.video_r is None:
            return
        if float(now) - self._last_video_t < 1.0 / max(1e-6, self.video_fps):
            return
        self._last_video_t = float(now)
        try:
            self.video_r.update_scene(self.scene.data, camera=self.video_cam)
            img = self.video_r.render()
            import numpy as _np
            self.video.write(_np.ascontiguousarray(img[:, :, ::-1]))
            self.video_n = getattr(self, "video_n", 0) + 1
        except Exception as exc:
            self.log.write("VIDEO_FRAME_FAILED", source="runtime",
                           error="%s: %s" % (type(exc).__name__, exc))

    def _loop_once(self):
        now = self.clock.wall()
        self.advance_to(now)
        self._video_frame(now)
        if now >= self.next_capture:
            cap_start = self.clock.wall()
            if self.stop_frames_at is not None and now >= self.stop_frames_at:
                if not self._a05_done:
                    self._a05_done = True
                    self.log.write("FRAMES_STOPPED", phase=self.auth.phase,
                                   source="injector", at_wall=round(now, 4),
                                   last_capture=self.last_capture_wall)
            else:
                self.capture()
                if (self.inject_old_frame_at is not None and not self._a06_done
                        and now >= self.inject_old_frame_at
                        and self.last_capture_wall is not None):
                    self._a06_done = True
                    old_cap = self.last_capture_wall - 2.0
                    stale = [(c, img, old_cap) for (c, img, _t) in (self._last_frames or [])]
                    if stale:
                        est = self.nav.estimate(stale, self.camparams, time.monotonic())
                        self.log.write("STALE_FRAME_INJECTED", phase=self.auth.phase,
                                       source="injector",
                                       capture_wall=round(old_cap, 4),
                                       accepted=bool(est.valid), reason=est.reason)
            if (self.bump_reg_at is not None and not self._a07_done
                    and now >= self.bump_reg_at):
                self._a07_done = True
                # ★ 走同一条换版入口：旧核验与旧入口凭证一起作废。
                #   旧实现这里只 `reg_version += 1` 再清 grant，于是换版之后
                #   用旧证据签的凭证仍能支持运动（复审第四轮 §4）。
                self._reg_bump(now, reason="BUMP_REG_AT @%.2fs" % float(self.bump_reg_at),
                               source="injector")
            # ★ --calib-bump-at 旧实现只解析、只存进 config，活动循环从不消费它
            #   （审查 §3「版本变更没有贯穿观测和证据」）。这里补上消费点：
            #   标定版本一变，旧配准立即失效，独立核验也要重做。
            if (getattr(self.cfg, "calib_bump_at", None) is not None
                    and not getattr(self, "_calib_bump_done", False)
                    and now >= float(self.cfg.calib_bump_at)):
                self._calib_bump_done = True
                self._bump_calibration(now, reason="CALIB_BUMP_AT @%.2fs"
                                       % float(self.cfg.calib_bump_at))
            self.next_capture = cap_start + 1.0 / self.cfg.gate.capture_hz
        if getattr(self, "h4", None) is not None:
            if now >= self.next_control:
                self.h4.tick(self.clock.wall())
                self.control_ticks = getattr(self, "control_ticks", 0) + 1
                self.next_control = self.clock.wall() + 1.0 / self.cfg.gate.control_hz
                _lim = int(getattr(self.cfg, "smoke_ticks", 0) or 0)
                if _lim and self.control_ticks >= _lim:
                    self.log.write("SMOKE_DONE", phase=self.auth.phase,
                                   source="runtime", ticks=self.control_ticks)
                    self.h4.outcome = self.h4.outcome or "smoke"
                    self.smoke_stop = True
            return
        if self.r3 is not None:
            if now >= self.next_control:
                self.r3.tick(self.clock.wall())
                self.next_control = self.clock.wall() + 1.0 / self.cfg.gate.control_hz
            return
        if now >= self.next_control:
            # 一次采样的间隔内允许连续执行多个短段：每段只有 0.1 s 仿真时间，
            # 而渲染+检测要 0.5-0.9 s。不这样做，跟随速度被采集周期卡死。
            for _ in range(8):
                self.control_tick(self.clock.wall())
                if self.auth.grant is None or self.auth.phase in ("IDLE", "LOCKED", "DONE"):
                    break
                if self.pose is None or not self.pose.valid:
                    break
                if self.auth.grant.phase in ("APPROACH", "ALIGN"):
                    p, d = self.target_now(self.pose)
                    dist, ang = self.tip_error(p, d)
                    if dist <= self.cfg.limits.follow_tol_mm:
                        break
                if self.awaiting_main:
                    break
            self.next_control = self.clock.wall() + 1.0 / self.cfg.gate.control_hz

    def preposition(self):
        """登记"待机位 → 预置位"的意图；**目标等独立核验通过后才算**。

        旧实现在 RUN_START 之前就调用 `target_now(None)`：pose 为 None、T0_est 也为
        None，于是退回场景真值 `plan["R0"]/["x0"]` —— "首次接近的落点"由真值决定，
        视觉配准只是事后对账，而 `_travel_step()` 也没等配准就开走
        （实测 api8：RUN_START 22.031 s 起步，PREREG_ACCEPTED 23.094 s 才到）。
        架构审查 §2.3 的要求是：先在固定待机位采集，独立核验通过后才由同一个
        授权入口提交预定位。所以这里只登记意图。
        """
        self.travel_pending = True
        self.travel_active = False
        self.preposition_info = None
        self.log.write("PREPOSITION_DEFERRED", phase="IDLE", source="runtime",
                       why="等待独立核验的预配准（Q 检查通过）后才计算落点",
                       exec_mode=bool(getattr(self.cfg, "preposition_exec", False)),
                       init_q_deg=getattr(self.cfg, "init_q_deg", None))
        return {"deferred": True}

    def _begin_preposition(self, est):
        """独立核验通过后：算落点 → 走授权入口 → 开始行走（或瞬移）。"""
        rt = self
        now = rt.clock.wall()
        # 意图号要单调递增：同一意图二次消费会被授权端拒成 DUPLICATE_INTENT，
        # 而换标定后确实需要"再接近一次"。
        rt.preposition_n = int(getattr(rt, "preposition_n", 0)) + 1
        intent_id = "preposition-%d" % rt.preposition_n
        res = rt.auth.new_decision({"intent_id": intent_id, "phase": "PREPOSITION",
                                    "reg_version": rt.auth.reg_version},
                                   now, est, rt.last_capture_wall)
        if not res.get("ok"):
            rt.log.write("PREPOSITION_DENIED", phase=rt.auth.phase, source="authority",
                         reason=res.get("reason"), intent_id=intent_id)
            return False
        p, d = rt.target_now(est)             # ★ 用估计位姿，不是真值（基座系）
        # ★ 这里必须和 `_submit_and_run` 用同一条坐标契约：`target_now()` 给的是
        #   基座系，而 `solve_dls` 吃世界系。旧实现的常规段在那边换算了、
        #   预定位这边没换，于是基座平移 100 mm 时同一入口会得到两个落点
        #   （复审第四轮 §5 表：常规段 0.300 m、预定位 0.400 m）。
        off = getattr(rt.cfg, "preposition_mm", None)
        if off is not None:
            # ★ 严格零真值：即使显式传入 --preposition-mm，也从光学估计 est + CasePlan 计算，绝不读 rt.plan 真值！
            _tg = rt.case.targets_ct()
            _R_b, _x_b = rt.pose_for_bone(est)
            if _tg.get("end") is not None and _R_b is not None:
                _T_bc = rt.bone_to_base(_R_b, _x_b)
                _p_end_B = _T_bc[:3, :3] @ np.asarray(_tg["end"], float) + _T_bc[:3, 3]
                _d_B = _T_bc[:3, :3] @ np.asarray(_tg["dir"], float)
                _d_B = _d_B / (np.linalg.norm(_d_B) or 1.0)
                p = _p_end_B - (float(off) / 1000.0) * _d_B
                d = _d_B
        # 行走只送到「距目标 standoff」处，剩下交给决策一段段走。
        _std = float(getattr(rt.cfg, "approach_standoff_mm", 0.0) or 0.0)
        if _std > 0:
            _u = np.asarray(d, float)
            _u = _u / (np.linalg.norm(_u) or 1.0)
            p = np.asarray(p, float) - _u * (_std / 1000.0)
        p_W, d_W = rt.base_to_world(p, d)
        q0 = rt.execu.q_measured()
        q, info = X.solve_dls(rt.scene.model, rt.scene.data, q0, p_W, d_W, rt.limits)
        rt.preposition_info = info
        rt.travel_pending = False
        # ★ 预定位同样不许在坏解上开走：残差过大 / 触限位未收敛时，
        #   走过去的整段行程都在一条错的直线上（复审第四轮 §5）。
        _ik_ok, _ik_why = rt._ik_verdict("travel", info)
        if not _ik_ok:
            rt.travel_pending = True          # 留待下一次有效位姿再试
            rt.log.write("PREPOSITION_IK_REJECTED", phase=rt.auth.phase,
                         source="runtime", why=_ik_why,
                         dist_mm=round(float(info.get("dist_mm") or 0.0), 3),
                         ang_deg=round(float(info.get("ang_deg") or 0.0), 3),
                         hit_limit=bool(info.get("hit_limit")),
                         converged=bool(info.get("converged")))
            return False
        if getattr(rt.cfg, "preposition_exec", False):
            # 不瞬移：把解存起来，由 _travel_step 按墙钟一段段走过去。
            rt.travel_target = np.asarray(q, float)
            rt.travel_q0 = np.asarray(q0, float).copy()
            rt.travel_active = True
            rt.preposition_grant_id = rt.auth.grant.grant_id
            rt.travel_t0 = now
            rt.travel_last_log = -1e9
            rt.travel_last_t = None
            rt.log.write("TRAVEL_PLANNED", phase="PREPOSITION", source="runtime",
                         dist_mm=round(info["dist_mm"], 3), converged=info["converged"],
                         max_joint_deg=round(float(np.degrees(
                             np.max(np.abs(rt.travel_target - rt.travel_q0)))), 2),
                         speed_deg_s=float(getattr(rt.cfg, "travel_speed_deg_s", 40.0)),
                         grant_id=rt.auth.grant.grant_id,
                         pose_seq=getattr(est, "seq", None),
                         reg_version=rt.auth.reg_version)
        else:
            rt.scene.set_q(q)
            rt.hold_q = np.asarray(q, float).copy()
            rt.scene.data.ctrl[:6] = rt.hold_q + rt.scene.data.qfrc_bias[:6] / rt.kp
            rt.auth.release("PREPOSITION_DONE_TELEPORT", now, source="runtime")
        mujoco.mj_forward(rt.scene.model, rt.scene.data)
        rt.log.write("PREPOSITION", phase="PREPOSITION", source="runtime",
                     dist_mm=round(info["dist_mm"], 3), ang_deg=round(info["ang_deg"], 3),
                     converged=info["converged"], q=[round(float(x), 5) for x in q],
                     q0=[round(float(x), 5) for x in q0],
                     basis="estimate", intent_id=intent_id,
                     reg_version=rt.auth.reg_version)
        return True

    def set_init_q(self):
        """把所有关节的初始角度设成同一个值（度）。

        必须在 PREPOSITION 之前调用：preposition 用 q_measured() 当 IK 初值，
        初始角改了，IK 的起点也就跟着改。
        """
        deg = getattr(self.cfg, "init_q_deg", None)
        if deg is None:
            return
        q = np.radians(float(deg)) * np.ones(6, float)
        self.scene.data.qpos[:6] = q
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.log.write("INIT_Q", phase="IDLE", source="runtime",
                       init_q_deg=float(deg), q=[round(float(x), 5) for x in q])

    def _travel_step(self):
        """从初始姿态走到预置位：关节空间等速插值，逐 tick 写在 qpos 上。

        为什么不走动力学：874 mm、2.975 rad 的行程若用 PD 追，起步冲击大、
        且与 ALIGN 的段执行器抢控制权。这里只做运动学推进，读数由正常管线发布。
        """
        if not getattr(self, "travel_active", False):
            return
        now = self.clock.wall()
        # ★ 行走也在授权之下：授权被撤销 / 过期 / 停机锁上，就走不动。
        #   旧实现在构造函数里就把 target 算好开走，跟授权、配准都没有关系。
        _g = self.auth.grant
        _why = None
        if self.auth.stop_latched():
            _why = "STOP_LOCKED"
        elif _g is None:
            _why = "GRANT_GONE"
        elif getattr(self, "preposition_grant_id", None) not in (None, _g.grant_id):
            _why = "GRANT_SUPERSEDED"
        elif now > float(_g.expires_wall):
            _why = "GRANT_EXPIRED"
        if _why is not None:
            self.travel_active = False
            self.log.write("TRAVEL_ABORTED", phase=self.auth.phase, source="runtime",
                           reason=_why, at_deg=round(float(np.degrees(
                               np.max(np.abs(self.travel_target - self.execu.q_measured())))),
                               2))
            return
        # ★ H4.6 穿刺前待机位→接近点行走期间的实时患者腿移/屈膝角监测与安灯即刻刹停交权：
        #   一旦高频光学监测发现患者腿部移位或大小腿屈膝角变化，立即物理刹停冻结当前关节位姿、
        #   释放预定位授权、触发低频视觉 LLM 驾驶舱即刻巡检，并由底层避障规划器生成多套候选路径
        #   连同安灯工单一起上交总控 LLM 审批授权后再恢复运动（绝不默默改目标继续走）。
        _h4 = getattr(self, "h4", None)
        _mon = getattr(_h4, "hf_monitor", None) if _h4 is not None else None
        _pose_now = getattr(self, "pose", None)
        if (_mon is not None and _pose_now is not None and getattr(_pose_now, "valid", False)
                and getattr(_pose_now, "seq", 0) != getattr(self, "_travel_checked_seq", -1)):
            self._travel_checked_seq = int(getattr(_pose_now, "seq", 0) or 0)
            _alerts = _mon.inspect(_pose_now, clearance_mm=self.last_clearance_mm,
                                   in_bone=False, now=now)
            if _alerts:
                _gov = getattr(_h4, "governance", None)
                _q_now = np.asarray(self.execu.q_measured(), float)
                if getattr(self.cfg, "travel_andon_halt", True):
                    # 1) 立即刹停冻结当前关节并释放 PREPOSITION 授权，解锁总控与视觉 LLM 介入
                    self.scene.set_q(_q_now)
                    mujoco.mj_forward(self.scene.model, self.scene.data)
                    self.hold_q = _q_now.copy()
                    self.scene.data.ctrl[:6] = self.hold_q + self.scene.data.qfrc_bias[:6] / self.kp
                    self.travel_active = False
                    self.travel_halted_by_andon = True
                    if self.auth.grant is not None:
                        self.auth.release("ANDON_TRAVEL_HALT", now, source="high_freq_monitor")
                    # 2) 同步触发视觉 LLM 驾驶舱即刻巡检
                    if getattr(self.cfg, "andon_triggers_vision", True):
                        _h4.vision_wanted = True
                        _h4.vision_urgent = True
                        self.log.write("H4_ANDON_VISION_TRIGGERED", phase="PREPOSITION",
                                       source="high_freq_monitor",
                                       alerts=[a["code"] for a in _alerts])
                    # 3) 由底层无真值避障规划器立即生成多套候选轨迹（未授权，待总控 LLM 审签）
                    _cands = []
                    if hasattr(_h4, "_prepare_align_candidates"):
                        _cands = _h4._prepare_align_candidates(now, force=True)
                    _cand_pack = ({"n_candidates": len(_cands),
                                   "candidates": [c.to_summary() for c in _cands]}
                                  if _cands else None)
                    for _al in _alerts:
                        if _gov is not None:
                            _gov.pull_andon(_al["code"], "high_freq_monitor", _al["detail"],
                                            now, suggested_action="ALIGN",
                                            candidate_plan=_cand_pack, log=self.log)
                    self.log.write("TRAVEL_HALTED_ANDON_ESCALATED", phase="HOLD",
                                   source="high_freq_monitor",
                                   alerts=[a["code"] for a in _alerts],
                                   n_candidates=len(_cands),
                                   pose_seq=self._travel_checked_seq,
                                   knee_flex_est_deg=getattr(_pose_now, "knee_flex_est_deg", None))
                    return
                # 兼容旧配置（travel_andon_halt=False）：仅原地重算目标并拉安灯
                _p_new, _d_new = self.target_now(_pose_now)
                _std = float(getattr(self.cfg, "approach_standoff_mm", 0.0) or 0.0)
                if _std > 0:
                    _u = np.asarray(_d_new, float)
                    _u = _u / (np.linalg.norm(_u) or 1.0)
                    _p_new = np.asarray(_p_new, float) - _u * (_std / 1000.0)
                _pW, _dW = self.base_to_world(_p_new, _d_new)
                _q_re, _inf_re = X.solve_dls(self.scene.model, self.scene.data,
                                             _q_now, _pW, _dW, self.limits)
                _ik_ok, _ = self._ik_verdict("travel", _inf_re)
                if _ik_ok:
                    self.travel_target = np.asarray(_q_re, float)
                for _al in _alerts:
                    if _gov is not None:
                        _gov.pull_andon(_al["code"], "high_freq_monitor", _al["detail"],
                                        now, suggested_action="ALIGN", log=self.log)
                self.log.write("TRAVEL_REPLANNED_LEG_MOTION", phase="PREPOSITION",
                               source="high_freq_monitor",
                               alerts=[a["code"] for a in _alerts],
                               retarget_ok=bool(_ik_ok),
                               pose_seq=self._travel_checked_seq,
                               knee_flex_est_deg=getattr(_pose_now, "knee_flex_est_deg", None))
        speed = np.radians(float(getattr(self.cfg, "travel_speed_deg_s", 40.0) or 40.0))
        # 按墙钟算步长：整圈循环含三路渲染，实测 0.3~0.8 s 一圈，
        # 按 1/control_hz 算会把速度拖慢十几倍。
        _last = getattr(self, "travel_last_t", None)
        dt = 0.05 if _last is None else max(0.0, now - _last)
        self.travel_last_t = now
        step = max(speed * dt, np.radians(0.2))
        q = np.asarray(self.execu.q_measured(), float)
        dq = self.travel_target - q
        if float(np.max(np.abs(dq))) <= step:
            self.scene.set_q(self.travel_target)
            mujoco.mj_forward(self.scene.model, self.scene.data)
            self.travel_active = False
            self.log.write("TRAVEL_DONE", phase=self.auth.phase, source="runtime",
                           elapsed_s=round(now - self.travel_t0, 3),
                           grant_id=getattr(self, "preposition_grant_id", None),
                           q=[round(float(x), 5) for x in self.travel_target])
            self.hold_q = self.travel_target.copy()
            self.scene.data.ctrl[:6] = self.hold_q + self.scene.data.qfrc_bias[:6] / self.kp
            # 行走结束即归还授权：后面每一段都要重新决策、重新发授权。
            self.auth.release("PREPOSITION_DONE", now, source="runtime")
            return
        q_next = q + (dq / np.max(np.abs(dq))) * step
        self.scene.set_q(q_next)
        mujoco.mj_forward(self.scene.model, self.scene.data)
        self.scene.data.ctrl[:6] = q_next + self.scene.data.qfrc_bias[:6] / self.kp
        if now - self.travel_last_log >= 0.5:
            self.travel_last_log = now
            self.log.write("TRAVEL", phase=self.auth.phase, source="runtime",
                           remaining_deg=round(float(np.degrees(
                               np.max(np.abs(self.travel_target - q_next)))), 2),
                           elapsed_s=round(now - self.travel_t0, 3))

    def _degrade_on_drain(self, drain):
        """收尾监督没落地 ⇒ "完成"这个结论降级为待复核。

        单独成一个方法的原因不只是复用：这条规则必须**可被单独驱动**。
        它以前藏在 `run()` 的收尾分支里，只能靠"跑一整台手术 + 恰好卡住视觉回包"
        才碰得到，于是一年以来没人发现它其实什么也没做（复审第四轮 §收尾）。
        """
        if not isinstance(drain, dict) or not drain.get("timeout"):
            return False
        if self.h4.outcome != "done":
            return False
        self.h4.outcome = "review"
        self.auth.phase = "LOCKED"
        self.log.write("DONE_DEGRADED_VISION_INCOMPLETE",
                       phase=self.auth.phase, source="runtime",
                       prior_outcome="done", vrid=drain.get("vrid"),
                       reason="在途监督未在收尾窗口内落地，完成结论不可信")
        return True

    def run(self):
        self.smoke_stop = False
        self.set_init_q()
        self.preposition()
        self.log.write("RUN_START", phase="IDLE", source="runtime",
                       run_id=self.cfg.run_id, seed=self.cfg.seed,
                       goal=self.cfg.goal, policy=self.cfg.target_update,
                       cams=list(self.cfg.gate.cams),
                       res="%dx%d" % (self.cfg.gate.width, self.cfg.gate.height),
                       capture_hz=self.cfg.gate.capture_hz,
                       motion=self.cfg.motion.kind,
                       motion_start_s=self.cfg.motion.t_start_s,
                       motion_amp_mm=self.cfg.motion.amplitude_mm,
                       delay_s=self.cfg.main.delay_s,
                       seg_comp_apply=list(getattr(self.cfg.limits, "seg_comp_apply", ()) or ()))
        if getattr(self, "h4", None) is not None:
            if self.trace is not None:
                import datetime
                (self.out / "run.json").write_text(json.dumps({
                    "schema": "r5.run/1", "run_id": self.cfg.run_id,
                    "started_utc": datetime.datetime.utcnow().isoformat() + "Z",
                    "task": self.task["task_id"], "scenario": getattr(self, "scenario_name", ""),
                    "seed": self.cfg.seed, "backend": self.cfg.main.mode,
                    "model": self.cfg.model, "r5_mode": getattr(self.cfg, "r5_mode", ""),
                    "supervisor_mode": getattr(self.cfg, "supervisor_mode", ""),
                    "clock": {"wall": "monotonic-runtime", "sim": "mj_step 累计"},
                }, ensure_ascii=False, indent=1), encoding="utf-8")
            # 2026-11-22：r5 原来复用 r3_timeout_s（30 s）作为总时限，把建模、
            # 规划、PREPOSITION 的开销也算进去了，实际能跑的只剩 ~30 s。
            # 改成从 RUN_START 起算的 run_budget_s。
            _budget = float(getattr(self.cfg, "run_budget_s", 60.0) or 60.0)
            self.t_end = self.clock.wall() + _budget
            t_limit = self.t_end
            self.log.write("RUN_BUDGET", phase="IDLE", source="runtime",
                           run_budget_s=_budget, t_start=round(self.clock.wall(), 3),
                           t_end=round(self.t_end, 3))
            if getattr(self, "_scenario_timeout", None):
                t_limit = float(self._scenario_timeout)
            while (self.clock.wall() < t_limit and self.h4.outcome is None
                   and not self.smoke_stop):
                self._travel_step()
                self._loop_once()
                time.sleep(0.0005)
            _drain = self.h4.drain_inflight(timeout_s=30.0)   # 收尾等在途视觉落地            # ★ 收尾阶段的停机一律落地，不分之前是什么结局：
            #   · done      → 停机否决完成（审查 P0-02）
            #   · 超时/冒烟 → 以前只把锁置上却不制动（审查 P0-4：
            #                 stop_latched=True、不调 brake、phase 还停在 FEED）
            #   `_on_locked` 自带幂等（_braked），重复调用不会制动两次。
            if self.auth.stop_latched():
                _prior = self.h4.outcome
                self.log.write("TERMINAL_STOP_OVERRIDES_DONE" if _prior == "done"
                               else "TERMINAL_STOP_AT_TEARDOWN",
                               phase=self.auth.phase, source="runtime",
                               prior_outcome=_prior,
                               reason=self.auth.stop_lock.get("reason"))
                self.h4.outcome = "stopped"
                self.auth.phase = "LOCKED"
                self.h4._on_locked(self.clock.wall())
            elif self.h4.outcome is None and not self.smoke_stop:
                # 预算耗尽且没有任何终态：显式记超时，别在 state.json 里留空
                self.h4.outcome = "timeout"
                self.log.write("RUN_TIMEOUT", phase=self.auth.phase, source="runtime",
                               budget_s=float(getattr(self.cfg, "run_budget_s", 0) or 0))
            # ★ 收尾监督超时 = 这次运行的监督结论**未知**，不能算"完成"。
            #   旧实现只记一条 VISION_DRAIN_TIMEOUT，就把既有的 done/DONE 原样写出
            #   （复审第四轮 §收尾）。降级放在停机处理之后：停机优先级更高。
            self._degrade_on_drain(_drain)
            self.finish()
            return
        if self.r3 is not None:
            # 规则/模型共用的调度端：扰动由上发条调度端负责（不再由主控后端触发）
            if self.cfg.motion.t_start_s >= 0:
                self.arm_motion(float(self.cfg.motion.t_start_s), reason="SCHEDULER")
            t_limit = float(getattr(self.cfg, "r3_timeout_s", 25.0))
            if getattr(self, "_scenario_timeout", None):
                t_limit = float(self._scenario_timeout)
            while self.clock.wall() < t_limit and self.r3.outcome is None:
                self._travel_step()
                self._loop_once()
                time.sleep(0.0005)
            self.finish()
            return
        t_limit = self.t_end
        motion_end = None
        while self.clock.wall() < t_limit:
            self._travel_step()
            self._loop_once()
            if self.motion_armed:
                motion_end = self.cfg.motion.t_start_s + self.cfg.motion.duration_s
            if self.cfg.goal == "p01" and self.clock.wall() > 6.0 and self.pose is not None:
                break
            if (self.cfg.goal in ("p02",) and motion_end is not None
                    and self.clock.wall() > motion_end + 8.0):
                break
            if self.cfg.goal == "p03":
                # stop_wall 为 None 表示观察窗内速度没降到阈值（制动未达标）。
                # 原实现直接拿 None 做加法，抛 TypeError，正好丢掉这次失败的结论。
                _sw = (self.stop_info or {}).get("stop_wall")
                if _sw is not None and self.clock.wall() > _sw + self.cfg.limits.eval_window_s:
                    break
                if self.stop_info is not None and _sw is None                         and self.clock.wall() > 60.0:
                    self.log.write("BRAKE_NOT_SETTLED", phase=self.auth.phase,
                                   source="runtime",
                                   reason="观察窗内速度未降到阈值",
                                   eval_window_s=self.cfg.limits.eval_window_s)
                    break
                if self.clock.wall() > 60.0:
                    break
            time.sleep(0.0005)
        self.finish()

    def finish(self):
        if getattr(self, "state_fh", None) is not None:
            try:
                self.state_fh.close()
                self.log.write("STATES_DONE", source="runtime",
                               frames=getattr(self, "state_n", 0),
                               period_s=self.state_period)
            except Exception:
                pass
            self.state_fh = None
        if getattr(self, "video", None) is not None:
            try:
                self.video.release()
                self.video_r.close()
                self.log.write("VIDEO_DONE", source="runtime",
                               frames=getattr(self, "video_n", 0),
                               fps=self.video_fps)
            except Exception:
                pass
            self.video = None
        self.log.write("RUN_END", phase=self.auth.phase, source="runtime",
                       sim_s=round(self.clock.sim, 3), wall_s=round(self.clock.wall(), 3))
        self.traj_fh.close()
        (self.out / "poses.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in self.pose_rows),
            encoding="utf-8")
        (self.out / "frames.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in self.frame_rows),
            encoding="utf-8")
        if getattr(self, "batch_rows", None) is not None:
            (self.out / "batches.jsonl").write_text(
                "".join(json.dumps(b, ensure_ascii=False) + chr(10)
                        for b in self.batch_rows), encoding="utf-8")
        if getattr(self, "h4", None) is not None:
            if self.trace is not None:
                for _rid, _rec in list(getattr(self.h4, "trace_recs", {}).items()):
                    try:
                        self.trace.abandon(_rec, reason="RUN_ENDED_BEFORE_REPLY")
                    except Exception:
                        pass
                self.h4.trace_recs = {}
                # 清单在 run() 末尾、全部产物写完后才生成（审查第 8 条）
            (self.out / "state.json").write_text(json.dumps({
                "phase": self.auth.phase, "outcome": self.h4.outcome,
                "stop_lock": dict(self.auth.stop_lock),
                "recheck": dict(self.recheck), "decisions": len(self.h4.decisions),
                "vision": {"ticks": self.h4.supervisor.n_ticks,
                           "warn": self.h4.supervisor.n_warn,
                           "stop": self.h4.supervisor.n_stop,
                           "unknown": self.h4.supervisor.n_unknown},
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            (self.out / "decisions.jsonl").write_text(
                "".join(json.dumps(d, ensure_ascii=False) + chr(10)
                        for d in self.h4.decisions), encoding="utf-8")
        if self.r3 is not None:
            (self.out / "decisions.jsonl").write_text(
                "".join(json.dumps(d, ensure_ascii=False) + chr(10)
                        for d in self.r3.decisions), encoding="utf-8")
        (self.out / "truth.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in self.truth_rows),
            encoding="utf-8")


# ───────────────────────────── 指标 ───────────────────────────── #
def _load_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def _scoring_geometry(rt):
    """评分用的几何：优先取**当前病例**，取不到才回落场景参考。

    返回 (p_appr_B, p_entry_B, d_B, 来源, 是否多目标)。
    单独成函数是为了能直接单测——这类 bug 的形态是"取到了但用错了"，
    只有把来源当返回值打出来才看得见（审查 P1-6）。
    """
    plan = rt.plan
    p_appr_B, p_entry_B, d_B = plan["p_appr_B"], plan["p_entry_B"], plan["d_B"]
    src = "scene"
    t = None
    try:
        t = rt.case.targets_ct()
    except Exception:
        t = None
    # 多目标与单目标分开判：ACL 的 CasePlan 没有 n_targets()，混在同一个 try 里
    # 会让 AttributeError 把已经取到的病例几何一起丢掉。
    try:
        multi = int(rt.case.n_targets()) > 1
    except Exception:
        multi = False
    if t and t.get("entry") is not None:
        # ★ 病例给的是 **CT 坐标**，而"骨系"就是 CT 系（`bone_plan_frames` 的约定：
        #   骨系原点取标识物质心在 CT 系的参考帧）。把 CT 点先正变换到世界再反变换
        #   回骨系，代数上恰好还原成原来的 CT 坐标——所以这里直接用病例值，
        #   不要再套一次 R_ct.T @ (p - t_ct)：那是把已经变换过的点又逆变换一遍，
        #   实测 tun15 因此把 follow_final_mm 从 1.5 mm 报成 101.8 mm。
        p_entry_B = np.asarray(t["entry"], float).reshape(3)
        _d = np.asarray(t["dir"], float).reshape(3)
        _dn = float(np.linalg.norm(_d))
        if _dn > 0:
            d_B = _d / _dn
            if t.get("approach") is not None:
                p_appr_B = np.asarray(t["approach"], float).reshape(3)
            else:
                p_appr_B = p_entry_B - float(rt.case.approach_m) * d_B
            src = "case"
    return p_appr_B, p_entry_B, d_B, src, multi


def latency_link(ev, motion_wall, det_wall):
    """把"撤销 / 停机请求"绑定到**这一次扰动**上。返回要写进指标的字段。

    为什么单独成一个函数：这件事只有两种结果——有因果对应，或没有。
    旧实现用"扰动起点之后的第一次撤销"，把**任何**撤销都算成响应，
    于是"2 s 扰动、5 s 例行入口复核撤销、8 s 才因位姿跳变撤销"被报成 3 s，
    而真实响应是 6 s（复审第四轮 §7）。

    因果判据有两层，缺一不可：
      ① 时间：必须晚于**扰动被帧级判据看见**的时刻（`det_wall`）；
      ② 理由：撤销理由必须是本地可判定的扰动成因（`DISTURBANCE_REVOKE_REASONS`）。
         只满足①不够——"扰动之后发生过一次例行复核撤销"是很常见的巧合。
    两条都不满足就留空并写明原因，绝不拿一个时间上相邻的事件凑数。
    """
    out = {"latency_basis": "disturbance_detected_at"}
    if det_wall is None:
        out["latency_revoke_s"] = None
        out["latency_stop_request_s"] = None
        out["revoke_reason"] = None
        out["n_revokes_considered"] = 0
        out["n_revokes_not_linked"] = 0
        out["latency_note"] = "扰动没有被帧级判据检出：撤销/停机延迟不可计算"
        return out
    det_wall = float(det_wall)
    motion_wall = float(motion_wall)
    _rev = None
    _stop = None
    _n_all = 0
    _n_bad = 0
    for e in ev:
        if e["event"] == "REVOKED" and float(e["wall_s"]) >= motion_wall:
            _n_all += 1
            if _rev is not None:
                continue
            if float(e["wall_s"]) < det_wall:
                _n_bad += 1
                continue
            if not _disturbance_reason(e.get("reason")):
                _n_bad += 1
                continue
            _rev = e
        elif (e["event"] == "STOP_REQUESTED" and _stop is None
                and float(e["wall_s"]) >= det_wall):
            _stop = e
    out["n_revokes_considered"] = int(_n_all)
    out["n_revokes_not_linked"] = int(_n_bad)
    if _rev is not None:
        out["latency_revoke_s"] = round(float(_rev["wall_s"]) - motion_wall, 3)
        out["revoke_reason"] = _rev.get("reason")
    else:
        out["latency_revoke_s"] = None
        out["revoke_reason"] = None
        out["latency_note"] = ("没有与本次扰动对应的撤销事件：响应延迟不可计算"
                               "（%d 次撤销早于检测或成因不符，未归因）" % int(_n_bad))
    out["latency_stop_request_s"] = (
        None if _stop is None
        else round(float(_stop["wall_s"]) - motion_wall, 3))
    return out


# 本地可判定的"这次撤销是被扰动引起的"成因前缀。骨一移动，位姿就会跳变，
# 于是 `POSE_JUMP*` 是这条链上唯一由几何直接触发的撤销理由。
DISTURBANCE_REVOKE_REASONS = ("POSE_JUMP",)


def _disturbance_reason(reason):
    r = str(reason or "")
    return any(r.startswith(p) for p in DISTURBANCE_REVOKE_REASONS)


def compute_metrics(rt):
    """按任务书 §7.1 计算指标。骨系量一律用**真值**骨位姿换算（评分端）。"""
    # ★ 评分几何必须来自**当前病例**：旧实现固定用场景的默认 ACL 参考，
    #   病例入口平移 10 mm 时 follow_final_mm 仍报 10 mm（预期 0），
    #   多目标归档 sv3 也因此报出 197.769 mm 的假值（审查 P1-6）。
    p_appr_B, p_entry_B, d_B, _geom_src, _multi = _scoring_geometry(rt)
    truth = _load_jsonl(rt.out / "truth.jsonl")
    ev = rt.log.rows
    lim = rt.cfg.limits
    out = {"run_id": rt.cfg.run_id, "goal": rt.cfg.goal, "policy": rt.cfg.target_update,
           "seed": rt.cfg.seed}
    # 评分用的是哪一套几何（case = 当前病例；scene = 回落的场景参考）
    out["scoring_geometry"] = _geom_src

    # 1) 骨系跟随误差序列
    series = []
    for row in truth:
        R = np.asarray(C.quat_wxyz_to_mat(row["bone_quat"]), float)
        x = np.asarray(row["bone_x"], float)
        tip = np.asarray(row["tip_W"], float)
        tip_B = R.T @ (tip - x)
        q_B = tip_B - p_entry_B
        s = float(q_B @ d_B)
        lat = float(np.linalg.norm(q_B - s * d_B))
        series.append({"wall_s": row["wall_s"], "sim_s": row["sim_s"],
                       "follow_mm": round(float(np.linalg.norm(tip_B - p_appr_B)) * 1000, 3),
                       "axial_mm": round(s * 1000, 3), "lateral_mm": round(lat * 1000, 3),
                       "entry_dist_mm": round(float(np.linalg.norm(tip_B - p_entry_B)) * 1000, 3)})
    (rt.out / "truth_bone.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in series), encoding="utf-8")

    t_motion0 = rt.cfg.motion.t_start_s
    t_motion1 = t_motion0 + rt.cfg.motion.duration_s
    during = [r for r in series if t_motion0 <= r["wall_s"] <= t_motion1]
    after = [r for r in series if r["wall_s"] >= t_motion1]
    if during:
        out["follow_during_max_mm"] = max(r["follow_mm"] for r in during)
        out["follow_during_end_mm"] = during[-1]["follow_mm"]
    if after:
        out["follow_after_end_mm"] = after[-1]["follow_mm"]
    if series and not _multi:
        out["follow_final_mm"] = series[-1]["follow_mm"]
        out["entry_final_mm"] = series[-1]["entry_dist_mm"]
        out["lateral_final_mm"] = series[-1]["lateral_mm"]
        out["axial_final_mm"] = series[-1]["axial_mm"]
        out["follow_max_mm"] = max(r["follow_mm"] for r in series)
    elif _multi:
        # 多目标取证没有"骨外跟随"这一说：目标每换一次，参考点就变一次。
        # 旧实现照样按场景 ACL 几何算一条 follow 序列，报出 197 mm 这种假值。
        out["follow_final_mm"] = None
        out["follow_note"] = "多目标取证：骨外跟随指标不适用（目标随索引变化）"

    # 2) 轴角（真值骨系）
    _last = truth[-1] if truth else None
    R_true = (C.quat_wxyz_to_mat(_last["bone_quat"]) if _last is not None
              else np.asarray(rt.scene.R_true, float))
    axis_W = np.asarray(rt.execu.tip_axis(), float)
    axis_B = R_true.T @ axis_W
    cos = float(np.clip(axis_B @ d_B, -1.0, 1.0))
    out["axis_deg_final"] = round(float(np.degrees(np.arccos(cos))), 3)

    # 3) 延迟链（事件）
    def first_ev(name, after_wall=None):
        for e in ev:
            if e["event"] != name:
                continue
            if after_wall is not None and e["wall_s"] < after_wall:
                continue
            return e
        return None
    motion_ev = first_ev("MOTION_START") or {"wall_s": max(0.0, t_motion0)}
    # 检测：以**实际运动判据**为准 —— 扰动起点之后，首个"连续两帧估计位移 ≥ 2 mm"的位姿。
    # （单帧阈值容易被估计噪声触发；普通 POSE_PUBLISHED 只计作一次观测发布。）
    det_wall, det_thresh, base = None, 2.0, None
    disps = []
    for p in rt.pose_rows:
        valid = bool(p.get("valid")) and p.get("x")
        if valid and p["capture_wall"] <= float(motion_ev["wall_s"]):
            base = p["x"]
            disps = []
            continue
        if not valid or base is None:
            continue
        d_mm = float(np.linalg.norm(np.asarray(p["x"]) - np.asarray(base))) * 1000.0
        disps.append((p["capture_wall"], d_mm))
        if len(disps) >= 2 and disps[-1][1] >= det_thresh and disps[-2][1] >= det_thresh:
            det_wall = disps[-2][0]
            break
    det = {"wall_s": det_wall} if det_wall is not None else None
    rev = first_ev("REVOKED", after_wall=float(motion_ev["wall_s"]))
    brake = first_ev("BRAKE_DONE", after_wall=float(motion_ev["wall_s"]))
    stop = first_ev("STOP_REQUESTED", after_wall=float(motion_ev["wall_s"]))
    out["t_motion_s"] = round(float(motion_ev["wall_s"]), 3)
    out["t_detect_s"] = None if det is None else round(float(det["wall_s"]), 3)
    out["t_revoke_s"] = None if rev is None else round(float(rev["wall_s"]), 3)
    out["t_stop_request_s"] = None if stop is None else round(float(stop["wall_s"]), 3)
    out["t_stop_s"] = None if brake is None else brake.get("stop_wall")
    # ★ 静态场景没有扰动，就不该有"扰动响应延迟"。旧实现拿"任何一次 REVOKED"
    #   减去 MOTION_START：tun12 里 2.172 s 的 MOTION_START 与 101.125 s 的
    #   "入口复核"撤销一减，得出 98.953 s（审查 P1-7）。两件事没有因果关系。
    _static = str(getattr(rt.cfg.motion, "kind", "") or "") == "static"
    if _static:
        out["latency_detect_s"] = None
        out["latency_revoke_s"] = None
        out["latency_stop_request_s"] = None
        out["latency_note"] = "静态场景：没有扰动，扰动响应延迟不适用"
    else:
        if det is not None:
            out["latency_detect_s"] = round(float(det["wall_s"]) - float(motion_ev["wall_s"]), 3)
        # ★ 撤销/停机延迟绑定到**这次扰动自己引起**的那次事件（见 `latency_link`）。
        for _k, _v in latency_link(ev, motion_ev["wall_s"],
                                   None if det is None else det["wall_s"]).items():
            out[_k] = _v
    out["extra_fwd_mm"] = None if rt.stop_info is None else rt.stop_info["extra_fwd_mm"]
    out["extra_fwd_at_stop_mm"] = (None if rt.stop_info is None
                                   else rt.stop_info.get("extra_fwd_at_stop_mm"))
    out["post_stop_drift_mm"] = (None if rt.stop_info is None
                                 else rt.stop_info.get("post_stop_drift_mm"))
    # ★ 这两个计数器只在**旧控制路径**里更新。H4 的进给走自己的段执行，
    #   从未给它们加过数，于是 r5 运行里它们恒为 0.0——报表上看起来像
    #   "一段都没进给"（审查 P2-14）。宁可写 null 加说明，也不要给假零。
    if (getattr(rt, "h4", None) is not None
            and float(rt.commanded_axial_mm) == 0.0
            and float(rt.measured_axial_mm) == 0.0):
        out["commanded_axial_mm"] = None
        out["measured_axial_mm"] = None
        out["axial_note"] = ("H4 控制路径不更新这两个计数器；进给的实测值见 "
                             "procedure.task_metrics.tunnel（reached_* / depth_mm）")
    else:
        out["commanded_axial_mm"] = round(rt.commanded_axial_mm, 2)
        out["measured_axial_mm"] = round(rt.measured_axial_mm, 2)
    out["contact_seen"] = bool(rt.contact_seen)
    out["stale_frames"] = int(getattr(rt.nav, "n_stale", 0))
    out["decel_s"] = None if rt.stop_info is None else rt.stop_info["decel_s"]

    # 4) 观测年龄与相位
    ages = [r["age_s"] for r in rt.pose_rows if r.get("age_s") is not None]
    out["obs_age_n"] = len(ages)
    out["obs_age_p50_s"] = None if not ages else round(float(np.median(ages)), 3)
    out["obs_age_max_s"] = None if not ages else round(float(np.max(ages)), 3)
    seg_rows = [e for e in ev if e["event"] == "SEGMENT_SUBMITTED"]
    out["segments"] = len(seg_rows)
    out["seg_pose_age_p50_s"] = (None if not seg_rows else
                                 round(float(np.median([e.get("pose_age_s") or 0 for e in seg_rows])), 3))
    out["events"] = rt.log.counts()
    out["phase_final"] = rt.auth.phase
    out["rev_epoch"] = rt.auth.rev_epoch
    out["rejects"] = [r["reason"] for r in rt.auth.rejects][-8:]
    out["frames"] = len(rt.frame_rows)
    out["render_ms_median"] = (None if not rt.frame_rows else
                               round(float(np.median([sum(r["render_ms"].values())
                                                      for r in rt.frame_rows])), 1))
    out["sim_wall_ratio"] = round(rt.clock.sim / max(rt.clock.wall(), 1e-6), 4)
    if getattr(rt, "h4", None) is not None:
        out.update(rt.h4.metrics())
        out["task"] = rt.task["task_id"]
        out["scenario"] = getattr(rt, "scenario_name", "")
        out["batches"] = len(getattr(rt, "batch_rows", []) or [])
    if getattr(rt, "r3", None) is not None:
        out.update(rt.r3.metrics())
        out["task"] = rt.task["task_id"]
        out["scenario"] = getattr(rt, "scenario_name", "")
        out["task_text"] = rt.task["text"]
        out["batches"] = len(getattr(rt, "batch_rows", []) or [])
        out["recheck"] = dict(rt.recheck)
    return out


def run(cfg, out_root=None, allow_reuse=False):
    """跑一次。**同名运行目录非空时拒绝启动**。

    审查第 8 条：原实现 `mkdir(exist_ok=True)`，加上 EventLog 启动即清空事件文件，
    同号重跑会静默覆盖旧证据（交付文档里的复跑命令正好用了已存在的运行号）。
    """
    out_root = Path(out_root or _RUNS_DIR)
    out_dir = out_root / cfg.run_id
    if out_dir.exists() and any(out_dir.iterdir()) and not allow_reuse:
        raise SystemExit(
            "运行目录已存在且非空：%s；换一个 --run-id，或显式加 "
            "--reuse-run-dir（会覆盖旧证据）。" % out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = cfg.write(out_dir / "config.json")
    rt = Runtime(cfg, out_dir)
    rt.log.write("MOTION_START", phase="IDLE", source="injector",
                 at_s=cfg.motion.t_start_s, sim_s=cfg.motion.t_start_s) \
        if False else None
    rt.run()
    met = compute_metrics(rt)
    met["config_hash"] = cfg_hash
    try:
        import h4_telemetry as TEL
        met["cost_and_usage"] = TEL.export_run_telemetry(
            out_dir, metrics=met, write_files=True)
    except Exception as exc:
        rt.log.write("H4_TELEMETRY_FAILED", source="telemetry",
                     error="%s: %s" % (type(exc).__name__, exc))
    (out_dir / "metrics.json").write_text(json.dumps(met, ensure_ascii=False, indent=1),
                                          encoding="utf-8")
    if getattr(rt, "trace", None) is not None:
        man = rt.trace.manifest()          # 此时 decisions/state/metrics/truth/ledger/thinking 均已落盘
        missing = rt.trace.check_required()
        if missing:
            rt.log.write("R5_MANIFEST_INCOMPLETE", source="trace",
                         missing=missing, n_files=man.get("n_files"))
    try:
        if out_dir.parent.name == "runs":
            import h4_run_manager as RM
            RM.update_experiments_index(out_dir.parent)
    except Exception as exc:
        rt.log.write("H4_INDEX_UPDATE_FAILED", source="telemetry",
                     error="%s: %s" % (type(exc).__name__, exc))
    return met, out_dir


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal", default="p02", choices=["p01", "p02", "p03", "r3", "r4", "r5"])
    ap.add_argument("--policy", default="follow", choices=["freeze", "follow"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--stop-frames-at", type=float, default=None)
    ap.add_argument("--bump-reg-at", type=float, default=None)
    ap.add_argument("--inject-old-frame-at", type=float, default=None)
    # 任务名不再写死在 choices 里：第二个术式（survey）有自己的模式名，
    # 合法与否由术式包与 T3.TASKS 共同决定。
    ap.add_argument("--task", default="align_recheck")
    ap.add_argument("--scenario", default="normal",
                    choices=["normal", "recoverable", "persistent", "blocked_both", "reg_change"])
    ap.add_argument("--main-mode", default=None, choices=["standin", "rules", "llm"])
    ap.add_argument("--allow-api", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--model-timeout", type=float, default=None,
                    help="单次模型调用超时（秒）。推理型模型的思路链会让大提示变慢，"
                         "默认 20 s 会把正常回包判成 TIMEOUT。")
    ap.add_argument("--supervisor", default="script", choices=["off", "script", "vision"])
    ap.add_argument("--vision-period", type=float, default=5.0)
    ap.add_argument("--stop-at", type=float, default=None)
    ap.add_argument("--r5-mode", default="active", choices=["active", "shadow"])
    ap.add_argument("--record-states", default=None,
                    help="把仿真状态写成 jsonl，供离线渲染（不影响时序）")
    ap.add_argument("--state-period", type=float, default=0.05)
    ap.add_argument("--video", default=None, help="录制 mp4 到该路径")
    ap.add_argument("--video-fps", type=float, default=20.0)
    ap.add_argument("--video-cam", default="fixed_b")
    ap.add_argument("--smoke-ticks", type=int, default=0,
                    help="冒烟：只跑 N 个控制 tick 就收尾")
    ap.add_argument("--planner", default=None, choices=["rules", "llm"])
    ap.add_argument("--calib-bump-at", type=float, default=None)
    ap.add_argument("--start-stage", default=None,
                    choices=["entry", "verify_entry", "feed", "withdraw"],
                    help="调试用：直接进入某个阶段（跳过 ENTRY 遮挡问题）")
    ap.add_argument("--flow-bump-at", type=float, default=None,
                    help="墙钟到点提升流程版本（验证撤销原授权）")
    ap.add_argument("--r3-timeout", type=float, default=None,
                    help="R3/R4/R5 自动尝试的墙钟上限（真实模型需要更大）")
    ap.add_argument("--reuse-run-dir", action="store_true",
                    help="允许复用非空的运行目录（会覆盖旧证据；默认拒绝）")
    ap.add_argument("--init-q-deg", type=float, default=None,
                    help="六个关节的初始角度（度），在 PREPOSITION 之前写入")
    ap.add_argument("--procedure", default=None,
                    help="术式 id，如 acl:tunnel_sim / survey；缺省按 --task 推")
    ap.add_argument("--case", dest="case_path", default=None,
                    help="病例文件（ACL 用 markers_acl90s.json；survey 用目标点表）")
    ap.add_argument("--preposition-mm", type=float, default=None,
                    help="预置位离骨面的距离（mm）；越大起始越远")
    ap.add_argument("--sync-roles", action="store_true",
                    help="所有专员回完话之前不许推进/决策")
    ap.add_argument("--no-seg-comp", action="store_true",
                    help="关闭段长补偿（用于 ON/OFF 对照实验；默认按术式配置开启撤回段补偿）")
    ap.add_argument("--preposition-exec", action="store_true",
                    help="从初始姿态真的走到预置位，不瞬移")
    ap.add_argument("--travel-speed-deg", type=float, default=None,
                    help="行走时的关节角速度上限（度/秒）")
    ap.add_argument("--run-budget", type=float, default=None,
                    help="从 RUN_START 起的运行预算（秒）")
    # ── H4 消融与创新架构开关 ──
    ap.add_argument("--thinking-policy", default=None,
                    choices=["adaptive", "always_on", "always_off", "omit"],
                    help="DeepSeek 双速认知路由策略（默认 adaptive）")
    ap.add_argument("--cockpit-mode", default=None,
                    choices=["off", "hybrid_vision"],
                    help="H4 1280x960 时空流式驾驶舱模式（off / hybrid_vision）")
    ap.add_argument("--no-stream", action="store_true",
                    help="关闭 Skydive 风格连续流式输入缓冲与关键帧门控（消融对照用）")
    ap.add_argument("--stream-sse", action="store_true",
                    help="在线 API 开启可中途抢占的 SSE 流式传输")
    ap.add_argument("--stream-prefix-cache", action="store_true",
                    help="开启常驻前缀缓存流会话（仅增量发送变化字段）")
    ap.add_argument("--no-cockpit-ar", action="store_true",
                    help="关闭驾驶舱 AR+SoM 叠加标注（用于界面消融对照）")
    ap.add_argument("--parallel-tools", action="store_true",
                    help="总控开启 DeepSeek 原生并行只读诊断工具回环")
    ap.add_argument("--no-shield", action="store_true",
                    help="关闭 H4 SafetyShield/CBF/幻觉复算闸门（仅用于消融对照）")
    ap.add_argument("--no-recovery", action="store_true",
                    help="关闭 H4 SRT-H 有界闭环纠偏恢复引擎（仅用于消融对照）")
    ap.add_argument("--use-api6-cams", action="store_true",
                    help="启用 api6 解剖三相机外参布局")
    ap.add_argument("--pre-puncture-shift", default=None,
                    help="穿刺前患者整腿平移 dx,dy,dz（mm），如 8,-6,5")
    ap.add_argument("--pre-puncture-rot", type=float, default=None,
                    help="穿刺前患者整腿旋转角（度）")
    ap.add_argument("--knee-flex-deg", type=float, default=None,
                    help="穿刺前大小腿相对屈膝角度变化（度）")
    ap.add_argument("--inter-tunnel-flex-deg", type=float, default=None,
                    help="双隧道切换时新增大小腿屈膝角变化（度）")
    a = ap.parse_args()
    c = CFG.preset(a.goal, target_update=a.policy, seed=a.seed, run_id=a.run_id)
    c.stop_frames_at = a.stop_frames_at
    c.bump_reg_at = a.bump_reg_at
    c.inject_old_frame_at = a.inject_old_frame_at
    c.task = a.task
    c.scenario = a.scenario
    c.allow_api = bool(a.allow_api)
    c.model = a.model
    if a.model_timeout is not None:
        c.model_timeout_s = float(a.model_timeout)
    c.supervisor_mode = a.supervisor
    c.vision_period_s = a.vision_period
    c.stop_at = a.stop_at
    if a.init_q_deg is not None:
        c.init_q_deg = float(a.init_q_deg)
    if getattr(a, "no_seg_comp", False):
        # 对照实验用：关掉补偿，其余完全一致。改动**留痕**（RUN_START 里能看到）。
        c.limits.seg_comp_apply = ()
    if getattr(a, "procedure", None):
        # ★ 术式与任务名只解析一次：给了 --procedure 就以它为准，
        #   --task 只是兼容别名；两者明确冲突就在启动时报错，不许各说一套
        #   （复审 §3 第二项：`--procedure survey` 配默认 `--task align_recheck`
        #   会让回复校验按 ACL 白名单拒掉 CAPTURE）。
        import procedure as _P
        import procedure_acl as _PA
        import procedure_acl_dual as _PAD
        import procedure_survey as _PS
        if not _P.all_ids():
            _PA.register_all()
            _PS.register()
        if "acl:dual_tunnel" not in _P.all_ids():
            _PAD.register()
        _proc = _P.get(str(a.procedure))
        _task_given = any(x == "--task" or x.startswith("--task=")
                          for x in sys.argv[1:])
        if _task_given and getattr(_proc, "mode", "") and a.task != _proc.mode:
            raise SystemExit("--task %s 与 --procedure %s 冲突：该术式的模式是 %s"
                             % (a.task, a.procedure, _proc.mode))
        c.procedure = str(a.procedure)
        if c.procedure == "acl:dual_tunnel":
            c.use_api6_cams = True
            c.dual_bone_scene = True
            if not getattr(a, "case_path", None):
                c.case_path = str(_find_cfg("acl_dual_tunnel_case.json"))
        if getattr(_proc, "mode", ""):
            c.task = _proc.mode          # 让任务字典与术式同源
            a.task = _proc.mode
    if getattr(a, "case_path", None):
        c.case_path = str(a.case_path)
    if a.preposition_mm is not None:
        c.preposition_mm = float(a.preposition_mm)
    if a.sync_roles:
        c.sync_roles = True
    if a.preposition_exec:
        c.preposition_exec = True
    if a.travel_speed_deg is not None:
        c.travel_speed_deg_s = float(a.travel_speed_deg)
    if a.run_budget is not None:
        c.run_budget_s = float(a.run_budget)
    c.r5_mode = a.r5_mode
    if a.r3_timeout is not None:
        c.r3_timeout_s = a.r3_timeout
    if a.flow_bump_at is not None:
        c.flow_bump_at = a.flow_bump_at
    if a.start_stage is not None:
        c.start_stage = a.start_stage
    if a.record_states:
        c.record_states = a.record_states
        c.state_period_s = a.state_period
    if a.video:
        c.video_out = a.video
        c.video_fps = a.video_fps
        c.video_cam = a.video_cam
    if a.smoke_ticks:
        c.smoke_ticks = int(a.smoke_ticks)
    if a.planner:
        c.planner_mode = a.planner
    if a.calib_bump_at is not None:
        c.calib_bump_at = a.calib_bump_at
    if a.main_mode:
        c.main.mode = a.main_mode
    if getattr(a, "thinking_policy", None):
        c.thinking_policy = str(a.thinking_policy)
    if getattr(a, "cockpit_mode", None):
        c.cockpit_mode = str(a.cockpit_mode)
    if getattr(a, "no_stream", False):
        c.enable_stream_input = False
    if getattr(a, "stream_sse", False):
        c.enable_stream_sse = True
    if getattr(a, "stream_prefix_cache", False):
        c.stream_session_prefix_cache = True
    if getattr(a, "no_cockpit_ar", False):
        c.cockpit_ar_overlay = False
    if getattr(a, "parallel_tools", False):
        c.use_parallel_tools = True
    if getattr(a, "no_shield", False):
        c.enable_shield = False
    if getattr(a, "no_recovery", False):
        c.enable_recovery = False
    if getattr(a, "use_api6_cams", False):
        c.use_api6_cams = True
    if getattr(a, "pre_puncture_shift", None):
        _ps = [float(x.strip()) for x in str(a.pre_puncture_shift).split(",") if x.strip()]
        if len(_ps) == 3:
            c.motion.pre_puncture_shift_mm = tuple(_ps)
    if getattr(a, "pre_puncture_rot", None) is not None:
        c.motion.pre_puncture_rot_deg = float(a.pre_puncture_rot)
    if getattr(a, "knee_flex_deg", None) is not None:
        c.motion.knee_flex_delta_deg = float(a.knee_flex_deg)
    if getattr(a, "inter_tunnel_flex_deg", None) is not None:
        c.motion.inter_tunnel_flex_deg = float(a.inter_tunnel_flex_deg)
    met, d = run(c, allow_reuse=a.reuse_run_dir)
    print(json.dumps({k: met.get(k) for k in
                      ("run_id", "goal", "policy", "follow_final_mm", "follow_max_mm",
                       "latency_detect_s", "latency_revoke_s", "latency_basis",
                       "n_revokes_before_detect", "revoke_reason", "extra_fwd_mm",
                       "frameh_s" if False else "frames", "events", "phase_final")},
                     ensure_ascii=False, indent=1))
    print("->", d)
