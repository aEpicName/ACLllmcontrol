# -*- coding: utf-8 -*-
"""R4 控制器：总控 + 对齐/复观专员 + 视觉监督 + 停机锁，全部走同一条消息总线。

要点
----
* 每个角色最多一条在途请求；结果按 request_id 交付（A 不能冒充 B）。
* WARN 进总控收件箱，下一次决策快照带着它；STOP_REQUEST 直接置本地锁，不等总控。
* 总控等待期间，采集、执行、停机通道照常运行。
"""
import json

import numpy as np

import h3_llm_client as C5
import h3_main as M
import h4_agents as A4
import h4_bus as B4
import h6_planner as PL
import h6_workflow as WF
import procedure as P
import procedure_acl
import procedure_acl_dual
import procedure_survey
import actions as ACT
import scene_adapter as SA
import h4_cockpit as CKP
import h4_deepseek_agent as DSA
import h4_error_budget as EB
import h4_governance as GOV
import h4_obstacle_planner as OBS
import h4_recovery as REC
import h4_shield as SHD


class H4Controller(object):
    def __init__(self, rt):
        self.rt = rt
        self.bus = B4.Bus(rt.log, rt.clock)
        self.align = A4.AlignSpecialist()
        self.recheck = A4.RecheckSpecialist()
        self.orch = A4.Orchestrator()
        mode = getattr(rt.cfg, "supervisor_mode", "script")
        self.buffer = A4.ImageBuffer()
        self.supervisor = A4.VisionSupervisor(rt.log, self.buffer,
                                             period_s=getattr(rt.cfg, "vision_period_s", 5.0),
                                             mode=mode,
                                             cams=tuple(rt.cfg.gate.cams))
        self.mode = getattr(rt.cfg.main, "mode", "rules")
        self.records = {}           # role -> request_id
        self.latest = {"align": None, "recheck": None}
        self.warnings = []
        self.decisions = []
        self.outcome = None
        # 收尾监督是否落地。`VISION_DRAIN_TIMEOUT` 之后这里为 True：
        # 这次运行的监督结论是未知的，指标里必须看得见（复审第四轮 §收尾）。
        self.supervision_incomplete = False
        # 被本地驳回的"帧相同"告警计数（静态场景的预期现象，不是异常）
        self.vision_dup_expected = 0
        # 被本地驳回的"关于告警的告警"计数（自喂循环的入口，不再开单）
        self.anomaly_meta_ignored = 0
        # 入口凭证被**本地几何**拒绝过：这不是"还在进行中"，是"这次复核不成立"，
        # 判据要能判失败（从而走 on_fail），不能永远返回 None 让节点原地空转。
        self._proof_denied = None
        self._proof_geom = None
        self.last_recheck_req = None
        self.stop_at = getattr(rt.cfg, "stop_at", None)
        # 脚本替身的"推理延迟"：用于证明慢回包不拖住控制线程
        self.role_delay = {"align": 0.3, "recheck": 0.3, "orchestrator": 0.6}
        self.trace = getattr(rt, "trace", None)
        self.trace_recs = {}
        self.r5_mode = getattr(rt.cfg, "r5_mode", None)
        self.step_n = 0
        self.script_pending = []
        self.vision_manifests = []
        # ── 后端分流（审查第 1 条：配置了 llm 却永远走脚本）──
        # main_mode 决定谁来产生"总控动作"；r5_mode 决定模型结果是否被采纳。
        self.main_mode = self.mode
        self.r5_mode = getattr(rt.cfg, "r5_mode", "active") or "active"
        # 模型调用不经过 LlmMain：审查第 6 条要求"归档的 body = 发出去的 body"，
        # 而 LlmMain 会自己再构造一次请求体，system 也可能与归档用的不是同一份。
        # 这里由控制器自己持有唯一 body，归档与发送共用。
        self.main_client = None
        self.model_jobs = {}        # mrid -> {event, reply, meta, error}
        # 实际产生过动作的适配器；归档与指标都以它为准，不以配置名为准。
        self.executed_backend = "script" if self.main_mode != "llm" else "none"
        self.model_requests = {}    # model_rid -> {role, snap, record, deadline}
        self.model_rid = None
        self.model_n = 0
        self.last_rules_rid = None
        self.active_record = None
        self.shadow = []            # 影子组：模型提案与规则动作并列留档
        self.model_failures = []
        self.warn_read = 0
        self.warn_consumed = 0
        # ── 视觉异步（审查第 4 条：网络等待不得挡住锁后制动）──
        self.vision_inflight = None
        self.vision_wanted = False
        self._sync_wait_since = None
        self._sync_wait_role = ()
        self.round_on = False
        self.round_n = 0
        self.round_t0 = 0.0
        self.round_expect = set()
        self.round_got = set()
        self.vision_n = 0
        # ── 阶段图（设计书 §可执行阶段图）──
        # 图给出"当前允许哪些动作"，决策只能在里面选；推进与预算由本地掌控。
        _task_id = (rt.task or {}).get("task_id") or "align_hold"
        self.task_id = _task_id
        # ★ 术式决定一切：动作集合、参考图、必需阶段、完成判据、指标、病例格式。
        #   主循环此后不认识 "tunnel_sim" 这类字符串 —— 它们只活在术式包里。
        _proc_id = str(getattr(rt.cfg, "procedure", "") or "")
        if not _proc_id:
            _proc_id = "acl:%s" % procedure_acl.norm_mode(_task_id)
        if _proc_id == "acl:dual_tunnel" and _proc_id not in P.all_ids():
            procedure_acl_dual.register()
        self.proc = P.get(_proc_id)
        self.proc_state = {}                 # 术式自己的运行状态（核心不解释它）
        self.node_exec = {}                  # 节点 id -> 在本节点执行过的动作名
        # 病例就绪后让术式按病例定型（目标数决定图规模那种），再建图。
        if callable(getattr(self.proc, "configure", None)) and rt.case is not None:
            _p2 = self.proc.configure(rt.case)
            if _p2 is not None:
                self.proc = _p2
        # mode 由术式定：`acl:tunnel_sim` → "tunnel_sim"。
        # 旧实现取 --task 的值，于是 `--task align_hold --procedure acl:tunnel_sim`
        # 会让隧道的 terminal() 按 align_hold 分支跑，隧道专属检查整段被跳过。
        self.mode = str(getattr(self.proc, "mode", "") or _task_id)
        self.task_actions = self.proc.action_names()
        # 任务白名单同样来自术式：--procedure 和 --task 打架时不该各说一套。
        rt.task["allow"] = tuple(self.task_actions)
        self.flow_plan = self.proc.reference_flow(1)
        _v = WF.validate(self.flow_plan, self.task_actions,
                         self.proc.required_nodes,
                         goal_actions=self.proc.goal_actions,
                         limits=getattr(rt.cfg, "limits", None))
        if not _v.ok:
            raise SystemExit("术式 %s 的参考图不合法：%s" % (self.proc.id, _v.issues))
        self.flow = WF.FlowRunner(self.flow_plan)
        # ── 暂停（PAUSE）与会诊（CONSULT）──
        # 暂停是"主动停下来想一想"，与停机锁不同：停机锁要人工复位，暂停可以自己继续。
        self.paused = False
        self.pause_t0 = 0.0
        self.pause_total_s = 0.0
        self.n_pause = 0
        self.consult = None          # 当前会诊单：{id, at, question, roles, replies}
        self.n_consult = 0
        # 声明了却没实现的动作在这里就会抛错，而不是等模型恰好提议到它
        self.actions = ACT.bind(self, self.proc)
        # 场景声明与校验：缺对象直接拒绝启动（间隙测距那类问题在这一步暴露）
        self.obs = SA.SceneAdapter(rt.scene, getattr(rt, "nav", None))
        rt.scene_adapter = self.obs
        rt.log.write("PROCEDURE_LOADED", source="procedure", procedure=self.proc.id,
                     version=self.proc.version, mode=self.mode,
                     actions=list(self.task_actions),
                     anatomy_geoms=list(self.obs.decl["anatomy_geoms"]),
                     cameras=list(self.obs.decl["cameras"]))
        _start = str(getattr(rt.cfg, "start_stage", "") or "").lower()
        if _start in ("entry", "verify_entry", "feed", "withdraw"):
            # 调试入口：ENTRY 在仿真里会被自身遮挡卡住，直接从后续阶段起跑，
            # 才能验证 FEED / WITHDRAW 这两段真的能执行。
            if _start in self.flow.by:
                self.flow.cur = _start
                rt.log.write("R4_FLOW_JUMP", source="flow", to=_start,
                             reason="DEBUG_START_STAGE")
            if _start in ("feed", "withdraw"):
                rt.entry_proof = {"request_id": "debug-start",
                                  "evidence_capture_wall": 0.0,
                                  "last_motion_end_wall": None,
                                  "at_wall": 0.0, "consumed": True}
                rt.log.write("ENTRY_PROOF_READY", source="debug",
                             request_id="debug-start", capture_wall=0.0,
                             last_motion_end_wall=None)
        rt.log.write("R4_FLOW_REFERENCE", source="flow", task=_task_id,
                     procedure=self.proc.id, procedure_version=self.proc.version,
                     flow_version=self.flow_plan.flow_version,
                     entry=self.flow_plan.entry, goal=self.flow_plan.goal,
                     n_nodes=len(self.flow_plan.nodes),
                     allowed=list(self.task_actions))
        self.attempt_ids = {}       # request_id -> attempt_id（索引对账用）
        self.audits = []            # 本地合规核对记录
        self.planner_mode = str(getattr(rt.cfg, "planner_mode", "rules") or "rules")
        self.planner_error = None
        self.planner_meta = {}
        # ★ 规划推迟到配准就绪之后：构造控制器时 prereg 还是 None，规划器只能
        #   拿到空上下文；更糟的是失败了也没人记账（审查 §3「规划器拿到错误的上下文」）。
        self.planner_done = (self.planner_mode != "llm")
        self.planner_source = "reference"
        self.planner_tries = 0
        self.planner_t0 = float(rt.clock.wall())
        self.planner_wait_s = float(getattr(rt.cfg, "planner_wait_s", 25.0) or 25.0)
        self._flow_bumped = False
        self.audit_n = 0
        # ── 专员也能走模型（align / recheck）──
        self.role_jobs = {}         # role -> {rid, job, record}
        self.role_records = {}      # role -> record（规则分支）
        self.role_n = {"align": 0, "recheck": 0}
        # ── 授权内本地多段续行状态（高层阶段授权与底层短段伺服解耦）──
        self._grant_segs_run = 0
        self._grant_continue_id = None
        self._grant_continue_phase = None
        # ── H4 创新层组件（根信任护栏 / 闭环纠偏 / 双速认知路由 / 并行工具 / 误差预算 / 视觉驾驶舱）──
        self.shield_enabled = bool(getattr(rt.cfg, "enable_shield", True))
        self.recovery_enabled = bool(getattr(rt.cfg, "enable_recovery", True))
        self.shield = SHD.SafetyShield()
        self.recovery = REC.RecoveryEngine()
        _tpol = str(getattr(rt.cfg, "thinking_policy", "adaptive") or "adaptive").strip().lower()
        self.thinking_policy = _tpol
        self.cognitive = DSA.CognitiveRouter("adaptive" if _tpol == "omit" else _tpol)
        self.error_budget = EB.ErrorBudgetTracker()
        self.toolbox = DSA.SurgicalToolBox(self)
        self.cockpit_mode = str(getattr(rt.cfg, "cockpit_mode", "off") or "off").strip().lower()
        self.cockpit_ar_overlay = bool(getattr(rt.cfg, "cockpit_ar_overlay", True))
        self.use_parallel_tools = bool(getattr(rt.cfg, "use_parallel_tools", False))
        _ptp = str(getattr(rt.cfg, "parallel_tools_policy", "off") or "off").strip().lower()
        self.parallel_tools_policy = ("always" if (self.use_parallel_tools and _ptp == "off") else _ptp)
        self.cockpit_layouts = {}
        self.cockpit_renders = 0
        self._last_shield_blocked = False
        self._last_eb_batch_id = None
        self._last_eb_wall = None
        self._consec_est_fail = 0
        self._recovery_occ_fired = False
        # ── H4.5 / H4.6 底层无真值避障多候选规划 / 高频监测 / 视觉安灯联动 / 管理学治理看板 ──
        self.obstacle_planner = OBS.ObstacleAvoidancePlanner(
            safe_clearance_mm=float(getattr(rt.cfg, "obstacle_safe_clearance_mm", 10.0) or 10.0),
            hard_clearance_mm=float(getattr(rt.cfg, "obstacle_hard_clearance_mm", 4.0) or 4.0),
        )
        self.hf_monitor = OBS.HighFreqSafetyMonitor()
        self.governance = GOV.GovernanceBoard()
        self.candidate_avoid_plans = []
        self._avoid_plan_registry = {}
        self.active_avoid_plan = None
        self.avoid_wp_idx = 0
        self.latest_vision = None
        self.vision_urgent = False
        self._last_prereq_denied = False
        self._align_grant_seq = 0
        self._tunnel_switched_idx = -1
        # ── H4.7 LLM 主导的 SPC+FMEA / 权变授权 / WHO 双签门控 / 魔鬼代言人开关 ──
        self.enable_spc_fmea = bool(getattr(rt.cfg, "enable_spc_fmea", True))
        self.enable_dynamic_delegation = bool(getattr(rt.cfg, "enable_dynamic_delegation", True))
        self.require_dual_key_gates = bool(getattr(rt.cfg, "require_dual_key_gates", False))
        self.enable_devils_advocate = bool(getattr(rt.cfg, "enable_devils_advocate", False))

    def _active_tunnel_id(self):
        case = getattr(self.rt, "case", None)
        if case is not None and hasattr(case, "active_tunnel"):
            t = case.active_tunnel()
            if isinstance(t, dict) and t.get("id"):
                return str(t["id"])
        return "default"

    def _build_gate_dossier_for(self, action, now):
        """H4.7 为当前动作构造 WHO 阶段门控双签档案（评估独立参谋 Key 2 QA 项）。"""
        gov = getattr(self, "governance", None)
        if gov is None:
            return None
        act = str(action or "").upper()
        tid = self._active_tunnel_id()
        rt = self.rt
        pose = getattr(rt, "pose", None)
        lim = rt.cfg.limits
        st = None
        try:
            st = rt.track_state() if hasattr(rt, "track_state") else None
        except Exception:
            st = None

        gate_type = None
        if act == "ALIGN":
            if (getattr(self, "require_dual_key_gates", False)
                    or getattr(self, "candidate_avoid_plans", None)):
                gate_type = "SIGN_IN"
        elif act == "FEED":
            gate_type = "TIME_OUT_FEED"
        elif act == "NEXT_TUNNEL":
            gate_type = "TIME_OUT_TUNNEL_SWITCH"
        elif act == "DONE":
            gate_type = "SIGN_OUT"
        if gate_type is None:
            gov.pending_gate = None
            return None
        if gov.is_gate_approved(gate_type, tid):
            gov.pending_gate = None
            return None

        max_age = float(getattr(rt.auth, "max_pose_age_s", lim.max_pose_age_s))
        age_s = None
        if pose is not None and getattr(pose, "capture_wall", None) is not None:
            age_s = max(0.0, float(now) - float(pose.capture_wall))
        elif pose is not None:
            age_s = getattr(pose, "age_s", None)
        pose_fresh = bool(pose is not None and getattr(pose, "valid", False)
                          and (age_s is None or float(age_s) <= max_age))
        no_stop = not bool(rt.auth.stop_latched())
        no_phys_andon = not bool(gov.has_blocking_andon())

        checks = []
        if gate_type == "SIGN_IN":
            cands = list(getattr(self, "candidate_avoid_plans", None) or [])
            safe_cand_ok = (not cands) or any(getattr(c, "ok", False) for c in cands)
            checks = [
                ("optical_pose_fresh", pose_fresh,
                 "valid=%s age=%s/%.2fs" % (bool(pose and getattr(pose, "valid", False)),
                                            "-" if age_s is None else round(age_s, 2), max_age)),
                ("safe_avoidance_candidate_ready", safe_cand_ok,
                 "n_candidates=%d safe=%d" % (len(cands), sum(1 for c in cands if getattr(c, "ok", False)))),
                ("no_stop_lock", no_stop, "stop_latched=%s" % (not no_stop)),
            ]
        elif gate_type == "TIME_OUT_FEED":
            proof = getattr(rt, "entry_proof", None)
            pv_ok = bool(proof is not None and (
                proof.get("reg_version") is None
                or int(proof.get("reg_version")) == int(rt.auth.reg_version)
            ))
            ang, ang_why = self._axis_dev_deg(st)
            lat_ok = (st is not None and float(st["r_mm"]) <= float(lim.lateral_tol_mm))
            ang_ok = (ang is not None and float(ang) <= float(lim.follow_tol_deg))
            v_lvl = str((getattr(self, "latest_vision", None) or {}).get("level") or "NONE").upper()
            checks = [
                ("entry_proof_binocular_fresh", pv_ok,
                 "proof=%s reg=%s" % (bool(proof), (proof or {}).get("reg_version"))),
                ("entry_geometry_in_tol", bool(lat_ok and ang_ok),
                 "r=%s/%.2fmm ang=%s/%.2fdeg" % (
                     "-" if st is None else round(float(st["r_mm"]), 3), float(lim.lateral_tol_mm),
                     "-" if ang is None else round(float(ang), 3), float(lim.follow_tol_deg))),
                ("vision_no_stop", v_lvl != "STOP_REQUEST", "vision_level=%s" % v_lvl),
                ("no_physical_andon", no_phys_andon, "open_blocking=%s" % (not no_phys_andon)),
            ]
        elif gate_type == "TIME_OUT_TUNNEL_SWITCH":
            reached_ok = bool(getattr(rt, "reached_target", False))
            out_bone = bool(st is not None and float(st["s_mm"]) <= 0.0)
            checks = [
                ("prev_tunnel_reached", reached_ok, "reached_target=%s" % reached_ok),
                ("needle_withdrawn_outside_bone", out_bone,
                 "s_mm=%s" % ("-" if st is None else round(float(st["s_mm"]), 2))),
                ("optical_pose_fresh", pose_fresh, "valid=%s" % bool(pose and getattr(pose, "valid", False))),
                ("no_physical_andon", no_phys_andon, "open_blocking=%s" % (not no_phys_andon)),
            ]
        elif gate_type == "SIGN_OUT":
            _req = self.proc.required_nodes
            _miss = self.flow.completed(_req) if (_req and getattr(self, "flow", None)) else []
            is_tunnel = ("FEED" in tuple(getattr(self, "task_actions", ()) or ()))
            out_bone = (bool(st is not None and float(st["s_mm"]) <= 0.0) if is_tunnel
                        else bool(rt.in_band(now)))
            checks = [
                ("required_nodes_complete", len(_miss) == 0,
                 "missing=%s" % (",".join(_miss) if _miss else "none")),
                ("needle_safe_outside_bone", out_bone,
                 "s_mm=%s" % ("-" if st is None else round(float(st["s_mm"]), 2))),
                ("no_physical_andon", no_phys_andon, "open_blocking=%s" % (not no_phys_andon)),
                ("no_stop_lock", no_stop, "stop_latched=%s" % (not no_stop)),
            ]
        return gov.build_gate_dossier(gate_type, tunnel_id=tid, checks=checks, now=now)

    def _check_devils_advocate_triggers(self, action, now, chosen_plan=None):
        """H4.7 判定高危推进前是否存在需发起魔鬼代言人（Devil's Advocate）质询的 HRO 触发条件。"""
        act = str(action or "").upper()
        if act not in ("ALIGN", "FEED", "NEXT_TUNNEL", "DONE"):
            return []
        gov = getattr(self, "governance", None)
        if gov is None:
            return []
        # 对 FEED 仅在首段破骨前或 SPC 漂移/视觉告警时触发，不反复打断骨内正常续推
        trigs = []
        bus = getattr(self, "bus", None)
        open_w = bus.open_warns() if (bus is not None and hasattr(bus, "open_warns")) else []
        v_lvl = str((getattr(self, "latest_vision", None) or {}).get("level") or "").upper()
        if v_lvl == "WARN" or any(w.get("source") == "vision" for w in open_w):
            trigs.append("VISION_CONFLICT")
        if bool((gov.spc_last or {}).get("drift_detected", False)):
            trigs.append("SPC_DRIFT")
        f_band = str((gov.fmea_last or {}).get("band") or "GREEN").upper()
        if f_band in ("ORANGE", "RED") and act in ("FEED", "NEXT_TUNNEL", "DONE"):
            trigs.append("HIGH_FMEA_RISK(%s)" % f_band)
        st = None
        try:
            st = self.rt.track_state() if hasattr(self.rt, "track_state") else None
        except Exception:
            st = None
        if act == "FEED" and st is not None:
            lat_tol = float(self.rt.cfg.limits.lateral_tol_mm)
            if float(st.get("r_mm", 0.0)) >= 0.75 * lat_tol:
                trigs.append("MARGINAL_MARGIN(r_mm=%.2f)" % float(st["r_mm"]))
        if act == "ALIGN" and chosen_plan is not None:
            safe_cl = float(getattr(getattr(self, "obstacle_planner", None),
                                    "safe_clearance_mm", 10.0) or 10.0)
            cl = getattr(chosen_plan, "min_clearance_mm", None)
            if cl is not None and float(cl) < safe_cl:
                trigs.append("MARGINAL_MARGIN(clearance=%.1fmm)" % float(cl))
        return trigs

    def _trigger_andon_vision(self, now, reason=""):
        """H4.6 高频安灯联动：立刻唤起一次低频视觉 LLM 驾驶舱巡检，不受 60 s 常规冷却限制。"""
        if not bool(getattr(self.rt.cfg, "andon_triggers_vision", True)):
            return
        self.vision_wanted = True
        self.vision_urgent = True
        if hasattr(self.rt, "log"):
            self.rt.log.write("H4_ANDON_VISION_TRIGGERED", source="governance",
                              reason=str(reason or "")[:120], at_wall=round(float(now), 3))

    def _prepare_align_candidates(self, now, force=False):
        """H4.6 先规划多套候选避障轨迹（未授权），供总控 LLM 审签选择（Plan-then-Authorize）。"""
        rt = self.rt
        opl = getattr(self, "obstacle_planner", None)
        pose = getattr(rt, "pose", None)
        if (opl is None or pose is None or not getattr(pose, "valid", False)
                or getattr(rt, "scene", None) is None
                or getattr(rt.scene, "model", None) is None):
            return []
        try:
            p, d = rt.target_now(pose)
            dist, _ang = rt.tip_error(p, d)
        except Exception:
            return []
        if dist <= 10.0:
            self.candidate_avoid_plans = []
            return []
        _ct = (rt.case.active_tunnel()
               if (getattr(rt, "case", None) is not None and hasattr(rt.case, "active_tunnel"))
               else None)
        _tid = (_ct.get("id") if _ct else "default")
        _bone = (rt.case.active_bone()
                 if (getattr(rt, "case", None) is not None and hasattr(rt.case, "active_bone"))
                 else "femur")
        _reg_v = int(getattr(rt.auth, "reg_version", 0) or 0)
        _inflight = (getattr(self, "model_rid", None) is not None
                     or self.records.get("orchestrator") is not None)
        _ex = list(getattr(self, "candidate_avoid_plans", None) or [])
        if _inflight and _ex and all(c.tunnel_id == _tid and c.reg_version == _reg_v for c in _ex):
            # 在途总控决策冻结了当前候选方案列表：不中途刷新 plan_id，避免诱发 INV_OBSTACLE_PLAN_NOT_FOUND 竞态
            return _ex
        if not force:
            _act = getattr(self, "active_avoid_plan", None)
            if (_act is not None and _act.ok and _act.authorized
                    and _act.tunnel_id == _tid and _act.reg_version == _reg_v):
                return list(getattr(self, "candidate_avoid_plans", None) or [_act])
            if _ex and all(c.tunnel_id == _tid and c.reg_version == _reg_v for c in _ex):
                return _ex
        cands = opl.plan_candidates(
            rt, p, d, pose, tunnel_id=_tid, bone=_bone, now=now,
            keepout_ct=getattr(rt.cfg, "keepout_obstacles_ct", None),
        )
        self.candidate_avoid_plans = list(cands)
        if not hasattr(self, "_avoid_plan_registry") or self._avoid_plan_registry is None:
            self._avoid_plan_registry = {}
        for _cp in cands:
            self._avoid_plan_registry[_cp.plan_id] = _cp
        if len(self._avoid_plan_registry) > 48:
            for _old_k in list(self._avoid_plan_registry.keys())[:-48]:
                self._avoid_plan_registry.pop(_old_k, None)
        self.active_avoid_plan = None
        self.avoid_wp_idx = 0
        if hasattr(rt, "log"):
            rt.log.write("H4_OBSTACLE_CANDIDATES", source="obstacle_planner",
                         tunnel_id=_tid, bone=_bone, n_candidates=len(cands),
                         candidates=[c.to_summary() for c in cands])
        return cands

    def _should_use_parallel_tools(self, cur_act):
        """H4.6 自适应并行诊断工具策略：异常安灯、候选避障审批、边界/跨隧道门控时自动启用工具箱。"""
        pol = str(getattr(self, "parallel_tools_policy", "off") or "off").strip().lower()
        if pol == "always":
            return True
        if pol != "adaptive":
            return bool(getattr(self, "use_parallel_tools", False))
        gov = getattr(self, "governance", None)
        if gov is not None and gov.has_open_andon():
            return True
        if gov is not None:
            if bool((gov.spc_last or {}).get("drift_detected", False)):
                return True
            if str((gov.fmea_last or {}).get("band") or "GREEN").upper() in ("ORANGE", "RED"):
                return True
            if gov.pending_gate is not None or (gov.active_challenge and not gov.active_challenge.get("resolved")):
                return True
            if str(gov.llm_commanded_level or "").upper() in ("L1", "L2"):
                return True
        if getattr(self, "_last_shield_blocked", False) or getattr(self, "_last_prereq_denied", False):
            return True
        if (getattr(self, "candidate_avoid_plans", None)
                and not (getattr(self, "active_avoid_plan", None)
                         and self.active_avoid_plan.authorized)):
            return True
        if str(cur_act or "").upper() in ("VERIFY", "NEXT_TUNNEL", "DONE"):
            return True
        return False

    # ───────────── H4 创新层辅助方法 ───────────── #
    def _thinking_for(self, role, retry_idx=0, critical_action_hint=None):
        """通过双速认知路由决定本轮请求是否开启 DeepSeek thinking（System-1/System-2）。"""
        if getattr(self, "thinking_policy", "omit") == "omit":
            return None
        cog = getattr(self, "cognitive", None)
        if cog is None:
            return None
        flow = getattr(self, "flow", None)
        node = (flow.node() or {}) if flow is not None else {}
        phase = str(node.get("action") or getattr(self.rt.auth, "phase", "") or "").upper()
        zone = node.get("zone")
        bus = getattr(self, "bus", None)
        open_w = bus.open_warns() if (bus is not None and hasattr(bus, "open_warns")) else []
        n_block = sum(1 for w in open_w if w.get("severity") == "blocking")
        rec = getattr(self, "recovery", None)
        rec_active = bool(rec is not None and getattr(rec, "active_plan", None))
        gov = getattr(self, "governance", None)
        mode, why = cog.decide(
            role=role, phase=phase, zone=zone,
            paused=bool(getattr(self, "paused", False)),
            blocking_warns=n_block,
            shield_blocked=bool(getattr(self, "_last_shield_blocked", False)),
            recovery_active=rec_active,
            retry_idx=retry_idx,
            critical_action_hint=critical_action_hint,
            andon_open=bool(gov is not None and gov.has_open_andon()),
            prereq_denied=bool(getattr(self, "_last_prereq_denied", False)),
            spc_drift=bool(gov is not None and (gov.spc_last or {}).get("drift_detected", False)),
            fmea_band=(str((gov.fmea_last or {}).get("band") or "GREEN") if gov is not None else "GREEN"),
            gate_pending=bool(gov is not None and gov.pending_gate is not None),
            challenge_open=bool(gov is not None and gov.active_challenge
                                and not gov.active_challenge.get("resolved")),
            llm_delegation=(gov.llm_commanded_level if gov is not None else None),
        )
        if hasattr(self.rt, "log"):
            self.rt.log.write("H4_COGNITIVE_ROUTE", source="cognitive",
                              role=role, thinking=mode, reason=why,
                              phase=phase, retry=int(retry_idx or 0))
        return mode

    def _update_h4_telemetry(self, now):
        """每批新观测到达时更新 6 项误差预算、标识物 SVD 条件数与恢复引擎高可见度记录。"""
        rt = self.rt
        eb = getattr(self, "error_budget", None)
        if eb is None:
            return
        bs = getattr(rt, "batches", None) or []
        if not bs:
            return
        b = bs[-1]
        bid = b.get("batch_id")
        if bid == getattr(self, "_last_eb_batch_id", None):
            return
        self._last_eb_batch_id = bid
        st = None
        try:
            st = rt.track_state() if hasattr(rt, "track_state") else None
        except Exception:
            st = None
        pose = getattr(rt, "pose", None)
        mk_3d = None
        if pose is not None and getattr(pose, "markers_3d", None) is not None:
            mk_3d = pose.markers_3d
        elif getattr(rt, "case", None) is not None and getattr(rt.case, "markers_ct", None):
            mk_3d = rt.case.markers_ct
        prev_eb_w = getattr(self, "_last_eb_wall", None)
        dt_eb = (max(0.05, float(now) - float(prev_eb_w))
                 if prev_eb_w is not None else 0.5)
        self._last_eb_wall = float(now)
        jump_mm = float(getattr(rt, "jump_mm", 0.0) or 0.0)
        motion_speed_mm_s = (round(abs(jump_mm) / dt_eb, 3) if b.get("valid") else 0.0)
        # 仅在进入沿轴穿刺走廊（ENTRY/VERIFY/FEED/WITHDRAW）统计局部执行横向误差；
        # 骨外 ALIGN 阶段正在按避障弧线（elevated_arc）绕过下肢与器械，离轴距属有意避障而非跟踪误差。
        _cur_act = str((self.flow.node() or {}).get("action") or "").upper() if getattr(self, "flow", None) else ""
        _in_corridor = (
            st is not None and st.get("r_mm") is not None and st.get("s_mm") is not None
            and not getattr(rt, "travel_active", False)
            and not getattr(rt, "travel_pending", False)
            and _cur_act in ("ENTRY", "VERIFY", "FEED", "WITHDRAW")
        )
        exec_err = float(st["r_mm"]) if _in_corridor else 0.0
        _max_age = float(getattr(rt.auth, "max_pose_age_s", rt.cfg.limits.max_pose_age_s))
        _p_age = None
        if pose is not None and getattr(pose, "capture_wall", None) is not None:
            _p_age = max(0.0, float(now) - float(pose.capture_wall))
        elif pose is not None:
            _p_age = getattr(pose, "age_s", None)
        _in_precision_zone = (
            _in_corridor and st is not None and st.get("s_mm") is not None
            and (_cur_act in ("VERIFY", "FEED") or float(st["s_mm"]) >= -15.0)
        )
        rec = eb.update(
            rms_px=b.get("rms_px"),
            fit_rms_mm=b.get("fit_rms_mm"),
            q_err_mm=b.get("q_err_mm"),
            skew_s=b.get("skew_s"),
            motion_speed_mm_s=motion_speed_mm_s,
            exec_err_mm=exec_err,
            markers_3d=mk_3d,
            now=now,
            pose_age_s=_p_age,
            lateral_tol_mm=float(rt.cfg.limits.lateral_tol_mm),
            max_pose_age_s=_max_age,
            in_corridor=_in_precision_zone,
        )
        r_eng = getattr(self, "recovery", None)
        gov = getattr(self, "governance", None)
        hf_mon = getattr(self, "hf_monitor", None)
        # ★ H4.7 统计过程控制（SPC）+ 动态 FMEA 风险态势评估（参谋情报层，漂移时交回 LLM 主导）
        if getattr(self, "enable_spc_fmea", True) and gov is not None:
            _node_now = (self.flow.node() or {}) if getattr(self, "flow", None) else {}
            _zn_now = str(_node_now.get("zone") or (
                "intra_bone" if (st is not None and float(st.get("s_mm", 0.0)) > 0.0) else "extra_bone"
            ))
            _svd_d = rec.get("svd") or {}
            _cams_seen = b.get("cams_seen") or []
            _ncams = len(_cams_seen) if _cams_seen else len(getattr(rt.cfg.gate, "cams", (1, 2, 3)))
            _open_w = self.bus.open_warns() if (getattr(self, "bus", None) and hasattr(self.bus, "open_warns")) else []
            _n_blk = sum(1 for w in _open_w if w.get("severity") == "blocking")
            _lv = getattr(self, "latest_vision", None) or {}
            _v_age = (max(0.0, float(now) - float(_lv["at_wall"]))
                      if _lv.get("at_wall") is not None else None)
            _rp_out = gov.update_risk_posture(
                phase=_cur_act or getattr(rt.auth, "phase", ""),
                zone=_zn_now,
                spc=rec.get("spc"),
                n_cams_seen=_ncams,
                coplanar_risk=bool(_svd_d.get("coplanar_risk", False)),
                pose_age_ratio=(float(_p_age) / max(0.1, _max_age) if _p_age is not None else 0.0),
                consec_est_fail=int(getattr(self, "_consec_est_fail", 0)),
                blocking_warns=_n_blk,
                vision_level=_lv.get("level"),
                vision_age_s=_v_age,
                stop_latched=bool(rt.auth.stop_latched()),
                shield_blocked=bool(getattr(self, "_last_shield_blocked", False)),
                now=now,
                log=getattr(rt, "log", None),
            )
            if _rp_out.get("new_drift") and not rt.auth.stop_latched():
                # 领先指标捕获漂移：立刻结束自主续推，将指挥权交回主导手术的 LLM
                self._reset_grant_continue()
                _rules_txt = "; ".join((_rp_out.get("spc") or {}).get("triggered_rules") or [])[:160]
                gov.pull_andon(
                    "PRE_ANDON_DRIFT", "spc_fmea",
                    "SPC 领先指标检出过程漂移（RPN=%d/%s）：%s"
                    % (_rp_out["fmea"]["rpn"], _rp_out["fmea"]["band"], _rules_txt),
                    now, suggested_action=_cur_act or "HOLD", log=getattr(rt, "log", None),
                )
                if _rp_out["fmea"]["band"] in ("ORANGE", "RED"):
                    self._trigger_andon_vision(now, reason="SPC_FMEA_" + _rp_out["fmea"]["band"])
        if b.get("valid"):
            self._consec_est_fail = 0
            self._recovery_occ_fired = False
            if r_eng is not None:
                svd = rec.get("svd") or {}
                q_now = None
                try:
                    q_now = rt.execu.q_measured() if hasattr(rt, "execu") else None
                except Exception:
                    q_now = None
                r_eng.note_good_observation(
                    s_mm=(st.get("s_mm") if st is not None else None),
                    q=q_now,
                    n_markers=b.get("n_markers") or 0,
                    coplanar_risk=bool(svd.get("coplanar_risk", False)),
                )
                # 观测恢复正常且当前无护栏阻断/入口几何拒签时，清除恢复计划让双速路由回到 System-1
                if (r_eng.active_plan is not None
                        and not getattr(self, "_last_shield_blocked", False)
                        and getattr(self, "_proof_denied", None) is None):
                    r_eng.clear_active()
            # ★ H4.5 高频底层确定性安全监测（非预定位行走期；预定位行走期由 _travel_step 实时巡检）
            #   避障间隙告警仅在骨外自由对齐/跨膝转移阶段生效；沿轴穿刺（ENTRY/VERIFY/FEED/WITHDRAW）
            #   针尖本就须逼近并接触目标骨面入口（s=0 mm），此时仅监测腿移与屈膝角变化，不误报避障间隙。
            if (hf_mon is not None
                    and not getattr(rt, "travel_active", False)
                    and not getattr(rt, "travel_pending", False)
                    and not rt.auth.stop_latched()
                    and pose is not None and getattr(pose, "valid", False)):
                _in_surgical_axis = (_cur_act in ("ENTRY", "VERIFY", "FEED", "WITHDRAW", "DONE")
                                     or bool(st is not None and st.get("s_mm") is not None
                                             and float(st["s_mm"]) > 0.5))
                _alerts = hf_mon.inspect(
                    pose,
                    clearance_mm=getattr(rt, "last_clearance_mm", None),
                    in_bone=_in_surgical_axis,
                    now=now,
                )
                for _al in _alerts:
                    _cplan = None
                    _already_open = bool(
                        gov is not None and any(
                            t.code == str(_al["code"]).upper()
                            for t in gov.open_tickets.values()
                        )
                    )
                    if not _in_surgical_axis:
                        self._hold(now, "高频安全监测安灯停机：%s" % _al["code"])
                        if not _already_open:
                            self._trigger_andon_vision(now, reason=_al["code"])
                            try:
                                _cands = self._prepare_align_candidates(now, force=True)
                                if _cands:
                                    _cplan = {
                                        "n_candidates": len(_cands),
                                        "candidates": [c.to_summary() for c in _cands],
                                    }
                            except Exception:
                                _cplan = None
                        if gov is not None:
                            gov.pull_andon(_al["code"], "high_freq_monitor", _al["detail"],
                                           now, suggested_action="ALIGN",
                                           candidate_plan=_cplan, log=rt.log)
                    else:
                        self._hold(now, "穿刺轴线期高频安全异常：%s" % _al["code"])
                        if not _already_open:
                            self._trigger_andon_vision(now, reason=_al["code"])
                        if gov is not None:
                            gov.pull_andon(_al["code"], "high_freq_monitor", _al["detail"],
                                           now, suggested_action="HOLD", log=rt.log)
        else:
            self._consec_est_fail = int(getattr(self, "_consec_est_fail", 0)) + 1
            if (getattr(self, "recovery_enabled", True) and r_eng is not None
                    and self._consec_est_fail >= 2
                    and not getattr(self, "_recovery_occ_fired", False)
                    and not rt.auth.stop_latched()):
                self._recovery_occ_fired = True
                _rp = r_eng.diagnose({
                    "consec_est_fail": self._consec_est_fail,
                    "s_mm": (st.get("s_mm") if st is not None else None),
                    "stop_latched": False,
                })
                if hasattr(rt, "log"):
                    rt.log.write("H4_RECOVERY_PLAN", source="recovery", **_rp)
                if gov is not None:
                    gov.pull_andon("OCCLUSION", "recovery",
                                   str(_rp.get("reason") or "连续光学追踪失效"),
                                   now, suggested_action="REOBSERVE", log=rt.log)
                self._trigger_andon_vision(now, reason="OCCLUSION")

    def _local_claim_truth(self, now, frozen_snap=None):
        """供代码侧复算闸门（SafetyShield.verify_claims）比对用的本地实测事实字典。

        优先使用决策时的冻结快照 `frozen_snap`（即模型实际看到的输入），避免在途运动导致
        20 mm 级假阳性拦截；同时在沿轴隧道动作阶段屏蔽无意义的接近点 `dist_mm`。
        """
        rt = self.rt
        truth = {}
        in_tunnel_phase = (
            str((self.flow.node() or {}).get("action") or "").upper()
            in ("ENTRY", "VERIFY", "FEED", "WITHDRAW")
        )
        if isinstance(frozen_snap, dict):
            tun = frozen_snap.get("tunnel")
            if isinstance(tun, dict):
                if tun.get("r_mm") is not None:
                    truth["r_mm"] = float(tun["r_mm"])
                if tun.get("s_mm") is not None:
                    truth["s_mm"] = float(tun["s_mm"])
                if tun.get("ang_deg") is not None:
                    truth["ang_deg"] = float(tun["ang_deg"])
            if frozen_snap.get("dist_mm") is not None and not in_tunnel_phase:
                truth["dist_mm"] = float(frozen_snap["dist_mm"])
            if frozen_snap.get("ang_deg") is not None and "ang_deg" not in truth:
                truth["ang_deg"] = float(frozen_snap["ang_deg"])
            if frozen_snap.get("pose_age_s") is not None:
                truth["pose_age_s"] = float(frozen_snap["pose_age_s"])
            if truth:
                return truth
        try:
            st = rt.track_state() if hasattr(rt, "track_state") else None
        except Exception:
            st = None
        if st is not None:
            if st.get("r_mm") is not None:
                truth["r_mm"] = float(st["r_mm"])
            if st.get("s_mm") is not None:
                truth["s_mm"] = float(st["s_mm"])
            if st.get("ang_deg") is not None:
                truth["ang_deg"] = float(st["ang_deg"])
        pose = getattr(rt, "pose", None)
        if pose is not None:
            try:
                import h3_auth as _A
                truth["pose_age_s"] = float(_A.pose_age(pose, now))
            except Exception:
                if getattr(pose, "age_s", None) is not None:
                    truth["pose_age_s"] = float(pose.age_s)
            if (not in_tunnel_phase and getattr(pose, "R", None) is not None
                    and hasattr(rt, "target_now") and hasattr(rt, "tip_error")):
                try:
                    p, d = rt.target_now(pose)
                    dist, ang = rt.tip_error(p, d)
                    truth["dist_mm"] = float(dist)
                    truth.setdefault("ang_deg", float(ang))
                except Exception:
                    pass
        return truth

    def _cockpit_cam_images(self, now=None, picks=None):
        """取最新一批同步相机图像 dict {cam: ndarray}，依次查 picks / buffer / _last_frames / ring。"""
        if picks:
            for pk in reversed(picks):
                cams = (pk or {}).get("cams") or {}
                if any(v is not None for v in cams.values()):
                    return {k: v for k, v in cams.items() if v is not None}
        buf = getattr(self, "buffer", None)
        if buf is not None:
            try:
                pks = buf.pick(float(now or 0.0), window=60.0)
                for pk in reversed(pks or []):
                    cams = (pk or {}).get("cams") or {}
                    if any(v is not None for v in cams.values()):
                        return {k: v for k, v in cams.items() if v is not None}
            except Exception:
                pass
        last_f = getattr(self.rt, "_last_frames", None)
        if last_f:
            out = {}
            for item in last_f:
                if isinstance(item, (list, tuple)) and len(item) >= 2 and item[1] is not None:
                    out[str(item[0])] = item[1]
            if out:
                return out
        ring = getattr(self.rt, "ring", None)
        if ring is not None:
            try:
                pks = ring.recent(1)
                if pks:
                    cams = (pks[-1] or {}).get("cams") or {}
                    return {k: v for k, v in cams.items() if v is not None}
            except Exception:
                pass
        return {}

    def _cockpit_state(self, now):
        """汇总驾驶舱 HUD 渲染所需的确定性状态字典。"""
        rt = self.rt
        flow = getattr(self, "flow", None)
        node = (flow.node() or {}) if flow is not None else {}
        st = None
        try:
            st = rt.track_state() if hasattr(rt, "track_state") else None
        except Exception:
            st = None
        truth = self._local_claim_truth(now)
        g = getattr(rt.auth, "grant", None)
        g_left = max(0.0, float(getattr(g, "expires_wall", now)) - float(now)) if g is not None else 0.0
        sh_st = self.shield.stats() if getattr(self, "shield", None) else {}
        cg_st = self.cognitive.stats() if getattr(self, "cognitive", None) else {}
        rc_st = self.recovery.stats() if getattr(self, "recovery", None) else {}
        bs = getattr(rt, "batches", None) or []
        last_b = bs[-1] if bs else {}
        return {
            "t_s": float(now or 0.0),
            "phase": str(node.get("action") or getattr(rt.auth, "phase", "INIT")),
            "zone": str(node.get("zone") or "extra_bone"),
            "allowed_actions": list(flow.allowed_actions()) if flow is not None else [],
            "stop_latched": bool(rt.auth.stop_latched()),
            "dist_mm": truth.get("dist_mm", 0.0),
            "r_mm": (st.get("r_mm") if st else truth.get("r_mm", 0.0)),
            "s_mm": (st.get("s_mm") if st else truth.get("s_mm", -150.0)),
            "plan_mm": (st.get("plan_mm") if st else 77.6),
            "ang_deg": truth.get("ang_deg", 0.0),
            "lateral_tol_mm": float(rt.cfg.limits.lateral_tol_mm),
            "pose_age_s": truth.get("pose_age_s", 0.0),
            "max_pose_age_s": float(getattr(rt.auth, "max_pose_age_s", rt.cfg.limits.max_pose_age_s)),
            "reg_version": int(getattr(rt.auth, "reg_version", 0)),
            "n_markers": int(last_b.get("n_markers") or 0),
            "batch_id": last_b.get("batch_id"),
            "consec_ok": int(getattr(rt, "consec_ok", 0)),
            "grant_left_s": g_left,
            "entry_proof_ok": bool(getattr(rt, "entry_proof", None) is not None),
            "shield_checked": sh_st.get("action_checked", 0),
            "shield_blocked": sh_st.get("action_blocked", 0) + sh_st.get("seg_blocked", 0),
            "shield_clamped": sh_st.get("seg_clamped", 0),
            "claims_intercepted": sh_st.get("claims_intercepted", 0),
            "thinking_policy": cg_st.get("policy", self.thinking_policy),
            "thinking_now": ((cg_st.get("last") or {}).get("thinking") or "disabled"),
            "fast_calls": cg_st.get("fast_calls", 0),
            "slow_calls": cg_st.get("slow_calls", 0),
            "recovery_active": ((self.recovery.active_plan or {}).get("fault")
                                if getattr(self, "recovery", None) else "IDLE") or "IDLE",
            "recovery_triggers": rc_st.get("total_triggers", 0),
            "recovery_escalations": rc_st.get("escalations", 0),
            "last_note": (self.shield.last_verdict.reason
                          if (getattr(self, "shield", None) and self.shield.last_verdict)
                          else "NOMINAL"),
        }

    def render_cockpit(self, now, picks=None, ar_overlays=None):
        """渲染一张 1280×960 H4 手术视觉驾驶舱图，返回 (rgb_ndarray, layout_dict)。"""
        cams = tuple(getattr(self.rt.cfg.gate, "cams", ("fixed_a", "fixed_b", "fixed_c")))
        imgs = self._cockpit_cam_images(now=now, picks=picks)
        st = self._cockpit_state(now)
        eb_last = self.error_budget.last if getattr(self, "error_budget", None) else None
        if ar_overlays is None and self.cockpit_ar_overlay:
            ar_overlays = CKP.build_ar_overlays_from_runtime(self.rt, cams=cams)
        rgb, layout = CKP.compose_cockpit(
            imgs, state=st, ar_overlays=ar_overlays, budget_rec=eb_last,
            ar_overlay=self.cockpit_ar_overlay, cams=cams,
        )
        self.cockpit_renders += 1
        return rgb, layout

    # ───────────── 快照 ───────────── #
    def limits(self):
        """给模型看的门限。总控与专员必须看到同一份，否则同一个概念会被各自猜。

        2026-11-22 修订（意见书第 4 条）：原先只发 4 个字段，模型看不到
        fit_residual_tol_mm / q_check_tol_mm / spacing_tol_mm，于是拿自己想象的
        "1 mm" 去判残差，把 fit_rms=0.9085、q_err=1.2976（门限 1.5 / 2.0）
        误判成"超过 1 mm"，进而报了 EVIDENCE_INCONSISTENT。
        现在每个指标都带上它的门限与判读方向，模型不再自己发明阈值。
        """
        lim = self.rt.cfg.limits
        nav = getattr(self.rt, "nav", None)

        def g(obj, name, default=None):
            return getattr(obj, name, default) if obj is not None else default

        out = {"follow_tol_mm": lim.follow_tol_mm,
               "follow_tol_deg": lim.follow_tol_deg,
               "hold_s": lim.hold_s,
               "max_pose_age_s": lim.max_pose_age_s,
               # 配置值与生效值分开写：生效值可能按实测观测周期放宽过，
               # 报告里不能拿配置值当成"实际执行的约束"。
               "max_pose_age_s_effective": round(
                   float(getattr(self.rt.auth, "max_pose_age_s",
                                 lim.max_pose_age_s)), 3),
               "obs_period_s": (None if getattr(self, "obs_period_s", None) is None
                                else round(float(self.obs_period_s), 3)),
               "fit_residual_tol_mm": g(lim, "fit_residual_tol_mm"),
               "q_check_tol_mm": g(lim, "q_check_tol_mm"),
               "lateral_tol_mm": g(lim, "lateral_tol_mm"),
               "depth_tol_mm": g(lim, "depth_tol_mm"),
               "withdraw_tol_mm": g(lim, "withdraw_tol_mm"),
               "spacing_tol_mm": g(nav, "spacing_tol_mm"),
               "ref_tol_mm": g(nav, "ref_tol_mm"),
               "rms_tol_px": g(nav, "rms_tol_px")}
        out["metric_owner"] = {
            "fit_rms_mm": "fit_residual_tol_mm",
            "q_err_mm": "q_check_tol_mm",
            "spacing_err_mm": "spacing_tol_mm",
            "ref_err_mm": "ref_tol_mm",
            "rms_px": "rms_tol_px",
            "dist_mm": "follow_tol_mm",
            "ang_deg": "follow_tol_deg"}
        out["rule"] = ("指标超过对应门限才算超限；同一批内各指标独立判定。"
                       "骨静止时多批残差数值相同属于可复现，不是证据不一致。")
        return out

    def snapshot(self, warnings):
        snap = M.build_snapshot(self.rt)
        snap["limits"] = self.limits()
        snap["stop_latched"] = self.rt.auth.stop_latched()
        snap["stop"] = dict(self.rt.auth.stop_lock)
        snap["recheck_request"] = self.last_recheck_req
        snap["warnings"] = warnings
        # 未结单的告警摘要：带 age 与复发次数，模型据此区分"新问题"和"一直在的老问题"。
        snap["warnings_open"] = self.bus.open_warns()
        # 暂停与会诊：模型要能看见"我现在是停着的、停了多久、谁已经回了话"
        snap["paused"] = bool(getattr(self, "paused", False))
        snap["pause_s"] = (round(max(0.0, self.rt.clock.wall() - self.pause_t0), 3)
                           if getattr(self, "paused", False) else 0.0)
        snap["pause_count"] = int(getattr(self, "n_pause", 0))
        snap["consult"] = self.consult
        # 2026-11-23：对齐意见可能是在行走途中产生的（机械臂还在 761 mm 外），
        # 它引用的批次早已不在当前快照里。带着这种过期意见，模型会把它当成
        # "与现场实测冲突" 而报 evidence_conflict 并锁停（api7 实测）。
        # 这里按"证据批次是否还在当前快照"过滤，过期的直接不下发。
        _bids = set(M.collect_batch_ids(snap))
        for _k in ("align", "recheck"):
            _v = self.latest.get(_k)
            if _v is None:
                snap[_k + "_view"] = None
                continue
            _ev = set(_v.get("evidence_ids") or [])
            if _ev and not (_ev & _bids):
                self.rt.log.write("R4_VIEW_DROPPED", source="controller", role=_k,
                                  evidence=sorted(_ev)[:4],
                                  reason="证据批次不在当前快照")
                snap[_k + "_view"] = None
            else:
                snap[_k + "_view"] = _v
        snap["flow"] = self.flow.state() if getattr(self, "flow", None) else None
        if getattr(self, "governance", None) is not None:
            _cur_snap_act = str((self.flow.node() or {}).get("action") or "").upper() if getattr(self, "flow", None) else ""
            if _cur_snap_act in ("ALIGN", "FEED", "NEXT_TUNNEL", "DONE"):
                try:
                    self._build_gate_dossier_for(_cur_snap_act, self.rt.clock.wall())
                except Exception:
                    pass
            else:
                self.governance.pending_gate = None
            snap["governance"] = self.governance.snapshot_view()
        if getattr(self, "active_avoid_plan", None) is not None:
            snap["obstacle_plan"] = self.active_avoid_plan.to_summary()
        if getattr(self, "candidate_avoid_plans", None):
            snap["obstacle_candidates"] = [c.to_summary() for c in self.candidate_avoid_plans]
            snap["obstacle_plan_authorized"] = bool(
                getattr(self, "active_avoid_plan", None) and self.active_avoid_plan.authorized
            )
        if getattr(self, "latest_vision", None) is not None:
            snap["vision_latest"] = dict(self.latest_vision)
        if getattr(self.rt, "travel_halted_by_andon", False):
            snap["travel_halted_by_andon"] = True
        _case = getattr(self.rt, "case", None)
        if _case is not None and hasattr(_case, "n_tunnels"):
            _ct = _case.active_tunnel()
            snap["dual_bone"] = {
                "active_tunnel": (_ct.get("id") if _ct else "default"),
                "active_bone": _case.active_bone(),
                "tunnel_idx": int(getattr(_case, "cur_tunnel_idx", 0)),
                "n_tunnels": int(_case.n_tunnels()),
                "completed_tunnels": [
                    c.get("id") for c in (getattr(self.rt, "completed_tunnels", None) or [])
                ],
                "knee_flex_est_deg": getattr(getattr(self.rt, "pose", None),
                                             "knee_flex_est_deg", None),
            }
        return self._snapshot_geometry(snap)

    def _snapshot_geometry(self, snap):
        """把"几何"这一块按阶段换成语义正确的那一套。

        对齐阶段：`dist_mm` / `ang_deg` / `aligned` 有意义——针尖还没到目标点。
        隧道阶段：它们**没有意义**。工具离"接近点"几十毫米是正常的，它已经在骨内，
        正沿计划轴往里走。把对齐语义的字段留在快照里，模型会看到
        "在 FEED 节点却离目标 82 mm"这种"正确但无用"的矛盾，然后合理地暂停
        （实测 api2：PAUSE 的理由就是这句"证据互相矛盾"）。

        这里换成语义正确的那一组，并把旧字段显式置 null（不是删掉）——
        置 null 表示"这一刻不适用"，删掉会让模型以为字段丢了。
        """
        rt = self.rt
        _pmode = str(getattr(getattr(self, "proc", None), "mode", "") or "")
        _is_tunnel_proc = (
            "FEED" in set(getattr(self, "task_actions", ()) or ())
            or ("tunnel" in _pmode)
        )
        if not _is_tunnel_proc:
            return snap
        try:
            st = rt.track_state()
        except Exception as exc:
            st = None
            snap["geometry_note"] = "隧道阶段：轨道状态读取失败（%s）" % type(exc).__name__
        if st is None:
            snap.setdefault("geometry_note", "隧道阶段：当前没有可用的轨道状态")
            return snap
        _node_obj = {}
        try:
            if getattr(self, "flow", None) is not None:
                _node_obj = self.flow.node() or {}
        except Exception:
            _node_obj = {}
        _node = str(_node_obj.get("id") or "")
        _node_act = str(_node_obj.get("action") or "").upper()
        # 在骨外对齐 / 保持 / 跨隧道切换节点保留 dist_mm / ang_deg / aligned 供对齐专员与总控使用；
        # 进入沿轴隧道动作（ENTRY/VERIFY/FEED/WITHDRAW/DONE）或单元测试无 flow 时显式置 null。
        _keep_align_geom = bool(_node_obj) and (_node_act in ("ALIGN", "HOLD", "NEXT_TUNNEL"))
        if not _keep_align_geom:
            snap["dist_mm"] = None
            snap["ang_deg"] = None
            snap["aligned"] = None
        _withdrawing = (_node == "withdraw" or _node_act == "WITHDRAW"
                        or str(getattr(getattr(rt, "auth", None), "phase", "")
                               or "").upper() == "WITHDRAW")
        _appr_mm = -float(rt.case.approach_m) * 1000.0
        _s_mm = float(st["s_mm"])
        _plan_mm = float(st["plan_mm"])
        _hit = getattr(rt, "reached_snapshot", None) or {}
        _tun = {
            "s_mm": st["s_mm"], "r_mm": st["r_mm"], "plan_mm": st["plan_mm"],
            "approach_mm": round(_appr_mm, 3),
            # 达靶是**历史事实**，不是"此刻状态"：改名并带上发生时刻，
            # 免得与"此刻还差多少"并排读成矛盾。
            "reached_at_depth": bool(getattr(rt, "reached_target", False)),
            "reached_at_wall": _hit.get("wall"),
            "lateral_tol_mm": float(rt.cfg.limits.lateral_tol_mm),
            "depth_tol_mm": float(rt.cfg.limits.depth_tol_mm),
            "withdraw_tol_mm": float(rt.cfg.limits.withdraw_tol_mm),
        }
        if _node_obj.get("zone") is not None:
            _tun["node_zone"] = _node_obj.get("zone")
        if _withdrawing:
            _tun["remaining_mm"] = None
            # 正数 = 还需沿轴退出多少毫米（目标在骨外接近点）
            _tun["to_approach_mm"] = round(_s_mm - _appr_mm, 3)
            if _node_obj.get("stop_at_s_mm") is not None:
                _stop_s = float(_node_obj["stop_at_s_mm"])
                _tun["node_stop_s_mm"] = round(_stop_s, 3)
                _tun["to_node_stop_mm"] = round(_s_mm - _stop_s, 3)
            snap["geometry_note"] = (
                "撤回阶段：目标在骨外接近点（tunnel.approach_mm）；若当前节点声明了 "
                "node_stop_s_mm（如 0.0 骨面出口），则先退至该边界交总控复核再退至接近点。"
                "看 tunnel.to_approach_mm（正数=还需沿轴退出多少，≤ withdraw_tol_mm 即到位）、"
                "tunnel.r_mm（横向偏差）；remaining_mm 在撤回期不适用，已置 null。"
                "reached_at_depth 表示**曾经**到过计划深度，不代表此刻位置。")
        else:
            _tun["remaining_mm"] = round(_plan_mm - _s_mm, 3)
            _tun["to_approach_mm"] = None
            snap["geometry_note"] = (
                "隧道阶段：dist_mm/aligned 不适用；看 tunnel.s_mm（沿轴实测深度）、"
                "tunnel.r_mm（横向偏差）、tunnel.remaining_mm（还差多少到计划深度）。"
                "reached_at_depth 只在进给期用来判断是否已到过计划深度。")
        snap["tunnel"] = _tun
        return snap

    # ───────────── 每 tick ───────────── #
    def tick(self, now):
        rt = self.rt
        # 实测 tick 周期（EWMA）。规则专员的截止时间必须按它算：
        # 一圈里要渲三路图，实测 0.8–3 s，固定的 3 s 截止会把"两跳才回"的规则回包
        # 判成 LATE_REPLY（实测 src_smoke6/7）。
        _prev = getattr(self, "_last_tick_wall", None)
        if _prev is not None:
            _dt = max(0.0, float(now) - float(_prev))
            self.tick_period_s = (_dt if getattr(self, "tick_period_s", None) is None
                                  else 0.7 * float(self.tick_period_s) + 0.3 * _dt)
        self._last_tick_wall = float(now)
        # 实测观测周期：直接取最近两批的 capture_wall 之差。
        # 不能用"tick 里看到的 last_capture_wall 之差"——一个 tick 之间可能落了
        # 两批，那样量到的是两个周期的和（实测 src_smoke9 得到 2.83 s，真值 1.75 s）。
        _bs = getattr(rt, "batches", None) or []
        if len(_bs) >= 2:
            _c1 = _bs[-1].get("capture_wall")
            _c0 = _bs[-2].get("capture_wall")
            if _c1 is not None and _c0 is not None and float(_c1) > float(_c0):
                _d = float(_c1) - float(_c0)
                _p = getattr(self, "obs_period_s", None)
                self.obs_period_s = (_d if _p is None
                                     else 0.7 * float(_p) + 0.3 * _d)
        self._adapt_pose_budget(now)
        rt.refresh_band(now)
        self._update_h4_telemetry(now)
        if self.outcome is not None:
            return
        # 0) 注入式停机（用于"段内拍停"验收）
        if (self.stop_at is not None and now >= self.stop_at
                and not rt.auth.stop_latched()):
            self._request_stop(now, "INJECTED(%.2fs)" % self.stop_at, "injector")
        # 1) 锁：置位后**立即**制动。审查第 4 条：原顺序里视觉巡检（可阻塞 30 s）
        #    排在制动之前，锁已为真而制动未跑。
        if rt.auth.stop_latched():
            self._on_locked(now)
            return
        # ★ LOCKED 但没有停机锁 = "授权层不许动，而没有人喊停"。
        #   这类状态的来源都是"本地的某个判据不肯继续"：进给段跑到一半被中止、
        #   暂停期间有段被中止而拒绝恢复……旧实现让它一直走到预算耗尽，
        #   最终写成 `timeout`——把一个明确的"要人看一眼"记成"没跑完"。
        if rt.auth.phase == "LOCKED" and self.outcome is None:
            rt.log.write("R4_LOCKED_REVIEW", source="authority",
                         reason=getattr(rt.auth, "lock_reason", None) or "LOCKED",
                         partial_aborts=len(getattr(rt.auth, "partial_aborts", []) or []))
            self.outcome = "review"
            return
        # 2) 授权看门狗：R5 分支原先绕开了常规 control_tick，这里补上
        self._safety_watchdog(now)
        # 2b) 复观证据是否还"新鲜"：早于本轮稳定起点就作废，让总控重新采
        self._invalidate_stale_recheck(now)
        # 2b-2) 告警工单兜底维护：长期无复发就销账
        self._sync_warnings(now)
        # 2b-3) 暂停不能无限期
        self._pause_watchdog(now)
        # 2c) 流程版本变更：旧授权立即失效（设计书：新流程版本生效时撤销原授权）
        self._flow_version_check(now)
        # 3) 视觉监督：起线程即返回，本 tick 不做网络等待
        self._vision_poll(now)
        # 3b) 兜底必须在预配准门之前：观测一直无效时 prereg 永远不成立，
        #     门内再判就永远轮不到（实测 blocked_both 三相机 21 批全废、零事件）。
        self._deadman_check(now)
        # 3d) 规划：配准就绪后（或等待超时）一次性完成；换了图就本轮先不决策
        if self._maybe_plan(now):
            return
        # 3e) 预定位进行中：不产生任何决策或授权。
        #     行走是运动学推进、会占住主循环，这期间发出去的专员请求必然回得晚
        #     （实测 src_smoke6：align-001 以 LATE_REPLY(5.875s > 5.454s) 被拒）。
        #     人还没就位，"对齐得怎么样"本来也没有意义。
        if getattr(rt, "travel_active", False) or getattr(rt, "travel_pending", False):
            return
        # 3c) 预配准门：待机位首帧配准通过独立核验之前，不产生任何决策或授权
        if not getattr(rt, "prereg_done", True):
            return
        # ★ 视觉回包可能刚刚置锁：这一刻必须制动并结束本轮。
        #   否则同一轮里总控的 DONE 仍会照常应用（审查第 1 条：stop_latched=True
        #   却 phase=DONE、brake 调用 0 次）。
        if rt.auth.stop_latched():
            self._on_locked(now)
            return
        # 3) 专员：各自最多一条在途（可走规则，也可走模型）
        # 先把到期的规则回包投进总线，再收——反过来的话一次往返要跨两个 tick，
        # 规则专员的 2 s 截止会被自己拖过期（实测 REQUEST_EXPIRED ×4）。
        self._run_scripts(now)
        # ★ 高层阶段授权与底层短段伺服解耦：
        #   在 ENTRY / WITHDRAW 已获得高层授权且原授权余命充足、无新告警/暂停时，
        #   本地闭环继续推下一个短段，不必每 10 mm 停下来重新请示大模型。
        if self._maybe_auto_continue(now):
            return
        if getattr(rt.cfg, "sync_roles", False):
            self._round_tick(now)
        else:
            for role in ("align", "recheck"):
                if role == "align" and not self._align_role_needed():
                    continue
                if role == "recheck" and (self.last_recheck_req is None
                                          or self.rt.recheck.get("done")):
                    continue
                self._role_tick(role, now)
        # 4) 总控
        self._main_tick(now)
        # 5) 等待期间继续执行本地对齐
        if rt.auth.grant is not None and rt.auth.grant.phase in ("APPROACH", "ALIGN"):
            self._align_step(now)

    def _plan_from_model(self, rt, ready=None):
        """让模型交一张阶段图；校验不过就保留参考图并留痕。

        设计书要求"没有合格图就静止"。当前允许退回参考图，但必须记下退回了，
        否则规划失败会被当成规划成功。
        """
        reg = getattr(rt, "prereg", None)
        _prid = "mreq-planner-%03d" % max(1, self.planner_tries)
        _trace_begin = getattr(self, "_trace_begin", None)
        _trace_end = getattr(self, "_trace_end", None)
        _max_retries = max(0, int(getattr(rt.cfg, "model_max_retries", 2) or 0))
        p, meta, err = None, {}, None

        for _attempt in range(1 + _max_retries):
            if callable(_trace_begin):
                def _on_planner_body(body, prompt=None, _rid=_prid):
                    _snap_in = prompt
                    if _snap_in is None:
                        try:
                            _snap_in = json.loads(body["messages"][1]["content"])
                        except Exception:
                            _snap_in = {"raw_prompt": body["messages"][1]["content"]}
                    _trace_begin("planner", _rid, _snap_in, as_snapshot=True,
                                 system=PL.SYSTEM, body=body, backend="llm",
                                 model=getattr(rt.cfg, "model", None))
            else:
                _on_planner_body = None
            _plan_think = self._thinking_for("planner", retry_idx=_attempt)
            _plan_to = max(40.0, float(getattr(rt.cfg, "model_timeout_s", 60.0) or 60.0))
            p, meta, err = PL.plan(rt, rt.task or {}, getattr(rt, "case", None), reg,
                                   self.task_actions,
                                   required=self.proc.required_nodes,
                                   flow_version=self.flow_plan.flow_version,
                                   # 必需阶段的 id→动作对应关系一并给过去：
                                   # 只给 id 列表，模型会把 "verify" 当成动作 VERIFY
                                   # （实测 llm1，整份图被拒）。
                                   ref_plan=self.flow_plan,
                                   model=getattr(rt.cfg, "model", None),
                                   timeout_s=_plan_to,
                                   allow_api=bool(getattr(rt.cfg, "allow_api", False)),
                                   trace_body=_on_planner_body,
                                   thinking=_plan_think)
            meta = dict(meta or {})
            _plan_reply = meta.get("reply") or (p.to_dict() if p is not None
                                                else {"error": err or "PLAN_NO_REPLY"})
            _transport = {k: v for k, v in meta.items()
                          if k not in ("reply", "visible_text")}
            if callable(_trace_end):
                _trace_end(_prid, _plan_reply, error=err,
                           raw=meta.get("raw_text"),
                           transport=_transport or None,
                           visible_text=meta.get("visible_text"))
            if p is not None:
                break
            _recov = (self._is_recoverable_model_error(err, meta=meta)
                      or str(err or "").startswith("PLAN_PARSE:"))
            if _attempt < _max_retries and _recov and not rt.auth.stop_latched():
                rt.log.write("R4_PLANNER_RETRY", source="planner",
                             request_id=_prid, attempt=_attempt + 2,
                             max_retries=_max_retries, error=str(err)[:200])
                continue
            break

        self.planner_meta = {k: v for k, v in (meta or {}).items()
                             if k not in ("raw_text", "reply", "visible_text")}
        if p is None:
            self.planner_error = err
            self.planner_source = "reference"
            rt.log.write("R4_PLANNER_FAILED", source="planner",
                         error=str(err)[:200], fallback="reference",
                         allowed=list(self.task_actions), reg_ready=bool(ready))
            return
        self.planner_error = None
        self.flow_plan = p
        self.planner_source = "model"
        rt.log.write("R4_PLANNER_OK", source="planner", plan_source=p.source,
                     entry=p.entry, goal=p.goal, n_nodes=len(p.nodes),
                     flow_version=p.flow_version, allowed=list(self.task_actions),
                     reg_ready=bool(ready))

    def _maybe_plan(self, now):
        """配准就绪后（或等待超时）才规划一次。返回是否刚刚换了图。"""
        if self.planner_done or self.planner_mode != "llm":
            return False
        rt = self.rt
        # ★ 预定位正在进行时不要换图。装载新图会走 `_flow_version_check` 撤销原授权，
        #   正在执行的那段定位运动会被当场打断——器械停在半路，离目标还有几百毫米
        #   （实测 llm3：TRAVEL_ABORTED(GRANT_EXPIRED) at_deg=123.45，其后 remain=769 mm）。
        #   预定位走完再规划，代价只是晚几秒。
        if getattr(rt, "travel_active", False) or getattr(rt, "travel_pending", False):
            return False
        ready = bool(getattr(rt, "prereg_done", False))
        if not ready and (float(now) - float(self.planner_t0)) < self.planner_wait_s:
            return False
        self.planner_done = True
        self.planner_tries += 1
        self.planner_waited_s = round(float(now) - float(self.planner_t0), 2)
        self._plan_from_model(rt, ready=ready)
        self.flow = WF.FlowRunner(self.flow_plan)
        rt.log.write("R4_FLOW_PLAN", source="flow", task=self.task_id,
                     flow_version=self.flow_plan.flow_version,
                     entry=self.flow_plan.entry, goal=self.flow_plan.goal,
                     n_nodes=len(self.flow_plan.nodes),
                     plan_source=self.planner_source,
                     planner_error=self.planner_error,
                     allowed=list(self.task_actions),
                     reg_ready=ready,
                     waited_s=round(float(now) - float(self.planner_t0), 2))
        return True

    # ───────────── 专员（规则 / 模型） ───────────── #
    def _role_uses_model(self):
        """专员何时走模型：只有 llm + active。

        shadow 的语义是"模型只旁听、规则执行"。专员若也用模型，总控看到的输入
        就变了，影子组与规则组不再可比，所以 shadow 下专员保持规则。
        """
        return self.main_mode == "llm" and self.r5_mode == "active"

    def _role_tick(self, role, now):
        if self.role_jobs.get(role) is not None:
            self._collect_role(role, now)
            return
        rid = self.records.get(role)
        if rid is None:
            self._role_request(role, now)
            return
        rep = self.bus.collect(rid, now)
        if rep is None:
            return
        self.records[role] = None
        rec = self.role_records.pop(role, None)
        if rep.get("error"):
            self.rt.log.write("R4_ROLE_ERROR", source=role, error=rep["error"])
            self.latest[role] = None
            self._trace_end(rid, rep, error=rep["error"])
            return
        self._role_finish(role, rid, rep, now, rec, source="rules")

    def _role_request(self, role, now):
        rt = self.rt
        snap = M.build_snapshot(rt)
        snap["limits"] = self.limits()
        snap["recheck_request"] = self.last_recheck_req
        self.step_n += 1
        # 会诊期：专员要知道"是被点名回答哪个问题"，否则它只会按常规状态机回一句
        if self.consult is not None and not self.consult.get("closed"):
            snap["consult"] = {"id": self.consult.get("id"),
                               "question": self.consult.get("question"),
                               "focus": self.consult.get("focus")}
        # 专员也要看到语义正确的那一组几何：隧道阶段还发对齐语义的 dist，
        # align 会一路报 OUT_OF_BAND，总控据此以为"证据互相矛盾"（实测 api2）。
        self._snapshot_geometry(snap)
        use_model = self._role_uses_model()
        _mt = float(getattr(rt.cfg, "model_timeout_s", 20.0))
        # 规则替身要"发→下一跳投递→再下一跳收"，两跳起步；按实测周期给余量。
        _rules = max(3.0, 3.0 * float(getattr(self, "tick_period_s", 1.0) or 1.0))
        deadline = now + (_mt if use_model else _rules)
        rec = {"frozen": snap, "issued": now, "deadline": deadline,
               "reg_version": rt.auth.reg_version,
               "rev_epoch": rt.auth.rev_epoch,
               "batch_ids": sorted(M.collect_batch_ids(snap)),
               "recheck_parent": (self.last_recheck_req or {}).get("request_id"),
               # ★ 复观证据要按**被回答的那次请求**判：新鲜度下限与必需视角都要带上，
               #   否则 `_bind_recheck` 只能拿批次并集，拼出一次假通过（审查 §2.5）。
               "recheck_after_wall": (self.last_recheck_req or {}).get("after_wall"),
               "recheck_cams": list((self.last_recheck_req or {}).get("cams") or []),
               "expired": False}
        system = A4.system_for(role, cams=getattr(rt.cfg.gate, "cams", None),
                               markers=("M1", "M2", "M3", "M4"),
                               extra=(self.proc.roles or {}).get(role + "_extra"))
        if use_model:
            self.role_n[role] += 1
            rid = "mreq-%s-%03d" % (role, self.role_n[role])
            _r_think = self._thinking_for(role, retry_idx=0)
            body = C5.build_body(system, snap, model=getattr(rt.cfg, "model", None),
                                 thinking=_r_think)
            self._trace_begin(role, rid, snap, system=system, body=body,
                              backend="llm", model=getattr(rt.cfg, "model", None))
            import threading
            job = {"event": threading.Event(), "reply": None, "meta": None,
                   "error": None, "exc": None, "visible_text": None,
                   "timeout_s": _mt, "snap": snap, "body": body}
            self.role_jobs[role] = {"rid": rid, "job": job, "record": rec,
                                    "system": system, "body": body,
                                    "snap": snap, "timeout_s": _mt, "retries": 0}
            rt.log.write("R4_ROLE_BACKEND", source=role, backend="llm",
                         request_id=rid, reg_version=rec["reg_version"])
            threading.Thread(target=self._role_worker,
                             args=(role, rid, job, body), daemon=True).start()
            return
        rid = self.bus.submit(role, snap, now, deadline,
                              meta={"evidence": [b["batch_id"]
                                                 for b in snap["batches"][-2:]]})
        self.records[role] = rid
        self.role_records[role] = rec
        self._trace_begin(role, rid, snap, system=system)
        self.script_pending.append({"rid": rid, "role": role, "payload": snap,
                                    "due": now + self.role_delay.get(role, 0.3)})

    def _retry_role_request(self, role, entry, now, err_str):
        """专员遇到可恢复错误时复用原 rid 发起下一次尝试（a02/a03...）。"""
        import threading
        rid = entry["rid"]
        entry["retries"] = int(entry.get("retries") or 0) + 1
        timeout_s = float(entry.get("timeout_s")
                          or (entry.get("job") or {}).get("timeout_s")
                          or getattr(self.rt.cfg, "model_timeout_s", 20.0)
                          or 20.0)
        rec = entry.get("record")
        if isinstance(rec, dict):
            rec["deadline"] = float(now) + timeout_s
        body = entry.get("body") or (entry.get("job") or {}).get("body")
        if isinstance(body, dict):
            _rt_think = self._thinking_for(role, retry_idx=entry["retries"])
            if _rt_think in ("enabled", "disabled"):
                body = dict(body)
                body["thinking"] = {"type": _rt_think}
                entry["body"] = body
        snap = entry.get("snap") or (entry.get("job") or {}).get("snap") or {}
        self._trace_begin(role, rid, snap, system=entry.get("system"),
                          body=body, backend="llm",
                          model=getattr(self.rt.cfg, "model", None))
        new_job = {"event": threading.Event(), "reply": None, "meta": None,
                   "error": None, "exc": None, "visible_text": None,
                   "timeout_s": timeout_s, "snap": snap, "body": body}
        entry["job"] = new_job
        self.role_jobs[role] = entry
        max_retries = max(0, int(getattr(self.rt.cfg, "model_max_retries", 2) or 0))
        self.rt.log.write("R4_ROLE_RETRY", source=role, request_id=rid,
                          attempt=entry["retries"] + 1, max_retries=max_retries,
                          error=err_str)
        threading.Thread(target=self._role_worker,
                         args=(role, rid, new_job, body), daemon=True).start()

    def _role_worker(self, role, rid, job, body):
        allow = bool(getattr(self.rt.cfg, "allow_api", False))
        try:
            reply, meta = C5.send_body(body, allow_api=allow, request_id=rid,
                                       timeout_s=job.get("timeout_s") or 20.0)
            job["reply"] = reply
            job["meta"] = meta
            job["visible_text"] = (reply or {}).get("_raw_text")
        except Exception as exc:
            job["error"] = "%s: %s" % (type(exc).__name__, exc)
            job["exc"] = exc
            job["meta"] = getattr(exc, "meta", None)
            job["visible_text"] = getattr(exc, "visible_text", None)
        finally:
            job["event"].set()

    def _collect_role(self, role, now):
        entry = self.role_jobs.get(role)
        if entry is None:
            return False
        job, rec, rid = entry["job"], entry["record"], entry["rid"]
        max_retries = max(0, int(getattr(self.rt.cfg, "model_max_retries", 2) or 0))
        retries = int(entry.get("retries") or 0)
        _body = entry.get("body") or (job or {}).get("body")
        if not job["event"].is_set():
            if now > float(rec.get("deadline") or now):
                self._trace_end(rid, {"error": "TIMEOUT"}, error="TIMEOUT")
                if (retries < max_retries and not self.rt.auth.stop_latched()
                        and _body is not None):
                    self._retry_role_request(role, entry, now, "TIMEOUT")
                    return False
                self.role_jobs.pop(role, None)
                self.rt.log.write("R4_ROLE_UNAVAILABLE", source=role,
                                  request_id=rid, error="TIMEOUT")
                self.latest[role] = None
                return True
            return False
        if job.get("error"):
            meta_t = job.get("meta") or {}
            self._trace_end(rid, {"error": job["error"]}, error=job["error"],
                            raw=meta_t.get("raw_text"),
                            transport=meta_t or None,
                            visible_text=job.get("visible_text"))
            if (retries < max_retries and not self.rt.auth.stop_latched()
                    and _body is not None
                    and self._is_recoverable_model_error(
                        job["error"], exc=job.get("exc"), meta=meta_t)):
                self._retry_role_request(role, entry, now, job["error"])
                return False
            self.role_jobs.pop(role, None)
            self.rt.log.write("R4_ROLE_UNAVAILABLE", source=role,
                              request_id=rid, error=job["error"])
            self.latest[role] = None
            return True
        self.role_jobs.pop(role, None)
        self._role_finish(role, rid, dict(job.get("reply") or {}), now, rec,
                          source="model", meta=job.get("meta"))
        return True

    def _role_finish(self, role, rid, rep, now, rec, source="rules", meta=None):
        """统一落地：校验 → 复观绑定 → 写 latest → 归档。"""
        rt = self.rt
        rec = rec or {}
        if role == "recheck":
            rep = self._bind_recheck(rep, rec, rec.get("frozen") or {})
        probe = dict(rec)
        probe.update({"reg_version_now": rt.auth.reg_version,
                      "rev_epoch_now": rt.auth.rev_epoch,
                      "expired": now > float(rec.get("deadline") or now)})
        ok, why = M.validate_role_reply(role, rep, probe)
        if not ok:
            rt.log.write("R4_ROLE_RESULT_REJECTED", source=role, request_id=rid,
                         reason=why, status=rep.get("status"),
                         evidence=rep.get("evidence_ids"), applied_from=source)
            self.latest[role] = None
            self._trace_end(rid, rep, error=why,
                            raw=(meta or {}).get("raw_text"), transport=meta,
                            visible_text=rep.get("_raw_text"))
            return
        if role == "recheck":
            rep = self._accept_recheck(rid, rep, now,
                                       expect_parent=rec.get("recheck_parent"))
        self.latest[role] = rep
        self.round_got.add(role)
        self._trace_end(rid, rep, raw=(meta or {}).get("raw_text"), transport=meta,
                        visible_text=rep.get("_raw_text"))
        # 会诊回执：这条意见挂到当前会诊单上，下一轮快照里模型能看到"谁已经回了"
        self._record_consult_reply(role, rep, now)
        rt.log.write("R4_ROLE_RESULT", source=role,
                     status=rep.get("status"), evidence=rep.get("evidence_ids"),
                     reason=str(rep.get("reason") or "")[:100],
                     applied_from=source)

    def _bind_recheck(self, rep, rec, snap):
        """补齐复观回包的绑定字段，并由**本地从原始批次重算**核验结论。

        模型只被要求给 status 与 evidence_ids。父请求号、配准版本、证据采集时刻
        由运行时从**发请求时的记录**与批次表反查：让模型抄 request_id 既不可靠，
        也会把"抄错"和"答错"混成一件事。

        ★ 旧实现取"所有引用批次里最晚的 capture_wall"，并把各批次的相机取并集：
          第 9 秒只有 A、B 的两批，加第 11 秒只有 C 的一批，就能拼出
          "时刻新鲜 + 三个视角齐全"，于是 `_accept_recheck` 写入 done=True
          ——没有任何一批同时满足新鲜、有效、视角齐全（架构审查 §2.5）。
          现在逐批判定，只有**单批**能满足全部条件才算数。
        """
        out = dict(rep or {})
        if out.get("parent_request_id") is None:
            out["parent_request_id"] = rec.get("recheck_parent")
        if out.get("reg_version") is None:
            out["reg_version"] = rec.get("reg_version")
        ids = [str(x) for x in (out.get("evidence_ids") or [])]
        batches = {b.get("batch_id"): b for b in (snap.get("batches") or [])}
        want_cams = set(rec.get("recheck_cams") or [])
        after = rec.get("recheck_after_wall")
        if after is None:                       # 兼容旧记录结构
            after = (self.last_recheck_req or {}).get("after_wall")
        reg_now = getattr(self.rt.auth, "reg_version", None)
        audit, usable = [], []
        for bid in ids:
            b = batches.get(bid)
            if b is None:
                audit.append({"batch_id": bid, "ok": False, "why": "NOT_FOUND"})
                continue
            problems = []
            if not b.get("valid"):
                problems.append("INVALID(%s)" % (b.get("reason") or "-"))
            cap = b.get("capture_wall")
            if cap is None or after is None or float(cap) <= float(after):
                problems.append("STALE(%s<=%s)" % (cap, after))
            if b.get("reg_version") != reg_now:
                problems.append("REG(%s!=%s)" % (b.get("reg_version"), reg_now))
            b_cams = set(b.get("cams_seen") or [])
            _min_c = min(2, len(want_cams)) if want_cams else 0
            if want_cams and len(want_cams & b_cams) < _min_c:
                problems.append("CAMS(%s)" % sorted(b_cams))
            if b.get("q_independent") is False:
                problems.append("NO_Q_CHECK")
            row = {"batch_id": bid, "ok": not problems,
                   "capture_wall": cap, "reg_version": b.get("reg_version"),
                   "cams_seen": sorted(b_cams), "n_markers": b.get("n_markers"),
                   "q_err_mm": b.get("q_err_mm"),
                   "why": ",".join(problems) if problems else ""}
            audit.append(row)
            if row["ok"]:
                usable.append(row)
        # ★ 只用单批的字段，绝不并集。没有可用批次就明确写成 None，
        #   交给 `_accept_recheck` 拒绝——而不是留一个看起来新鲜的合成数。
        best = (sorted(usable, key=lambda r: -float(r["capture_wall"] or 0))[0]
                if usable else None)
        out["evidence_batches"] = audit
        out["cams_seen"] = list(best["cams_seen"]) if best else []
        out["evidence_capture_wall"] = best["capture_wall"] if best else None
        out["evidence_batch_id"] = best["batch_id"] if best else None
        out["evidence_single_batch_ok"] = bool(best)
        return out

    # ───────────── 总控（三路分流） ───────────── #
    def _roles_pending(self, now):
        """还没说完话的专员（含视觉监督与总控自己）。"""
        out = []
        for role in ("align", "recheck"):
            if self.role_jobs.get(role) is not None or self.records.get(role) is not None:
                out.append(role)
        if getattr(self, "vision_inflight", None) is not None:
            out.append("vision")
        if getattr(self, "model_rid", None) is not None:
            out.append("orchestrator")
        return out

    def _align_role_needed(self):
        """骨外对齐专员只在对齐/保持阶段、首轮尚无意见、或会诊点名时才出动。

        隧道阶段（ENTRY/VERIFY/FEED/WITHDRAW/DONE）里 dist_mm/ang_deg 均为 null，
        继续每轮调用 align 专员既无几何信息又白烧 50+ 次 API 调用与墙钟时间。
        """
        if self.consult is not None and not self.consult.get("closed"):
            if "align" in (self.consult.get("roles") or ()):
                return True
        if self.latest.get("align") is None:
            return True
        act = str((self.flow.node() or {}).get("action") or "").upper()
        return act in ("ALIGN", "HOLD")

    def _reset_grant_continue(self):
        self._grant_segs_run = 0
        self._grant_continue_id = None
        self._grant_continue_phase = None

    def _node_policy(self, action):
        """读取当前阶段节点声明的风险分区与执行策略，并用本地硬安全包络二次夹紧。"""
        rt = self.rt
        lim = getattr(getattr(rt, "cfg", None), "limits", None)
        intra_max = float(getattr(lim, "feed_seg_mm", 10.0) or 10.0)
        extra_max = float(getattr(lim, "extra_bone_seg_max_mm", 25.0) or 25.0)
        flow = getattr(self, "flow", None)
        node = (flow.node() or {}) if flow is not None else {}
        act = str(action or "").upper()
        if str(node.get("action") or "").upper() != act:
            return {"zone": None, "seg_mm": None, "stop_at_s_mm": None,
                    "auto_continue": None, "max_segs": None}
        zone = node.get("zone")
        zone = str(zone).strip().lower() if zone is not None else None
        if act == "FEED":
            zone = "intra_bone"      # 纵深防御：运行期绝不允许 FEED 降级为骨外
        seg_mm = node.get("seg_mm")
        if seg_mm is not None:
            try:
                seg_mm = float(seg_mm)
                cap = intra_max if (zone == "intra_bone" or act == "FEED") else extra_max
                seg_mm = max(0.5, min(seg_mm, cap))
            except Exception:
                seg_mm = None
        stop_s = node.get("stop_at_s_mm")
        if stop_s is not None:
            try:
                stop_s = float(stop_s)
            except Exception:
                stop_s = None
        ac = node.get("auto_continue")
        if not isinstance(ac, bool):
            ac = None
        if act in ("FEED", "VERIFY", "DONE", "REVIEW"):
            ac = False
        ms = node.get("max_segs")
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < 1:
            ms = None
        elif ms > 20:
            ms = 20
        return {"zone": zone, "seg_mm": seg_mm, "stop_at_s_mm": stop_s,
                "auto_continue": ac, "max_segs": ms}

    def _phase_auto_continue_cfg(self, action):
        """判断某动作在当前节点是否允许授权内续行，并返回 (allowed, max_segs)。"""
        act = str(action or "").upper()
        if act in ("VERIFY", "DONE", "REVIEW"):
            return False, 0
        pol = self._node_policy(act)
        cfg_phases = tuple(str(p).upper() for p in
                           (getattr(self.rt.cfg, "auto_continue_phases",
                                    ("ENTRY", "WITHDRAW")) or ()))
        cfg_max = int(getattr(self.rt.cfg, "auto_continue_max_segs", 8) or 0)
        if act == "FEED":
            # FEED 只有在运行配置显式放开且节点未禁止时才续行，默认一律逐段模型确认
            allowed = (act in cfg_phases) and (pol["auto_continue"] is not False)
        elif pol["auto_continue"] is not None:
            allowed = bool(pol["auto_continue"])
        else:
            allowed = (act in cfg_phases)
        max_segs = int(pol["max_segs"]) if pol["max_segs"] is not None else cfg_max
        base_ok = (bool(allowed) and max_segs > 1)
        if getattr(self, "enable_dynamic_delegation", True) and getattr(self, "governance", None) is not None:
            return self.governance.scaled_auto_continue(base_ok, max_segs)
        return base_ok, max_segs

    def _maybe_auto_continue(self, now):
        """在高层已批的同一份有效授权内，本地闭环连续推进短段（如 ENTRY / WITHDRAW）。

        安全约束不降级：
        - 绝不自行签发新授权：只复用总控刚批的那一份 `grant_id` 且余命必须 ≥ 1.2×segment_max_s；
        - 遇到暂停、停机锁、未读告警、阻塞告警、位姿无效/过期、在途模型请求即刻交回总控；
        - 每段仍走原 `_entry_step`/`_withdraw_step`/`_feed_step`（受 seg_mm、逐子步安全复核约束）；
        - 达到单批上限或当前节点子目标边界（如骨面 `stop_at_s_mm=0.0`）即交回总控复盘。
        """
        rt = self.rt
        if (getattr(self, "paused", False) or rt.auth.stop_latched()
                or self.outcome is not None):
            self._reset_grant_continue()
            return False
        if (getattr(self, "model_rid", None) is not None
                or self.records.get("orchestrator") is not None):
            return False
        g = rt.auth.grant
        if g is None:
            self._reset_grant_continue()
            return False
        gp = str(getattr(g, "phase", "") or "").upper()
        gid = getattr(g, "grant_id", None)
        if (gp != getattr(self, "_grant_continue_phase", None)
                or gid != getattr(self, "_grant_continue_id", None)):
            return False
        node_act = str((self.flow.node() or {}).get("action") or "").upper()
        if node_act != gp:
            self._reset_grant_continue()
            return False
        _allowed, max_segs = self._phase_auto_continue_cfg(node_act)
        if not _allowed:
            self._reset_grant_continue()
            return False
        if int(getattr(self, "_grant_segs_run", 0)) >= max_segs:
            self._reset_grant_continue()
            return False
        pre_ok, _ = self._prereq_ok(node_act)
        if not pre_ok:
            self._reset_grant_continue()
            return False
        # 阻塞告警（在工单池或未读收件箱）：永久注销本次续行，立刻交回总控复核。
        _inbox = list(getattr(self.bus, "inbox", None) or ())
        if (any(w.get("severity") == "blocking" for w in self.bus.open_warns())
                or any(w.get("severity") == "blocking" for w in _inbox)):
            self._reset_grant_continue()
            return False
        # H4.7 SPC 漂移 / 未结魔鬼代言人质询 / 物理安灯：立刻交回主导 LLM 掌控
        _gov_ac = getattr(self, "governance", None)
        if _gov_ac is not None and (
                _gov_ac.has_blocking_andon()
                or bool((_gov_ac.spc_last or {}).get("drift_detected", False))
                or (_gov_ac.active_challenge and not _gov_ac.active_challenge.get("resolved"))):
            self._reset_grant_continue()
            return False
        # 首次出现的视觉 advisory 告警：仅暂停本轮续行（不清登记），让总控看一眼后
        # 可在同一份有效授权内继续；总控自己记的 executor advisory 或已复发(recurrence)
        # 的 advisory 不打断本地续行（解决 api10 自己打断自己导致撤回退化为 12 轮的问题）。
        if any(w.get("source") == "vision" and not w.get("recurrence") for w in _inbox):
            return False
        # 余命不足以跑完下一段 ⇒ 不在本地续签，交回总控重新授权
        left = float(getattr(g, "expires_wall", now)) - float(now)
        need = max(1.0, float(getattr(rt.cfg, "segment_max_s", 6.0) or 6.0)) * 1.2
        if left < need:
            self._reset_grant_continue()
            return False
        pose = rt.pose
        if pose is None or pose.R is None or not getattr(pose, "valid", True):
            self._reset_grant_continue()
            return False
        if (pose.age_s is not None
                and pose.age_s > float(getattr(rt.auth, "max_pose_age_s",
                                               rt.cfg.limits.max_pose_age_s))):
            self._reset_grant_continue()
            return False
        if self.actions.success(node_act, now) is True:
            self._flow_autoadvance(now)
            self._reset_grant_continue()
            return False
        prev_reject = getattr(rt, "last_seg_reject", None)
        found, _ = self.actions.run(node_act, now, {"action": node_act, "source": "local_continue"})
        if not found:
            self._reset_grant_continue()
            return False
        self._grant_segs_run = int(getattr(self, "_grant_segs_run", 0)) + 1
        if getattr(self, "governance", None) is not None:
            self.governance.note_delegated_step(node_act)
        rt.log.write("R4_LOCAL_CONTINUE", source="control", phase=gp,
                     grant_id=gid, seg_in_grant=self._grant_segs_run,
                     max_segs=max_segs, left_s=round(left, 3))
        if rt.auth.stop_latched():
            self._reset_grant_continue()
            self._on_locked(now)
            return True
        if rt.auth.grant is None or (getattr(rt, "last_seg_reject", None) != prev_reject
                                     and getattr(rt, "last_seg_reject", None) is not None):
            self._reset_grant_continue()
            return True
        if self.actions.success(node_act, now) is True:
            self._flow_autoadvance(now)
            if rt.auth.grant is not None and str(getattr(rt.auth.grant, "phase", "")).upper() == gp:
                rt.auth.release("PHASE_DONE:%s" % gp, now, source="control")
            self._reset_grant_continue()
        return True

    def _round_wanted(self, now):
        want = []
        if self._align_role_needed():
            want.append("align")
        if self.last_recheck_req is not None and not self.rt.recheck.get("done"):
            want.append("recheck")
        if getattr(self.rt.cfg, "vision_on_demand", False):
            if getattr(self, "vision_wanted", False) or self.vision_inflight is not None:
                want.append("vision")
        else:
            sup = getattr(self, "supervisor", None)
            if sup is not None and sup.due(now):
                want.append("vision")
        return want

    def _round_tick(self, now):
        """一轮 = 一次性把该问的专员全发出去，全部回完才放行决策。

        为什么改成"一块发"：原先每个 tick 只发一个专员，而且回包一到就立刻再发，
        导致 role_jobs 几乎永远非空，同步关卡把总控饿死（实测 60 s 内
        align 被调 12 次、总控只被调 1 次）。改成成批下发后，三个专员并发跑，
        一轮耗时 ≈ 最慢那个，而不是相互串行。
        """
        rt = self.rt
        if getattr(self, "model_rid", None) is not None:
            return                       # 总控在想：别开新一轮，免得白问一遍
        if not self.round_on:
            _want = self._round_wanted(now)
            if not _want:
                return                   # 本阶段无需额外专员，直接放行总控
            self.round_n += 1
            self.round_on = True
            self.round_t0 = float(now)
            self.round_expect = set(_want)
            self.round_got = set()
            rt.log.write("R4_ROUND_OPEN", source="controller", round_id=self.round_n,
                         expect=sorted(self.round_expect))
        for role in ("align", "recheck"):
            if role in self.round_expect:
                self._role_tick(role, now)      # 没有在途就当场发出（同一 tick 全发）
        lim = float(getattr(rt.cfg, "round_timeout_s", 25.0) or 25.0)
        full = self.round_got >= self.round_expect
        if full or (float(now) - self.round_t0) >= lim:
            rt.log.write("R4_ROUND_DONE", source="controller", round_id=self.round_n,
                         got=sorted(self.round_got), expect=sorted(self.round_expect),
                         timed_out=(not full),
                         waited_s=round(float(now) - self.round_t0, 3))
            self.round_on = False

    def _sync_barrier(self, now, where):
        """所有专员回完话之前不推进。

        实测：25.813 s 阶段图从 align 推到 hold，当时对齐专员 mreq-align-003
        还没回包（它 25.797 s 发出、约 28.98 s 才到），本地用 rt.in_band()
        抢跑推进，之后动作集里没有 ALIGN，那 0.15 mm 再也补不回来。
        """
        if not getattr(self.rt.cfg, "sync_roles", False):
            return False
        pend = self._roles_pending(now)
        if not pend:
            self._sync_wait_since = None
            return False
        now_s = float(now)
        if self._sync_wait_since is None or self._sync_wait_role != tuple(pend):
            self._sync_wait_since = now_s
            self._sync_wait_role = tuple(pend)
            self.rt.log.write("R4_SYNC_WAIT", source="controller", where=where,
                              pending=list(pend))
        lim = float(getattr(self.rt.cfg, "sync_roles_max_s", 30.0) or 30.0)
        if now_s - self._sync_wait_since >= lim:
            self.rt.log.write("R4_SYNC_TIMEOUT", source="controller", where=where,
                              pending=list(pend), waited_s=round(now_s - self._sync_wait_since, 3))
            self._sync_wait_since = None
            return False
        return True

    def _main_tick(self, now):
        """审查第 1 条：配置了 llm 也永远走脚本。这里按 main_mode/r5_mode 分流。

        rules           : 规则产出动作，规则被执行
        llm + shadow    : 模型与规则**各出提案**，执行规则的决定，两份都归档
        llm + active    : 只请求模型；模型不可用即保持并记原因，不回落规则
        """
        rt = self.rt
        if getattr(rt, "travel_active", False):
            return          # 还在走向预置位：不决策、不授权，避免和行走抢控制权
        if self.model_rid is not None:
            got = self._collect_model(now)
            if self.r5_mode != "shadow":
                return                              # 模型主导：等它
            # 审查第 6 条：影子组里模型慢不该拖住规则。规则该跑就跑，
            # 模型结果收到后只记提案。
        if self.records.get("orchestrator") is not None:
            rep = self.bus.collect(self.records["orchestrator"], now)
            if rep is not None:
                self.records["orchestrator"] = None
                self._trace_end(self.last_rules_rid or "", rep)
                self._on_orchestrator(rep, now, source="rules")
            return
        if self.latest.get("align") is None:
            # 没有任何专员意见时，执行者根本没有被调用的机会——而"观测全废"
            # 恰恰是最该停机的情形。这里本地兜底判一次，不依赖任何模型。
            self._deadman_check(now)
            return
        if self._waiting_recheck(now):
            return
        # H4.6：若安灯刚触发了即时视觉 LLM 巡检且在途（未超过 15 s），先等视觉落地再发总控快照
        _vi = getattr(self, "vision_inflight", None)
        if (_vi is not None and _vi.get("urgent")
                and (float(now) - float(_vi.get("sent_wall") or now)) < 15.0):
            return
        # 用户要求：所有专员说完话之前不许下一步。
        # 同步模式下由轮次控制：本轮没收齐就不推进、不决策。
        if getattr(rt.cfg, "sync_roles", False):
            if self.round_on:
                return                   # 本轮专员还没回齐
        elif self._sync_barrier(now, "main_tick"):
            return
        self._flow_autoadvance(now)
        self._main_request(now)

    def _flow_autoadvance(self, now):
        """当前节点的成功条件已成立就前进，不等决策。

        设计书里"只有控制器能切换当前节点"——这里就是控制器在切。
        若不自动前进，决策会一直在过时的节点上选动作：实测规则脚本在对齐已入带后
        仍选 DONE，而图还停在 align 节点，于是连续 FLOW_REJECTED。
        """
        rt = self.rt
        if self._sync_barrier(now, "flow_autoadvance"):
            return
        # ★ 暂停期不推进游标。观察条件可能照样成立（比如"已入带""保持够久"），
        #   但暂停的意思是**先别动**；这时候让图自己往前走，等于冻结了动作却没收住流程。
        if getattr(self, "paused", False):
            return
        for _ in range(8):
            n = self.flow.node()
            act = str(n.get("action") or "").upper()
            # ★ 成功判据也来自术式注册表：这里不再认识 ALIGN/HOLD/FEED 这些名字。
            #   动作名不再是"这段代码猜它成没成"的依据，而是去问它自己的判据。
            if act in self.proc.goal_actions:
                break
            # "必须执行一次的命令"（换点、取证）要有本节点的执行记录才允许推进；
            # 纯观察条件（已入带、保持够久）不设这条门槛，否则没人决策就永远停住。
            _spec = self.actions.get(act)
            if (_spec is not None and _spec.spec.exec_required
                    and self.node_exec.get(self.flow.cur) != act):
                break
            _pre_ok, _ = self._prereq_ok(act)
            if not _pre_ok:
                break
            if self.actions.success(act, now) is not True:
                break
            _node, _why = self.flow.advance(act, True, count=False)
            rt.log.write("R4_FLOW_AUTO", source="flow", action=act, node=_node,
                         why=_why, reason="条件已成立")

    def _waiting_recheck(self, now):
        """复观在途时先等它落地再做任务级决策。

        n=1 实测：总控在复观完成前就发下一轮，每轮都看到 recheck.done=False，
        连续 7 次 REOBSERVE、把复观预算耗光。等它落地即可打破空转；
        超过 15 s 仍未落地就不再等，避免卡死。
        """
        rt = self.rt
        if rt.recheck.get("done") or not rt.recheck.get("pending"):
            return False
        # 判"复观是否在途"要看状态标志，不要看 role_jobs：
        # 规则模式的复观走消息总线，不进 role_jobs，原先的等待逻辑对它是失效的，
        # 于是总控在复观完成前就发下一轮，每轮快照都看到 done=False（实测循环 3 次）。
        after = (self.last_recheck_req or {}).get("after_wall")
        if after is None:
            return False
        return (float(now) - float(after)) < 15.0

    def _main_request(self, now):
        rt = self.rt
        # H4.6 先规划后审批：在进入 ALIGN 请求总控前预先算好多套候选避障路径写入快照
        _cur_act_pre = str((self.flow.node() or {}).get("action") or "").upper() if getattr(self, "flow", None) else ""
        if (_cur_act_pre == "ALIGN"
                and bool(getattr(rt.cfg, "require_plan_authorization", True))
                and not (getattr(self, "active_avoid_plan", None)
                         and self.active_avoid_plan.authorized)):
            self._prepare_align_candidates(now, force=False)
        warns = self.bus.take_warnings(now)
        self.warnings.extend(warns)
        self.warn_read += len(warns)
        snap = self.snapshot(self.warnings)          # 冻结：告警与专员意见都在里面
        # 决策者必须看得到**阶段图当前位置**：规则替身要靠它跟随图，
        # 模型也要靠它知道"这个节点要求我做哪个动作"。缺了它，两边都只能猜。
        snap["flow"] = self.flow.state()
        self.step_n += 1
        # 规则替身 ~1 s 内回；真实模型带推理要几秒，给独立的截止时间
        _mt = float(getattr(rt.cfg, "model_timeout_s", 20.0))
        _rules = max(3.0, 3.0 * float(getattr(self, "tick_period_s", 1.0) or 1.0))
        deadline = now + (_mt if self.main_mode == "llm" else _rules)
        # 提示词说的是"快照中出现过的 batch_id"，校验就该按这个口径：
        # 只认 batches[-4:] 会把 last_valid / last_failure / recheck.batch_ids
        # 里的合法批次判成 UNKNOWN_EVIDENCE（n=1 实测 5 次全因此被拒）。
        batch_ids = sorted(M.collect_batch_ids(snap))
        record = {"frozen": snap, "issued": now, "deadline": deadline,
                  "reg_version": rt.auth.reg_version,
                  "rev_epoch": rt.auth.rev_epoch,
                  "batch_ids": batch_ids,
                  "warn_ids": [w.get("warn_id") for w in warns],
                  "recheck_parent": (self.last_recheck_req or {}).get("request_id"),
                  "expired": False}
        self.active_record = record
        meta = {"evidence": batch_ids[-2:], "warnings": len(self.warnings),
                "warn_ids": record["warn_ids"],
                "reg_version": record["reg_version"]}
        use_model = (self.main_mode == "llm")
        use_rules = (not use_model) or (self.r5_mode == "shadow")
        if use_model:
            self.model_n += 1
            mrid = "mreq-orchestrator-%03d" % self.model_n
            _cur_act = str((self.flow.node() or {}).get("action") or "").upper()
            _hint = ("FEED_FIRST" if (_cur_act == "FEED" and not getattr(rt, "reached_target", False))
                     else _cur_act)
            _m_think = self._thinking_for("orchestrator", retry_idx=0,
                                          critical_action_hint=_hint)
            _use_gui = False
            _ckp_layout = None
            _use_tools = self._should_use_parallel_tools(_cur_act)
            _gui_trace_payload = None
            if getattr(self, "cockpit_mode", "off") == "gui_click":
                _imgs = self._cockpit_cam_images(now=now)
                if _imgs:
                    _cams = tuple(getattr(rt.cfg.gate, "cams", ("fixed_a", "fixed_b", "fixed_c")))
                    _ar_ov = (CKP.build_ar_overlays_from_runtime(rt, cams=_cams)
                              if self.cockpit_ar_overlay else None)
                    body, _assets, _ckp_layout = CKP.build_cockpit_messages(
                        _imgs, state=self._cockpit_state(now),
                        ar_overlays=_ar_ov,
                        budget_rec=(self.error_budget.last if getattr(self, "error_budget", None) else None),
                        mode="gui_click", ar_overlay=self.cockpit_ar_overlay,
                        cams=_cams, model=getattr(rt.cfg, "model", None),
                        thinking=_m_think, batch_ids=batch_ids,
                        extra_context={
                            "node": self.flow.cur,
                            "recheck": snap.get("recheck"),
                            "paused": bool(snap.get("paused", False)),
                            "warnings_open_n": len(snap.get("warnings_open") or []),
                            "entry_proof_ok": bool(getattr(rt, "entry_proof", None) is not None),
                        },
                    )
                    system = body["messages"][0]["content"]
                    self.cockpit_renders += 1
                    self.cockpit_layouts[mrid] = _ckp_layout
                    _use_gui = True
                    _use_tools = False
                    # GUI 点击模式需上传 1280×960 base64 图，按视觉链路给足超时（>=45 s）
                    _gui_to = max(_mt, float(getattr(rt.cfg, "vision_timeout_s", 0.0) or 0.0), 45.0)
                    _mt = _gui_to
                    deadline = now + _mt
                    record["deadline"] = deadline
                    _refs = []
                    for _a in _assets:
                        _ref = {"batch_id": _a["batch_id"], "cam": _a["cam"], "tag": _a["tag"],
                                "sha256": _a["sha256"], "bytes": _a["bytes"],
                                "capture_wall": _a["capture_wall"], "shape": _a["shape"],
                                "dup_of": _a.get("dup_of")}
                        if self.trace is not None:
                            try:
                                _got = self.trace.put_asset(
                                    _a["png"], mime="image/png",
                                    meta={"tag": _a["tag"], "cam": _a["cam"]})
                                _ref["asset"] = _got["path"]
                            except Exception:
                                pass
                        _refs.append(_ref)
                    _utxt = ""
                    try:
                        _utxt = body["messages"][1]["content"][0]["text"]
                    except Exception:
                        _utxt = ""
                    _gui_trace_payload = {
                        "schema": "h4.cockpit-gui/1",
                        "role": "orchestrator",
                        "system_prompt": system,
                        "user_text": _utxt,
                        "n_images": len(_refs),
                        "images": _refs,
                        "snapshot": snap,
                    }
            if not _use_gui:
                system = A4.system_for("orchestrator",
                                       actions=self.flow.allowed_actions(),
                                       cams=getattr(rt.cfg.gate, "cams", None),
                                       markers=("M1", "M2", "M3", "M4"),
                                       extra=(self.proc.roles or {}).get(
                                           "orchestrator_extra"))
                _tools = (self.toolbox.schemas() if (_use_tools and getattr(self, "toolbox", None))
                          else None)
                body = C5.build_body(system, snap,
                                     model=getattr(rt.cfg, "model", None),
                                     thinking=_m_think,
                                     tools=_tools,
                                     tool_choice=("auto" if _tools else None))
                if _tools:
                    # 并行工具回环可能执行 2~3 轮 HTTP 往返，主循环等待截止时间需放宽以免中途误判超时
                    deadline = now + max(_mt * 2.0, _mt + 30.0)
                    record["deadline"] = deadline
            self.model_requests[mrid] = {"role": "orchestrator", "snap": snap,
                                         "record": record, "deadline": deadline,
                                         "system": system, "body": body,
                                         "timeout_s": _mt, "retries": 0,
                                         "cockpit_layout": _ckp_layout,
                                         "use_parallel_tools": _use_tools,
                                         "gui_trace_payload": _gui_trace_payload}
            self.model_rid = mrid
            if _gui_trace_payload is not None:
                self._trace_begin("orchestrator", mrid, _gui_trace_payload,
                                  as_snapshot=False, system=None,
                                  body=body, backend="llm",
                                  model=getattr(rt.cfg, "model", None))
            else:
                self._trace_begin("orchestrator", mrid, snap, system=system,
                                  body=body, backend="llm",
                                  model=getattr(rt.cfg, "model", None))
            import threading
            job = {"event": threading.Event(), "reply": None, "meta": None,
                   "error": None, "exc": None, "visible_text": None,
                   "body": body, "timeout_s": _mt,
                   "cockpit_layout": _ckp_layout,
                   "use_parallel_tools": _use_tools}
            self.model_jobs[mrid] = job
            threading.Thread(target=self._model_worker,
                             args=(mrid, job, body), daemon=True).start()
            rt.log.write("R4_MAIN_BACKEND", source="orchestrator",
                         backend="llm", r5_mode=self.r5_mode, request_id=mrid,
                         reg_version=record["reg_version"],
                         cockpit_gui=_use_gui, parallel_tools=_use_tools,
                         thinking=_m_think)
        if use_rules:
            rid = self.bus.submit("orchestrator", snap, now, deadline, meta=meta)
            self.records["orchestrator"] = rid
            self.last_rules_rid = rid
            self.active_record = record
            if not use_model:
                self._trace_begin("orchestrator", rid, snap,
                                  system=A4.system_for(
                                      "orchestrator",
                                      actions=self.flow.allowed_actions(),
                                      cams=getattr(rt.cfg.gate, "cams", None),
                                      markers=("M1", "M2", "M3", "M4")))
            self.script_pending.append({"rid": rid, "role": "orchestrator",
                                        "payload": snap, "record": record,
                                        "due": now + self.role_delay.get("orchestrator", 0.6)})

    @staticmethod
    def _is_recoverable_model_error(err_str, exc=None, meta=None):
        """区分可恢复瞬时/解析错误与确定性错误（离线/缺 key/鉴权失败绝不重试）。"""
        if isinstance(exc, C5.ClientOffline):
            return False
        s = str(err_str or "")
        for fatal in ("ClientOffline", "NO_API_KEY",
                      "EMPTY_SYSTEM_PROMPT", "EMPTY_SNAPSHOT"):
            if fatal in s:
                return False
        status = (meta or {}).get("http_status")
        if status is None:
            import re as _re
            _m = _re.search(r"HTTP_(\d{3})", s)
            if _m:
                status = int(_m.group(1))
        if status is not None:
            status = int(status)
            if status in (400, 401, 403, 404, 422):
                return False
            if status in (408, 429) or 500 <= status < 600:
                return True
        for tok in ("REPLY_NOT_JSON", "EMPTY_REPLY", "REPLY_NOT_OBJECT",
                    "BAD_ENVELOPE", "MISMATCHED_RESULT", "TIMEOUT", "Timeout",
                    "timed out", "ConnectError", "RemoteProtocolError",
                    "ReadError", "WriteError", "NetworkError", "ProtocolError",
                    "ConnectionResetError", "ConnectionError"):
            if tok in s:
                return True
        return False

    def _retry_model_request(self, mrid, info, job, now, err_str):
        """复用原 request_id 发起下一次尝试（a02/a03...），不改变原有业务快照。"""
        import threading
        info["retries"] = int(info.get("retries") or 0) + 1
        timeout_s = float(info.get("timeout_s")
                          or (job or {}).get("timeout_s")
                          or getattr(self.rt.cfg, "model_timeout_s", 20.0)
                          or 20.0)
        _wait_s = (max(timeout_s * 2.0, timeout_s + 30.0)
                   if info.get("use_parallel_tools") else timeout_s)
        new_deadline = float(now) + _wait_s
        info["deadline"] = new_deadline
        rec = info.get("record")
        if isinstance(rec, dict):
            rec["deadline"] = new_deadline
            self.active_record = rec
        body = info.get("body") or (job or {}).get("body")
        if isinstance(body, dict):
            _mt_think = self._thinking_for("orchestrator", retry_idx=info["retries"])
            if _mt_think in ("enabled", "disabled"):
                body = dict(body)
                body["thinking"] = {"type": _mt_think}
                info["body"] = body
        _gtp = info.get("gui_trace_payload")
        if _gtp is not None:
            self._trace_begin("orchestrator", mrid, _gtp, as_snapshot=False,
                              system=None, body=body, backend="llm",
                              model=getattr(self.rt.cfg, "model", None))
        else:
            self._trace_begin("orchestrator", mrid, info.get("snap") or {},
                              system=info.get("system"), body=body, backend="llm",
                              model=getattr(self.rt.cfg, "model", None))
        new_job = {"event": threading.Event(), "reply": None, "meta": None,
                   "error": None, "exc": None, "visible_text": None,
                   "body": body, "timeout_s": timeout_s,
                   "cockpit_layout": info.get("cockpit_layout"),
                   "use_parallel_tools": bool(info.get("use_parallel_tools"))}
        self.model_jobs[mrid] = new_job
        self.model_requests[mrid] = info
        self.model_rid = mrid
        max_retries = max(0, int(getattr(self.rt.cfg, "model_max_retries", 2) or 0))
        self.rt.log.write("R4_MODEL_RETRY", source="orchestrator",
                          request_id=mrid, attempt=info["retries"] + 1,
                          max_retries=max_retries, error=err_str)
        threading.Thread(target=self._model_worker,
                         args=(mrid, new_job, body), daemon=True).start()

    def _model_worker(self, mrid, job, body):
        """线程里发送。不管是离线门控还是网络错误，都写进 job 由主循环统一处置。"""
        allow = bool(getattr(self.rt.cfg, "allow_api", False))
        try:
            if job.get("use_parallel_tools") and getattr(self, "toolbox", None) is not None:
                reply, meta, tlog = DSA.run_parallel_tool_loop(
                    body, self.toolbox, timeout_s=job.get("timeout_s") or 20.0,
                    allow_api=allow, request_id=mrid,
                )
                meta = dict(meta or {})
                meta["tool_calls_log"] = tlog
            else:
                reply, meta = C5.send_body(body, allow_api=allow, request_id=mrid,
                                           timeout_s=job.get("timeout_s") or 20.0)
            _ckp_layout = job.get("cockpit_layout")
            if _ckp_layout is not None and isinstance(reply, dict) and reply.get("_raw_text"):
                _parsed = CKP.parse_cockpit_reply(reply["_raw_text"], _ckp_layout)
                _parsed["_raw_text"] = reply["_raw_text"]
                _parsed.setdefault("request_id", mrid)
                reply = _parsed
            job["reply"] = reply
            job["meta"] = meta
            job["visible_text"] = (reply or {}).get("_raw_text")
        except Exception as exc:
            job["error"] = "%s: %s" % (type(exc).__name__, exc)
            job["exc"] = exc
            job["meta"] = getattr(exc, "meta", None)
            job["visible_text"] = getattr(exc, "visible_text", None)
        finally:
            job["event"].set()

    def _collect_model(self, now):
        """收模型回包。成功则应用（active）或并列留档（shadow）。"""
        mrid = self.model_rid
        info = self.model_requests.get(mrid) or {}
        rec = info.get("record") or {}
        job = self.model_jobs.get(mrid)
        max_retries = max(0, int(getattr(self.rt.cfg, "model_max_retries", 2) or 0))
        retries = int(info.get("retries") or 0)
        if job is None or not job["event"].is_set():
            if now > float(rec.get("deadline") or now):
                self._trace_end(mrid, {"error": "TIMEOUT"}, error="TIMEOUT")
                if (retries < max_retries and not self.rt.auth.stop_latched()
                        and (info.get("body") or (job or {}).get("body")) is not None):
                    self._retry_model_request(mrid, info, job, now, "TIMEOUT")
                    return False
                self.model_rid = None
                self.model_requests.pop(mrid, None)
                self.model_jobs.pop(mrid, None)
                self.model_failures.append({"request_id": mrid, "error": "TIMEOUT"})
                self.rt.log.write("R4_MODEL_UNAVAILABLE", source="orchestrator",
                                  request_id=mrid, error="TIMEOUT")
                if self.r5_mode != "shadow":
                    self._hold(now, "模型超时")
                    self.outcome = "llm_unavailable"
                return True
            return False
        if job.get("error"):
            rep = {"request_id": mrid, "error": job["error"]}
        else:
            rep = dict(job.get("reply") or {})
            rep.setdefault("request_id", mrid)
        shadow = (self.r5_mode == "shadow")
        meta_t = job.get("meta") or {}
        if rep.get("error"):
            self._trace_end(mrid, rep, error=rep["error"],
                            raw=meta_t.get("raw_text"),
                            transport=meta_t or None,
                            visible_text=job.get("visible_text"))
            if (retries < max_retries and not self.rt.auth.stop_latched()
                    and self._is_recoverable_model_error(
                        rep["error"], exc=job.get("exc"), meta=meta_t)
                    and (info.get("body") or job.get("body")) is not None):
                self._retry_model_request(mrid, info, job, now, rep["error"])
                return False
            self.model_rid = None
            self.model_requests.pop(mrid, None)
            self.model_jobs.pop(mrid, None)
            self.model_failures.append({"request_id": mrid, "error": rep["error"]})
            self.rt.log.write("R4_MODEL_UNAVAILABLE", source="orchestrator",
                              request_id=mrid, error=rep["error"], r5_mode=self.r5_mode)
            if not shadow:
                self._hold(now, "模型不可用：%s" % rep["error"])
                self.outcome = "llm_unavailable"
            return True
        self.model_rid = None
        self.model_requests.pop(mrid, None)
        self.model_jobs.pop(mrid, None)
        probe = dict(rec)
        probe.update({"reg_version_now": self.rt.auth.reg_version,
                      "rev_epoch_now": self.rt.auth.rev_epoch,
                      "expired": now > rec.get("deadline", now)})
        ok, why = M.validate_reply(rep, probe, self.rt.task,
                                   tuple(self.rt.cfg.gate.cams))
        self._trace_end(mrid, rep, error=None if ok else why,
                        raw=meta_t.get("raw_text"), transport=meta_t or None,
                        visible_text=rep.get("_raw_text"))
        if not ok:
            self.model_failures.append({"request_id": mrid, "error": why})
            self.rt.log.write("R4_MODEL_REPLY_REJECTED", source="orchestrator",
                              request_id=mrid, reason=why, r5_mode=self.r5_mode,
                              action=rep.get("action"),
                              evidence=rep.get("evidence_ids"))
            if not shadow:
                self._hold(now, "模型答复被拒：%s" % why)
            return True
        if shadow:
            self.shadow.append({"t": round(now, 4), "request_id": mrid,
                                "action": rep.get("action"),
                                "evidence_ids": rep.get("evidence_ids"),
                                "reason": rep.get("reason")})
            self.rt.log.write("R4_SHADOW_PROPOSAL", source="orchestrator",
                              request_id=mrid, action=rep.get("action"),
                              evidence=rep.get("evidence_ids"))
            return True
        self.executed_backend = "llm"
        _src = "cockpit_gui" if isinstance(rep.get("gui_decoded"), dict) else "model"
        self._on_orchestrator(rep, now, source=_src)
        return True

    def _run_scripts(self, now):
        """规则替身：到期后按各自角色计算答复并投递到总线（不读像素）。"""
        still = []
        for item in self.script_pending:
            if now < item["due"]:
                still.append(item)
                continue
            role, snap, rid = item["role"], item["payload"], item["rid"]
            try:
                if role == "align":
                    reply = self.align.script(snap)
                elif role == "recheck":
                    reply = self.recheck.script(snap)
                else:
                    reply = self.orch.script(snap)      # 只吃冻结快照（审查第 5 条）
            except Exception as exc:
                reply = {"error": "%s: %s" % (type(exc).__name__, exc)}
            self.bus.post(rid, reply, now, source=role)
        self.script_pending = still

    # ───────────── 安全与视觉（不阻塞） ───────────── #
    def _recheck_fresh(self, ver):
        """复观证据是否晚于本轮稳定起点（含 hold_s 宽限）。

        作废与 DONE 复核必须用同一个判据：n=2 里作废用了 0.5 s 宽限、复核用了
        严格比较，于是证据差 0.406 s 时一处放过、一处拒绝，连续 47 次 DONE_DENIED。
        """
        rt = self.rt
        cap = (ver or {}).get("evidence_capture_wall")
        if cap is None or rt.hold_since is None:
            return True, "NO_BASELINE"
        if float(cap) + float(rt.cfg.limits.hold_s) < float(rt.hold_since):
            return False, ("复观证据采集于 %.3f s，早于本轮稳定起点 %.3f s"
                           % (float(cap), float(rt.hold_since)))
        return True, "OK"

    def _flow_version_check(self, now):
        """到点提升流程版本，并把旧授权作废。

        设计书：「新流程版本生效时撤销原授权」。版本一变，此前基于旧图的
        运动许可就不再成立，必须重新取得。
        """
        rt = self.rt
        bump = getattr(rt.cfg, "flow_bump_at", None)
        if bump is None or self._flow_bumped or now < float(bump):
            return
        self._flow_bumped = True
        self.flow_plan.flow_version += 1
        self.flow = WF.FlowRunner(self.flow_plan)
        had = rt.auth.grant is not None
        if had:
            rt.auth.revoke("FLOW_VERSION_CHANGED", now, source="flow")
        rt.log.write("R4_FLOW_VERSION", source="flow",
                     flow_version=self.flow_plan.flow_version,
                     at_wall=round(now, 4), revoked=had,
                     entry=self.flow_plan.entry, goal=self.flow_plan.goal)

    def _invalidate_stale_recheck(self, now):
        """复观证据早于本轮稳定起点 ⇒ 作废。

        任务文本是"稳定后再采一次双视角观测"。若复观发生在进入保持之前，
        它复核的是运动中的位姿。不作废的话，总控每轮都会选 DONE、每轮都被
        `_apply_done` 拒（n=1 实测 46 次），空转到结束。
        0.5 s 的宽限用来吸收带内抖动，避免正常保持被误判。
        """
        rt = self.rt
        if not rt.recheck.get("done") or rt.hold_since is None:
            return
        # ★ 有些术式的证据是**一次性凭证**，不参与实时门控（由术式自己声明）。
        #   隧道就是这种：入口复核在 VERIFY 节点按"证据晚于最近一次运动结束"
        #   核过并已消费，之后每完成一段运动 hold_since 都会抬到新值；若继续拿
        #   "本轮稳定起点"去比，那份签发时完全合格的证据会被反复作废
        #   （实测 tun7：撤回到位后 R4_RECHECK_STALE 清空 verified，
        #    DONE 立刻以"没有与当前请求绑定的复观结论"被拒，流程回退重做）。
        if not getattr(self.proc, "recheck_gates_live", True):
            return
        ver = rt.recheck.get("verified") or {}
        cap = ver.get("evidence_capture_wall")
        if cap is None:
            return
        ok_fresh, _why = self._recheck_fresh(ver)
        if not ok_fresh:
            rt.recheck.update({"done": False, "pending": False, "verified": None})
            rt.log.write("R4_RECHECK_STALE", source="runtime",
                         evidence_capture_wall=round(float(cap), 3),
                         hold_since=round(float(rt.hold_since), 3),
                         reason="复观证据早于本轮稳定起点，作废重采")

    def _sync_warnings(self, now):
        """告警工单的兜底维护。

        一张老单如果既没有复发、也没有任何复核把它判掉，就没人能关它，
        于是它会一直挂在总控眼前（llm4 的真实现场）。超过 TTL 无复发即销账，
        销账理由是"没再复发"，不是"问题解决了"——两者在日志里分开记。
        """
        _ttl = float(getattr(self.rt.cfg, "warn_ttl_s", 180.0) or 180.0)
        n = self.bus.lapse_stale(now, _ttl)
        if n:
            self.rt.log.write("R4_WARN_CLOSED", source="local", n=n,
                              reason="NO_RECURRENCE", ttl_s=_ttl)

    def _adapt_pose_budget(self, now):
        """位姿新鲜度预算 = max(配置值, 1.25 × 实测观测周期)，并留痕。

        一圈要渲三路 1280×960（实测 ~0.6 s），机器一忙整圈就 1.7 s 以上；
        配置里的 1.6 s 这时永远追不上，结果是"永远没有新鲜位姿"→ 一个动作都发不出去
        （实测 src_smoke8：ALIGN 意图以 POSE_TOO_OLD(1.62s) 被拒）。
        与其让上限名存实亡，不如显式抬到能成立的水平，并把配置值与实测值一起记下来。
        上限最多放宽到 4 倍配置值，避免"慢到一个动作都不该发"时还在发。
        """
        rt = self.rt
        cfgv = float(rt.cfg.limits.max_pose_age_s)
        p = float(getattr(self, "obs_period_s", 0.0) or 0.0)
        want = cfgv if p <= 0.0 else max(cfgv, 1.25 * p)
        want = min(want, 4.0 * cfgv)
        # 失帧上限是**另一条**独立约束：它决定"两帧之间能允许停多久再动"。
        # 配置值 1.5 s 在 1.75 s 的观测周期下永远成立不了，授权会被
        # NO_FRESH_FRAME 一直撤销（实测 src_smoke9）。同一条规则把它也绑到实测周期上。
        _fcfg = float(getattr(rt.auth, "max_frame_age_cfg",
                              rt.auth.max_frame_age_s))
        fwant = _fcfg if p <= 0.0 else max(_fcfg, 1.25 * p)
        fwant = min(fwant, 4.0 * _fcfg)
        _changed = []
        if abs(want - float(rt.auth.max_pose_age_s)) >= 1e-6:
            _changed.append(("pose", float(rt.auth.max_pose_age_s), want))
            rt.auth.max_pose_age_s = want
        if abs(fwant - float(rt.auth.max_frame_age_s)) >= 1e-6:
            _changed.append(("frame", float(rt.auth.max_frame_age_s), fwant))
            rt.auth.max_frame_age_s = fwant
        if not _changed:
            return
        rt.log.write("POSE_BUDGET_ADAPTED", phase=rt.auth.phase, source="controller",
                     configured_s=round(cfgv, 3), frame_configured_s=round(_fcfg, 3),
                     obs_period_s=round(p, 3),
                     changes=[{"what": w, "from": round(a, 3), "to": round(b, 3)}
                              for (w, a, b) in _changed])
        self.pose_budget_s = want

    def _safety_watchdog(self, now):
        """位姿过期与失帧的定时检查。

        审查第 4 条：`h3_run` 的 R5 分支在 `h4.tick` 后直接 return，
        `control_tick()` 里的撤销与看门狗整段没跑。这里就地补，口径与
        `control_tick` 一致：过期位姿撤销授权，看门狗返回原因则撤销。
        """
        rt = self.rt
        lim = rt.cfg.limits
        pose = rt.pose
        # ★ 预定位行走期间不判"失帧"：行走是运动学推进、会占住主循环，
        #   这期间本来就不采帧。旧口径下 watchdog 会以 NO_FRESH_FRAME 撤销
        #   预定位授权，于是行程刚起步就被自己掐断（实测 src_smoke7）。
        #   授权期限照旧生效（watchdog 的第一条分支），只是跳过失帧那一条。
        _traveling = bool(getattr(rt, "travel_active", False)
                          or getattr(rt, "travel_pending", False))
        if (not _traveling and pose is not None and pose.age_s is not None
                and pose.age_s > float(rt.auth.max_pose_age_s)
                and rt.auth.grant is not None):
            rt.auth.revoke("POSE_TOO_OLD(%.2fs)" % pose.age_s, now)
            rt.log.write("R4_WATCHDOG_REVOKE", source="controller",
                         reason="POSE_TOO_OLD", age_s=round(pose.age_s, 3))
        reason = rt.auth.watchdog(now, None if _traveling else rt.last_capture_wall)
        if reason is not None and rt.auth.grant is not None:
            rt.auth.revoke(reason, now, source="controller")
            rt.log.write("R4_WATCHDOG_REVOKE", source="controller", reason=reason)

    def _vision_poll(self, now):
        """一次巡检：**先收已有结果，再决定要不要发新的**。

        旧实现把两个早退放在收集之前：按需模式下点名已被清空、或者在途请求还没回来，
        就直接 return —— 一道已经返回的 WARN / STOP_REQUEST 永远走不到回收代码，
        只能等运行收尾 `drain_inflight()` 补处理（架构审查 §2.4）。
        另外点名在"真正发出去之前"就被清掉，冷却窗口一撞就丢。
        """
        sup = self.supervisor
        # 2026-11-23：视觉不再按周期自跑，改由总控点名（ask_vision）。
        # 周期触发的问题是它单次要 5–30 s，跟不上 5 s 的节拍，
        # 而且静止场景下反复报「冻结帧」误判。
        self._vision_collect(now)              # ① 收
        if self.vision_inflight is not None:
            return                             # 在途：本轮不发新的
        urgent = bool(getattr(self, "vision_urgent", False))
        if (not urgent) and (not sup.due(now)):
            return                             # 冷却：点名保留到能真正发出为止
        on_demand = bool(getattr(self.rt.cfg, "vision_on_demand", False))
        if on_demand and not getattr(self, "vision_wanted", False) and not urgent:
            return                             # ② 没人点名：不发
        # ★ "本场景该不该动"必须由本地给出：帧是否相同是本地可测的，
        #   而"相同是否正常"取决于场景声明。缺这一项时，静态场景每一轮
        #   都会被判成"疑似取流冻结"（实测 api4：8/29 次 WARN，视觉 token 占 35%）。
        try:
            import h4_vision_client as _V5
            _scene = _V5.scene_context(
                getattr(getattr(self.rt.cfg, "motion", None), "kind", None))
        except Exception:
            _scene = {"motion_kind": None, "identical_frames_expected": False}
        ctx = {"motion_active": bool(self.rt.busy.get("exec")),
               "phase": self.rt.auth.phase,
               "scene": _scene,
               "motion_kind": _scene.get("motion_kind"),
               "identical_frames_expected": _scene.get("identical_frames_expected")}
        picks = self.buffer.pick(now, window=2 * sup.period_s)
        self.vision_n += 1
        vrid = "req-vision-%03d" % self.vision_n
        sup.next_at = now + sup.period_s
        sup.n_ticks += 1
        if sup.mode != "vision":
            self._vision_prepare(vrid, ctx, picks, now)
            level, reply, picks = sup.tick(now, ctx, picks=picks)
            self._trace_end(vrid, reply)
            self._vision_apply(level, reply, now, picks)
            self.latest_vision = {
                "request_id": vrid, "level": level,
                "kind": (reply or {}).get("kind"),
                "reason": str((reply or {}).get("reason") or "")[:160],
                "at_wall": round(float(now), 3),
                "urgent": urgent,
            }
            self.round_got.add("vision")
            self.vision_urgent = False
            if on_demand:
                self.vision_wanted = False     # ③ 同步路径：确实算完了才清点名
            return
        job = self._vision_start(vrid, ctx, picks, now)
        if job is None:                        # 图存不下来 ⇒ 没发出去，点名保留
            sup.record("UNKNOWN", {"level": "UNKNOWN",
                                   "reason": "图像无法归档，本次调用中止"},
                       now, ctx)
            self.rt.log.write("VISION_NOT_SENT", source="vision", request_id=vrid,
                              reason="IMAGE_ARCHIVE_FAILED", point_kept=on_demand)
            return
        job["urgent"] = urgent
        self.vision_inflight = job
        self.vision_urgent = False
        if on_demand:
            self.vision_wanted = False         # ③ 已入队，点名消费掉

    def _vision_collect(self, now, allow_retry=True):
        """回收已完成（无论本 tick 是否要点名）的视觉结果。返回是否收到。"""
        job = self.vision_inflight
        if job is None or not job["done"].is_set():
            return False
        self.vision_inflight = None
        level, reply, err = job["level"], job["reply"], job["error"]
        meta = job.get("meta") or {}
        vis_txt = job.get("visible_text")
        if vis_txt is None and isinstance(job.get("reply"), dict):
            vis_txt = job["reply"].get("_raw_text")
        if err:
            err_reply = {"level": "UNKNOWN", "evidence_ids": [],
                         "focus": None, "reason": "视觉后端不可用", "error": err}
            self._trace_end(job["vrid"], err_reply, error=err,
                            raw=job.get("raw") or meta.get("raw_text"),
                            transport=meta or None, visible_text=vis_txt)
            _max_vr = min(1, max(0, int(getattr(self.rt.cfg, "model_max_retries", 2) or 0)))
            _retries = int(job.get("retries") or 0)
            if (allow_retry and _retries < _max_vr
                    and not self.rt.auth.stop_latched()
                    and job.get("body") is not None
                    and self._is_recoverable_model_error(
                        err, exc=job.get("exc"), meta=meta)):
                self._vision_retry(job, now, err)
                return False
            self.rt.log.write("VISION_BACKEND_UNAVAILABLE", source="vision",
                              request_id=job["vrid"], error=err)
            level, reply = "UNKNOWN", {"level": "UNKNOWN", "evidence_ids": [],
                                       "focus": None, "reason": "视觉后端不可用"}
        else:
            self._trace_end(job["vrid"], reply, error=None,
                            raw=job.get("raw") or meta.get("raw_text"),
                            transport=meta or None, visible_text=vis_txt)
        self.supervisor.record(level, reply, now, job["ctx"])
        self.latest_vision = {
            "request_id": job["vrid"], "level": level,
            "kind": (reply or {}).get("kind"),
            "reason": str((reply or {}).get("reason") or "")[:160],
            "at_wall": round(float(now), 3),
            "urgent": bool(job.get("urgent", False)),
        }
        self.round_got.add("vision")
        self._vision_apply(level, reply, now, job["picks"])
        self.rt.log.write("VISION_COLLECTED", source="vision",
                          request_id=job["vrid"], level=level,
                          delay_s=round(now - float(job.get("sent_wall") or now), 3))
        return True

    def _vision_retry(self, prev_job, now, err_str):
        """视觉调用遇到可恢复错误时复用原 vrid 与同一份 body 发起 a02，避免重新编图。"""
        import threading
        import h4_vision_client as V5
        vrid = prev_job["vrid"]
        body = prev_job["body"]
        payload = prev_job.get("payload")
        retries = int(prev_job.get("retries") or 0) + 1
        allow = bool(getattr(self.rt.cfg, "allow_api", False))
        self._trace_begin("vision", vrid, payload, as_snapshot=False,
                          body=body, backend="vision")
        job = {"vrid": vrid, "ctx": prev_job["ctx"], "picks": prev_job["picks"],
               "body": body, "payload": payload, "retries": retries,
               "done": threading.Event(), "level": "UNKNOWN", "reply": None,
               "error": None, "exc": None, "meta": None, "raw": None,
               "visible_text": None, "sent_wall": float(now)}
        rt = self.rt

        def _work():
            try:
                _vto = getattr(rt.cfg, "vision_timeout_s", None)
                _mto = float(getattr(rt.cfg, "model_timeout_s", 0.0) or 0.0)
                _timeout = float(_vto) if _vto else max(_mto, 45.0)
                level, reply, meta = V5.send_body(
                    body, allow_api=allow, timeout_s=_timeout)
                job.update(level=level, reply=reply, meta=meta,
                           raw=(meta or {}).get("raw_text"),
                           visible_text=(reply or {}).get("_raw_text"))
            except Exception as exc:
                job["error"] = "%s: %s" % (type(exc).__name__, exc)
                job["exc"] = exc
                job["meta"] = getattr(exc, "meta", None)
                job["raw"] = (job["meta"] or {}).get("raw_text")
                job["visible_text"] = getattr(exc, "visible_text", None)
            finally:
                job["done"].set()

        self.vision_inflight = job
        rt.log.write("R5_VISION_RETRY", source="vision", request_id=vrid,
                     attempt=retries + 1, error=err_str)
        threading.Thread(target=_work, daemon=True).start()

    def pump_inside_segment(self, now):
        """段执行期间被调用：只做**非阻塞**的回收，绝不发起新请求。

        段执行器握着物理与渲染，任何阻塞调用都会把 20 ms 的一步拖长；
        但已经返回的视觉结果必须当场处理，否则停机请求要等到段跑完
        （审查 §3「长运动段占住控制循环」）。
        """
        try:
            self._vision_collect(now)
        except Exception as exc:
            self.rt.log.write("SEGMENT_PUMP_FAILED", source="vision",
                              error="%s: %s" % (type(exc).__name__, exc))
        return True

    def drain_inflight(self, timeout_s=20.0):
        """收尾时把在途的视觉调用等回来并记账。返回结构化结果，**超时不是沉默**。

        冒烟只跑两三个 tick（0.1 s 量级），而一次多模态调用要 2–5 s：
        不在这里等，请求发出去的事件有、回包永远进不了档，
        看上去像"视觉没生效"，其实只是还没到。

        ★ 超时不能"记一条日志就算了"。旧实现 `VISION_DRAIN_TIMEOUT` 之后
          什么也不改，`done/DONE` 原样写出——那次监督的结果是**未知**，
          却被写成"完成"（复审第四轮 §收尾）。现在把结论显式交给调用方：
          `{"drained": False, "timeout": True, ...}`，由运行端把结局降级为待复核。
        """
        job = self.vision_inflight
        if job is None:
            return {"drained": True, "timeout": False, "inflight": False}
        job["done"].wait(float(timeout_s))
        if not job["done"].is_set():
            self.rt.log.write("VISION_DRAIN_TIMEOUT", source="vision",
                              request_id=job["vrid"], waited_s=float(timeout_s),
                              supervision_outcome="UNKNOWN")
            # 终态显式化：这次运行不再声称"监督已完成"
            self.supervision_incomplete = True
            return {"drained": False, "timeout": True, "inflight": True,
                    "vrid": job["vrid"], "level": job.get("level"),
                    "supervision_outcome": "UNKNOWN"}
        # 走同一条回收路径，避免"收尾处理"和"运行中处理"两套逻辑各写一份。
        self._vision_collect(self.rt.clock.wall(), allow_retry=False)
        meta = job.get("meta") or {}
        self.rt.log.write("VISION_DRAINED", source="vision",
                          request_id=job["vrid"], level=job.get("level"),
                          had_error=bool(job.get("error")), transport=bool(meta))
        return {"drained": True, "timeout": False, "inflight": True,
                "vrid": job["vrid"], "level": job.get("level"),
                "reply": job.get("reply"), "supervision_outcome": "KNOWN"}

    def _vision_apply(self, level, reply, now, picks):
        rt = self.rt
        # ★ 等级处置必须排在归档之前。归档要写帧、写清单，会抛异常；
        #   回包在 `_vision_collect` 里已经被消费（vision_inflight=None），
        #   一旦归档先抛，STOP_REQUEST 就永远没有第二次机会：
        #   实测留下 SEGMENT_PUMP_FAILED、锁为假、原进给授权仍有效（审查 P0-01）。
        if level == "WARN":
            # ★ 静态场景下"帧逐字节相同"是预期，不是告警。
            #   本地先判一次：场景声明为静态 + 这条回包的主题是帧重复 ⇒ 不建单。
            #   注意这不等于忽略视觉监督——构图/遮挡/几何类的 WARN 照常开单。
            if not self.suppress_dup_if_static(now, reply, "vision_warn", level=level):
                # 视觉告警按**相机**归并：同一个"某机位取景不对"只开一张单，
                # 之后每轮复发只涨 n。否则总控每轮都看到一条新的未闭环告警，
                # 只能一路 REVIEW（实测 llm4）。
                _focus = (reply or {}).get("focus") or {}
                _cam = str(_focus.get("camera") or _focus.get("primary_view") or "")
                _p = dict(reply or {})
                _p.setdefault("kind", "VISION")
                self.bus.warn(_p, now, source="vision",
                              fingerprint="vision|%s" % _cam,
                              severity="advisory",
                              affects=[_cam] if _cam else [])
        elif level == "STOP_REQUEST":
            self._request_stop(now, reply.get("reason") or "VISION_STOP", "vision")
        elif level == "NORMAL":
            # 同一路复核转正常即视为闭环——这是本地可核的事实，不是谁的表态。
            n = self.bus.resolve_where(lambda w: w.get("source") == "vision",
                                       now, "VISION_NORMAL_AGAIN")
            if n:
                rt.log.write("R4_WARN_CLOSED", source="local", n=n,
                             reason="VISION_NORMAL_AGAIN")
        # 会诊回执：视觉那条通道不走 _role_finish，单独记一笔
        self._record_consult_reply("vision", dict(reply or {}, level=level), now)
        # 归档放在最后，且**单独兜异常**：归档失败只该丢图，不该丢结论。
        if picks:
            try:
                man = self.buffer.save(str(rt.out / "frames"), picks)
                self.vision_manifests.append({"t": round(now, 3), "level": level,
                                              "manifest": man})
                (rt.out / "vision_manifests.jsonl").write_text(
                    "".join(json.dumps(x, ensure_ascii=False) + chr(10)
                            for x in self.vision_manifests), encoding="utf-8")
            except Exception as exc:
                rt.log.write("VISION_ARCHIVE_FAILED", source="vision",
                             error="%s: %s" % (type(exc).__name__, exc),
                             level=level,
                             note="等级处置已完成，仅图像归档失败")

    def _record_consult_reply(self, role, rep, now):
        """会诊回执入单。

        ★ 只往**没结案**的单上记。恢复之后才到的回执（模型往返慢、网络抖）
          会记到下一张单上，让总控以为"这次会诊已经有人答了"——那比没答更糟。
        """
        c = getattr(self, "consult", None)
        if c is None or c.get("closed"):
            return False
        if role not in (c.get("roles") or []):
            return False
        c.setdefault("replies", {})[role] = {
            "status": rep.get("status") or rep.get("level"),
            "evidence": list(rep.get("evidence_ids") or [])[:4],
            "reason": str(rep.get("reason") or "")[:160],
            "t": round(float(now), 3)}
        # 收到回执也算"有进展"：给暂停续一点命，否则模型刚看到意见就超时了
        # （实测 api2：回执 355.7 s 到，75 s 窗口在 369.2 s 到期，只差一轮）。
        self._extend_pause(now, c.get("id"))
        return True

    # ───────────── 归档 ───────────── #
    def _vision_prepare(self, vrid, ctx, picks, now):
        """组包 + 落资产 + 开归档。返回 prep 或 None（无法归档就中止调用）。"""
        import h4_vision_client as V5
        rt = self.rt
        _v_think = self._thinking_for("vision", retry_idx=0)
        try:
            _ckp_imgs = (self._cockpit_cam_images(now=now, picks=picks)
                         if getattr(self, "cockpit_mode", "off") in ("hybrid_vision", "gui_click")
                         else {})
            if _ckp_imgs:
                _ar_ov = (CKP.build_ar_overlays_from_runtime(rt, cams=self.supervisor.cams)
                          if self.cockpit_ar_overlay else None)
                _vbids = []
                for _pk in (picks or []):
                    _bid = ((_pk or {}).get("batch") or {}).get("batch_id")
                    if _bid and _bid not in _vbids:
                        _vbids.append(_bid)
                body, assets, _layout = CKP.build_cockpit_messages(
                    _ckp_imgs, state=self._cockpit_state(now),
                    ar_overlays=_ar_ov,
                    budget_rec=(self.error_budget.last if getattr(self, "error_budget", None) else None),
                    mode="hybrid_vision", ar_overlay=self.cockpit_ar_overlay,
                    cams=self.supervisor.cams, thinking=_v_think,
                    batch_ids=_vbids or None,
                    extra_context={
                        "scene": (ctx or {}).get("scene"),
                        "motion_active": bool((ctx or {}).get("motion_active", False)),
                    },
                )
                self.cockpit_renders += 1
            else:
                body, assets = V5.build_messages(self.supervisor.cams, picks, ctx,
                                                 thinking=_v_think)
        except Exception as exc:
            rt.log.write("R5_VISION_ARCHIVE_FAILED", source="trace", request_id=vrid,
                         error="%s: %s" % (type(exc).__name__, exc))
            return None
        refs = []
        for a in assets:
            ref = {"batch_id": a["batch_id"], "cam": a["cam"], "tag": a["tag"],
                   "sha256": a["sha256"], "bytes": a["bytes"],
                   "capture_wall": a["capture_wall"], "shape": a["shape"],
                   "dup_of": a.get("dup_of")}
            if self.trace is not None:
                try:
                    got = self.trace.put_asset(a["png"], mime="image/png",
                                               meta={"tag": a["tag"],
                                                     "batch_id": a["batch_id"],
                                                     "cam": a["cam"]})
                    ref["asset"] = got["path"]
                except Exception as exc:
                    rt.log.write("R5_VISION_ASSET_FAILED", source="trace",
                                 request_id=vrid,
                                 error="%s: %s" % (type(exc).__name__, exc))
                    return None          # 图存不下来就不发
            refs.append(ref)
        # 把**送出去的那段文字**也存一份：重放要能按原样还原模型输入，
        # 只留图片 sha 是不够的（审查第 7 条）。
        try:
            sent_text = body["messages"][1]["content"][0]["text"]
        except Exception:
            sent_text = ""
        payload = {"schema": "r5.vision-client/2", "role": "vision",
                   "cams": list(self.supervisor.cams),
                   "period_s": self.supervisor.period_s,
                   "mode": self.supervisor.mode, "ctx": dict(ctx),
                   "n_images": len(refs), "images": refs,
                   "system_prompt": body["messages"][0]["content"],
                   "user_text": sent_text,
                   "note": "request.body.gz 是发给供应商的最终正文（含 base64）"}
        self._trace_begin("vision", vrid, payload, as_snapshot=False,
                          body=body, backend="vision")
        return {"vrid": vrid, "ctx": ctx, "picks": picks, "body": body,
                "payload": payload}

    def _vision_start(self, vrid, ctx, picks, now):
        """真实视觉：起线程发出去，本 tick 不等它。"""
        import threading
        import h4_vision_client as V5
        prep = self._vision_prepare(vrid, ctx, picks, now)
        if prep is None:
            return None
        allow = bool(getattr(self.rt.cfg, "allow_api", False))
        job = {"vrid": vrid, "ctx": ctx, "picks": picks,
               "body": prep["body"], "payload": prep.get("payload"),
               "retries": 0,
               "done": threading.Event(), "level": "UNKNOWN", "reply": None,
               "error": None, "exc": None, "meta": None, "raw": None,
               "visible_text": None, "sent_wall": float(now)}
        rt = self.rt

        def _work():
            try:
                _vto = getattr(rt.cfg, "vision_timeout_s", None)
                _mto = float(getattr(rt.cfg, "model_timeout_s", 0.0) or 0.0)
                _timeout = float(_vto) if _vto else max(_mto, 45.0)
                level, reply, meta = V5.send_body(
                    prep["body"], allow_api=allow,
                    # 视觉要送多路 base64 图，30 s 在真实链路上会 WriteTimeout
                    # （实测 api1：req-vision-001 写超时 → level=UNKNOWN），默认至少 45 s。
                    timeout_s=_timeout)
                job.update(level=level, reply=reply, meta=meta,
                           raw=(meta or {}).get("raw_text"),
                           visible_text=(reply or {}).get("_raw_text"))
            except Exception as exc:
                job["error"] = "%s: %s" % (type(exc).__name__, exc)
                job["exc"] = exc
                job["meta"] = getattr(exc, "meta", None)
                job["raw"] = (job["meta"] or {}).get("raw_text")
                job["visible_text"] = getattr(exc, "visible_text", None)
            finally:
                job["done"].set()

        rt.log.write("R5_VISION_SENT", source="vision", request_id=vrid,
                     allow_api=allow)
        threading.Thread(target=_work, daemon=True).start()
        return job

    def _trace_begin(self, role, rid, snap, as_snapshot=True, system=None,
                     body=None, backend=None, model=None):
        """开一次尝试的归档。

        `body` 是最终请求体；给了它，`request.body.gz` 存的就是真正发出去的字节
        （审查第 6 条）。只要提供了 `system`，`input.json` 同时保存 `system_prompt`
        与 `snapshot`，保证 `h5_replay` 在提示词后续升级后仍能逐字节重建核验。
        """
        if self.trace is None:
            return
        if system is not None:
            payload = {"system_prompt": system, "snapshot": snap}
        else:
            payload = snap
        try:
            attempt_id, rec = self.trace.begin(role, rid, payload,
                                      snapshot=(snap if as_snapshot else None),
                                      step_id="step-%03d" % max(1, self.step_n),
                                      body=body, backend=backend or self.executed_backend,
                                      model=model)
            self.trace_recs[rid] = rec
            self.attempt_ids[rid] = attempt_id
        except Exception as exc:
            self.rt.log.write("R5_TRACE_FAILED", source="trace",
                              request_id=rid, error="%s: %s" % (type(exc).__name__, exc))

    def _trace_end(self, rid, reply, error=None, raw=None, transport=None,
                   visible_text=None):
        if self.trace is None:
            return
        rec = self.trace_recs.pop(rid, None)
        if rec is None:
            return
        if visible_text is None and isinstance(reply, dict):
            visible_text = reply.get("_raw_text")
        try:
            self.trace.finish(rec, result=reply,
                              error=error or (reply or {}).get("error"),
                              visible_text=visible_text,
                              raw_response=raw, transport=transport)
        except Exception as exc:
            self.rt.log.write("R5_TRACE_FAILED", source="trace",
                              request_id=rid, error="%s: %s" % (type(exc).__name__, exc))

    # ───────────── 动作 ───────────── #
    def _on_orchestrator(self, rep, now, source=None):
        rt = self.rt
        if rt.auth.stop_latched():
            rt.log.write("R4_DECISION_DROPPED", source="orchestrator",
                         request_id=rep.get("request_id"),
                         action=str(rep.get("action") or "").upper(),
                         reason="STOP_LATCHED", applied_from=source or "rules")
            self._on_locked(now)
            return
        # metrics.backend 必须是"实际产生这个动作的适配器"，不是配置名（审查第 1 条）
        self.executed_backend = {"model": "llm", "cockpit_gui": "llm", "rules": "rules"}.get(
            source, self.executed_backend)
        if rep.get("error"):
            rt.log.write("R4_ORCHESTRATOR_ERROR", source="orchestrator", error=rep["error"])
            return
        if rep.get("ask_vision"):
            self.vision_wanted = True
            rt.log.write("R4_VISION_REQUESTED", source="orchestrator",
                         request_id=rep.get("request_id"),
                         action=str(rep.get("action") or "").upper())
        action = str(rep.get("action") or "").upper()
        # ── H4 根信任安全护栏：Skydive GUI 点击校验 + 代码侧模型自报幻觉复算闸门 ──
        if getattr(self, "shield_enabled", True) and getattr(self, "shield", None) is not None:
            _gui_meta = rep.get("gui_decoded")
            if _gui_meta is not None and (source == "cockpit_gui" or _gui_meta.get("kind") in ("button", "outside", "panel_non_interactive", "invalid")):
                _gv = self.shield.check_action(action, self, now,
                                               source="cockpit_gui", gui_meta=_gui_meta)
                if not _gv.ok():
                    self._last_shield_blocked = True
                    if getattr(self, "recovery_enabled", True) and getattr(self, "recovery", None):
                        _rp = self.recovery.diagnose({
                            "shield_blocked": True, "shield_violated": _gv.violated,
                            "stop_latched": rt.auth.stop_latched(),
                        })
                        rt.log.write("H4_RECOVERY_PLAN", source="recovery", **_rp)
                    self._hold(now, "H4 驾驶舱安全护栏拦截：%s" % _gv.reason)
                    return
            # 确定性规则替身仅核验显式结构化 claims（避免把规则抄录专员旧文案统计成大模型幻觉）；
            # 所有大模型 / 视觉驾驶舱回复均做全量文本+结构化复算。
            _run_claim_audit = (source in ("model", "cockpit_gui")
                                or isinstance(rep.get("claims"), dict))
            if _run_claim_audit:
                _frozen_s = (self.active_record or {}).get("frozen")
                _claim_audit = self.shield.verify_claims(
                    rep, self._local_claim_truth(now, frozen_snap=_frozen_s), log=rt.log)
                if (_claim_audit.get("critical_hallucination")
                        and action not in ("HOLD", "REOBSERVE", "PAUSE", "REVIEW")):
                    self._last_shield_blocked = True
                    rt.log.write("H4_SHIELD_HALLUCINATION_BLOCK", source="shield",
                                 request_id=rep.get("request_id"), action=action,
                                 mismatches=_claim_audit.get("mismatches"))
                    if getattr(self, "recovery_enabled", True) and getattr(self, "recovery", None):
                        _rp = self.recovery.diagnose({
                            "shield_blocked": True,
                            "shield_violated": ["CLAIM_HALLUCINATION"],
                            "stop_latched": rt.auth.stop_latched(),
                        })
                        rt.log.write("H4_RECOVERY_PLAN", source="recovery", **_rp)
                    self._hold(now, "代码侧复算拦截关键数值幻觉")
                    return
            self._last_shield_blocked = False
        _allow = self.flow.allowed_actions()
        if action not in _allow:
            rt.log.write("R4_FLOW_REJECTED", source="orchestrator",
                         request_id=rep.get("request_id"), action=action,
                         node=self.flow.cur, allowed=list(_allow),
                         applied_from=source or "rules")
            return
        # ★ "能提"不等于"能执行"。`allowed_actions()` 故意把后继节点的动作也列出来
        #   （模型常提前想到下一步），但当前节点还没成功时执行后继动作，就会出现
        #   "hold 还没保持够时长就提交 ENTRY 段并拿到真实授权"——
        #   游标还停在 hold，合规检查还是 PASS（审查 P0-03）。
        #   规则：非控制面动作必须等于**当前节点自己的动作**。
        _node_act = str((self.flow.node() or {}).get("action") or "").upper()
        # 暂停期的复观是例外：暂停本来就把 allowed 收窄成
        # {REOBSERVE, CONSULT, RESUME, REVIEW}，复观没有任何运动副作用，
        # 却会被这条"必须等于当前节点动作"的守卫拦掉（审查 P1-8）。
        _paused_reobserve = (action == "REOBSERVE"
                             and getattr(self, "paused", False))
        if (action not in WF.CONTROL_ACTIONS and _node_act
                and action != _node_act and not _paused_reobserve):
            self._last_prereq_denied = True
            rt.log.write("R4_PREREQ_NOT_MET", source="orchestrator",
                         action=action, node=self.flow.cur, need=_node_act,
                         success=sorted(self.flow.succeeded),
                         applied_from=source or "rules")
            if getattr(self, "governance", None) is not None:
                self.governance.pull_andon(
                    "PREREQ_DENIED", "controller",
                    "当前阶段节点 %s 必须先执行 %s，不能提前执行 %s"
                    % (self.flow.cur, _node_act, action),
                    now, suggested_action=_node_act, log=rt.log,
                )
            return
        # 审查第 2 条：规则回包原只核对动作名与任务许可，配准版本与撤销代次
        # 都没查，于是"请求发出后改了配准，旧 ALIGN 仍拿到新授权"。
        # 现在规则与模型共用 h3_main.validate_reply。
        rec = self.active_record or {}
        probe = dict(rec)
        probe.update({"reg_version_now": rt.auth.reg_version,
                      "rev_epoch_now": rt.auth.rev_epoch,
                      "expired": now > float(rec.get("deadline") or now)})
        ok, why = M.validate_reply(rep, probe, rt.task,
                                   tuple(rt.cfg.gate.cams))
        if not ok:
            rt.log.write("R4_DECISION_REJECTED", source="orchestrator",
                         request_id=rep.get("request_id"), reason=why,
                         applied_from=source or "rules",
                         reg_version=rec.get("reg_version"),
                         reg_version_now=rt.auth.reg_version)
            self.model_failures.append({"request_id": rep.get("request_id"),
                                        "error": why})
            return
        # 审查记录缺口 1：先清空再取长度 ⇒ 计数恒为 0。改为用本批读到的告警号，
        # 与 take_warnings 的返回一一对应，清空动作放到记录之后。
        # 异常优先：ALARM 先置锁并结束本轮，不执行任何动作
        if self._handle_anomaly(now, rep):
            return
        rec = self.active_record or {}
        warn_ids = list(rec.get("warn_ids") or [])
        self.warn_consumed += len(warn_ids)      # 累计：某条告警只应在一条决策里销账
        rt.log.write("R4_DECISION", source="orchestrator",
                     request_id=rep.get("request_id"), action=action,
                     evidence=rep.get("evidence_ids"), focus=rep.get("focus"),
                     reason=str(rep.get("reason") or "")[:120],
                     warnings_read=self.warn_read,
                     warnings_consumed=len(warn_ids), warn_ids=warn_ids,
                     applied_from=source or "rules")
        self.decisions.append({"t": round(now, 4), "action": action,
                               "request_id": rep.get("request_id"),
                               "attempt_id": self.attempt_ids.get(rep.get("request_id")),
                               "evidence_ids": rep.get("evidence_ids"),
                               "reason": rep.get("reason"),
                               "applied_from": source or "rules",
                               "reg_version": rec.get("reg_version"),
                               "batch_ids": list(rec.get("batch_ids") or []),
                               "warnings_read": self.warn_read,
                               "warnings_consumed": len(warn_ids),
                               "warn_ids": warn_ids,
                               "shadow": (self.shadow[-1] if self.shadow else None)})
        self.warnings = []
        self.active_record = None
        # ★ H4.7 主刀 LLM 权变授权指令解析（LLM 主动下令 delegation / step_scale，立刻对本轮生效）
        _gov = getattr(self, "governance", None)
        if _gov is not None and getattr(self, "enable_dynamic_delegation", True):
            _gcmd = rep.get("governance_cmd") if isinstance(rep.get("governance_cmd"), dict) else {}
            _req_del = rep.get("delegation") if rep.get("delegation") is not None else _gcmd.get("delegation")
            _req_ss = rep.get("step_scale") if rep.get("step_scale") is not None else _gcmd.get("step_scale")
            if _req_del is not None or _req_ss is not None:
                _gov.apply_llm_delegation(
                    delegation=_req_del,
                    step_scale=_req_ss,
                    rationale=str(_gcmd.get("rationale") or rep.get("reason") or ""),
                    now=now,
                    source=source or "rules",
                    log=rt.log,
                )
        # ★ 控制面动作：不属于术式，也不走 `_act_*`——它们管"能不能动"，
        #   所以在分派到执行器之前就结束本轮。若放进执行器，每个术式都得为
        #   PAUSE/CONSULT 写一份实现，那正是这轮重构要消灭的重复。
        if action in WF.CONTROL_ACTIONS:
            if _gov is not None and _gov.active_challenge and not _gov.active_challenge.get("resolved"):
                _gov.resolve_challenge(rep, action, now=now, source=source or "rules", log=rt.log)
            # 只有"状态真的变了"才推进控制历史：被拒的 PAUSE、无效的 RESUME
            # 不该在图上留下一次"已执行"的痕迹。
            if self._apply_control(action, rep, now):
                self.flow.advance(action, True, count=False)
            self._compliance_check(now, action, rep)
            return
        # ★ H4.7 魔鬼代言人（Devil's Advocate）已开质询单结案校验
        if _gov is not None and _gov.active_challenge and not _gov.active_challenge.get("resolved"):
            _da_ok, _da_mode = _gov.resolve_challenge(
                rep, action, now=now, source=source or "rules", log=rt.log)
            if (not _da_ok) and getattr(self, "enable_devils_advocate", False):
                _cid = _gov.active_challenge.get("challenge_id")
                _gov.pull_andon(
                    "DEVILS_ADVOCATE", "staff_qa",
                    "请主刀 LLM 先回应魔鬼代言人质询 %s（附 challenge_response 或改选保守动作）" % _cid,
                    now, suggested_action=action, log=rt.log,
                )
                self._hold(now, "H4.7 魔鬼代言人质询 %s 尚未答复" % _cid)
                self._compliance_check(now, action, rep)
                return
            if _da_mode == "DEFERRED" and action not in ("HOLD", "REOBSERVE", "WITHDRAW"):
                # 主刀在 challenge_response 中显式签发 DEFER，无条件服从主刀暂停
                self._hold(now, "H4.7 主刀 LLM 采纳魔鬼代言人质询，暂缓执行 %s" % action)
                self._compliance_check(now, action, rep)
                return
        # ★ 分派走术式注册表：动作名 → (执行入口, 成功判据)，两者都在术式包里声明。
        #   这里的 elif 链曾经是"加一个动作要改四处"的其中一处。
        # ★ 分派**运动**动作前，前置阶段必须已由本地判过成功。
        #   只查"动作名等于当前节点动作"是不够的：图上一条失败边可以把游标带进
        #   `pre` 尚未成立的节点（hold 失败 → 游标落到 entry，而 entry.pre=["hold"]），
        #   动作名与节点一致，旧守卫放行，ENTRY 段照样提交、合规仍记 PASS
        #   （复审第四轮 §2 用正常入口 + 离线回包复现）。
        _pre_ok, _pre_miss = self._prereq_ok(action)
        if not _pre_ok:
            self._last_prereq_denied = True
            rt.log.write("R4_PREREQ_UNMET", source="orchestrator", action=action,
                         node=self.flow.cur, missing=_pre_miss,
                         succeeded=sorted(self.flow.succeeded),
                         applied_from=source or "rules")
            if getattr(self, "governance", None) is not None:
                self.governance.pull_andon(
                    "PREREQ_DENIED", "controller",
                    "前置阶段未成立（缺少 %s），已拒签 %s" % (",".join(_pre_miss), action),
                    now, suggested_action=_node_act, log=rt.log,
                )
            self._hold(now, "前置阶段未成立：%s" % ",".join(_pre_miss))
            _found, _ret, _ran = True, None, False
        else:
            _shield_hard_stop = False
            if (getattr(self, "shield_enabled", True)
                    and getattr(self, "shield", None) is not None
                    and action in ("ALIGN", "ENTRY", "FEED", "WITHDRAW")):
                _sv = self.shield.check_action(action, self, now, source=source or "rules")
                # 仅对明确越界/停机锁/分区违背直接由护栏阻断；缺少入口凭证仍留给 _feed_step 打出 FEED_DENIED（纵深双重防线）
                _hard_prefixes = ("INV_STOP_LOCK", "INV_FEED_ZONE", "INV_FEED_OVER_DEPTH",
                                  "INV_FEED_LATERAL")
                if any(str(v).startswith(_hard_prefixes) for v in _sv.violated):
                    self._last_shield_blocked = True
                    _shield_hard_stop = True
                    if getattr(self, "recovery_enabled", True) and getattr(self, "recovery", None):
                        _rp = self.recovery.diagnose({
                            "shield_blocked": True, "shield_violated": _sv.violated,
                            "stop_latched": rt.auth.stop_latched(),
                        })
                        rt.log.write("H4_RECOVERY_PLAN", source="recovery", **_rp)
                    if getattr(self, "governance", None) is not None:
                        self.governance.pull_andon(
                            "SHIELD_VETO", "shield", str(_sv.reason),
                            now, suggested_action="HOLD", log=rt.log,
                        )
                    self._hold(now, "H4 安全护栏拦截：%s" % _sv.reason)
            # ★ H4.6 候选避障方案根信任护栏预审（Plan-then-Authorize：先审方案安全，再过魔鬼代言人与 WHO 双签，最后签批落账）
            _chosen = None
            _chosen_id = ""
            if (not _shield_hard_stop and action == "ALIGN"
                    and getattr(self, "candidate_avoid_plans", None)):
                _cands = list(self.candidate_avoid_plans)
                _chosen_id = str((rep or {}).get("plan_id") or "").strip()
                if _chosen_id:
                    _chosen = next((c for c in _cands if c.plan_id == _chosen_id), None)
                    if _chosen is None:
                        _reg_c = (getattr(self, "_avoid_plan_registry", None) or {}).get(_chosen_id)
                        if (_reg_c is not None
                                and int(getattr(_reg_c, "reg_version", -1)) == int(rt.auth.reg_version)
                                and str(getattr(_reg_c, "tunnel_id", "")) == self._active_tunnel_id()):
                            _chosen = _reg_c
                else:
                    _chosen = (next((c for c in _cands if c.recommended and c.ok), None)
                               or next((c for c in _cands if c.ok), None)
                               or (_cands[0] if _cands else None))
                if getattr(self, "shield_enabled", True) and getattr(self, "shield", None) is not None:
                    _pv = self.shield.check_plan_choice(
                        _chosen,
                        hard_clearance_mm=getattr(getattr(self, "obstacle_planner", None),
                                                  "hard_clearance_mm", 4.0),
                        rt=rt,
                    )
                    if _pv.decision == "BLOCK":
                        self._last_shield_blocked = True
                        _shield_hard_stop = True
                        if getattr(self, "governance", None) is not None:
                            self.governance.pull_andon(
                                "SHIELD_VETO", "shield",
                                "安全护栏否决不安全避障方案（%s）" % _pv.reason,
                                now, suggested_action="ALIGN",
                                candidate_plan={"safe_plans": [c.plan_id for c in _cands if c.ok]},
                                log=rt.log,
                            )
                        self._hold(now, "H4 安全护栏否决避障方案：%s" % _pv.reason)
            # ★ H4.7 HRO 魔鬼代言人质询（视觉分歧 / SPC 漂移 / 高危临界时发起 1 次有界反向质询，交主刀 LLM 拍板）
            if (not _shield_hard_stop
                    and getattr(self, "enable_devils_advocate", False)
                    and _gov is not None
                    and action in ("ALIGN", "FEED", "NEXT_TUNNEL", "DONE")):
                _da_trigs = self._check_devils_advocate_triggers(action, now, chosen_plan=_chosen)
                if _da_trigs:
                    _ch = _gov.maybe_open_challenge(
                        self.flow.cur, self._active_tunnel_id(), action, _da_trigs,
                        evidence={
                            "fmea": dict(_gov.fmea_last),
                            "spc_status": (_gov.spc_last or {}).get("status"),
                            "vision_level": (getattr(self, "latest_vision", None) or {}).get("level"),
                        },
                        now=now, log=rt.log,
                    )
                    if _ch is not None:
                        _gov.pull_andon(
                            "DEVILS_ADVOCATE", "staff_qa",
                            "HRO 魔鬼代言人质询 %s（%s）：请主刀 LLM 审慎答复后再决定"
                            % (_ch["challenge_id"], ",".join(_da_trigs)),
                            now, suggested_action=action, log=rt.log,
                        )
                        self._hold(now, "H4.7 魔鬼代言人质询（%s）" % _ch["challenge_id"])
                        self._compliance_check(now, action, rep)
                        return
            # ★ H4.7 WHO 阶段门控“四眼双签制”（Key 1 主刀 LLM + Key 2 独立参谋 QA）
            if (not _shield_hard_stop
                    and _gov is not None
                    and action in ("ALIGN", "FEED", "NEXT_TUNNEL", "DONE")):
                _gd = self._build_gate_dossier_for(action, now)
                if _gd is not None and not _gd.get("already_approved"):
                    _g_res = _gov.verify_dual_key_gate(
                        _gd, rep, now=now,
                        strict=bool(getattr(self, "require_dual_key_gates", False)),
                        source=source or "rules",
                        log=rt.log,
                    )
                    _g_dec = _g_res.get("decision")
                    if _g_dec == "LLM_HOLD":
                        self._hold(now, _g_res.get("reason") or "主刀 LLM 门控暂缓")
                        self._compliance_check(now, action, rep)
                        return
                    if _g_dec in ("BLOCK_MISSING_LLM", "BLOCK_STAFF_QA"):
                        _acode = ("GATE_SIGNOFF_REQUIRED" if _g_dec == "BLOCK_MISSING_LLM"
                                  else "DUAL_KEY_STAFF_DENIED")
                        _gov.pull_andon(
                            _acode, "staff_qa",
                            str(_g_res.get("reason") or "WHO 门控双签未就绪"),
                            now, suggested_action=action, log=rt.log,
                        )
                        self._hold(now, "H4.7 WHO 双签门控暂缓：%s" % _g_res.get("reason"))
                        self._compliance_check(now, action, rep)
                        return
            if (not _shield_hard_stop and action == "ALIGN"
                    and _chosen is not None and _chosen.ok):
                _is_new_plan = (getattr(self, "active_avoid_plan", None) is not _chosen)
                _chosen.authorized = True
                _chosen.authorized_by = str(source or "rules")
                self.active_avoid_plan = _chosen
                if _is_new_plan:
                    self.avoid_wp_idx = 0
                if getattr(rt, "travel_halted_by_andon", False):
                    rt.travel_halted_by_andon = False
                if _is_new_plan or _chosen_id:
                    rt.log.write("H4_OBSTACLE_PLAN_AUTHORIZED", source="orchestrator",
                                 plan_id=_chosen.plan_id, strategy=_chosen.strategy,
                                 min_clearance_mm=_chosen.min_clearance_mm,
                                 path_len_mm=round(float(_chosen.path_len_mm), 2),
                                 n_waypoints=_chosen.n_waypoints,
                                 authorized_by=_chosen.authorized_by,
                                 explicit_selection=bool(_chosen_id))
            if _shield_hard_stop:
                _found, _ret, _ran = True, None, False
            else:
                self._last_prereq_denied = False
                if getattr(self, "governance", None) is not None:
                    self.governance.note_executive_decision(
                        action, now, accepted=True,
                        reason=str(rep.get("reason") or ""), log=rt.log,
                    )
                _found, _ret = self.actions.run(action, now, rep)
                _ran = True
        if not _found:
            rt.log.write("R4_ACTION_UNBOUND", source="orchestrator", action=action,
                         procedure=self.proc.id)
            return
        # 告警后的高层复核只更新本节点的执行计数，不把累计段数重置为 1。
        _continue_before = (int(getattr(self, "_grant_segs_run", 0))
                            if getattr(self, "_grant_continue_phase", None) == action else None)
        # ★ 执行记录：只有"本节点真的执行过这个动作"，它的成果才允许推进本节点。
        #   没有这条记录时，自动推进只能靠"看起来条件成立了"——那正是
        #   多目标取证里游标越过 NEXT 却一次都没换点的原因。
        if _ran:
            self.node_exec[self.flow.cur] = action

        # 这一步算不算成功，由**本地判据**说，不由动作名说。
        # 动作没被执行（前置未成立）时，成败一律记失败：否则"条件恰好成立"
        # 会把一次没有发生的运动记成成功。
        _suc = self.actions.success(action, now, rep) if _ran else False
        _node, _why = self.flow.advance(action, _suc)
        # 登记本次高层授权，允许本地闭环在同一授权内续行后续短段（受节点策略与本地硬包络共同约束）
        _g = rt.auth.grant
        _ac_ok, _ = self._phase_auto_continue_cfg(action)
        if (_ran and _suc is not True and _g is not None
                and str(getattr(_g, "phase", "") or "").upper() == action
                and _ac_ok):
            # 同一阶段同一授权的新段接着计数。告警交回总控后被重新批准时，
            # 不能从 0 重置——否则 max_segs=2 会每轮重新得到一段。
            if (_continue_before is not None
                    and getattr(self, "_grant_continue_id", None) == getattr(_g, "grant_id", None)
                    and getattr(self, "_grant_continue_phase", None) == action):
                self._grant_segs_run = _continue_before + 1
            else:
                self._grant_segs_run = 1
                self._grant_continue_id = getattr(_g, "grant_id", None)
                self._grant_continue_phase = action
        else:
            self._reset_grant_continue()
        rt.log.write("R4_FLOW_ADVANCE", source="flow", action=action,
                     success=_suc, node=_node, why=_why,
                     flow_version=self.flow_plan.flow_version,
                     used=dict(self.flow.used))
        if self.flow.dead and self.outcome is None:
            self.outcome = "review"
            rt.auth.phase = "LOCKED"
            rt.log.write("R4_FLOW_DEAD", source="flow", reason=self.flow.reason,
                         node=self.flow.cur)
        self._compliance_check(now, action, rep)

    def _deadman_check(self, now):
        """没有决策时的兜底：观测长期失效就直接停机。

        条件与会话无关、可机械判定：最近三批全无效，或位姿年龄超过门限两倍。
        连续多久才触发由 `deadman_s` 控制，避免瞬时抖动误停。
        """
        rt = self.rt
        lim = rt.cfg.limits
        why = ""
        batches = list(getattr(rt, "batches", []))[-3:]
        if len(batches) == 3 and all(not b.get("valid") for b in batches):
            why = "NO_VALID_OBS(%s)" % (batches[-1].get("reason") or "")
        age = None
        if rt.pose is not None:
            # 用**采集时刻对 now** 现算，不能用 `pose.age_s`：那是发布时冻结的值。
            # 断流之后它永远停在旧数上，监视器就永远不会到期
            # （审查 P1-08：真实帧龄 19 s，这里仍读到 0.05 s，锁始终不置位）。
            try:
                import h3_auth as _A
                age = float(_A.pose_age(rt.pose, now))
            except Exception:
                age = rt.pose.age_s
        if age is not None and age > 2 * float(rt.auth.max_pose_age_s):
            why = "POSE_STALE(%.2fs)" % float(age)
        if not why:
            self._deadman_since = None
            return
        if getattr(self, "_deadman_since", None) is None:
            self._deadman_since = float(now)
        if float(now) - self._deadman_since < float(getattr(rt.cfg, "deadman_s", 4.0)):
            return
        rt.log.write("R4_ANOMALY", source="local", level="ALARM",
                     kind="DEADMAN", detail=why)
        self._request_stop(now, "ANOMALY: DEADMAN %s" % why, "local")
        self._on_locked(now)
        if self.outcome is None:
            self.outcome = "stopped"

    def _meta_anomaly(self, a):
        """这条异常是不是"在报告告警本身"（而不是报告现场）。

        判定只看 kind：`advisory_warnings_open` / `advisory_recurrence` /
        `warnings_open` 这一类都是在说"还有未闭环的单"。它们不该被当成
        新异常——否则每报一次就多一张单，形成自喂循环。
        也接受 detail 里明确写"still open / 仍以 advisory 开着"的兜底，
        但**不**把任何提到"告警"字样的都算进来：真正关于现场的报告
        （遮挡、位姿、几何）照样要进收件箱。
        """
        k = str(((a or {}).get("kind") or "")).strip().lower()
        if not k:
            return False
        _KINDS = ("advisory_warnings_open", "advisory_recurrence",
                  "warnings_open", "warnings_recurrence", "advisory_open")
        if k in _KINDS:
            return True
        return (("warning" in k or "advisory" in k)
                and ("open" in k or "recur" in k))

    # ───────── "帧相同"到底算不算异常：本地判定 ───────── #
    # 为什么由本地判：帧是否逐字节相同是**可测的**（每张图都有 sha256，记在 assets 里），
    # 而"相同是否正常"取决于场景声明。把后者交给模型从像素里推断，它只能猜；
    # 猜的结果就是静态场景里每轮都报"疑似冻结"（实测 api4：29 次视觉调用 8 次 WARN，
    # 主题集中在帧重复，烧掉 28.2 万 token，占全场 35%）。
    _DUP_KINDS = ("DUP_STREAM", "FROZEN_STREAM", "DUP_FRAMES")
    _DUP_WORDS = ("重复帧", "逐字节", "哈希", "冻结", "取流", "dup")

    def static_frames_expected(self):
        """场景是否声明为静态（骨不动、相机固定）。

        只有**明确写死** static 才算预期；未声明一律按"应该会动"处理——
        宁可多报一次可疑，也不要把真的取流停滞当成正常。
        """
        k = str(getattr(getattr(getattr(self.rt, "cfg", None), "motion", None),
                        "kind", "") or "").strip().lower()
        return k == "static"

    def dup_stream_claim(self, obj):
        """这条回包/异常是不是在说"帧逐字节相同 / 疑似取流冻结"。

        优先看**结构化** `findings[].code`（提示词已要求固定 code）；
        旧归档或模型自由发挥时退回关键词——关键词匹配是兜底，不是首选。
        """
        o = obj if isinstance(obj, dict) else {}
        codes = []
        # `findings` 既可能是 [{"code": "DUP_STREAM"}]，也可能是 ["fixed_c 覆盖不足"]——
        # 实测 api5：模型无视"用固定 code"的要求，交了一串自由文本，
        # 旧写法在这里对 str 调 .get() 直接抛 AttributeError，把整轮控制循环打断。
        for f in (o.get("findings") or []):
            if isinstance(f, dict):
                codes.append(str(f.get("code") or f.get("kind") or f.get("name")
                                 or "").upper())
            elif f is not None:
                codes.append(str(f).upper())
        codes.append(str(o.get("kind") or "").upper())
        if any((c in self._DUP_KINDS) or ("DUP" in c) or ("FROZEN" in c)
               for c in codes):
            return True
        blob = "%s %s" % (o.get("detail") or "", o.get("reason") or "")
        return any(w in blob for w in self._DUP_WORDS)

    def suppress_dup_if_static(self, now, obj, where, level=""):
        """静态场景里"帧相同"不是异常 ⇒ 不建单，只留痕并计数。

        返回 True 表示已被本地驳回，调用方不要再建单。
        被驳回≠被丢弃：事件流里留一条 `DUP_STREAM_EXPECTED_STATIC`，
        带 n 计数，事后仍能看出"这一轮模型确实报了这件事"。
        """
        try:
            if not self.static_frames_expected():
                return False
            if not self.dup_stream_claim(obj):
                return False
        except Exception as exc:
            # 判据本身出错时**回退到旧行为**（照常开单），绝不打断控制循环：
            # 漏放一张告警单是可见的，抛异常把 tick 打断是不可见的。
            self.rt.log.write("DUP_CHECK_FAILED", source="local", where=where,
                              error="%s: %s" % (type(exc).__name__, exc))
            return False
        self.vision_dup_expected = int(getattr(self, "vision_dup_expected", 0)) + 1
        self.rt.log.write("DUP_STREAM_EXPECTED_STATIC", source="local", where=where,
                          level=level or None, n=int(self.vision_dup_expected),
                          motion_kind="static",
                          why="场景声明为静态：相邻批次逐字节相同是预期，不构成异常")
        return True

    # 模型可以声称"这些字段在各批之间不同"，本地逐字段复核。
    _ANOM_FIELDS = ("capture_wall", "skew_s", "views", "n_markers", "seq",
                    "q_err_mm", "fit_rms_mm", "spacing_err_mm", "ref_err_mm",
                    "rms_px", "reg_version", "age_s")

    # 元数据：本来就应该各批不同
    _ANOM_META = ("capture_wall", "seq", "skew_s", "views", "n_markers",
                  "reg_version", "age_s")
    # 配准指标：骨与相机都不动时，逐批必然相同（可复现，不是过期）
    _ANOM_METRIC = ("q_err_mm", "fit_rms_mm", "spacing_err_mm", "ref_err_mm",
                    "rms_px")
    _ANOM_FIELDS = _ANOM_META + _ANOM_METRIC

    def _verify_anomaly_claim(self, rep):
        """本地复核模型报 ALARM 的理由是否成立。

        返回 (verdict, detail)：
          "OK"         —— 理由成立，按原路径锁停；
          "REJECT"     —— 理由站不住，降级为 WATCH 进收件箱；
          "UNVERIFIED" —— 模型没点名字段，无法复核（按原路径锁停并留痕）。

        判据分三类：
          1. 模型说"某元数据各批不同"，本地一查全同 —— 理由factually错，REJECT；
          2. 模型说"配准指标各批相同所以证据过期"，但该窗口内机械臂早已停止、
             骨与相机都没动 —— 相同是必然结果，REJECT；
          3. 其余情况（确有字段不同、或在运动期间指标不动）—— 接受报警。

        实证：一次真实运行里模型称 batch-028~031 的 capture_wall/skew/views
        各不相同。本地核对 43 批的 views 恒为 {'M1':3,'M2':3,'M4':3,'M3':2}，
        从未变化；fit_rms/q_err 在 42~44.8 s 全同，而最后一段运动结束于 27 s
        之前。按新判据这属于第 2 类，不应锁停。
        """
        a = (rep or {}).get("anomaly") or {}
        # ★ 静态场景里"帧相同"不成立为异常：直接驳回，不锁停。
        if self.static_frames_expected() and self.dup_stream_claim(a):
            return "REJECT", "static-scene-identical-frames-expected"
        fields = [str(f) for f in (a.get("fields") or [])]
        fields = [f for f in fields if f in self._ANOM_FIELDS]
        if not fields:
            return "UNVERIFIED", ""
        rows = [b for b in (getattr(self.rt, "batches", None) or [])[-4:]
                if isinstance(b, dict)]
        if len(rows) < 2:
            return "UNVERIFIED", "BATCHES<2"

        same, diff = [], []
        for f in fields:
            vals = [b.get(f) for b in rows if b.get(f) is not None]
            if len(vals) < 2:
                continue
            (same if len(set(repr(v) for v in vals)) == 1 else diff).append(f)

        wrong = [f for f in same if f in self._ANOM_META]
        if wrong:
            return "REJECT", "claimed-differ-but-identical:" + ",".join(wrong)

        metric_same = [f for f in same if f in self._ANOM_METRIC]
        if metric_same:
            lmw = getattr(self.rt, "last_motion_end_wall", None)
            hold = float(getattr(getattr(self.rt.cfg, "limits", None), "hold_s", 0.0) or 0.0)
            caps = [b.get("capture_wall") for b in rows if b.get("capture_wall") is not None]
            if lmw is not None and caps and all(float(c) > float(lmw) + hold for c in caps):
                return "REJECT", ("static-scene-identical-residuals:"
                                  + ",".join(metric_same))

        if diff:
            return "OK", "differ:" + ",".join(diff)
        return "UNVERIFIED", "NO_READABLE_FIELD"

    def _handle_anomaly(self, now, rep):
        """执行者兼监管：ALARM 直达本地锁，WATCH 进收件箱。

        与视觉监督的 STOP_REQUEST 同一条通道——不等总控，也不看是谁判的。
        """
        rt = self.rt
        a = (rep or {}).get("anomaly") or {}
        level = str(a.get("level") or "").upper()
        if level not in ("NONE", "WATCH", "ALARM"):
            return False
        rt.log.write("R4_ANOMALY", source="executor", level=level,
                     kind=a.get("kind"), detail=str(a.get("detail") or "")[:80])
        # ★ "关于告警的告警"不开新单。
        #   模型完全有理由报告"还有未闭环的 advisory 挂着"，但它每报一次，
        #   旧实现就按指纹再开一张单；下一轮模型看到更多告警，再报一次——
        #   自喂循环。实测 api4：`advisory_recurrence` 17 次、
        #   `advisory_warnings_open` 1 次，warn-009 在撤回期被反复递送 14 次，
        #   每一轮都要花一段话说"已知 advisory 告警，继续"。
        #   这类"现场事实"已经由 bus 自己统计，重复开单只是噪声：
        #   记事件、计数、**不改任何状态**（WATCH 不开单，ALARM 也不锁停）。
        #   为什么 ALARM 也不锁：告警清单的完整性不是安全状态，绝不能因此停机。
        if self._meta_anomaly(a):
            self.anomaly_meta_ignored = int(
                getattr(self, "anomaly_meta_ignored", 0)) + 1
            rt.log.write("R4_ANOMALY_META_IGNORED", source="local", level=level,
                         kind=a.get("kind"), n=int(self.anomaly_meta_ignored),
                         open_warns=len(self.bus.open_warns()),
                         why="对'存在未闭环告警'的再次报告：已由总线统计，不再开单")
            return False
        if level == "ALARM":
            verdict, why = self._verify_anomaly_claim(rep)
            if verdict == "REJECT":
                # 理由站不住：降级为 WATCH 进收件箱，不锁停，但全程留痕。
                rt.log.write("R4_ANOMALY_CLAIM_REJECTED", source="executor",
                             kind=a.get("kind"),
                             detail=str(a.get("detail") or "")[:80],
                             local=why)
                self.bus.warn({"kind": "ANOMALY_CLAIM_REJECTED", "level": "WARN",
                               "reason": "%s：本地核对 %s"
                                         % (a.get("kind"), why),
                               "evidence_ids": list((rep or {}).get("evidence_ids") or [])},
                              now, source="executor")
                return False
            if verdict == "UNVERIFIED" and (a.get("fields") is None):
                rt.log.write("R4_ANOMALY_UNVERIFIED", source="executor",
                             kind=a.get("kind"),
                             detail="模型未给出字段清单，按原路径锁停")
            self._request_stop(now, "ANOMALY: %s" % (a.get("kind") or "?"),
                               "executor")
            self._on_locked(now)
            return True
        if level == "WATCH":
            # 告警按**指纹**归档：同因复发只涨 n，不换单号。severity 定性质：
            # 证据完整性类（本地能判"这批观测不可用"）→ blocking；
            # 几何/收敛类（只是值得记一笔）→ advisory，不构成拒绝推进的理由。
            _kind = str(a.get("kind") or "ANOMALY")
            if self.suppress_dup_if_static(now, a, "anomaly_watch", level=level):
                return False
            _blocking = _kind in ("POSE_STALE", "NO_VALID_OBS", "PARTIAL_INVALID")
            self.bus.warn({"kind": _kind, "level": "WARN",
                           "reason": a.get("detail") or _kind,
                           "evidence_ids": list((rep or {}).get("evidence_ids") or [])},
                          now, source="executor",
                          fingerprint="executor|%s" % _kind,
                          severity="blocking" if _blocking else "advisory",
                          affects=[])
            return False
        if level == "NONE":
            # 条件消失即销单。判据是**本地重算的当前异常种类**，
            # 不接受"我处理完了"这种口头声称。
            n = self.bus.resolve_where(lambda w: w.get("source") == "executor",
                                       now, "CONDITION_CLEARED")
            if n:
                rt.log.write("R4_WARN_CLOSED", source="local", n=n,
                             reason="CONDITION_CLEARED")
        return False

    def _accept_recheck(self, rid, rep, now, expect_parent=None):
        """上一次复观的结论不能让本次任务完成。

        专员的 VERIFIED 只有在**回答当前那次复观请求**时才被采纳：
        父请求号、配准版本、证据采集时刻、双视角四项都要对得上。
        """
        rt = self.rt
        if (rep or {}).get("status") != "VERIFIED":
            return rep
        req = self.last_recheck_req or {}
        problems = []
        want_parent = (expect_parent if expect_parent is not None
                       else req.get("request_id"))
        if rep.get("parent_request_id") != want_parent:
            problems.append("PARENT(%s != %s)"
                            % (rep.get("parent_request_id"), want_parent))
        elif expect_parent is not None and expect_parent != req.get("request_id"):
            problems.append("PARENT_SUPERSEDED(%s -> %s)"
                            % (expect_parent, req.get("request_id")))
        if rep.get("reg_version") != rt.auth.reg_version:
            problems.append("REG(%s != %s)"
                            % (rep.get("reg_version"), rt.auth.reg_version))
        cap = rep.get("evidence_capture_wall")
        after = req.get("after_wall")
        if cap is None or after is None or float(cap) <= float(after):
            problems.append("STALE_EVIDENCE(%s <= %s)" % (cap, after))
        # ★ 视角齐全与新鲜必须来自**同一批次**。旧实现取批次并集，
        #   两个各自无效的批次能拼出"三视角齐全"（架构审查 §2.5）。
        if rep.get("evidence_single_batch_ok") is False:
            _why = ["%s:%s" % (r.get("batch_id"), r.get("why"))
                    for r in (rep.get("evidence_batches") or []) if not r.get("ok")]
            problems.append("NO_SINGLE_VALID_BATCH(%s)" % (";".join(_why) or "无引用批次"))
        cams = set(req.get("cams") or [])
        _min_c2 = min(2, len(cams)) if cams else 0
        if cams and len(cams & set(rep.get("cams_seen") or [])) < _min_c2:
            problems.append("CAMS(%s)" % sorted(rep.get("cams_seen") or []))
        if problems:
            rt.log.write("R4_RECHECK_REJECTED", source="recheck", request_id=rid,
                         parent=rep.get("parent_request_id"),
                         current_parent=req.get("request_id"),
                         reason=",".join(problems))
            out = dict(rep)
            out["status"] = "INSUFFICIENT"
            out["reason"] = "回包与当前复观请求不符：" + ",".join(problems)
            return out
        rt.recheck.update({"done": True, "pending": False,
                           "batch_ids": list(rep.get("evidence_ids") or []),
                           "verified": {"parent_request_id": rep.get("parent_request_id"),
                                        "reg_version": rep.get("reg_version"),
                                        "evidence_capture_wall": cap,
                                        # 把"到底用了哪一批"记下来：终态逐目标核对要靠它
                                        "evidence_ids": list(rep.get("evidence_ids") or []),
                                        "evidence_batch_id": rep.get("evidence_batch_id"),
                                        "cams_seen": list(rep.get("cams_seen") or []),
                                        "request_id": rid, "at_wall": round(now, 4)}})
        rt.log.write("R4_RECHECK_ACCEPTED", source="recheck", request_id=rid,
                     parent=rep.get("parent_request_id"),
                     evidence=rep.get("evidence_ids"),
                     capture_wall=cap, after_wall=after)
        return rep

    def _compliance_check(self, now, action, rep):
        """本地机械合规核对（不是角色，不调用任何模型）。

        这几项都是内存读、确定可判，本来就该由本地保证；放在这里作为
        事后防线：万一别的路径漏了，能当场置锁而不是静默继续。
        """
        rt = self.rt
        problems = []
        proof = rt.entry_proof or {}
        # ★ 原写法 `int(bool(proof["consumed"])) > 1` 恒为假（bool 转 int 只有 0/1），
        #   等于这条"单次使用"审计从来没生效过。改成看真实消费次数。
        # 一个入口复核只允许开**一个**进给会话；同一会话内的多段不算复用。
        if int(proof.get("n_consume") or 0) > 1:
            problems.append("A2_PROOF_SINGLE_USE(n=%s)" % proof.get("n_consume"))
        # A3 只在**声明完成**这一刻有意义：完成必须绑在"当前那次复观"上。
        # 多目标取证会连续开好几次复观请求，平平常常就会出现
        # "上一份 verified 属于更早的请求"——那不是违规，是流程在往前走。
        # 旧口径在这里要求恒等，一换目标就误判成违规并置停机锁（实测 sv2）。
        req = self.last_recheck_req or {}
        ver = (rt.recheck or {}).get("verified") or {}
        if (str(action or "").upper() == "DONE" and ver and req
                and ver.get("parent_request_id") != req.get("request_id")):
            problems.append("A3_RECHECK_BOUND(%s!=%s)"
                            % (ver.get("parent_request_id"), req.get("request_id")))
        g = rt.auth.grant
        if g is not None and getattr(g, "expires_wall", None) is not None                 and float(g.expires_wall) < float(now):
            problems.append("A5_GRANT_EXPIRED")
        self.audit_n += 1
        aid = "chk-%03d" % self.audit_n
        self.audits.append({"audit_id": aid, "t": round(now, 4),
                            "action": action, "problems": problems,
                            "verdict": "VIOLATION" if problems else "PASS"})
        rt.log.write("R4_COMPLIANCE", source="local", check_id=aid,
                     action=action, problems=problems,
                     verdict="VIOLATION" if problems else "PASS")
        if problems:
            rt.log.write("R4_COMPLIANCE_VIOLATION", source="local", check_id=aid,
                         problems=problems)
            self._request_stop(now, "COMPLIANCE: %s" % ",".join(problems), "local")

    # ───────────── 控制面：暂停 / 会诊 / 恢复 ───────────── #
    def _apply_control(self, action, rep, now):
        """PAUSE / CONSULT / RESUME / REVIEW 的执行入口。

        返回 True 表示"状态确实变了"，由调用方决定是否记进控制历史。
        不碰几何，只改"能不能动"。
        """
        rt = self.rt
        _did = False
        if action == "PAUSE":
            _did = self._apply_pause(now, rep)
        elif action == "CONSULT":
            _did = self._apply_consult(now, rep)
        elif action == "RESUME":
            _did = self._apply_resume(now, rep)
        elif action == "REVIEW":
            # REVIEW 也在这里兜住：任何术式都必须能转人工，不该依赖某个包恰好
            # 声明了它（`allowed_actions` 一律放行 REVIEW，执行入口也必须一律在）。
            self._act_review(now, rep)
            _did = True
        rt.log.write("R4_CONTROL", source="orchestrator", action=action,
                     applied=bool(_did), paused=self.paused,
                     in_consult=bool(self.consult),
                     reason=str((rep or {}).get("reason") or "")[:120])
        return _did

    def _apply_pause(self, now, rep):
        """喊停：撤销运动授权、冻结动作，但观测照常。返回是否真的进入暂停。"""
        rt = self.rt
        if rt.auth.stop_latched():
            # 已经停机锁了：那是"出事了"，不是"想一想"。不能再降级成可自恢复的暂停。
            rt.log.write("R4_PAUSE_REJECTED", source="orchestrator",
                         reason="STOP_LATCHED")
            return False
        if self.paused:
            rt.log.write("R4_PAUSE_IGNORED", source="orchestrator",
                         reason="ALREADY_PAUSED")
            return False
        _cap = int(getattr(rt.cfg, "max_pauses", 3) or 3)
        if self.n_pause >= _cap:
            rt.log.write("R4_PAUSE_BUDGET_EXHAUSTED", source="orchestrator",
                         n=self.n_pause, cap=_cap,
                         detail="暂停次数用尽，只能转人工")
            self.outcome = "review"
            rt.auth.phase = "LOCKED"
            return False
        self.n_pause += 1
        self.paused = True
        self.pause_t0 = float(now)
        _cap_s = float(getattr(rt.cfg, "pause_max_s", 60.0) or 60.0)
        self.pause_deadline = float(now) + _cap_s
        rt.auth.pause((rep or {}).get("reason") or "总控喊停", now)
        rt.log.write("R4_PAUSE", source="orchestrator", n=self.n_pause,
                     reason=str((rep or {}).get("reason") or "")[:160],
                     from_phase=getattr(rt.auth, "_paused_from", "?"),
                     seg_aborted=bool(getattr(rt.auth, "_paused_had_seg", False)))
        # ★ 这里**不能**再调 `_hold()`：它会把 auth.phase 写成 "HOLD"，
        #   把刚设上的 PAUSED 冲掉。后果不是"看不出来"，而是下一次 RESUME 会发现
        #   授权侧不在暂停态，按 AUTH_NOT_PAUSED 直接转人工——暂停变成一次终止。
        #   撤销授权由 `auth.pause()` 自己做了，_hold 在这里没有任何额外作用。
        return True

    def _apply_consult(self, now, rep):
        """会诊：暂停期内点名要意见。会诊本身不推进流程，只收意见。

        ★ 同一轮暂停里**再次** CONSULT 是"追加"，不是新开一张单。
          旧实现每次 new 一张并把上一张标成 closed，于是：
          模型第一问发出后，专员回话是在**旧单**名下的，新单一开、旧单关闭，
          回执全被丢掉，模型看到 replies 永远为空，只好一直再问，直到暂停超时
          （实测 api1：consult-02/03 各开一次，`sent` 两次都是空，60 s 后转人工）。
        """
        rt = self.rt
        if not self.paused:
            rt.log.write("R4_CONSULT_REJECTED", source="orchestrator",
                         reason="NOT_PAUSED")
            return False
        roles = [r for r in (rep.get("roles") or ("align", "recheck"))
                 if r in ("align", "recheck", "vision")]
        if not roles:
            roles = ["align", "recheck"]
        _q = str(rep.get("reason") or "")[:200]
        _max_ask = int(getattr(rt.cfg, "max_consults_per_pause", 3) or 3)

        c = self.consult
        if c is not None and not c.get("closed"):
            # —— 追加 ——
            if len(c.get("asks") or []) >= _max_ask:
                rt.log.write("R4_CONSULT_BUDGET_EXHAUSTED", source="orchestrator",
                             consult_id=c.get("id"), asks=len(c.get("asks") or []),
                             cap=_max_ask)
                return False
            c.setdefault("asks", []).append(_q)
            new_roles = [r for r in roles if r not in (c.get("roles") or [])]
            c["roles"] = list(c.get("roles") or []) + new_roles
            self._extend_pause(now, c.get("id"))
        else:
            # —— 新开 ——
            self.n_consult += 1
            c = {"id": "consult-%02d" % self.n_consult,
                 "at": round(float(now), 3), "question": _q, "asks": [_q],
                 "roles": list(roles), "replies": {},
                 "focus": rep.get("focus"), "closed": False}
            self.consult = c
            self._extend_pause(now, c["id"])

        if "vision" in c["roles"]:
            self.vision_wanted = True
        _sent = []
        for role in c["roles"]:
            if role == "vision":
                continue               # 视觉走自己的异步通道（vision_wanted）
            if self.role_jobs.get(role) is not None or self.records.get(role):
                continue               # 已有在途：它落地后下一轮会自动带上会诊问题
            self._role_request(role, now)
            _sent.append(role)
        _pending = [r for r in c["roles"] if r not in (c.get("replies") or {})]
        rt.log.write("R4_CONSULT_EXTEND" if c.get("asks")[:-1] else "R4_CONSULT_OPEN",
                     source="orchestrator", consult_id=c["id"],
                     roles=list(c["roles"]), sent=_sent, pending=_pending,
                     n_asks=len(c["asks"]), question=_q[:100])
        self._hold(now, "暂停中：向专员要意见")
        return True

    def _extend_pause(self, now, consult_id):
        """会诊活动给暂停续命，但总时长封顶——别让"一直在商量"变成"永远不停"。

        模型一轮往返 6–13 s，一次会诊光发出去就要十几秒；60 s 的固定窗口
        在会诊还没收齐时就到点了（实测 api1：pause_s=60.17 直接转人工）。
        """
        rt = self.rt
        if not self.paused:
            return
        _cap_s = float(getattr(rt.cfg, "pause_max_s", 60.0) or 60.0)
        _hard = float(self.pause_t0) + 2.0 * _cap_s          # 最多翻倍
        _add = max(10.0, _cap_s / 4.0)
        _cur = float(getattr(self, "pause_deadline", None) or
                     (float(self.pause_t0) + _cap_s))
        self.pause_deadline = min(_cur + _add, _hard)
        rt.log.write("R4_PAUSE_EXTENDED", source="local", consult_id=consult_id,
                     deadline_in_s=round(self.pause_deadline - float(now), 2),
                     hard_cap_s=round(_hard - float(now), 2))

    def _apply_resume(self, now, rep):
        """复盘后继续。返回是否真的恢复了。"""
        rt = self.rt
        if not self.paused:
            rt.log.write("R4_RESUME_IGNORED", source="orchestrator",
                         reason="NOT_PAUSED")
            return False
        if rt.auth.phase != "PAUSED":
            # 授权侧已经不在暂停态（例如停机锁或换图把它推走了）：
            # 这时不能再冒充"暂停中恢复"，只能转人工。
            rt.log.write("R4_RESUME_REFUSED", source="orchestrator",
                         reason="AUTH_NOT_PAUSED", phase=rt.auth.phase)
            self.paused = False
            self.flow.paused = False
            self.outcome = "review"
            return False
        if not rt.auth.resume(now, (rep or {}).get("reason") or ""):
            # 暂停期间有段被中止：现场必须人工确认，不能自己解封。
            rt.log.write("R4_RESUME_REFUSED", source="orchestrator",
                         reason="SEGMENT_ABORTED_DURING_PAUSE",
                         detail="暂停期间有段被中止，必须人工确认")
            self.paused = False
            self.flow.paused = False
            self.outcome = "review"
            return False
        self.paused = False
        self.pause_total_s += max(0.0, float(now) - float(self.pause_t0))
        if self.consult is not None:
            self.consult["closed"] = True          # 恢复即结案，别再挂给下一轮
        rt.log.write("R4_RESUME", source="orchestrator",
                     pause_s=round(float(now) - float(self.pause_t0), 2),
                     consult_id=(self.consult or {}).get("id"),
                     n_replies=len((self.consult or {}).get("replies") or {}),
                     reason=str((rep or {}).get("reason") or "")[:120])
        return True

    def _pause_watchdog(self, now):
        """喊停不能无限期：到期即转人工。

        到期时刻由 `pause_deadline` 决定：开局 = 现在 + pause_max_s，
        每次会诊按 `_extend_pause` 往后推，但总时长不超过两倍上限。
        """
        if not self.paused:
            return
        _cap_s = float(getattr(self.rt.cfg, "pause_max_s", 60.0) or 60.0)
        _dead = float(getattr(self, "pause_deadline", None)
                      or (float(self.pause_t0) + _cap_s))
        if float(now) > _dead:
            self.rt.log.write("R4_PAUSE_TIMEOUT", source="local",
                              pause_s=round(float(now) - float(self.pause_t0), 2),
                              limit_s=round(_dead - float(self.pause_t0), 2),
                              n_consults=int(getattr(self, "n_consult", 0)),
                              detail="暂停超时，转人工")
            self.pause_total_s += float(now) - float(self.pause_t0)
            self.paused = False
            self.flow.paused = False
            if self.consult is not None:
                self.consult["closed"] = True
            self.outcome = "review"
            self.rt.auth.phase = "LOCKED"

    def _apply_done(self, now, rep):
        """完成判据：**核心查共性，术式查个性**。

        核心只查三件与术式无关的事：停机锁、几何是否在带内、保持是否够久；
        再加一条"阶段图里每个必需阶段是否都被本地判过成功"。
        至于"这次手术还要满足什么才叫做完"，由术式包的 `terminal()` 回答。
        """
        rt = self.rt
        ok, why = True, "几何/保持满足"
        if getattr(self, "paused", False):
            ok, why = False, "暂停中：先复盘再声明完成"
        if rt.auth.stop_latched():
            ok, why = False, "本地已置停机锁"
        if not rt.in_band(now):
            ok, why = False, "不在误差带内"
        elif rt.hold_s < rt.cfg.limits.hold_s:
            ok, why = False, "保持 %.2f s 不足" % rt.hold_s
        # 图上走了捷径（align 直接到 done）时这里会拒绝
        if ok and getattr(self, "flow", None) is not None:
            _req = self.proc.required_nodes
            _miss = self.flow.completed(_req) if _req else []
            if _miss:
                ok, why = False, ("阶段图未按序完成，缺阶段：%s（已成功：%s）"
                                  % (",".join(_miss), ",".join(sorted(self.flow.succeeded))))
        if ok:
            ok, why = self.proc.terminal(self)
        if ok:
            self.outcome = "done"
            rt.auth.phase = "DONE"
            rt.log.write("R4_TASK_DONE", source="runtime", reason=str(why)[:120],
                         procedure=self.proc.id)
        else:
            rt.log.write("R4_DONE_DENIED", source="runtime", reason=str(why)[:160],
                         procedure=self.proc.id)
            self._hold(now, "完成条件不满足：%s" % why)

    # ───────── 动作执行入口（术式通过方法名声明，绑定在 __init__ 里做） ───────── #
    def _act_align(self, now, rep):
        if (rep or {}).get("source") == "local_continue":
            self._moved_grant = None
            self._align_step(now)
            return
        self._grant_align(now)

    def _succ_align_in_band(self, now, rep=None):
        return bool(self.rt.in_band(now))

    def _act_next_tunnel(self, now, rep):
        """双隧道跨骨切换：归档已完成隧道、切换至下一解剖隧道，并规划无碰避障弧线。"""
        rt = self.rt
        if not hasattr(rt.case, "has_more_tunnels") or not rt.case.has_more_tunnels():
            rt.log.write("TUNNEL_SWITCH_DENIED", source="control",
                         reason="NO_MORE_TUNNELS")
            return
        cur_t = rt.case.active_tunnel() or {}
        st_done = rt.track_state() or {}
        hit = dict(getattr(rt, "reached_snapshot", None) or {})
        rec_done = {
            "id": cur_t.get("id") or ("tunnel_%d" % (rt.case.cur_tunnel_idx + 1)),
            "bone": rt.case.active_bone(),
            "plan_mm": st_done.get("plan_mm"),
            "reached_depth_mm": hit.get("s_mm"),
            "reached_lateral_mm": hit.get("r_mm"),
            "reached_wall": hit.get("wall"),
            "withdraw_final_mm": st_done.get("s_mm"),
            "entry_proof": (rt.entry_proof or {}).get("request_id"),
            "completed_wall": round(float(now), 3),
        }
        if not hasattr(rt, "completed_tunnels") or rt.completed_tunnels is None:
            rt.completed_tunnels = []
        rt.completed_tunnels.append(rec_done)
        rt.case.advance_tunnel()
        # 清空单隧道临时状态，为第二条独立骨隧道做无污染初始化
        rt.reached_target = False
        rt.reached_snapshot = None
        rt.entry_proof = None
        rt.recheck = {"pending": False, "done": False, "request_id": None,
                      "after_wall": None, "batch_ids": [], "focus": None,
                      "verified": None}
        self.last_recheck_req = None
        self.latest["recheck"] = None
        self._proof_denied = None
        self._proof_geom = None
        rt.in_band_since = None
        rt.hold_s = 0.0
        rt.in_band_flag = False
        rt._align_prev_mm = None
        rt._align_stall = 0
        self._reset_grant_continue()
        self.active_avoid_plan = None
        self.avoid_wp_idx = 0
        self._moved_grant = None
        if rt.auth.grant is not None:
            rt.auth.release("TUNNEL_SWITCH", now, source="control")
        it_flex = float(getattr(getattr(rt.cfg, "motion", None),
                                "inter_tunnel_flex_deg", 0.0) or 0.0)
        if abs(it_flex) > 1e-6:
            rt.extra_knee_flex_deg = float(getattr(rt, "extra_knee_flex_deg", 0.0) or 0.0) + it_flex
        new_t = rt.case.active_tunnel() or {}
        new_bone = rt.case.active_bone()
        if getattr(self, "governance", None) is not None:
            self.governance.reset_tunnel_gates(new_t.get("id") or "default")
        _plan_sum = None
        self.candidate_avoid_plans = []
        self._avoid_plan_registry = {}
        self.active_avoid_plan = None
        try:
            _cands2 = self._prepare_align_candidates(now, force=True)
            if _cands2:
                _plan_sum = {
                    "n_candidates": len(_cands2),
                    "candidates": [c.to_summary() for c in _cands2],
                }
        except Exception as exc:
            rt.log.write("H4_OBSTACLE_PLAN_ERR", source="obstacle_planner",
                         error="%s: %s" % (type(exc).__name__, exc))
        # 跨隧道切换后立刻触发一次视觉 LLM 驾驶舱巡检，确保总控审批第二条隧道路径前看到现场视觉
        self._trigger_andon_vision(now, reason="TUNNEL_SWITCH:%s->%s" % (rec_done["id"], new_t.get("id")))
        self._tunnel_switched_idx = int(rt.case.cur_tunnel_idx)
        rt.log.write("TUNNEL_SWITCHED", source="control",
                     from_tunnel=rec_done["id"], to_tunnel=new_t.get("id"),
                     to_bone=new_bone, tunnel_idx=rt.case.cur_tunnel_idx,
                     n_tunnels=rt.case.n_tunnels(),
                     obstacle_candidates=_plan_sum)

    def _succ_tunnel_switched(self, now, rep=None):
        cur_i = int(getattr(self.rt.case, "cur_tunnel_idx", 0))
        return (int(getattr(self, "_tunnel_switched_idx", -1)) == cur_i and cur_i > 0)

    def _act_hold(self, now, rep):
        self._hold(now, "总控保持")

    def _succ_hold_elapsed(self, now, rep=None):
        return bool(self.rt.hold_s >= self.rt.cfg.limits.hold_s)

    def _act_reobserve(self, now, rep):
        rt = self.rt
        self.reobserve_n = getattr(self, "reobserve_n", 0) + 1
        budget = int(getattr(rt.cfg, "reobserve_budget", 6))
        if self.reobserve_n > budget:
            self.outcome = "timeout"
            rt.log.write("R4_RECHECK_BUDGET_EXHAUSTED", source="runtime",
                         reobserve_requests=self.reobserve_n, budget=budget,
                         pending_recheck=(self.last_recheck_req or {}).get("request_id"))
            return
        self._request_recheck(now, "总控请求复观",
                              mode=((rep or {}).get("mode") or "NEXT_SYNC_PAIR"))

    def _succ_recheck_done(self, now, rep=None):
        # 复观未完成时是"进行中"，不是失败：判失败会立刻退到回退节点
        return True if self.rt.recheck.get("done") else None

    def _act_verify_entry(self, now, rep):
        self._verify_entry(now)

    def _succ_entry_proof_ready(self, now, rep=None):
        if self.rt.entry_proof is not None:
            return True
        # 本地几何明确否定过 ⇒ 这次复核**失败**（走 on_fail 去复观/重对齐），
        # 不是"还在等进行中"。恒返回 None 会让 VERIFY 节点永远原地打转。
        if getattr(self, "_proof_denied", None):
            return False
        return None

    def _act_entry(self, now, rep):
        self._entry_step(now)

    def _succ_entry_reached(self, now, rep=None):
        st = self.rt.track_state()
        tol = self.rt.cfg.limits.depth_tol_mm
        return True if (st and abs(st["s_mm"]) <= tol) else None

    def _act_feed(self, now, rep):
        self._feed_step(now)

    def _succ_feed_reached(self, now, rep=None):
        return True if self.rt.reached_target else None

    def _act_withdraw(self, now, rep):
        self._withdraw_step(now)

    def _succ_withdraw_reached(self, now, rep=None):
        st = self.rt.track_state()
        if not st:
            return None
        pol = self._node_policy("WITHDRAW")
        target_s = (float(pol["stop_at_s_mm"])
                    if pol["stop_at_s_mm"] is not None
                    else -float(self.rt.case.approach_m) * 1000.0)
        tol = self.rt.cfg.limits.withdraw_tol_mm
        return True if st["s_mm"] <= target_s + tol else None

    def _act_done(self, now, rep):
        self._apply_done(now, rep)

    def _succ_done_settled(self, now, rep=None):
        return (self.outcome == "done")

    def _act_review(self, now, rep):
        self._hold(now, "总控转人工复核")
        self.outcome = "review"
        self.rt.auth.phase = "LOCKED"
        self.rt.log.write("R4_REVIEW", source="orchestrator",
                          reason=str((rep or {}).get("reason") or "")[:120])

    def _succ_review_requested(self, now, rep=None):
        return (self.outcome == "review")

    def _ensure_grant(self, now, phase):
        """隧道动作也要授权。缺授权就不提交段——否则只会在执行器里拿到 NO_GRANT。"""
        rt = self.rt
        if getattr(self, "paused", False):
            # 暂停期不签授权。授权层也会拒（reason=PAUSED），这里先挡一道，
            # 让日志里出现的是"因为暂停"，而不是一连串授权拒绝。
            rt.log.write("R4_GRANT_DENIED", source="authority", phase=phase,
                         reason="PAUSED")
            return False
        _g = rt.auth.grant
        if _g is not None:
            _gp = str(getattr(_g, "phase", "") or "").upper()
            if _gp == str(phase).upper():
                # ★ 阶段对了还不够：授权**剩余寿命要够跑完一段**。
                #   旧实现只要阶段相同就复用，于是从签发起一直用到快过期——
                #   段刚起步就撞 GRANT_EXPIRED，中途停住（实测 api4 seg 43、
                #   tun19 seg 15/40/46 全部是这么撞的：180 步里跑到 170 就断）。
                #   这里提前续签，代价只是多签一张纸，收益是段不再"跑一半"。
                _left = float(getattr(_g, "expires_wall", now)) - float(now)
                _need = max(1.0, float(getattr(rt.cfg, "segment_max_s", 6.0) or 6.0))
                _need = _need * 1.2
                if _left >= _need:
                    return True
                rt.log.write("GRANT_TOO_SHORT", source="control", phase=phase,
                             grant_id=getattr(_g, "grant_id", None),
                             left_s=round(_left, 3), need_s=round(_need, 3))
                rt.auth.release("TTL_TOO_SHORT:%.2fs<%.2fs" % (_left, _need), now,
                                source="control")
                _g = None
            else:
                # ★ 阶段不匹配就换授权，不能"有授权就复用"。
                #   旧写法只判 `grant is not None`，于是撤回拿着 feed 授权去提交，
                #   每次都以 KIND_PHASE_MISMATCH 被拒，直到旧授权 TTL 到期才放行
                #   （实测 tun8：首次撤回被拒到首次提交隔了 29.3 s）。
                rt.auth.release("PHASE_SWITCH:%s->%s" % (_gp or "?", phase), now,
                                source="control")
                rt.log.write("GRANT_RELEASED_FOR_PHASE", source="control",
                             had=_gp, want=str(phase).upper())
        res = rt.auth.new_decision({"intent_id": "h6-%s-%d" % (phase, len(self.decisions)),
                                    "phase": phase}, now, rt.pose,
                                   rt.last_capture_wall)
        if not res.get("ok"):
            rt.log.write("R4_GRANT_DENIED", source="authority", phase=phase,
                         reason=res.get("reason"))
            return False
        # 授权事件只由 Authority 写一条（`GRANT_ISSUED`）。控制器这里只记"我拿到了"，
        # 否则同一次签发会在事件流里出现两条，按 grant_id 对账时对不上（审查 P2-11）。
        rt.log.write("R4_GRANT_READY", source="control", phase=phase,
                     grant_id=getattr(rt.auth.grant, "grant_id", None))
        return True

    def _entry_step(self, now):
        """从骨外接近点沿已验证轴线定位到入口。

        按段推进（默认 10 mm），不是一次走完 150 mm。
        实测：一次走 150 mm 时机械臂大幅移动会遮住标识物，三角化连续失败，
        位姿一路变旧（最大 11.2 s），之后的授权全被 POSE_TOO_OLD 拒掉。
        """
        rt = self.rt
        pose = rt.pose
        if pose is None or pose.R is None:
            return
        st = rt.track_state()
        if st is None:
            return
        lim = rt.cfg.limits
        s_now = st["s_mm"]
        if abs(s_now) <= float(lim.depth_tol_mm):
            return
        if not self._ensure_grant(now, "ENTRY"):
            return
        pol = self._node_policy("ENTRY")
        # 骨外接近走廊（s_now <= 0）可采用策划者声明的骨外步长（受 extra_bone_seg_max_mm 夹紧）；
        # 若针尖意外过冲到骨内（s_now > 0），一律夹紧到骨内细步长 feed_seg_mm。
        seg_lim = (float(pol["seg_mm"])
                   if (s_now <= 0.0 and pol["seg_mm"] is not None)
                   else float(lim.feed_seg_mm))
        _d_scale = (self.governance.effective_step_scale()
                    if (getattr(self, "enable_dynamic_delegation", True)
                        and getattr(self, "governance", None) is not None) else 1.0)
        if _d_scale < 0.999:
            seg_lim = max(float(getattr(lim, "min_feed_step_mm", 0.5) or 0.5), seg_lim * _d_scale)
        step = min(seg_lim, abs(s_now))
        target_s = 0.0 if abs(s_now) <= step else s_now + (step if s_now < 0 else -step)
        p = st["entry_B"] + target_s / 1000.0 * st["dir_B"]
        if getattr(self, "shield_enabled", True) and getattr(self, "shield", None) is not None:
            _fv, p = self.shield.filter_segment("entry", p, st["dir_B"], st, lim)
            if _fv.decision == "BLOCK":
                self._last_shield_blocked = True
                rt.log.write("H4_CBF_SEGMENT_BLOCKED", source="shield", kind="entry",
                             violated=_fv.violated, margins=_fv.margins)
                self._hold(now, "H4 CBF 拦截入口段：%s" % _fv.reason)
                return
            if _fv.decision == "PROJECT_CLAMP":
                rt.log.write("H4_CBF_SEGMENT_CLAMPED", source="shield", kind="entry",
                             clamped=_fv.clamped_target, margins=_fv.margins)
        rt._submit_and_run(p, st["dir_B"], pose, now, kind="entry",
                           feed_mm=abs(step))
        rt.log.write("ENTRY_SEGMENT", source="control", from_mm=round(s_now, 3),
                     to_mm=round(target_s, 3), r_mm=st["r_mm"],
                     seg_mm=round(seg_lim, 3), zone=pol["zone"],
                     delegation=(self.governance.effective_level if getattr(self, "governance", None) else "L4"),
                     step_scale=_d_scale)

    def _verify_entry(self, now):
        """入口复核：证据帧须晚于复观请求**和最近一次运动结束**。

        满足即建立一次性凭证；不满足就发起一次复观。
        """
        rt = self.rt
        ver = rt.recheck.get("verified") or {}
        cap = ver.get("evidence_capture_wall")
        last = rt.last_motion_end_wall
        fresh = (rt.recheck.get("done") and cap is not None
                 and (last is None or float(cap) > float(last)))
        # ★ 凭证必须绑定**证据自己的**版本，不是"取凭证那一刻的运行版本"。
        #   旧写法写的是当前版本：配准从 v1 升到 v2 后，用 v1 位姿采到的复核
        #   会被签成 v2 凭证，然后用 v1 位姿提交 feed（审查 P0-1）。
        _ver_v = ver.get("reg_version")
        _ver_c = ver.get("calib_rev", getattr(rt.scene, "calib_rev", None))
        if fresh and (_ver_v is not None
                      and int(_ver_v) != int(rt.auth.reg_version)):
            rt.log.write("ENTRY_PROOF_STALE", source="control",
                         evidence_reg=_ver_v, now_reg=rt.auth.reg_version,
                         reason="证据版本与当前配准不一致")
            fresh = False
        # ★ 进给会话进行中不要重新武装入口复核：新的 proof 带 consumed=False，
        #   下一段的"新运动即注销"规则会立刻把它作废，进给就此断掉
        #   （实测 tun3：深度停在 7.94 mm，之后每轮 FEED_DENIED / NO_ENTRY_PROOF）。
        # ★ 不再"重新武装时保留旧凭证"：凭证的生死交给 `_move()` 按运动种类判
        #   （feed/withdraw 保留，其余注销）。在这里特判会把已消费的旧凭证救回来，
        #   于是重新对齐之后复核节点直接成功（审查 P0-1）。
        # ★ 签凭证之前必须核**本地几何**：证据说的是"这一刻针尖在哪、朝哪"，
        #   而凭证一旦签出就会支持后续全部进给段。旧实现只核"证据晚于最近一次
        #   运动结束"和版本，朝向/横向读的是模型回包里 `axis_deg`/`lateral_mm`
        #   两个字段——它们根本不在此刻的路径上产生，等于没核（复审第四轮 §3）。
        if fresh:
            _st = rt.track_state()
            _ang, _ang_why = self._axis_dev_deg(_st)
            _lat_mm = None if _st is None else float(_st["r_mm"])
            _ang_tol = float(rt.cfg.limits.follow_tol_deg)
            _lat_tol = float(rt.cfg.limits.lateral_tol_mm)
            _why = ""
            if _st is None:
                _why = "NO_TRACK_STATE"
            elif _ang is None:
                _why = _ang_why or "AXIS_INVALID"
            elif _ang > _ang_tol:
                _why = "AXIS(%.2f>%.2f)" % (_ang, _ang_tol)
            elif _lat_mm > _lat_tol:
                _why = "LATERAL(%.2f>%.2f)" % (_lat_mm, _lat_tol)
            self._proof_geom = {"axis_deg": None if _ang is None else round(_ang, 3),
                                "axis_tol_deg": _ang_tol,
                                "lateral_mm": None if _lat_mm is None
                                else round(_lat_mm, 3),
                                "lateral_tol_mm": _lat_tol,
                                "axis_src": ("local" if _ang is not None
                                             else _ang_why),
                                "at_wall": round(float(now), 4), "why": _why}
            if _why:
                rt.log.write("ENTRY_PROOF_DENIED_GEOMETRY", source="control",
                             reason=_why, request_id=ver.get("request_id"),
                             **self._proof_geom)
                self._proof_denied = {"reason": _why, "at_wall": round(float(now), 4)}
                if getattr(self, "recovery_enabled", True) and getattr(self, "recovery", None):
                    _rplan = self.recovery.diagnose({
                        "proof_denied": self._proof_denied,
                        "s_mm": (None if _st is None else _st.get("s_mm")),
                        "stop_latched": rt.auth.stop_latched(),
                    })
                    rt.log.write("H4_RECOVERY_PLAN", source="recovery", **_rplan)
                self._hold(now, "入口复核：本地几何不满足（%s）" % _why)
                return
        if fresh:
            rt.entry_proof = {"request_id": ver.get("request_id"),
                              "evidence_capture_wall": cap,
                              "last_motion_end_wall": last,
                              "at_wall": round(now, 4), "consumed": False,
                              # 绑证据自己的版本，不写运行时当前值
                              "reg_version": (int(_ver_v) if _ver_v is not None
                                              else int(rt.auth.reg_version)),
                              "calib_rev": _ver_c,
                              "evidence_batch": ver.get("evidence_batch_id"),
                              "axis_deg": (self._proof_geom or {}).get("axis_deg"),
                              "lateral_mm": (self._proof_geom or {}).get("lateral_mm"),
                              # 凭证里的角度/横偏来自**本地实测**，不是模型回包字段：
                              # `axis_deg`/`lateral_mm` 此前取的是 `ver.get(...)`，
                              # 而这两个键在这条路径上根本没有人写（复审第四轮 §3）。
                              "geom_src": "local"}
            self._proof_denied = None
            rt.log.write("ENTRY_PROOF_READY", source="control",
                         request_id=ver.get("request_id"), capture_wall=cap,
                         last_motion_end_wall=last)
            return
        if ver:
            rt.log.write("ENTRY_PROOF_STALE", source="control",
                         capture_wall=cap, last_motion_end_wall=last,
                         reason="证据不晚于最近运动结束")
        self._request_recheck(now, "入口复核", mode="IMMEDIATE_PAIR")

    def _prereq_ok(self, action):
        """分派前的硬前置：本节点声明的 `pre` 是否都已由本地判过成功。

        只对**运动**动作生效。观察类动作（REOBSERVE/VERIFY/HOLD/DONE）不作要求：
        它们本身就是"去看看再说"，卡住它们反而会让流程无法自愈。
        返回 (ok, missing_node_ids)。
        """
        _act = str(action or "").upper()
        if _act not in ("ALIGN", "ENTRY", "FEED", "WITHDRAW"):
            return True, []
        node = self.flow.node() or {}
        pre = [str(x) for x in (node.get("pre") or [])]
        if not pre:
            return True, []
        miss = [p for p in pre if p not in self.flow.succeeded]
        return (not miss), miss

    def _axis_dev_deg(self, st):
        """实测器械轴与**计划轴**的夹角（度）。返回 (ang, why)；why 非空表示读数不可用。

        三件事必须一起成立，否则"夹角"这个数没有意义：
          ① 世界系读数 → 基座系用 `R @ d`（不是 `R.T`，见 `h3_run.dir_world_to_base`）；
          ② 向量有限、可归一化；
          ③ 计划轴 `st["dir_B"]` 也在（轨道状态没建立时无从比较）。

        ★ 旧实现把 ①②③ 全写成"不满足就跳过这段判据"，于是零向量与 NaN 读数
          都能把整条朝向约束**取消掉**，而不是让它失败（复审第四轮 §3）。
        """
        try:
            _ax_W = self.rt.execu.tip_axis()
        except Exception as exc:
            return None, "AXIS_READ_FAILED(%s)" % type(exc).__name__
        _ax_B, _why = self.rt.dir_world_to_base(_ax_W)
        if _ax_B is None:
            return None, _why or "AXIS_INVALID"
        _plan = None if st is None else st.get("dir_B")
        if _plan is None:
            return None, "PLAN_AXIS_MISSING"
        _p = np.asarray(_plan, float).reshape(3)
        _pn = float(np.linalg.norm(_p))
        if not np.isfinite(_pn) or _pn < 1e-9:
            return None, "PLAN_AXIS_DEGENERATE"
        _cos = float(np.clip(float(_ax_B @ (_p / _pn)), -1.0, 1.0))
        _ang = float(np.degrees(np.arccos(_cos)))
        if not np.isfinite(_ang):
            return None, "AXIS_ANGLE_NOT_FINITE"
        return _ang, ""

    def _feed_step(self, now):
        """按段进给：目标 = 入口 + (s + step)·u，step 受段长与制动余量限制。"""
        rt = self.rt
        st = rt.track_state()
        pose = rt.pose
        if st is None or pose is None or pose.R is None:
            return
        lim = rt.cfg.limits
        plan = st["plan_mm"]
        remain = plan - st["s_mm"]
        _tol = float(lim.depth_tol_mm)
        _brake = float(lim.feed_brake_margin_mm)
        _lat = float(lim.lateral_tol_mm)
        _r = float(st["r_mm"])
        _ang_tol = float(lim.follow_tol_deg)
        # 朝向判据每段算一次，供"达靶"与"放行"两处共用同一份读数。
        _ang, _ang_why = self._axis_dev_deg(st)
        # ★ "停止继续进给"和"达靶成功"是**两个结论**，不能用一个 `remain <= tol` 同时表达。
        #   旧写法先记达靶再走横向判据，于是：
        #     ① 超深（比计划深 10 mm）也算达靶；
        #     ② 到深度但横偏 3 mm，也先把 reached_target 置真。
        #   两组都能过终态判据（撤回后横偏又被拉回来了），等于把"偏着打到底"记成成功。
        if remain < -_tol:
            rt.log.write("FEED_OVER_DEPTH", source="control",
                         s_mm=st["s_mm"], plan_mm=plan, over_mm=round(-remain, 3),
                         depth_tol_mm=_tol, r_mm=round(_r, 3))
            self.bus.warn({"kind": "DEPTH_OVERSHOOT",
                           "reason": "进给超深 %.2f mm（s=%.2f，计划 %.2f）"
                                     % (-remain, st["s_mm"], plan),
                           "evidence_ids": []},
                          now, source="control",
                          fingerprint="control|DEPTH_OVERSHOOT",
                          severity="blocking", affects=[])
            self._hold(now, "进给超深：停止并转人工")
            return
        if remain <= _tol:
            if _r > _lat:
                rt.log.write("FEED_OFF_AXIS_AT_TARGET", source="control",
                             s_mm=st["s_mm"], plan_mm=plan, r_mm=round(_r, 3),
                             lateral_tol_mm=_lat)
                self.bus.warn({"kind": "LATERAL_DEVIATION",
                               "reason": "到达计划深度时横向偏差 %.2f mm 超过门限 %.2f mm"
                                         % (_r, _lat),
                               "evidence_ids": []},
                              now, source="control",
                              fingerprint="control|LATERAL_DEVIATION",
                              severity="blocking", affects=[])
                self._hold(now, "到达深度但横向超限：不算达靶")
                return
            # ★ 朝向同样是"这个靶算不算数"的组成部分。旧实现把朝向判据写在
            #   `remain <= tol` 的 return **之后**，于是"针尖正好在计划终点、
            #   器械却与计划轴垂直"会直接写入 FEED_TARGET_REACHED
            #   ——达靶标志成立，而整段进给没有一次看过朝向（复审第四轮 §3）。
            if _ang is None or _ang > _ang_tol:
                rt.log.write("FEED_AXIS_AT_TARGET", source="control",
                             s_mm=st["s_mm"], plan_mm=plan,
                             axis_deg=None if _ang is None else round(_ang, 3),
                             tol_deg=_ang_tol, why=_ang_why or "朝向超限",
                             reached_target=False)
                self.bus.warn({"kind": "AXIS_DEVIATION",
                               "reason": ("到达计划深度但朝向不可用（%s）" % _ang_why
                                          if _ang is None else
                                          "到达计划深度时器械轴偏离计划轴 %.2f°（容差 %.2f°）"
                                          % (_ang, _ang_tol)),
                               "evidence_ids": []},
                              now, source="control",
                              fingerprint="control|AXIS_DEVIATION",
                              severity="blocking", affects=[])
                self._hold(now, "到达深度但朝向不满足：不算达靶")
                return
            rt.reached_target = True
            # 达靶那一刻的实测值单独留一份：结束后 `depth_mm` 会变成撤回后的负值，
            # 两者混在一起看会以为"达靶深度是 -148.969 mm"（审查 P2-14）。
            rt.reached_snapshot = {"s_mm": st["s_mm"], "r_mm": round(_r, 3),
                                   "plan_mm": plan, "wall": round(float(now), 4),
                                   # 达靶那一刻的实测夹角一并留档：复核"这个靶算不算数"
                                   # 的时候要看得见当时的朝向（复审第四轮 §3）。
                                   "axis_deg": None if _ang is None else round(_ang, 3),
                                   "axis_tol_deg": _ang_tol,
                                   "axis_src": ("local" if _ang is not None
                                                else _ang_why)}
            rt.log.write("FEED_TARGET_REACHED", source="control",
                         s_mm=st["s_mm"], plan_mm=plan, r_mm=round(_r, 3),
                         lateral_tol_mm=_lat, depth_tol_mm=_tol,
                         axis_deg=None if _ang is None else round(_ang, 3),
                         axis_tol_deg=_ang_tol, grant_needed=False)
            return
        # ★ 横向偏差必须在**段与段之间**就拦住。
        #   设计书把"骨内风险"交给横向偏差 + 深度容差 + 入口复核三条判据，
        #   但改造前 `r_mm` 只出现在 FEED_SEGMENT 的日志和终态 `terminal()` 里——
        #   等手术做完才判"偏了 3 mm"，那时隧道已经打歪了。
        #   穿透类动作又不走骨外间隙约束（见 h3_exec，否则永远进不去），
        #   所以这一段是骨内唯一的过程性硬闸。
        if _r > _lat:
            rt.log.write("FEED_LATERAL_ABORT", source="control",
                         r_mm=round(_r, 3), tol_mm=_lat, s_mm=st["s_mm"],
                         why="横向偏差超限，拒绝继续进给")
            # ★ source 必须是 control，不能用 executor：
            #   `_handle_anomaly` 收到"本轮异常 NONE"时会把**所有 executor 告警**销掉，
            #   而这条是本地每段实测的几何事实，跟模型这一轮的异常判断无关；
            #   挂在 executor 下会被一次 NONE 误销，条件还在、单子却关了。
            self.bus.warn({"kind": "LATERAL_DEVIATION",
                           "reason": "横向偏差 %.2f mm 超过门限 %.2f mm（s=%.2f mm）"
                                     % (_r, _lat, st["s_mm"]),
                           "evidence_ids": []},
                          now, source="control",
                          fingerprint="control|LATERAL_DEVIATION",
                          severity="blocking", affects=[])
            self._hold(now, "横向偏差超限：停止进给")
            return
        # 回到容差内即销账——闭环的判据也是本地的，不等超时。
        _closed = self.bus.resolve_where(
            lambda w: w.get("kind") == "LATERAL_DEVIATION", now, "LATERAL_OK")
        if _closed:
            rt.log.write("R4_WARN_CLOSED", source="local", n=_closed,
                         reason="LATERAL_OK", r_mm=round(_r, 3), tol_mm=_lat)
        # ★ 朝向也必须查。旧实现四处判据（入口位置、复核时刻、进给横向、终态角度）
        #   没有一处看"器械轴与计划轴的夹角"，于是针尖正好在入口、器械却与计划轴
        #   垂直时，首段进给照样提交（审查 P0-2）。夹角用实测轴对计划轴，
        #   容差沿用 follow_tol_deg（与终态判据同源）。
        # ★ 判据"不成立"和"读数不可用"必须都靠**拒绝**来表达。
        #   旧写法 `if _ax_B is not None and _an > 0:` 把零向量、NaN 都归进"没有读数"
        #   这一类，然后整段判据被跳过——两种无效输入都提交了进给段（复审第四轮 §3）。
        if _ang is None:
            rt.log.write("FEED_AXIS_ABORT", source="control", why=_ang_why or "AXIS_INVALID",
                         s_mm=st["s_mm"], axis_deg=None,
                         detail="朝向读数不可用，按拒绝处理而不是跳过判据")
            self.bus.warn({"kind": "AXIS_DEVIATION",
                           "reason": "器械朝向读数不可用（%s）" % (_ang_why or "-"),
                           "evidence_ids": []},
                          now, source="control",
                          fingerprint="control|AXIS_DEVIATION",
                          severity="blocking", affects=[])
            self._hold(now, "器械朝向读数不可用：停止进给")
            return
        if _ang > _ang_tol:
            rt.log.write("FEED_AXIS_ABORT", source="control",
                         axis_deg=round(_ang, 3), tol_deg=_ang_tol,
                         s_mm=st["s_mm"], why="器械朝向偏离计划轴，拒绝进给")
            self.bus.warn({"kind": "AXIS_DEVIATION",
                           "reason": "器械轴偏离计划轴 %.2f°（容差 %.2f°）"
                                     % (_ang, _ang_tol),
                           "evidence_ids": []},
                          now, source="control",
                          fingerprint="control|AXIS_DEVIATION",
                          severity="blocking", affects=[])
            self._hold(now, "器械朝向超限：停止进给")
            return
        if not self._ensure_grant(now, "FEED"):
            return
        proof = rt.entry_proof
        if proof is None:
            rt.log.write("FEED_DENIED", source="control", reason="NO_ENTRY_PROOF")
            self._hold(now, "进给缺少入口复核")
            return
        # ★ 凭证必须绑定配准版本：换了配准，旧的"针尖在入口、方向对"就不再成立，
        #   而旧凭证此前没有版本，换版后仍能支持进给（审查 P0-04）。
        _pv = proof.get("reg_version")
        if _pv is not None and int(_pv) != int(rt.auth.reg_version):
            rt.log.write("FEED_DENIED", source="control", reason="STALE_ENTRY_PROOF",
                         proof_reg=_pv, now_reg=rt.auth.reg_version)
            rt.entry_proof = None
            self._hold(now, "配准版本已变，入口凭证作废")
            return
        # ★ 凭证在**首段提交成功**之后才消费，且一个进给会话只消费一次。
        #   旧实现先置 consumed 再提交：首段被拒也照消费，还写出 FEED_SEGMENT；
        #   而连续多段又会把 n_consume 加到 2，被合规检查当成"凭证复用"要求停机。
        _session = proof.get("session_id")
        _need_consume = (not proof.get("consumed")) or (_session is None)
        # ★ 制动余量(2 mm) 大于达靶容差(0.5 mm) 时，落在这两个数之间就没有出路：
        #   `remain - brake_margin` 为负 → step=0 → 既不进给也不达靶，判定空转
        #   （架构审查 §3「进给和撤回的终止条件互相冲突」）。
        #   但**只**判 `remain <= brake` 还不够：remain 略大于 brake 时，
        #   `remain - brake` 是个 0.02 mm 量级的碎步——走完实测深度只动 0.019 mm，
        #   remain 几乎不变，于是以每段约 3 s 的节奏无限微进给
        #   （实测 tun6：75.592→75.611 mm 重复 50 次，直到运行预算耗尽）。
        #   所以制动区按"离制动余量已不足一个最小有效步长"来划，一次走完。
        _min_step = float(getattr(lim, "min_feed_step_mm", 0.5) or 0.5)
        _d_scale = (self.governance.effective_step_scale()
                    if (getattr(self, "enable_dynamic_delegation", True)
                        and getattr(self, "governance", None) is not None) else 1.0)
        if remain <= _brake + _min_step:
            step = remain
            rt.log.write("FEED_BRAKE_ZONE", source="control",
                         remain_mm=round(remain, 3), brake_margin_mm=_brake,
                         depth_tol_mm=_tol, min_step_mm=_min_step,
                         decision="FINAL_MOVE_IN_BRAKE_ZONE")
        else:
            # 进给默认**不**补偿：进给段被中途停掉会转复核（第四轮的规则），
            # 放大段长等于提高那种代价的发生概率。要开启就改 `seg_comp_apply`。
            _feed_cap = float(lim.feed_seg_mm)
            if _d_scale < 0.999:
                _feed_cap = max(_min_step, _feed_cap * _d_scale)
            step, _fwhy = rt.compensated_step_mm(
                "feed", min(_feed_cap, remain - _brake), remain - _brake)
        if step <= 1e-6:
            rt.log.write("FEED_STALL", source="control", remain_mm=round(remain, 3),
                         brake_margin_mm=_brake, depth_tol_mm=_tol,
                         why="剩余量既不在容差内也不在制动区内")
            return
        p = st["entry_B"] + (st["s_mm"] + step) / 1000.0 * st["dir_B"]
        if getattr(self, "shield_enabled", True) and getattr(self, "shield", None) is not None:
            _fv, p = self.shield.filter_segment("feed", p, st["dir_B"], st, lim)
            if _fv.decision == "BLOCK":
                self._last_shield_blocked = True
                rt.log.write("H4_CBF_SEGMENT_BLOCKED", source="shield", kind="feed",
                             violated=_fv.violated, margins=_fv.margins)
                self._hold(now, "H4 CBF 拦截进给段：%s" % _fv.reason)
                return
            if _fv.decision == "PROJECT_CLAMP":
                rt.log.write("H4_CBF_SEGMENT_CLAMPED", source="shield", kind="feed",
                             clamped=_fv.clamped_target, margins=_fv.margins)
        res = rt._submit_and_run(p, st["dir_B"], pose, now, kind="feed", feed_mm=step)
        if res is None:
            # 提交被拒：凭证不消费，状态可重试，并把"拒绝"单独记一笔
            rt.log.write("FEED_SUBMIT_REJECTED", source="control",
                         reason=rt.last_seg_reject, consumed=False,
                         from_mm=st["s_mm"], step_mm=round(step, 3))
            return
        rt.log.write("FEED_SEGMENT", source="control", from_mm=st["s_mm"],
                     to_mm=round(st["s_mm"] + step, 3), r_mm=st["r_mm"],
                     completed=bool(res.get("completed")),
                     delegation=(self.governance.effective_level if getattr(self, "governance", None) else "L4"),
                     step_scale=_d_scale)
        # `rt.entry_proof is proof`：段执行期间凭证若被换掉（重新武装），
        # 不能把"消费"记到已经被摘下来的旧对象上——那会得到 consumed=True 但
        # rt.entry_proof 是 None 的假象（实测 tun4 的真因之一）。
        if _need_consume and res.get("completed") and rt.entry_proof is proof:
            # 首段真的走完，才把入口凭证消费掉，并开一个进给会话。
            proof["consumed"] = True
            proof["consumed_wall"] = round(now, 4)
            proof["session_id"] = "feed-%d" % (int(proof.get("n_consume") or 0) + 1)
            proof["n_consume"] = int(proof.get("n_consume") or 0) + 1
            rt.log.write("ENTRY_PROOF_CONSUMED", source="control",
                         request_id=proof.get("request_id"),
                         capture_wall=proof.get("evidence_capture_wall"),
                         consumed_wall=round(now, 4),
                         session_id=proof["session_id"],
                         n_sessions=proof["n_consume"])

    def _withdraw_step(self, now):
        """受控撤回：**分段**退回骨外接近点（每段 ≤ withdraw_seg_mm）。

        旧实现一次把目标设到接近点，让关节空间插值走完 150 mm：
        段内针尖轨迹明显偏离直线（审查 P1-07 在 api3 第 34 段量到距首尾连线 8.6 mm），
        而且整段只有一个 SEGMENT_DONE，没有段级可观测性——
        进给有 11 段可以逐段查，撤回只有 3 段而且每段都是"一把梭"。
        """
        rt = self.rt
        pose = rt.pose
        if pose is None or pose.R is None:
            return
        if not self._ensure_grant(now, "WITHDRAW"):
            return
        t = rt.case.targets_ct()
        if t["approach"] is None:
            rt.log.write("WITHDRAW_DENIED", source="control", reason="CASE_PLAN_NOT_READY")
            self._hold(now, "撤回缺少可用的计划目标")
            return
        lim = rt.cfg.limits
        # ★ 与 target_now()/track_state() 同一个变换，不在这里另写一份（支持双骨独立位姿）。
        _Rb, _xb = (rt.pose_for_bone(pose) if hasattr(rt, "pose_for_bone") else (pose.R, pose.x))
        if _Rb is None:
            return
        if _Rb is pose.R and _xb is pose.x:
            T_B_CT = rt.bone_to_base(pose.R, pose.x)
        else:
            T_B_CT = rt.bone_to_base(_Rb, _xb)
        R_B_CT = T_B_CT[:3, :3]
        p_appr_B = R_B_CT @ t["approach"] + T_B_CT[:3, 3]
        d_B = R_B_CT @ t["dir"]
        # 撤回是"沿隧道退出去"，器械朝向仍朝前（+u），不是把工具转 180°。
        tip_B = rt.world_to_base(rt.execu.tip())
        delta = p_appr_B - tip_B
        along = float(delta @ d_B)          # <0 表示还在骨内（d 指向骨内）
        _tol = float(lim.withdraw_tol_mm)
        pol = self._node_policy("WITHDRAW")
        _s_now_mm = None
        if t.get("entry") is not None:
            _entry_B = R_B_CT @ t["entry"] + T_B_CT[:3, 3]
            _s_now_mm = float((tip_B - _entry_B) @ d_B) * 1000.0
        _rem_mm = abs(along) * 1000.0
        if pol["stop_at_s_mm"] is not None and _s_now_mm is not None:
            # 策划者拆分了骨内撤回子阶段（如 stop_at_s_mm=0.0 骨面出口）：只退至本节点边界
            _rem_mm = min(_rem_mm, float(_s_now_mm) - float(pol["stop_at_s_mm"]))
        if _rem_mm <= _tol * 0.25:
            return                          # 已到本节点边界，不再提交空段
        _base_seg = float(getattr(lim, "withdraw_seg_mm", 0.0) or lim.feed_seg_mm)
        if pol["seg_mm"] is not None:
            # 纵深防御：物理上仍在骨内（s > 0）时，无论节点如何声明都强夹紧到骨内段长
            _seg_nom = (min(float(pol["seg_mm"]), _base_seg)
                        if (_s_now_mm is not None and _s_now_mm > 0.0)
                        else float(pol["seg_mm"]))
        else:
            _seg_nom = _base_seg
        _d_scale = (self.governance.effective_step_scale()
                    if (getattr(self, "enable_dynamic_delegation", True)
                        and getattr(self, "governance", None) is not None) else 1.0)
        if _d_scale < 0.999:
            _seg_nom = max(float(getattr(lim, "min_feed_step_mm", 0.5) or 0.5), _seg_nom * _d_scale)
        # ★ 名义段长 10 mm 实际只兑现 8.47 mm ⇒ 段数由**兑现量**决定
        #   （225.8 mm 要走 27 段而不是 23 段）。按实测达成率把命令放大，
        #   使实走落在名义值上；补偿有上限，且永远不超过剩余距离。
        _cmd_mm, _why = rt.compensated_step_mm("withdraw", _seg_nom, _rem_mm)
        step = _cmd_mm / 1000.0
        if not str(_why).startswith("OFF"):
            rt.log.write("WITHDRAW_STEP_COMPENSATED", source="control",
                         nominal_mm=_seg_nom, cmd_mm=round(_cmd_mm, 3),
                         remain_mm=round(_rem_mm, 3), why=_why,
                         rate=round(rt.seg_rate("withdraw"), 3))
        # ★ 目标点取在**计划轴线**上（接近点 + d·剩余参数），不是"从当前针尖退一段"。
        #   沿当前针尖退会把已有的横向偏差原样带出去：实测 tun10 撤回后横偏从
        #   0.02 mm 涨到 1.37 mm，末端 dist=1.57 mm 顶到误差带上限，
        #   DONE 被"不在误差带内"拒掉。指向轴线上的点则能在退的同时纠偏。
        #   `along` 是 (接近点−针尖)·d，针尖在接近点"往里"的参数是它的相反数。
        new_param = (-along) - step
        p_tgt_B = p_appr_B + d_B * new_param
        if getattr(self, "shield_enabled", True) and getattr(self, "shield", None) is not None:
            _wst = rt.track_state() if hasattr(rt, "track_state") else None
            _fv, p_tgt_B = self.shield.filter_segment("withdraw", p_tgt_B, d_B, _wst, lim)
            if _fv.decision == "BLOCK":
                self._last_shield_blocked = True
                rt.log.write("H4_CBF_SEGMENT_BLOCKED", source="shield", kind="withdraw",
                             violated=_fv.violated, margins=_fv.margins)
                self._hold(now, "H4 CBF 拦截撤回段：%s" % _fv.reason)
                return
            if _fv.decision == "PROJECT_CLAMP":
                rt.log.write("H4_CBF_SEGMENT_CLAMPED", source="shield", kind="withdraw",
                             clamped=_fv.clamped_target, margins=_fv.margins)
        _spd = float(getattr(lim, "withdraw_speed_mm_s", 0.0) or 0.0) or None
        rt._submit_and_run(p_tgt_B, d_B, pose, now, kind="withdraw",
                           speed_mm_s=_spd)
        rt.log.write("WITHDRAW_SEGMENT", source="control",
                     along_mm=round(along * 1000.0, 3),
                     step_mm=round(step * 1000.0, 3), seg_mm=_seg_nom,
                     cmd_mm=round(_cmd_mm, 3),
                     speed_mm_s=_spd, zone=pol["zone"],
                     stop_at_s_mm=pol["stop_at_s_mm"])

    def _request_recheck(self, now, why="总控请求复观", mode="NEXT_SYNC_PAIR"):
        """建立一次复观请求（供 REOBSERVE 与入口复核共用）。

        `mode` 两种：
        · NEXT_SYNC_PAIR —— 等下一同步批次（默认，代价小）
        · IMMEDIATE_PAIR —— 按请求立即采一对（证据更新，但打断采集节奏）
        """
        rt = self.rt
        mode = str(mode or "NEXT_SYNC_PAIR").upper()
        if mode not in ("NEXT_SYNC_PAIR", "IMMEDIATE_PAIR"):
            mode = "NEXT_SYNC_PAIR"
        self._hold(now, why)
        self.latest["recheck"] = None
        cur = self.last_recheck_req or {}
        in_flight = bool(cur.get("request_id")) and not rt.recheck.get("done")
        if in_flight:
            req_id, after = cur["request_id"], cur.get("after_wall")
            rt.log.write("R4_RECHECK_REUSED", source="orchestrator",
                         request_id=req_id, after_wall=after)
        else:
            req_id, after = "req-%s-%03d" % ("recheck", self.step_n), round(now, 4)
        rt.recheck.update({"pending": True, "done": False, "request_id": req_id,
                           "after_wall": after, "batch_ids": [],
                           "focus": None, "mode": mode})
        self.last_recheck_req = {"request_id": req_id, "after_wall": after,
                                 "focus": None, "cams": list(rt.cfg.gate.cams),
                                 "reg_version": rt.auth.reg_version, "mode": mode,
                                 "opened_by": cur.get("opened_by") or req_id}
        rt.log.write("R4_RECHECK_REQUESTED", source="orchestrator",
                     request_id=req_id, after_wall=after, why=why, mode=mode)
        if mode == "IMMEDIATE_PAIR":
            # 立刻去拍，不等下一个采集周期；after_wall 用拍照后的时刻更严
            rt.capture_now("RECHECK_IMMEDIATE")
            self.last_recheck_req["after_wall"] = after
            rt.recheck["after_wall"] = after

    def _grant_align(self, now):
        rt = self.rt
        _g = rt.auth.grant
        if _g is not None:
            _gp = str(getattr(_g, "phase", "") or "").upper()
            _left = float(getattr(_g, "expires_wall", now)) - float(now)
            _need = max(1.0, float(getattr(rt.cfg, "segment_max_s", 6.0) or 6.0)) * 1.2
            if _gp == "ALIGN" and _left >= _need:
                # 复用有效 ALIGN 授权并允许走下一段，彻底消除 DUPLICATE_INTENT 刷屏
                self._moved_grant = None
                return
            rt.auth.release("ALIGN_REFRESH:%s" % (_gp or "?"), now, source="control")
        self._align_grant_seq = int(getattr(self, "_align_grant_seq", 0)) + 1
        res = rt.auth.new_decision(
            {"intent_id": "r4-align-%d-%d" % (len(self.decisions), self._align_grant_seq),
             "phase": "ALIGN"}, now, rt.pose, rt.last_capture_wall,
        )
        if not res.get("ok"):
            rt.log.write("R4_ALIGN_DENIED", source="authority", reason=res.get("reason"))
        else:
            self._moved_grant = None

    def _hold(self, now, why):
        self._reset_grant_continue()
        if self.rt.auth.grant is not None:
            self.rt.auth.revoke(why, now, source="r4")
        # 暂停期不许被"保持"改写阶段：HOLD 是运动阶段，PAUSED 是控制状态，
        # 两者混在一起会让 RESUME 找不到自己该回哪儿。
        if (not self.rt.auth.stop_latched()
                and self.rt.auth.phase != "PAUSED"):
            self.rt.auth.phase = "HOLD"

    def _align_step(self, now):
        """一次授权走一段；支持底层无真值避障多航点弧线跟随与末端精对。"""
        rt = self.rt
        pose = rt.pose
        if pose is None or not pose.valid:
            return
        g = rt.auth.grant
        if g is None:
            return
        # 一次授权只允许一段：走完必须回一轮「专员判断 + 总控规划」或经合法 local_continue 再动。
        if getattr(rt.cfg, "one_move_per_grant", True) and getattr(self, "_moved_grant", None) == getattr(g, "grant_id", None):
            return
        p, d = rt.target_now(pose)
        dist, ang = rt.tip_error(p, d)
        rt.refresh_band(now)
        if not (dist > 0.5 or ang > 0.5):
            return
        pol = self._node_policy("ALIGN") if hasattr(self, "_node_policy") else {}
        step = float(pol.get("seg_mm") or getattr(rt.cfg, "align_move_mm", 20.0) or 20.0)

        # ★ H4.5 底层无真值避障路径规划与多航点跟踪（仅在真实 MuJoCo 场景且距目标 > 10 mm 时启用）
        p_goal_W, d_goal_W = rt.base_to_world(p, d)
        p_goal_W = np.asarray(p_goal_W, float).reshape(3)
        d_goal_W = np.asarray(d_goal_W, float).reshape(3)
        d_goal_W = d_goal_W / (np.linalg.norm(d_goal_W) or 1.0)
        d_use = d
        _plan_used = None
        _opl = getattr(self, "obstacle_planner", None)
        if (_opl is not None and dist > 10.0
                and getattr(rt, "scene", None) is not None
                and getattr(rt.scene, "model", None) is not None):
            _ct = (rt.case.active_tunnel()
                   if (getattr(rt, "case", None) is not None and hasattr(rt.case, "active_tunnel"))
                   else None)
            _tid = (_ct.get("id") if _ct else "default")
            _bone = (rt.case.active_bone()
                     if (getattr(rt, "case", None) is not None and hasattr(rt.case, "active_bone"))
                     else "femur")
            _ap = getattr(self, "active_avoid_plan", None)
            _req_auth = bool(getattr(rt.cfg, "require_plan_authorization", True))
            if (_ap is None or not _ap.ok or _ap.tunnel_id != _tid
                    or _ap.reg_version != int(getattr(rt.auth, "reg_version", 0) or 0)
                    or (_req_auth and not _ap.authorized)):
                if _req_auth:
                    # H4.6 强门控：未经总控 LLM 签批的候选避障轨迹绝不擅自执行
                    self._prepare_align_candidates(now, force=False)
                    rt.log.write("H4_OBSTACLE_AWAITING_AUTH", source="obstacle_planner",
                                 tunnel_id=_tid, bone=_bone,
                                 n_candidates=len(getattr(self, "candidate_avoid_plans", None) or []))
                    return
                _ap = _opl.plan_to_target(rt, p, d, pose, tunnel_id=_tid, bone=_bone, now=now)
                self.active_avoid_plan = _ap
                self.avoid_wp_idx = 0
                rt.log.write("H4_OBSTACLE_PLAN", source="obstacle_planner", **_ap.to_summary())
            if not _ap.ok:
                rt.log.write("H4_OBSTACLE_BLOCKED", source="obstacle_planner", **_ap.to_summary())
                if getattr(self, "governance", None) is not None:
                    self.governance.pull_andon("OBSTACLE_PROXIMITY", "obstacle_planner",
                                               _ap.reason, now, suggested_action="HOLD", log=rt.log)
                self._hold(now, "无安全避障路径：%s" % _ap.reason)
                return
            if _ap.waypoints_W:
                _wi = min(int(getattr(self, "avoid_wp_idx", 0)), len(_ap.waypoints_W) - 1)
                _tip_now = rt.execu.tip()
                while _wi < len(_ap.waypoints_W) - 1:
                    _wdist = float(np.linalg.norm(np.asarray(_ap.waypoints_W[_wi], float) - _tip_now)) * 1000.0
                    if _wdist <= 18.0:
                        _wi += 1
                        self.avoid_wp_idx = _wi
                    else:
                        break
                if _wi < len(_ap.waypoints_W) - 1:
                    p_goal_W = np.asarray(_ap.waypoints_W[_wi], float)
                    _dw = np.asarray(_ap.waypoints_dir_W[_wi], float)
                    _dw = _dw / (np.linalg.norm(_dw) or 1.0)
                    _db, _derr = rt.dir_world_to_base(_dw)
                    if not _derr and _db is not None:
                        d_use = _db
                        d_goal_W = _dw
                _plan_used = "%s[%d/%d]" % (_ap.strategy, _wi + 1, len(_ap.waypoints_W))
                # 已获 LLM 授权且全程间隙校验通过的无碰远场巡航段（距靶 > 100 mm）允许 80 mm 步长，避免 800 mm 返航碎片化
                if _ap.authorized and _ap.safe_margin_ok and dist > 100.0:
                    step = max(step, 80.0)

        u = p_goal_W - rt.execu.tip()
        n = float(np.linalg.norm(u))
        remain = n * 1000.0
        go = remain - step if remain > step else 0.0
        p_sub_W = (p_goal_W if n < 1e-9 else p_goal_W - (u / n) * (go / 1000.0))
        p_sub = rt.world_to_base(p_sub_W)
        # 远距离大角度对齐时平滑插值朝向，避免单步 37° 旋转触发大关节摆动或碰腿
        if remain > step and ang > 12.0:
            _frac = min(1.0, max(0.25, step / max(remain, 1e-3)))
            _cur_ax = np.asarray(rt.execu.tip_axis(), float)
            _cur_ax = _cur_ax / (np.linalg.norm(_cur_ax) or 1.0)
            _dw_s = (1.0 - _frac) * _cur_ax + _frac * d_goal_W
            _dw_s = _dw_s / (np.linalg.norm(_dw_s) or 1.0)
            _db_s, _err_s = rt.dir_world_to_base(_dw_s)
            if not _err_s and _db_s is not None:
                d_use = _db_s
        zone = float(getattr(rt.cfg, "near_zone_mm", 50.0) or 50.0)
        spd = (float(getattr(rt.cfg, "near_speed_mm_s", 8.0))
               if dist <= zone else float(getattr(rt.cfg, "far_speed_mm_s", 100.0)))
        self._moved_grant = getattr(g, "grant_id", None)
        rt.log.write("R4_MOVE", source="controller", remain_mm=round(remain, 2),
                     step_mm=round(remain - go, 2), after_mm=round(go, 2),
                     speed_mm_s=spd, grant_id=getattr(g, "grant_id", None),
                     avoid_plan=_plan_used)
        rt._submit_and_run(p_sub, d_use, pose, now, kind="align", speed_mm_s=spd)

    # ───────────── 停机 ───────────── #
    def _request_stop(self, now, reason, source):
        rt = self.rt
        first = rt.auth.request_stop(reason, now, source=source)
        if first:
            self.bus.log.write("R4_STOP_REQUEST", source=source, reason=reason,
                               at_wall=round(now, 4),
                               seg_running=bool(rt.busy.get("exec")))
        return first

    def _on_locked(self, now):
        rt = self.rt
        if getattr(self, "_braked", False):
            return
        self._braked = True
        # 审查第 4 条的验证锚点：这一行必须在"锁置位"的同一个 tick 内打出，
        # 且与是否有视觉/模型在途无关。
        rt.log.write("R4_LOCK_BRAKE_BEGIN", source="runtime", at_wall=round(now, 4),
                     vision_inflight=self.vision_inflight is not None,
                     model_inflight=self.model_rid is not None,
                     rules_inflight=self.records.get("orchestrator"))
        import numpy as np
        pose = rt.pose if rt.pose is not None else rt.prev_pose
        d = None
        if pose is not None and pose.R is not None:
            _, d = rt.target_now(pose)
        if d is None:
            d = np.array([0.0, 0.0, 1.0])
        info = rt.execu.brake(d, stop_window_s=0.5,
                              vel_eps_mm_s=rt.cfg.limits.stop_vel_mm_s)
        self.stop_info = info
        rt.stop_info = info
        rt.auth.phase = "LOCKED"
        self.outcome = "stopped"
        rt.log.write("R4_LOCKED", source="runtime", reason=rt.auth.stop_lock["reason"],
                     extra_fwd_at_stop_mm=info.get("extra_fwd_at_stop_mm"),
                     post_stop_drift_mm=info.get("post_stop_drift_mm"))

    # ───────────── 产物 / 指标 ───────────── #
    def metrics(self):
        s = self.supervisor
        return {"backend": self.executed_backend,
                "backend_configured": self.main_mode,
                "r5_mode": self.r5_mode,
                "model_calls": self.model_n,
                "role_model_calls": dict(self.role_n),
                "model_jobs_inflight": len(self.model_jobs),
                "model_failures": len(self.model_failures),
                "shadow_proposals": len(self.shadow),
                "warnings_read": self.warn_read,
                "warnings_consumed": self.warn_consumed,
                # 告警闭环：开了几张、复发几次、关掉几张、还剩几张
                "warnings_opened": self.bus.n_warn,
                "warnings_recurred": self.bus.n_recur,
                "warnings_resolved": self.bus.n_resolved,
                "warnings_open": len(self.bus.open_warns()),
                # 暂停与会诊
                "pauses": self.n_pause,
                "pause_total_s": round(self.pause_total_s, 3),
                "consults": self.n_consult,
                "consult_id": (self.consult or {}).get("id"),
                "reobserve_requests": getattr(self, "reobserve_n", 0),
                "flow": (self.flow.state() if getattr(self, "flow", None) else None),
                "audits": len(getattr(self, "audits", []) or []),
                "audit_violations": sum(1 for x in (getattr(self, "audits", []) or [])
                                        if x.get("verdict") == "VIOLATION"),
                "planner": {"mode": getattr(self, "planner_mode", "rules"),
                            "error": getattr(self, "planner_error", None),
                            # ★ 实际来源必须是可查的：规划失败而流程来自规则图时，
                            #   error 不能是 null、source 不能写 model（审查 §3）。
                            "source": getattr(self, "planner_source", "reference"),
                            "done": bool(getattr(self, "planner_done", True)),
                            "tries": int(getattr(self, "planner_tries", 0)),
                            "waited_s": getattr(self, "planner_waited_s", None),
                            "allowed_actions": list(getattr(self, "task_actions", ())),
                            "meta": getattr(self, "planner_meta", {})},
                "flow_plan": (self.flow_plan.to_dict()
                              if getattr(self, "flow_plan", None) else None),
                # ★ 术式自己的指标与运行状态：核心只负责原样落盘，不解释它
                "procedure": {"id": self.proc.id, "version": self.proc.version,
                              "mode": getattr(self, "mode", ""),
                              "declared": self.proc.to_dict(),
                              "task_metrics": (self.proc.metrics(self)
                                               if callable(self.proc.metrics)
                                               else {}),
                              "state": getattr(self, "proc_state", {})},
                "scene_decl": getattr(getattr(self, "obs", None), "decl", None),
                "supervisor_mode": s.mode,
                "outcome": self.outcome, "decisions": len(self.decisions),
                "supervision_complete": not bool(self.supervision_incomplete),
                "vision_dup_expected": int(getattr(self, "vision_dup_expected", 0)),
                "anomaly_meta_ignored": int(getattr(self, "anomaly_meta_ignored", 0)),
                "vision_ticks": s.n_ticks, "vision_normal": s.n_normal,
                "vision_warn": s.n_warn, "vision_stop": s.n_stop,
                "vision_unknown": s.n_unknown, "bus": self.bus.stats(),
                "stop_latched": bool(self.rt.auth.stop_lock.get("latched")),
                "stop_reason": self.rt.auth.stop_lock.get("reason"),
                "warnings_unread": len(self.bus.inbox),
                "h4": {
                    "cognitive": (self.cognitive.stats()
                                  if getattr(self, "cognitive", None) else {}),
                    "shield": (self.shield.stats()
                               if getattr(self, "shield", None) else {}),
                    "recovery": (self.recovery.stats()
                                 if getattr(self, "recovery", None) else {}),
                    "error_budget": (self.error_budget.summary()
                                     if getattr(self, "error_budget", None) else {}),
                    "toolbox": (self.toolbox.stats()
                                if getattr(self, "toolbox", None) else {}),
                    "cockpit": {
                        "mode": getattr(self, "cockpit_mode", "off"),
                        "ar_overlay": bool(getattr(self, "cockpit_ar_overlay", True)),
                        "renders": int(getattr(self, "cockpit_renders", 0)),
                    },
                    "obstacle_planner": (self.obstacle_planner.stats()
                                         if getattr(self, "obstacle_planner", None) else {}),
                    "hf_monitor": (self.hf_monitor.stats()
                                   if getattr(self, "hf_monitor", None) else {}),
                    "governance": (self.governance.stats()
                                   if getattr(self, "governance", None) else {}),
                }}
