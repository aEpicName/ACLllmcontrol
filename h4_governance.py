# -*- coding: utf-8 -*-
"""H4.5 / H4.7 管理学多智能体治理层（LLM 主导的手术高可靠组织架构）。

核心原则：**LLM 是手术的唯一直线主导者（Chief Surgeon）**；底层算法与参谋模块只负责
提供量化情报、趋势预警、多套候选方案、独立质检核验与物理安全底线，绝不越权代替 LLM 下达手术指令。

落地七项经典管理学与质量工程机制（零外部依赖）：
1. **直线-参谋制与 RACI 责权矩阵（Line-Staff Separation）**（H4.5）
2. **例外管理原则（Management by Exception, MBE）**（H4.5）
3. **丰田安灯拉绳与 PDCA 闭环工单（Andon Cord & PDCA）**（H4.5）
4. **三道防线治理指标（Three Lines of Defense）**（H4.5）
5. **动态 FMEA 风险优先级 + SPC 领先指标态势（ISO 14971 / TQM Poka-Yoke）**（H4.7）：
   实时计算 RPN = S(严重度) × O(发生度) × D(探测度)，划分为 GREEN / YELLOW / ORANGE / RED，
   趋势漂移时提前交权回 LLM 主导处置，从“事后救火”升级为“事前防呆”。
6. **LLM 主导的权变授权与动态控制跨度（Situational Leadership & Dynamic Span of Control）**（H4.7）：
   参谋给出建议档位（L4..L1）与安全上限；**总控 LLM 显式签发 `delegation`（L1–L4）与 `step_scale`（0.3–1.0）**
   掌控手术节拍与自主委派幅度。LLM 随时可主动收紧控制（比参谋更严 100% 尊重），仅在极端高危态受安全上限兜底。
7. **HRO 高可靠组织 WHO 阶段门控“四眼双签制” + 魔鬼代言人质询（Stage-Gate Dual-Key & Devil's Advocate）**（H4.7）：
   - 关键门控（`SIGN_IN` / `TIME_OUT_FEED` / `TIME_OUT_TUNNEL_SWITCH` / `SIGN_OUT`）实行双钥匙签核：
     * Key 1（主刀令）：由 **主导手术的 LLM** 显式签发 `gate_signoff`（LLM 签 `HOLD/NO_GO` 时系统无条件服从停下）；
     * Key 2（独立质检令）：由独立参谋（双目复核/视觉督导/几何护栏）核验通过；
   - 当视觉参谋告警冲突、SPC 漂移或安全余量临界时，发起有界 **魔鬼代言人（Devil's Advocate）** 反向质询，
     由总控 LLM 领衔查证工具、决定采纳避险或给出缓解举措后拍板推进。
"""
from dataclasses import dataclass, field


RACI_MATRIX = {
    "strategic_phase_graph": {
        "R": "planner", "A": "orchestrator", "C": "high_freq_monitor", "I": "audit_layer",
    },
    "obstacle_avoidance_path": {
        "R": "low_level_planner", "A": "orchestrator", "C": "high_freq_monitor", "I": "vision_supervisor",
    },
    "intra_bone_feed_grant": {
        "R": "orchestrator", "A": "safety_shield", "C": "vision_supervisor", "I": "audit_layer",
    },
    "andon_exception_halt": {
        "R": "high_freq_monitor", "A": "safety_shield", "C": "orchestrator", "I": "vision_supervisor",
    },
    "independent_recheck_audit": {
        "R": "recheck_specialist", "A": "audit_layer", "C": "vision_supervisor", "I": "orchestrator",
    },
}

# H4.7 WHO 手术安全核查三阶段门控“四眼双签”权责定义
WHO_STAGE_GATES = {
    "SIGN_IN": {
        "who_phase": "Sign-In（术前/新隧道入场核查）",
        "trigger_action": "ALIGN",
        "key1_commander": "orchestrator_llm",
        "key2_staff_qa": ("optical_registration", "obstacle_planner_shield"),
    },
    "TIME_OUT_FEED": {
        "who_phase": "Time-Out（首次破骨穿刺前暂停核查）",
        "trigger_action": "FEED",
        "key1_commander": "orchestrator_llm",
        "key2_staff_qa": ("recheck_binocular_proof", "entry_geometry", "vision_supervisor", "risk_posture"),
    },
    "TIME_OUT_TUNNEL_SWITCH": {
        "who_phase": "Time-Out（跨骨双隧道切换前核查）",
        "trigger_action": "NEXT_TUNNEL",
        "key1_commander": "orchestrator_llm",
        "key2_staff_qa": ("prev_tunnel_complete_withdrawn", "optical_registration", "andon_clear"),
    },
    "SIGN_OUT": {
        "who_phase": "Sign-Out（手术终态收尾核查）",
        "trigger_action": "DONE",
        "key1_commander": "orchestrator_llm",
        "key2_staff_qa": ("required_phases_complete", "needle_outside_bone", "andon_clear", "no_stop_lock"),
    },
}

# H4.7 权变领导四级授权档位（L1 最严 → L4 充分委派；数字越小控制越紧）
DELEGATION_ORDER = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}
DELEGATION_PROFILES = {
    "L4": {
        "level": "L4",
        "style": "DELEGATE",
        "desc": "充分委派（稳态放宽 MBE 控制跨度，常规步长）",
        "allow_auto_continue": True,
        "max_segs_scale": 1.0,
        "step_scale": 1.0,
        "vision_period_scale": 1.0,
        "recommend_tools": False,
        "recommend_thinking": False,
    },
    "L3": {
        "level": "L3",
        "style": "SUPERVISE",
        "desc": "参谋督导（发现趋势漂移：压缩自主跨度并适度降步长，交由 LLM 审视）",
        "allow_auto_continue": True,
        "max_segs_scale": 0.5,
        "step_scale": 0.80,
        "vision_period_scale": 0.75,
        "recommend_tools": True,
        "recommend_thinking": False,
    },
    "L2": {
        "level": "L2",
        "style": "COACH",
        "desc": "严格指导（高风险/刚历扰动：取消连续自主，逐段向 LLM 汇报，步长收缩至 60%）",
        "allow_auto_continue": False,
        "max_segs_scale": 0.0,
        "step_scale": 0.60,
        "vision_period_scale": 0.50,
        "recommend_tools": True,
        "recommend_thinking": True,
    },
    "L1": {
        "level": "L1",
        "style": "DIRECT",
        "desc": "集权微控（最高警戒：零自主跨度，步长收缩至 45%，强制 System-2 与多方核验）",
        "allow_auto_continue": False,
        "max_segs_scale": 0.0,
        "step_scale": 0.45,
        "vision_period_scale": 0.35,
        "recommend_tools": True,
        "recommend_thinking": True,
    },
}

_BAND_TO_LEVEL = {
    "GREEN": "L4",
    "YELLOW": "L3",
    "ORANGE": "L2",
    "RED": "L1",
}


def _norm_level(lvl):
    s = str(lvl or "").strip().upper()
    if s in DELEGATION_PROFILES:
        return s
    alias = {
        "DIRECT": "L1", "STRICT": "L1",
        "COACH": "L2", "TIGHT": "L2",
        "SUPERVISE": "L3", "GUARDED": "L3",
        "DELEGATE": "L4", "NORMAL": "L4",
    }
    return alias.get(s)


@dataclass
class AndonTicket:
    ticket_id: str
    code: str                   # LEG_SHIFT | KNEE_FLEXION_SHIFT | OBSTACLE_PROXIMITY | OCCLUSION | PREREQ_DENIED | SHIELD_VETO | VISION_WARN | PRE_ANDON_DRIFT | GATE_SIGNOFF_REQUIRED | DUAL_KEY_STAFF_DENIED | DEVILS_ADVOCATE
    source: str                 # high_freq_monitor | vision | shield | controller | spc_fmea | staff_qa
    opened_wall: float
    detail: str
    pdca_stage: str = "PLAN"    # PLAN -> DO -> CHECK -> ACT -> CLOSED
    suggested_action: str = ""
    candidate_plan: dict = None
    resolved_wall: float = None
    resolution: str = ""
    rounds_to_resolve: int = 0

    def to_dict(self):
        return {
            "ticket_id": self.ticket_id,
            "code": self.code,
            "source": self.source,
            "opened_wall": round(float(self.opened_wall), 3),
            "pdca_stage": self.pdca_stage,
            "detail": self.detail,
            "suggested_action": self.suggested_action,
            "candidate_plan": self.candidate_plan,
            "resolved_wall": (None if self.resolved_wall is None else round(float(self.resolved_wall), 3)),
            "resolution": self.resolution,
            "rounds_to_resolve": int(self.rounds_to_resolve),
        }


class GovernanceBoard(object):
    """管理学治理看板（H4.5 Line-Staff/MBE/Andon + H4.7 SPC-FMEA/LLM 主导权变授权/WHO 双签/魔鬼代言人）。"""

    def __init__(self):
        self.seq = 0
        self.tickets = []
        self.open_tickets = {}          # ticket_id -> AndonTicket
        self.last_feedback = None       # 最近一次拒签/异常反馈（直接注入快照消除重复误判）
        self.mbe_delegated_ops = 0      # 例外管理：在已授权包络内由底层自主完成的常规步数
        self.mbe_executive_calls = 0    # 唤醒高层 LLM 做门控/例外/跨阶段决策的次数
        self.andon_pulls = 0
        self.andon_by_code = {}
        self.pdca_closed = 0

        # ── H4.7 动态 FMEA + SPC 风险态势 ──
        self.fmea_last = {
            "severity": 2, "occurrence": 1, "detection": 1,
            "rpn": 2, "band": "GREEN",
            "reasons": [], "zone": "extra_bone", "phase": "ALIGN",
        }
        self.spc_last = {
            "status": "IN_CONTROL", "drift_detected": False,
            "ooc_detected": False, "triggered_rules": [], "ewma": {},
        }
        self.fmea_max_rpn = 2
        self.band_counts = {"GREEN": 0, "YELLOW": 0, "ORANGE": 0, "RED": 0}
        self.risk_timeline = []         # (t, rpn, band, effective_level, llm_cmd)
        self._last_spc_rules_sig = ()
        self._last_spc_alert_wall = -1e9

        # ── H4.7 LLM 主导的权变授权与控制跨度 ──
        self.staff_recommended_level = "L4"
        self.safety_ceiling_level = "L4"
        self.llm_commanded_level = None         # None=遵循当前建议；L1..L4=由总控 LLM 显式下令
        self.llm_commanded_step_scale = None    # float(0.25..1.0) 或 None
        self.llm_delegation_rationale = ""
        self.effective_level = "L4"
        self.llm_delegation_commands = 0
        self.llm_tighter_overrides = 0
        self.safety_ceiling_caps = 0
        self.delegation_history = []

        # ── H4.7 HRO WHO 阶段门控“四眼双签” ──
        self.approved_gates = {}        # gate_key -> record dict
        self.pending_gate = None        # 当前待审签门控 dossier（注入总控快照）
        self.gates_evaluated = 0
        self.gates_approved = 0
        self.gates_blocked_missing_llm = 0
        self.gates_blocked_staff_qa = 0
        self.gates_llm_held = 0
        self.gate_records = []

        # ── H4.7 HRO 魔鬼代言人（Devil's Advocate）有界质询 ──
        self.challenge_seq = 0
        self.active_challenge = None
        self.resolved_challenge_sigs = set()    # 防止同一事件重复刷质询
        self.challenges_opened = 0
        self.challenges_resolved_mitigated = 0
        self.challenges_resolved_deferred = 0
        self.challenge_history = []

    # ─────────── 1) 安灯与 PDCA（H4.5 兼容） ─────────── #
    def pull_andon(self, code, source, detail, now, suggested_action="",
                   candidate_plan=None, log=None):
        """拉响安灯：开具结构化 PDCA 异常工单并登记反馈。"""
        code = str(code or "UNKNOWN").upper()
        for t in self.open_tickets.values():
            if t.code == code:
                t.detail = str(detail or t.detail)
                if suggested_action:
                    t.suggested_action = str(suggested_action)
                if candidate_plan is not None:
                    t.candidate_plan = candidate_plan
                self.last_feedback = t.to_dict()
                return t
        self.seq += 1
        tid = "andon-%03d" % self.seq
        tk = AndonTicket(
            ticket_id=tid,
            code=code,
            source=str(source or "monitor"),
            opened_wall=float(now or 0.0),
            detail=str(detail or ""),
            pdca_stage="PLAN",
            suggested_action=str(suggested_action or ""),
            candidate_plan=candidate_plan,
        )
        self.tickets.append(tk)
        self.open_tickets[tid] = tk
        self.andon_pulls += 1
        self.andon_by_code[code] = self.andon_by_code.get(code, 0) + 1
        self.last_feedback = tk.to_dict()
        if log is not None:
            log.write("H4_ANDON_PULLED", source="governance",
                      ticket_id=tid, code=code, origin=tk.source,
                      suggested_action=tk.suggested_action,
                      detail=tk.detail[:180])
        return tk

    def note_executive_decision(self, action, now, accepted=True, reason="", log=None):
        """高层决策响应安灯：推进 PDCA（PLAN -> DO -> CHECK -> CLOSED）。"""
        self.mbe_executive_calls += 1
        closed_ids = []
        for tid, tk in list(self.open_tickets.items()):
            tk.rounds_to_resolve += 1
            if accepted:
                tk.pdca_stage = "CLOSED"
                tk.resolved_wall = float(now or 0.0)
                tk.resolution = "ACCEPTED:%s (%s)" % (str(action), str(reason or "ok")[:80])
                closed_ids.append(tid)
                self.pdca_closed += 1
                if log is not None:
                    log.write("H4_ANDON_RESOLVED", source="governance",
                              ticket_id=tid, code=tk.code, action=action,
                              rounds=tk.rounds_to_resolve)
            else:
                tk.pdca_stage = "CHECK"
        for tid in closed_ids:
            self.open_tickets.pop(tid, None)
        if accepted and not self.open_tickets:
            self.last_feedback = None

    def note_delegated_step(self, kind=""):
        """记录一次例外管理（MBE）授权包络内的底层自主执行步。"""
        self.mbe_delegated_ops += 1

    def has_open_andon(self):
        return bool(self.open_tickets)

    def has_blocking_andon(self):
        """是否存在物理/安全阻断性未结案安灯（排除纯治理流程提示类工单，避免门控自锁）。"""
        _meta = {
            "PRE_ANDON_DRIFT",
            "GATE_SIGNOFF_REQUIRED",
            "DUAL_KEY_STAFF_DENIED",
            "DEVILS_ADVOCATE",
            "PREREQ_DENIED",
        }
        return any(t.code not in _meta for t in self.open_tickets.values())

    # ─────────── 2) H4.7 动态 FMEA + SPC 风险态势评估 ─────────── #
    def update_risk_posture(self, phase="", zone="extra_bone", spc=None,
                            n_cams_seen=3, coplanar_risk=False,
                            pose_age_ratio=0.0, consec_est_fail=0,
                            blocking_warns=0, vision_level=None,
                            vision_age_s=None, stop_latched=False,
                            shield_blocked=False, now=0.0, log=None):
        """综合 SPC 领先指标、区域风险与传感冗余，实时计算动态 FMEA（RPN = S×O×D）。

        返回 dict（含 fmea / spc / new_drift / band_changed / recommended_level / effective_level）。
        """
        ph = str(phase or "").upper()
        zn = str(zone or "extra_bone").lower()
        spc_d = dict(spc or self.spc_last or {})
        self.spc_last = spc_d
        spc_status = str(spc_d.get("status") or "IN_CONTROL").upper()
        spc_drift = bool(spc_d.get("drift_detected", False))
        spc_ooc = bool(spc_d.get("ooc_detected", False))

        reasons = []
        # S（严重度 1..5）：由物理作业区域与阶段决定
        if zn == "intra_bone" or ph == "FEED":
            S = 5
            reasons.append("S=5(骨内穿刺高危区)")
        elif ph in ("VERIFY", "NEXT_TUNNEL", "DONE"):
            S = 4
            reasons.append("S=4(关键门控跃迁)")
        elif ph in ("ENTRY", "WITHDRAW", "ALIGN"):
            S = 3
        else:
            S = 2

        # O（发生度 1..5）：由 SPC 趋势、近期安灯与失败频度决定
        O = 1
        if spc_ooc:
            O += 2
            reasons.append("O+2(SPC失控)")
        elif spc_drift:
            O += 1
            reasons.append("O+1(SPC趋势漂移)")
        if self.has_blocking_andon():
            O += 2
            reasons.append("O+2(未结案安灯)")
        elif self.andon_pulls >= 2 and ph in ("ALIGN", "ENTRY", "VERIFY", "FEED"):
            O += 1
        if int(consec_est_fail or 0) >= 1:
            O += 1
            reasons.append("O+1(追踪丢帧)")
        if int(blocking_warns or 0) > 0 or shield_blocked:
            O += 2
            reasons.append("O+2(阻塞告警/护栏拒签)")
        O = max(1, min(5, O))

        # D（探测度 1..5，数值越大越难察觉）：由相机冗余、构型 SVD、位姿新鲜度与视觉巡检决定
        D = 1
        nc = int(n_cams_seen if n_cams_seen is not None else 3)
        if nc <= 1:
            D += 2
            reasons.append("D+2(单目/盲区)")
        elif nc == 2:
            D += 1
        if coplanar_risk:
            D += 1
            reasons.append("D+1(标识物共面病态)")
        if float(pose_age_ratio or 0.0) >= 0.72:
            D += 1
            reasons.append("D+1(位姿临近过期)")
        v_lvl = str(vision_level or "").upper()
        if v_lvl in ("WARN", "STOP_REQUEST", "UNKNOWN"):
            D += 1
            reasons.append("D+1(视觉=%s)" % v_lvl)
        elif vision_age_s is not None and float(vision_age_s) > 45.0 and S >= 4:
            D += 1
        D = max(1, min(5, D))

        rpn = int(S * O * D)
        prev_band = self.fmea_last.get("band", "GREEN")
        if stop_latched or int(blocking_warns or 0) > 0 or shield_blocked or rpn >= 56:
            band = "RED"
        elif self.has_blocking_andon() or spc_ooc or v_lvl == "WARN" or rpn >= 31:
            band = "ORANGE"
        elif spc_drift or rpn >= 16:
            band = "YELLOW"
        else:
            band = "GREEN"

        self.fmea_last = {
            "severity": S, "occurrence": O, "detection": D,
            "rpn": rpn, "band": band,
            "reasons": reasons[:5], "zone": zn, "phase": ph,
            "t": round(float(now or 0.0), 3),
        }
        if rpn > self.fmea_max_rpn:
            self.fmea_max_rpn = rpn
        self.band_counts[band] = self.band_counts.get(band, 0) + 1

        # 参谋建议授权档位与硬安全上限
        self.staff_recommended_level = _BAND_TO_LEVEL[band]
        self.safety_ceiling_level = _BAND_TO_LEVEL[band]
        self._recompute_effective_delegation()

        band_changed = (band != prev_band)
        raw_rules = list(spc_d.get("triggered_rules") or ())
        # 仅按语义规则名去重（剥离浮动数值）+ 冷却节流，避免同一持续偏移每帧刷单
        sem_sig = tuple(sorted({
            (r.split(":")[0] + ")" if ":" in r else r) for r in raw_rules
        }))
        now_f = float(now or 0.0)
        new_drift = bool(
            spc_drift and sem_sig
            and (sem_sig != self._last_spc_rules_sig
                 or (now_f - float(self._last_spc_alert_wall)) >= 12.0)
        )
        if new_drift:
            self._last_spc_rules_sig = sem_sig
            self._last_spc_alert_wall = now_f
        elif not spc_drift:
            self._last_spc_rules_sig = ()

        if band_changed or new_drift or not self.risk_timeline:
            self.risk_timeline.append({
                "t": round(float(now or 0.0), 3),
                "phase": ph, "zone": zn,
                "rpn": rpn, "band": band,
                "spc_status": spc_status,
                "staff_rec": self.staff_recommended_level,
                "llm_cmd": self.llm_commanded_level,
                "effective_level": self.effective_level,
                "step_scale": self.effective_step_scale(),
            })
            if len(self.risk_timeline) > 120:
                self.risk_timeline = self.risk_timeline[-120:]

        if log is not None and band_changed:
            log.write("H4_FMEA_BAND_CHANGE", source="governance",
                      from_band=prev_band, to_band=band, rpn=rpn,
                      S=S, O=O, D=D, spc_status=spc_status,
                      staff_rec=self.staff_recommended_level,
                      effective_level=self.effective_level,
                      reasons=reasons[:4])
        if log is not None and new_drift:
            log.write("H4_SPC_DRIFT_WARN", source="spc",
                      status=spc_status, rules=raw_rules[:4],
                      rpn=rpn, band=band,
                      effective_level=self.effective_level)
        return {
            "fmea": dict(self.fmea_last),
            "spc": dict(self.spc_last),
            "new_drift": new_drift,
            "band_changed": band_changed,
            "recommended_level": self.staff_recommended_level,
            "effective_level": self.effective_level,
        }

    # ─────────── 3) H4.7 LLM 主导的权变授权与控制跨度 ─────────── #
    def _recompute_effective_delegation(self):
        """合成生效授权档位：LLM 始终可比参谋收得更紧；仅当 LLM 企图越过当前风险安全上限时封顶。"""
        ceil = self.safety_ceiling_level or "L4"
        if self.llm_commanded_level is None:
            self.effective_level = self.staff_recommended_level or "L4"
            return self.effective_level
        if DELEGATION_ORDER[self.llm_commanded_level] <= DELEGATION_ORDER[ceil]:
            self.effective_level = self.llm_commanded_level
        else:
            self.effective_level = ceil
        return self.effective_level

    def apply_llm_delegation(self, delegation=None, step_scale=None,
                             rationale="", now=0.0, source="model", log=None):
        """执行主导手术的 LLM 下达的权变授权与步长指令。

        核心体现“LLM 主导权”：
        - LLM 主动要求比参谋建议更严格（如 GREEN 时主动收紧至 L2/L1 或 step_scale=0.5）→ 100% 尊重执行；
        - LLM 要求放宽至超出高危安全上限（如 RED/ORANGE 强行 L4）→ 按安全上限封顶并透明回报原因。
        """
        lvl = _norm_level(delegation)
        ss = None
        if step_scale is not None:
            try:
                ss = max(0.25, min(1.0, float(step_scale)))
            except (TypeError, ValueError):
                ss = None
        if lvl is None and ss is None:
            return None

        self.llm_delegation_commands += 1
        capped = False
        tighter = False
        ceil = self.safety_ceiling_level or "L4"
        rec = self.staff_recommended_level or "L4"
        if lvl is not None:
            self.llm_commanded_level = lvl
            if DELEGATION_ORDER[lvl] < DELEGATION_ORDER[rec]:
                tighter = True
                self.llm_tighter_overrides += 1
            if DELEGATION_ORDER[lvl] > DELEGATION_ORDER[ceil]:
                capped = True
                self.safety_ceiling_caps += 1
        if ss is not None:
            self.llm_commanded_step_scale = ss
            rec_ss = float(DELEGATION_PROFILES[rec]["step_scale"])
            if ss < rec_ss - 1e-6 and not tighter:
                tighter = True
                self.llm_tighter_overrides += 1
        self.llm_delegation_rationale = str(rationale or "")[:160]
        eff = self._recompute_effective_delegation()
        eff_ss = self.effective_step_scale()
        ev = {
            "t": round(float(now or 0.0), 3),
            "actor": str(source or "model"),
            "requested_level": lvl,
            "requested_step_scale": ss,
            "staff_recommended": rec,
            "safety_ceiling": ceil,
            "effective_level": eff,
            "effective_step_scale": eff_ss,
            "tighter_than_staff": tighter,
            "capped_by_safety": capped,
            "rationale": self.llm_delegation_rationale,
        }
        self.delegation_history.append(ev)
        if len(self.delegation_history) > 80:
            self.delegation_history = self.delegation_history[-80:]
        if log is not None:
            log.write("H4_LLM_DELEGATION_SET", source="orchestrator", **ev)
            if capped:
                log.write("H4_DELEGATION_CAPPED", source="governance",
                          requested=lvl, ceiling=ceil,
                          band=self.fmea_last.get("band"), rpn=self.fmea_last.get("rpn"))
        return ev

    def delegation_profile(self):
        eff = self._recompute_effective_delegation()
        prof = dict(DELEGATION_PROFILES[eff])
        prof["step_scale"] = self.effective_step_scale()
        prof["staff_recommended_level"] = self.staff_recommended_level
        prof["safety_ceiling_level"] = self.safety_ceiling_level
        prof["llm_commanded_level"] = self.llm_commanded_level
        prof["llm_commanded_step_scale"] = self.llm_commanded_step_scale
        return prof

    def effective_step_scale(self):
        """返回生效步长缩放系数（取生效档位上限与 LLM 显式步长指令中的更谨慎者）。"""
        eff = self._recompute_effective_delegation()
        base = float(DELEGATION_PROFILES[eff]["step_scale"])
        if self.llm_commanded_step_scale is not None:
            return round(max(0.25, min(base, float(self.llm_commanded_step_scale))), 3)
        return round(base, 3)

    def scaled_auto_continue(self, base_allowed, base_max_segs):
        """按当前权变授权档位伸缩 MBE 自主续推跨度。"""
        if not base_allowed or int(base_max_segs or 0) <= 1:
            return False, 0
        prof = self.delegation_profile()
        if not prof["allow_auto_continue"]:
            return False, 0
        scaled = int(round(int(base_max_segs) * float(prof["max_segs_scale"])))
        if prof["max_segs_scale"] > 0.0:
            scaled = max(2, scaled)
        return (scaled > 1), scaled

    # ─────────── 4) H4.7 WHO 阶段门控“四眼双签制”（Dual-Key Sign-Off） ─────────── #
    def gate_key(self, gate_type, tunnel_id="default"):
        gt = str(gate_type or "").upper()
        if gt == "SIGN_OUT":
            return "SIGN_OUT"
        return "%s:%s" % (gt, str(tunnel_id or "default"))

    def is_gate_approved(self, gate_type, tunnel_id="default"):
        return self.gate_key(gate_type, tunnel_id) in self.approved_gates

    def reset_tunnel_gates(self, tunnel_id):
        """切换隧道时清理目标隧道旧门控状态，确保第二条隧道执行全新双签。"""
        tid = str(tunnel_id or "default")
        for gt in ("SIGN_IN", "TIME_OUT_FEED", "TIME_OUT_TUNNEL_SWITCH"):
            self.approved_gates.pop(self.gate_key(gt, tid), None)

    def build_gate_dossier(self, gate_type, tunnel_id="default", checks=None, now=0.0):
        """构建 WHO 阶段门控双签档案，评估独立参谋质检钥匙（Key 2）并挂入快照待 LLM 审签。"""
        gt = str(gate_type or "").upper()
        gkey = self.gate_key(gt, tunnel_id)
        spec = WHO_STAGE_GATES.get(gt) or {}
        items = []
        failed = []
        for name, passed, detail in (checks or []):
            ok = bool(passed)
            items.append({"item": str(name), "ok": ok, "detail": str(detail or "")[:120]})
            if not ok:
                failed.append(str(name))
        staff_ok = (len(failed) == 0)
        already = gkey in self.approved_gates
        dossier = {
            "gate": gt,
            "gate_key": gkey,
            "who_phase": spec.get("who_phase") or gt,
            "trigger_action": spec.get("trigger_action") or "",
            "tunnel_id": str(tunnel_id or "default"),
            "already_approved": already,
            "key1_commander_required": (not already),
            "key2_staff_qa_ok": staff_ok,
            "key2_failed_items": failed,
            "checklist": items,
            "evaluated_wall": round(float(now or 0.0), 3),
        }
        self.pending_gate = None if already else dossier
        return dossier

    def verify_dual_key_gate(self, dossier, rep, now=0.0, strict=True,
                             source="model", log=None):
        """在不可逆门控动作执行前核对双钥匙签核（Key 1 主刀 LLM + Key 2 独立参谋质检）。

        返回 dict: {decision: "APPROVED"|"LLM_HOLD"|"BLOCK_MISSING_LLM"|"BLOCK_STAFF_QA"|"AUDIT_ONLY",
                    gate, gate_key, reason, ...}
        """
        if not dossier or dossier.get("already_approved"):
            return {"decision": "APPROVED", "gate": (dossier or {}).get("gate"),
                    "gate_key": (dossier or {}).get("gate_key"), "reason": "ALREADY_APPROVED"}
        self.gates_evaluated += 1
        gt = dossier["gate"]
        gkey = dossier["gate_key"]
        gs = (rep or {}).get("gate_signoff")
        has_explicit = isinstance(gs, dict)
        llm_gate = str((gs or {}).get("gate") or "").strip().upper() if has_explicit else ""
        llm_verdict = str((gs or {}).get("verdict") or "").strip().upper() if has_explicit else ""
        llm_rationale = str((gs or {}).get("rationale") or (rep or {}).get("reason") or "")[:160]
        llm_ack = list((gs or {}).get("checklist_ack") or []) if has_explicit else []

        # 1) 最高优先级尊重主刀 LLM 的明确否决/保持（哪怕参谋全绿，LLM 喊停也必须停！）
        if has_explicit and llm_verdict in ("HOLD", "NO_GO", "DENY", "BLOCK", "DEFER"):
            self.gates_llm_held += 1
            rec = {
                "t": round(float(now or 0.0), 3), "gate": gt, "gate_key": gkey,
                "decision": "LLM_HOLD", "actor": source,
                "key1_verdict": llm_verdict, "key2_staff_ok": dossier["key2_staff_qa_ok"],
                "rationale": llm_rationale,
            }
            self.gate_records.append(rec)
            if log is not None:
                log.write("H4_STAGE_GATE_LLM_HOLD", source="orchestrator", **rec)
            return dict(rec, reason="主刀 LLM 在 %s 门控主动签发 %s：%s" % (gt, llm_verdict, llm_rationale))

        # 2) Key 1（主刀 LLM 显式签核）判定
        key1_ok = bool(
            has_explicit
            and llm_verdict in ("GO", "APPROVE", "APPROVED", "OK", "SIGN")
            and (not llm_gate or llm_gate == gt or llm_gate == gkey.upper())
        )
        # 3) Key 2（独立参谋质检）判定
        key2_ok = bool(dossier.get("key2_staff_qa_ok", False))

        if key1_ok and key2_ok:
            self.gates_approved += 1
            rec = {
                "t": round(float(now or 0.0), 3), "gate": gt, "gate_key": gkey,
                "decision": "APPROVED", "actor": source,
                "key1_commander": "EXPLICIT_GO", "key2_staff_ok": True,
                "checklist_ack": llm_ack[:8], "rationale": llm_rationale,
            }
            self.approved_gates[gkey] = rec
            self.pending_gate = None
            self.gate_records.append(rec)
            if log is not None:
                log.write("H4_STAGE_GATE_APPROVED", source="governance", **rec)
            return dict(rec, reason="双签放行（主刀 LLM + 独立参谋 QA）")

        if not strict:
            # 非严格模式（兼容旧 H3 单元测试）：仅审计记录，不阻断既有无 gate_signoff 桩测试
            rec = {
                "t": round(float(now or 0.0), 3), "gate": gt, "gate_key": gkey,
                "decision": "AUDIT_ONLY", "actor": source,
                "key1_explicit": key1_ok, "key2_staff_ok": key2_ok,
                "key2_failed": list(dossier.get("key2_failed_items") or []),
            }
            if key2_ok:
                self.gates_approved += 1
                self.approved_gates[gkey] = rec
                self.pending_gate = None
            self.gate_records.append(rec)
            if log is not None:
                log.write("H4_STAGE_GATE_AUDIT", source="governance", **rec)
            return dict(rec, reason="审计放行（非严格模式）")

        if not key2_ok:
            self.gates_blocked_staff_qa += 1
            fail_s = ",".join(dossier.get("key2_failed_items") or ["STAFF_QA_FAILED"])
            rec = {
                "t": round(float(now or 0.0), 3), "gate": gt, "gate_key": gkey,
                "decision": "BLOCK_STAFF_QA", "actor": source,
                "key1_explicit": key1_ok, "key2_staff_ok": False,
                "key2_failed": list(dossier.get("key2_failed_items") or []),
            }
            self.gate_records.append(rec)
            if log is not None:
                log.write("H4_STAGE_GATE_BLOCKED", source="governance", **rec)
            return dict(rec, reason="独立参谋质检未通过（%s），禁止越过 %s 门控" % (fail_s, gt))

        # Key 2 已通过，但主刀 LLM 尚未显式签发 Key 1
        self.gates_blocked_missing_llm += 1
        rec = {
            "t": round(float(now or 0.0), 3), "gate": gt, "gate_key": gkey,
            "decision": "BLOCK_MISSING_LLM", "actor": source,
            "key1_explicit": False, "key2_staff_ok": True,
        }
        self.gate_records.append(rec)
        if log is not None:
            log.write("H4_STAGE_GATE_BLOCKED", source="governance", **rec)
        return dict(rec, reason="门控 %s 需由主刀 LLM 显式出具 gate_signoff（Key 1 主刀双签）" % gt)

    # ─────────── 5) H4.7 HRO 魔鬼代言人质询（Devil's Advocate） ─────────── #
    def maybe_open_challenge(self, node, tunnel_id, target_action, triggers,
                             evidence=None, now=0.0, log=None):
        """在角色分歧或临界风险时开启一张有界“魔鬼代言人”质询单，交由主导 LLM 审慎答复。

        每个 (node, tunnel_id, sorted(triggers)) 最多触发一次，绝不形成无限循环。
        """
        trig_list = sorted({str(x) for x in (triggers or []) if x})
        if not trig_list:
            return None
        sig = (str(node or ""), str(tunnel_id or "default"),
               str(target_action or "").upper(), tuple(trig_list))
        if sig in self.resolved_challenge_sigs:
            return None
        if self.active_challenge is not None and not self.active_challenge.get("resolved"):
            return self.active_challenge

        self.challenge_seq += 1
        cid = "da-%03d" % self.challenge_seq
        questions = []
        for tr in trig_list:
            if "VISION_CONFLICT" in tr:
                questions.append("视觉督导参谋仍存在未消解告警，当前直接执行 %s 是否存在遮挡/碰撞盲区？" % target_action)
            elif "SPC_DRIFT" in tr:
                questions.append("SPC 控制图检出误差/配准单调漂移，继续 %s 前是否应收缩步长(step_scale)或先复观？" % target_action)
            elif "HIGH_FMEA_RISK" in tr or "MARGINAL_MARGIN" in tr:
                questions.append("当前 FMEA 风险态势偏高或安全余量临界，请主刀 LLM 说明缓解举措或改选保守动作。")
            else:
                questions.append("请主刀 LLM 针对异常信号 %s 给出安全证伪与缓解说明。" % tr)

        ch = {
            "challenge_id": cid,
            "challenger": "staff_red_team",
            "node": str(node or ""),
            "tunnel_id": str(tunnel_id or "default"),
            "target_action": str(target_action or "").upper(),
            "triggers": trig_list,
            "questions": questions,
            "evidence": dict(evidence or {}),
            "opened_wall": round(float(now or 0.0), 3),
            "resolved": False,
            "resolution": None,
            "_sig": sig,
        }
        self.active_challenge = ch
        self.challenges_opened += 1
        if log is not None:
            log.write("H4_DEVILS_ADVOCATE_OPENED", source="governance",
                      challenge_id=cid, node=ch["node"], tunnel_id=ch["tunnel_id"],
                      target_action=ch["target_action"], triggers=trig_list,
                      questions=questions[:3])
        return ch

    def resolve_challenge(self, rep, action, now=0.0, source="model", log=None):
        """由主导 LLM 结案当前魔鬼代言人质询：可采纳改走保守动作，或显式给出缓解举措后拍板推进。

        返回 (resolved: bool, mode: str)。
        """
        ch = self.active_challenge
        if ch is None or ch.get("resolved"):
            return True, "NO_ACTIVE_CHALLENGE"
        act = str(action or "").upper()
        cautious_actions = ("HOLD", "REOBSERVE", "WITHDRAW", "PAUSE", "CONSULT", "REVIEW")
        resp = (rep or {}).get("challenge_response")
        has_resp = isinstance(resp, dict)
        resp_dec = str((resp or {}).get("decision") or "").strip().upper() if has_resp else ""
        mitigation = str((resp or {}).get("mitigation") or (resp or {}).get("rebuttal")
                         or (rep or {}).get("reason") or "")[:180]

        # 情形 A：主导 LLM 采纳质询，主动改走保守/核查动作（或显式 DEFER）
        if act in cautious_actions or resp_dec in ("DEFER", "HOLD", "ADOPT_CONCERN", "REOBSERVE"):
            ch["resolved"] = True
            ch["resolution"] = {
                "mode": "DEFERRED",
                "action": act,
                "mitigation": mitigation,
                "resolved_wall": round(float(now or 0.0), 3),
                "source": source,
            }
            self.resolved_challenge_sigs.add(ch["_sig"])
            self.challenges_resolved_deferred += 1
            self.challenge_history.append({k: v for k, v in ch.items() if k != "_sig"})
            self.active_challenge = None
            if log is not None:
                log.write("H4_DEVILS_ADVOCATE_RESOLVED", source="orchestrator",
                          challenge_id=ch["challenge_id"], mode="DEFERRED",
                          action=act, mitigation=mitigation)
            return True, "DEFERRED"

        # 情形 B：主导 LLM 经核查后显式回应魔鬼代言人并写明缓解举措（如降步长/收权）后拍板推进
        if has_resp and resp_dec in ("PROCEED", "MITIGATE_AND_PROCEED", "OVERRIDE", "GO"):
            ch["resolved"] = True
            ch["resolution"] = {
                "mode": "MITIGATED_PROCEED",
                "action": act,
                "mitigation": mitigation,
                "resolved_wall": round(float(now or 0.0), 3),
                "source": source,
            }
            self.resolved_challenge_sigs.add(ch["_sig"])
            self.challenges_resolved_mitigated += 1
            self.challenge_history.append({k: v for k, v in ch.items() if k != "_sig"})
            self.active_challenge = None
            if log is not None:
                log.write("H4_DEVILS_ADVOCATE_RESOLVED", source="orchestrator",
                          challenge_id=ch["challenge_id"], mode="MITIGATED_PROCEED",
                          action=act, mitigation=mitigation)
            return True, "MITIGATED_PROCEED"

        # 情形 C：LLM 重复原高危动作但未对魔鬼代言人质询表态 ⇒ 尚未结案
        return False, "UNANSWERED_CHALLENGE"

    # ─────────── 6) 快照视图与指标汇总 ─────────── #
    def snapshot_view(self):
        """注入总控快照的精简治理看板（零冗余、强可操作，突出 LLM 手术主导权）。"""
        prof = self.delegation_profile()
        out = {
            "mode": "llm_led_line_staff_spc_fmea_hro",
            "commander": "orchestrator_llm",
            "open_andon_n": len(self.open_tickets),
            "open_andon": [t.to_dict() for t in list(self.open_tickets.values())[-3:]],
            "last_feedback": self.last_feedback,
            "mbe_delegated_ops": self.mbe_delegated_ops,
            "mbe_executive_calls": self.mbe_executive_calls,
            "risk_posture": {
                "fmea": dict(self.fmea_last),
                "spc": {
                    "status": self.spc_last.get("status", "IN_CONTROL"),
                    "drift_detected": bool(self.spc_last.get("drift_detected", False)),
                    "triggered_rules": list(self.spc_last.get("triggered_rules") or [])[:4],
                },
                "delegation": {
                    "effective_level": prof["level"],
                    "style": prof["style"],
                    "effective_step_scale": prof["step_scale"],
                    "allow_auto_continue": prof["allow_auto_continue"],
                    "staff_recommended_level": prof["staff_recommended_level"],
                    "safety_ceiling_level": prof["safety_ceiling_level"],
                    "llm_commanded_level": prof["llm_commanded_level"],
                    "llm_commanded_step_scale": prof["llm_commanded_step_scale"],
                },
            },
        }
        if self.pending_gate is not None:
            out["pending_gate"] = dict(self.pending_gate)
        if self.active_challenge is not None and not self.active_challenge.get("resolved"):
            out["active_challenge"] = {
                k: v for k, v in self.active_challenge.items() if k != "_sig"
            }
        return out

    def stats(self):
        tot_ops = self.mbe_delegated_ops + self.mbe_executive_calls
        mbe_ratio = round(self.mbe_delegated_ops / float(tot_ops), 4) if tot_ops > 0 else 0.0
        resolved = [t for t in self.tickets if t.pdca_stage == "CLOSED"]
        mean_r = (round(sum(t.rounds_to_resolve for t in resolved) / float(len(resolved)), 2)
                  if resolved else 0.0)
        return {
            "framework": "LLM-Led Line-Staff + MBE + Andon-PDCA + SPC-FMEA + Dynamic-Delegation + HRO-DualKey",
            "raci_roles": len(RACI_MATRIX),
            "andon_pulls": self.andon_pulls,
            "andon_by_code": dict(self.andon_by_code),
            "andon_open_n": len(self.open_tickets),
            "pdca_closed": self.pdca_closed,
            "mean_resolution_rounds": mean_r,
            "mbe_delegated_ops": self.mbe_delegated_ops,
            "mbe_executive_calls": self.mbe_executive_calls,
            "mbe_delegation_ratio": mbe_ratio,
            # H4.7 扩展遥测
            "fmea_max_rpn": self.fmea_max_rpn,
            "fmea_last": dict(self.fmea_last),
            "fmea_band_counts": dict(self.band_counts),
            "spc_last": dict(self.spc_last),
            "delegation": {
                "effective_level": self.effective_level,
                "effective_step_scale": self.effective_step_scale(),
                "llm_commands": self.llm_delegation_commands,
                "llm_tighter_overrides": self.llm_tighter_overrides,
                "safety_ceiling_caps": self.safety_ceiling_caps,
                "history_n": len(self.delegation_history),
            },
            "stage_gates": {
                "evaluated": self.gates_evaluated,
                "approved": self.gates_approved,
                "approved_keys": sorted(self.approved_gates.keys()),
                "blocked_missing_llm": self.gates_blocked_missing_llm,
                "blocked_staff_qa": self.gates_blocked_staff_qa,
                "llm_held": self.gates_llm_held,
            },
            "devils_advocate": {
                "opened": self.challenges_opened,
                "resolved_mitigated": self.challenges_resolved_mitigated,
                "resolved_deferred": self.challenges_resolved_deferred,
                "active": bool(self.active_challenge and not self.active_challenge.get("resolved")),
            },
            "risk_timeline_n": len(self.risk_timeline),
        }
