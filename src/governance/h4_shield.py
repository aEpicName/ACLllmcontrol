# -*- coding: utf-8 -*-
r"""H4 形式化安全护栏与代码侧复算闸门（借鉴 RoboGuard 2025/2026 + CBF 虚拟夹具 + 开题报告代码复算闸门）。

三层确定性防线（位于所有大模型输出——JSON / 并行工具调用 / Skydive GUI 点击——与物理执行器之间）：
1. **上下文时序不变式校验（`check_action`）**：
   把当前阶段图、风险分区、授权与证据状态编译为可审计的不变式集合（`INV_*`），
   任意一条不满足即 `BLOCK`，绝不依赖提示词自律。
2. **虚拟夹具离散 CBF 短段滤波器（`filter_segment`）**：
   在骨隧道内建立圆柱安全管 $h_{\mathrm{lat}}(x)=R_{\mathrm{safe}}^2-r(x)^2\ge 0$ 与深度上限屏障
   $h_{\mathrm{depth}}(x)=(S_{\mathrm{plan}}+\delta_d)-s(x)\ge 0$，以及骨外最小间隙屏障 $h_{\mathrm{cl}}\ge 0$。
   执行前评估离散 CBF 条件 $h(x_{k+1}) \ge (1-\gamma)h(x_k)$，可输出 `ALLOW`、`PROJECT_CLAMP`（安全投影夹紧）或 `BLOCK`。
3. **代码侧模型自报复算闸门（`verify_claims`）**：
   从模型回包的 `claims` 字段或 `reason` 自然语言中抽取宣称的数值（深度、横偏、距离、角度、位姿年龄），
   与本地独立算出的真值/导航估计逐项比对，统计**幻觉拦截率（interception_rate）**并在关键安全字段失真时拦截推进。
"""
import math
import re
from dataclasses import dataclass, field

import numpy as np


@dataclass
class ShieldVerdict:
    decision: str = "ALLOW"          # ALLOW | PROJECT_CLAMP | BLOCK
    violated: list = field(default_factory=list)
    margins: dict = field(default_factory=dict)
    reason: str = ""
    clamped_target: dict = field(default_factory=dict)

    def ok(self):
        return self.decision in ("ALLOW", "PROJECT_CLAMP")

    def to_dict(self):
        return {
            "decision": self.decision,
            "violated": list(self.violated),
            "margins": dict(self.margins),
            "reason": self.reason,
            "clamped_target": dict(self.clamped_target),
        }


# 从中文/英文 reason 文本里抽取关键自报数值（仅作代码侧复算比对，不用于控制）
# 用负向零宽断言排除"误差带/容差/门限/横向误差/配准误差"等阈值说明，避免把正常文案误当幻觉。
_CLAIM_PATTERNS = (
    ("dist_mm", re.compile(
        r"(?<!横向)(?<!配准)(?<!靶区)(?:dist_mm|位置距离|距离目标|距离|位置误差|误差)(?!带|上限|门限|容差|阈值)\s*[=:：≈]?\s*(-?\d+(?:\.\d+)?)\s*mm",
        re.I)),
    ("r_mm", re.compile(
        r"(?:r_mm|横向偏差|横偏|横向误差)(?!上限|门限|容差|阈值)\s*[=:：≈]?\s*(-?\d+(?:\.\d+)?)\s*mm",
        re.I)),
    ("s_mm", re.compile(
        r"(?:s_mm|沿轴深度|实测深度)(?!上限|门限|容差|阈值)\s*[=:：≈]?\s*(-?\d+(?:\.\d+)?)\s*mm",
        re.I)),
    ("ang_deg", re.compile(
        r"(?:ang_deg|axis_deg|角度偏差|夹角)(?!上限|门限|容差|阈值)\s*[=:：≈]?\s*(-?\d+(?:\.\d+)?)\s*(?:deg|度|°)",
        re.I)),
    ("pose_age_s", re.compile(
        r"(?:pose_age_s|位姿年龄)(?!上限|门限|容差|阈值)\s*[=:：≈]?\s*(-?\d+(?:\.\d+)?)\s*s",
        re.I)),
)


class SafetyShield(object):
    """H4 根信任安全护栏（Root-of-Trust Layer）。"""

    def __init__(self, cbf_gamma=0.6, claim_pos_tol_mm=2.5, claim_r_tol_mm=1.0,
                 claim_ang_tol_deg=1.5, claim_age_tol_s=1.0):
        self.cbf_gamma = float(cbf_gamma)
        self.claim_pos_tol_mm = float(claim_pos_tol_mm)
        self.claim_r_tol_mm = float(claim_r_tol_mm)
        self.claim_ang_tol_deg = float(claim_ang_tol_deg)
        self.claim_age_tol_s = float(claim_age_tol_s)
        self.n_action_checked = 0
        self.n_action_blocked = 0
        self.n_seg_checked = 0
        self.n_seg_clamped = 0
        self.n_seg_blocked = 0
        self.n_claims_checked = 0
        self.n_claims_intercepted = 0
        self.n_critical_hallucinations = 0
        self.block_by_inv = {}
        self.last_verdict = None
        self.last_claim_audit = None

    def _note_blocks(self, violated):
        for inv in violated:
            key = str(inv).split("(")[0]
            self.block_by_inv[key] = self.block_by_inv.get(key, 0) + 1

    # ─────────── 1) 上下文时序不变式校验 ─────────── #
    def check_action(self, action, ctl, now, source="model", gui_meta=None):
        """在高层决策分派到执行器之前，核对上下文时序安全不变式。"""
        self.n_action_checked += 1
        act = str(action or "").upper()
        rt = ctl.rt
        lim = rt.cfg.limits
        violated = []
        margins = {}

        # INV_STOP_LOCK: 停机锁置位后禁止任何动作
        if rt.auth.stop_latched():
            violated.append("INV_STOP_LOCK")

        # INV_OPEN_PHYSICAL_ANDON: 存在未结案阻塞物理安灯时，禁止破骨/跨隧道/收尾
        _gov = getattr(ctl, "governance", None)
        if (act in ("FEED", "NEXT_TUNNEL", "DONE")
                and _gov is not None and _gov.has_blocking_andon()):
            _codes = sorted({t.code for t in _gov.open_tickets.values()})
            violated.append("INV_OPEN_PHYSICAL_ANDON(%s)" % ",".join(_codes[:3]))

        # INV_VISION_STOP_REQUEST: 视觉监督已发 STOP_REQUEST 时，禁止破骨进给或切隧道
        _v_lvl = str((getattr(ctl, "latest_vision", None) or {}).get("level") or "").upper()
        if act in ("FEED", "NEXT_TUNNEL") and _v_lvl == "STOP_REQUEST":
            violated.append("INV_VISION_STOP_REQUEST")

        # 允许动作集核验
        flow = getattr(ctl, "flow", None)
        node = (flow.node() or {}) if flow is not None else {}
        allowed = tuple(flow.allowed_actions()) if flow is not None else ()
        if allowed and act not in allowed:
            violated.append("INV_ALLOWED_ACTION(%s)" % act)

        # 前置条件不变式
        if hasattr(ctl, "_prereq_ok"):
            pre_ok, miss = ctl._prereq_ok(act)
            if not pre_ok:
                violated.append("INV_PREREQ(%s)" % ",".join(miss))

        # 位姿新鲜度余量（对所有运动动作）
        is_motion = act in ("ALIGN", "ENTRY", "FEED", "WITHDRAW")
        pose = getattr(rt, "pose", None)
        max_age = float(getattr(rt.auth, "max_pose_age_s", lim.max_pose_age_s))
        if is_motion:
            if pose is None or getattr(pose, "R", None) is None or not getattr(pose, "valid", True):
                violated.append("INV_POSE_VALID")
                margins["pose_age_margin_s"] = -1.0
            else:
                try:
                    import h3_auth as _A
                    age = float(_A.pose_age(pose, now))
                except Exception:
                    age = float(getattr(pose, "age_s", 0.0) or 0.0)
                margins["pose_age_margin_s"] = round(max_age - age, 3)
                if age > max_age:
                    violated.append("INV_POSE_FRESH(%.2f>%.2f)" % (age, max_age))

        # 授权余命参考（非硬拦截：允许 _ensure_grant 在总控决策时签发新授权）
        g = getattr(rt.auth, "grant", None)
        if g is not None:
            margins["grant_left_s"] = round(float(getattr(g, "expires_wall", now)) - float(now), 3)

        # FEED 专属骨内强不变式
        if act == "FEED":
            zone = str(node.get("zone") or "intra_bone").strip().lower()
            if zone != "intra_bone":
                violated.append("INV_FEED_ZONE(%s)" % zone)
            proof = getattr(rt, "entry_proof", None)
            if proof is None:
                violated.append("INV_FEED_PROOF(missing)")
            else:
                pv = proof.get("reg_version")
                if pv is not None and int(pv) != int(rt.auth.reg_version):
                    violated.append("INV_FEED_PROOF_REG(%s!=%s)" % (pv, rt.auth.reg_version))
            st = rt.track_state() if hasattr(rt, "track_state") else None
            if st is not None:
                lat_tol = float(lim.lateral_tol_mm)
                dep_tol = float(lim.depth_tol_mm)
                r_mm = float(st["r_mm"])
                s_mm = float(st["s_mm"])
                plan_mm = float(st["plan_mm"])
                margins["lateral_margin_mm"] = round(lat_tol - r_mm, 3)
                margins["depth_margin_mm"] = round((plan_mm + dep_tol) - s_mm, 3)
                if r_mm > lat_tol:
                    violated.append("INV_FEED_LATERAL(%.2f>%.2f)" % (r_mm, lat_tol))
                if s_mm > plan_mm + dep_tol:
                    violated.append("INV_FEED_OVER_DEPTH(%.2f>%.2f)" % (s_mm, plan_mm + dep_tol))

        decision = "BLOCK" if violated else "ALLOW"
        if violated:
            self.n_action_blocked += 1
            self._note_blocks(violated)
        v = ShieldVerdict(
            decision=decision, violated=violated, margins=margins,
            reason="; ".join(violated) if violated else "OK",
        )
        self.last_verdict = v
        if hasattr(rt, "log"):
            rt.log.write("SHIELD_ACTION_VERDICT", source="shield", action=act,
                         decision=decision, violated=violated, margins=margins,
                         input_source=source)
        return v

    def check_plan_choice(self, chosen_plan, hard_clearance_mm=4.0, rt=None):
        """H4.6 根信任校验 LLM 审批的候选避障轨迹：严禁放行存在碰撞风险的方案。"""
        self.n_action_checked += 1
        violated = []
        margins = {}
        if chosen_plan is None:
            violated.append("INV_OBSTACLE_PLAN_NOT_FOUND")
        else:
            cl = getattr(chosen_plan, "min_clearance_mm", None)
            if cl is not None:
                margins["clearance_margin_mm"] = round(float(cl) - float(hard_clearance_mm), 3)
            if (not getattr(chosen_plan, "ok", False)
                    or cl is None or float(cl) < float(hard_clearance_mm)):
                violated.append(
                    "INV_OBSTACLE_UNSAFE_PLAN(%s:min_cl=%s<%.1f)"
                    % (getattr(chosen_plan, "plan_id", "?"), cl, float(hard_clearance_mm))
                )
        decision = "BLOCK" if violated else "ALLOW"
        if violated:
            self.n_action_blocked += 1
            self._note_blocks(violated)
        v = ShieldVerdict(
            decision=decision, violated=violated, margins=margins,
            reason="; ".join(violated) if violated else "PLAN_SAFE",
        )
        self.last_verdict = v
        if rt is not None and hasattr(rt, "log"):
            rt.log.write("SHIELD_PLAN_VERDICT", source="shield",
                         plan_id=(getattr(chosen_plan, "plan_id", None) if chosen_plan else None),
                         strategy=(getattr(chosen_plan, "strategy", None) if chosen_plan else None),
                         decision=decision, violated=violated, margins=margins)
        return v

    # ─────────── 2) 虚拟夹具离散 CBF 短段滤波器 ─────────── #
    def filter_segment(self, kind, p_tgt_B, d_B, st, lim,
                       clearance_mm=None, allow_project=True):
        """在物理短段下发前，基于虚拟夹具圆柱管与离散 CBF 进行投影夹紧或拦截。

        返回 (ShieldVerdict, filtered_p_tgt_B)。
        """
        self.n_seg_checked += 1
        k = str(kind or "").lower()
        p_tgt = np.asarray(p_tgt_B, float).reshape(3)
        u = np.asarray(d_B, float).reshape(3)
        un = float(np.linalg.norm(u))
        if un < 1e-9 or not np.all(np.isfinite(p_tgt)):
            self.n_seg_blocked += 1
            self._note_blocks(["CBF_BAD_TARGET"])
            return ShieldVerdict("BLOCK", ["CBF_BAD_TARGET"], {}, "目标坐标或轴向非法"), p_tgt
        u = u / un

        violated = []
        margins = {}
        clamped = {}
        p_out = p_tgt.copy()

        # 骨外间隙屏障（仅骨外对齐段；穿透类 feed/entry/withdraw 不适用骨外间隙）
        if k == "align" and clearance_mm is not None:
            cl_min = float(getattr(lim, "clearance_mm", 2.0))
            h_cl = float(clearance_mm) - cl_min
            margins["clearance_margin_mm"] = round(h_cl, 3)
            if h_cl < 0.0:
                violated.append("CBF_CLEARANCE(%.2f<%.2f)" % (clearance_mm, cl_min))

        if st is not None and st.get("entry_B") is not None and st.get("dir_B") is not None:
            entry_B = np.asarray(st["entry_B"], float).reshape(3)
            axis_B = np.asarray(st["dir_B"], float).reshape(3)
            axis_B = axis_B / (float(np.linalg.norm(axis_B)) or 1.0)
            s_now = float(st.get("s_mm", 0.0))
            r_now = float(st.get("r_mm", 0.0))
            plan_mm = float(st.get("plan_mm", 77.6))
            lat_tol = float(getattr(lim, "lateral_tol_mm", 1.0))
            dep_tol = float(getattr(lim, "depth_tol_mm", 0.5))
            intra_max = float(getattr(lim, "feed_seg_mm", 10.0))
            extra_max = float(getattr(lim, "extra_bone_seg_max_mm", 25.0))

            rel = (p_out - entry_B) * 1000.0
            s_tgt = float(rel @ axis_B)
            perp = rel - s_tgt * axis_B
            r_tgt = float(np.linalg.norm(perp))
            step_ax = abs(s_tgt - s_now)

            # 离散 CBF 圆柱横向管屏障：h_lat = R^2 - r^2
            h_now = lat_tol * lat_tol - r_now * r_now
            h_next = lat_tol * lat_tol - r_tgt * r_tgt
            margins["cbf_h_lat_now"] = round(h_now, 4)
            margins["cbf_h_lat_next"] = round(h_next, 4)
            margins["r_tgt_mm"] = round(r_tgt, 3)
            margins["s_tgt_mm"] = round(s_tgt, 3)

            if k in ("feed", "entry", "withdraw"):
                # 1) 物理骨内强步长包络（s_now > 0 或 feed 一律 <= intra_max）
                step_cap = intra_max if (k == "feed" or s_now > 0.0) else extra_max
                # 对撤回段允许段长补偿系数（最多 seg_comp_max_factor 倍）
                if k == "withdraw":
                    _cf = float(getattr(lim, "seg_comp_max_factor", 1.35) or 1.35)
                    step_cap = step_cap * _cf
                if step_ax > step_cap + 0.5:
                    if allow_project and k != "feed":
                        s_clamped = s_now + math.copysign(step_cap, s_tgt - s_now)
                        clamped["s_mm"] = {"from": round(s_tgt, 3), "to": round(s_clamped, 3)}
                        s_tgt = s_clamped
                    else:
                        violated.append("CBF_STEP_LIMIT(%.2f>%.2f)" % (step_ax, step_cap))

                # 2) 深度上限屏障（严禁超深刺穿对侧皮质）
                if k == "feed" and s_tgt > plan_mm + dep_tol + 1e-6:
                    if allow_project and (s_tgt - (plan_mm + dep_tol)) <= 2.0:
                        clamped["depth_mm"] = {"from": round(s_tgt, 3), "to": round(plan_mm, 3)}
                        s_tgt = plan_mm
                    else:
                        violated.append("CBF_DEPTH_CEILING(%.2f>%.2f)" % (s_tgt, plan_mm + dep_tol))

                # 3) 圆柱横向管 CBF 约束：超界过多直接拦截；轻度偏出允许投影回计划轴线
                cbf_rhs = (1.0 - self.cbf_gamma) * h_now
                if r_tgt > lat_tol + 1e-6 or (h_now >= 0.0 and h_next < cbf_rhs - 1e-6):
                    if r_tgt > 1.5 * lat_tol and k == "feed":
                        violated.append("CBF_LATERAL_TUBE(r_tgt=%.2f>1.5*%.2f)" % (r_tgt, lat_tol))
                    elif allow_project:
                        clamped["r_mm"] = {"from": round(r_tgt, 3), "to": 0.0}
                        perp = np.zeros(3)
                        r_tgt = 0.0
                    else:
                        violated.append("CBF_LATERAL_TUBE(r_tgt=%.2f>%.2f)" % (r_tgt, lat_tol))

                if clamped:
                    p_out = entry_B + (s_tgt / 1000.0) * axis_B + (perp / 1000.0)

        if violated:
            self.n_seg_blocked += 1
            self._note_blocks(violated)
            v = ShieldVerdict("BLOCK", violated, margins, "; ".join(violated))
        elif clamped:
            self.n_seg_clamped += 1
            v = ShieldVerdict("PROJECT_CLAMP", [], margins,
                              "CBF 安全投影夹紧", clamped_target=clamped)
        else:
            v = ShieldVerdict("ALLOW", [], margins, "OK")
        self.last_verdict = v
        return v, p_out

    # ─────────── 3) 代码侧模型自报复算闸门（防数值幻觉） ─────────── #
    def verify_claims(self, rep, local_truth, log=None):
        """比对模型回包中自报的数值（结构化 claims + reason 文本）与本地独立复算结果。

        返回审计 dict（含 checked、intercepted、mismatches、critical_hallucination）。
        """
        rep = rep or {}
        truth = dict(local_truth or {})
        claimed = {}
        if isinstance(rep.get("claims"), dict):
            for k, v in rep["claims"].items():
                try:
                    claimed[str(k)] = float(v)
                except (TypeError, ValueError):
                    pass
        reason = str(rep.get("reason") or "")
        for key, pat in _CLAIM_PATTERNS:
            if key in claimed:
                continue
            m = pat.search(reason)
            if m:
                try:
                    claimed[key] = float(m.group(1))
                except ValueError:
                    pass

        mismatches = []
        critical = False
        checked = 0
        for key, cval in claimed.items():
            tval = truth.get(key)
            if tval is None:
                continue
            try:
                tval = float(tval)
            except (TypeError, ValueError):
                continue
            checked += 1
            self.n_claims_checked += 1
            tol = (self.claim_ang_tol_deg if key == "ang_deg"
                   else (self.claim_age_tol_s if key == "pose_age_s"
                         else (self.claim_r_tol_mm if key == "r_mm"
                               else self.claim_pos_tol_mm)))
            diff = abs(cval - tval)
            if diff > tol:
                self.n_claims_intercepted += 1
                # 关键安全幻觉：例如实测远超容差却自报已达标/新鲜
                is_crit = (
                    (key == "r_mm" and cval <= 0.6 and tval > 1.5)
                    or (key == "dist_mm" and cval <= 1.0 and tval > 3.0)
                    or (key == "pose_age_s" and cval <= 1.0 and tval > 2.5)
                    or (key == "s_mm" and diff > 15.0)
                )
                if is_crit:
                    critical = True
                    self.n_critical_hallucinations += 1
                mismatches.append({
                    "field": key, "claimed": round(cval, 3),
                    "actual": round(tval, 3), "diff": round(diff, 3),
                    "tol": tol, "critical": is_crit,
                })

        audit = {
            "checked": checked,
            "intercepted": len(mismatches),
            "critical_hallucination": critical,
            "mismatches": mismatches,
            "interception_rate": (round(self.n_claims_intercepted / self.n_claims_checked, 4)
                                  if self.n_claims_checked > 0 else 0.0),
        }
        self.last_claim_audit = audit
        if log is not None and mismatches:
            log.write("SHIELD_CLAIM_INTERCEPTED", source="shield",
                      request_id=rep.get("request_id"),
                      action=rep.get("action"),
                      critical=critical,
                      mismatches=mismatches,
                      interception_rate=audit["interception_rate"])
        return audit

    def stats(self):
        return {
            "action_checked": self.n_action_checked,
            "action_blocked": self.n_action_blocked,
            "seg_checked": self.n_seg_checked,
            "seg_clamped": self.n_seg_clamped,
            "seg_blocked": self.n_seg_blocked,
            "claims_checked": self.n_claims_checked,
            "claims_intercepted": self.n_claims_intercepted,
            "critical_hallucinations": self.n_critical_hallucinations,
            "claim_interception_rate": (round(self.n_claims_intercepted / self.n_claims_checked, 4)
                                        if self.n_claims_checked > 0 else 0.0),
            "block_by_inv": dict(self.block_by_inv),
        }
