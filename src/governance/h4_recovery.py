# -*- coding: utf-8 -*-
"""H4 闭环纠偏恢复引擎（借鉴 SRT-H Science Robotics 2025 分层自我纠偏思想）。

核心区别于 H3v1：
- H3v1 遇到入口几何轻度超差、机械臂挡住标识物（连续 ESTIMATE_FAILED）或安全护栏拦截时，
  只会 `_hold()` 原地停滞或等 `deadman_s` 超时锁停。
- H4 在不违背任何安全底线的前提下，引入**有界、分场景的闭环恢复剧本（Playbooks）**：
  1. `GEOMETRY_REALIGN`：入口复核几何不满足（横偏/朝向超差）⇒ 沿轴退回骨外安全缓冲（s = -10 mm）
     再精细重对齐，严禁在骨面或骨内侧向拖拽；
  2. `OCCLUSION_MICRO_RETREAT`：骨外连续观测失败（机械臂遮挡标记，n_markers < 3）且尚未触发死人开关
     ⇒ 向最近一次高可见度/低条件数构型做受限微退，恢复光学跟踪；若物理上已在骨内（s > 0），
     绝不允许非轴向退避，只允许纯轴向微撤或保持转人工；
  3. `STALE_OBS_REOBSERVE`：位姿临近过期或配准换版 ⇒ 触发 `IMMEDIATE_PAIR` 立即复观；
  4. `SHIELD_VETO_ADJUST`：护栏拦截动作 ⇒ 自动把认知路由升级为 System-2（开启 thinking）
     并把具体违背的不变式与余量反馈给总控纠偏。
- 每类剧本均带严格重试预算；预算耗尽立即升级为 `ESCALATE_REVIEW`，绝不无限循环。
"""


class RecoveryEngine(object):
    DEFAULT_BUDGETS = {
        "GEOMETRY_REALIGN": 2,
        "OCCLUSION_MICRO_RETREAT": 2,
        "STALE_OBS_REOBSERVE": 3,
        "SHIELD_VETO_ADJUST": 2,
    }

    def __init__(self, budgets=None):
        self.budgets = dict(self.DEFAULT_BUDGETS)
        if budgets:
            self.budgets.update({str(k): int(v) for k, v in budgets.items()})
        self.used = {k: 0 for k in self.budgets}
        self.history = []
        self.last_good_pose_s_mm = None
        self.last_good_q = None
        self.active_plan = None

    def note_good_observation(self, s_mm=None, q=None, n_markers=0, coplanar_risk=False):
        """记录最近一次高可见度、低病态的观测姿态，供遮挡恢复微退参考。"""
        if int(n_markers or 0) >= 3 and not coplanar_risk:
            if s_mm is not None:
                self.last_good_pose_s_mm = float(s_mm)
            if q is not None:
                self.last_good_q = [float(x) for x in q]

    def remaining(self, fault_kind):
        cap = int(self.budgets.get(fault_kind, 0))
        return max(0, cap - int(self.used.get(fault_kind, 0)))

    def diagnose(self, state):
        """根据当前运行态快照诊断是否需要启动纠偏恢复剧本。

        state 字段：
          - proof_denied: dict|None（入口几何拒签）
          - consec_est_fail: int（连续观测失败批次数）
          - s_mm: float|None（当前沿轴深度，>0 在骨内，<=0 在骨外）
          - pose_age_s: float|None
          - max_pose_age_s: float
          - shield_blocked: bool
          - shield_violated: list[str]
          - stop_latched: bool
        """
        st = dict(state or {})
        if st.get("stop_latched"):
            return {"needed": False, "fault": None, "action": "NONE",
                    "reason": "STOP_LATCHED"}

        s_mm = st.get("s_mm")
        in_bone = (s_mm is not None and float(s_mm) > 0.0)

        # 1) 入口复核几何拒签 → 骨外安全缓冲重对齐
        if st.get("proof_denied"):
            return self._issue(
                "GEOMETRY_REALIGN",
                recommended_action="ALIGN" if not in_bone else "WITHDRAW",
                target_s_mm=-10.0,
                require_thinking=True,
                reason="入口复核几何不满足（%s）：退回骨外 s=-10 mm 缓冲后重新精对齐"
                       % (st["proof_denied"].get("reason") or "?"),
            )

        # 2) 连续观测遮挡（机械臂挡住标识物，但尚未撞死人开关）
        if int(st.get("consec_est_fail") or 0) >= 2:
            if in_bone:
                # 骨内绝不允许侧向退避：只允许纯轴向小步撤回或转人工
                return self._issue(
                    "OCCLUSION_MICRO_RETREAT",
                    recommended_action="HOLD",
                    target_s_mm=None,
                    require_thinking=True,
                    reason="骨内阶段连续观测失效（%d 批）：禁止非轴向退避，保持并请求复观/人工确认"
                           % int(st["consec_est_fail"]),
                )
            retreat_s = (self.last_good_pose_s_mm
                         if (self.last_good_pose_s_mm is not None and self.last_good_pose_s_mm <= 0.0)
                         else (float(s_mm) - 10.0 if s_mm is not None else -20.0))
            return self._issue(
                "OCCLUSION_MICRO_RETREAT",
                recommended_action="ENTRY",
                target_s_mm=min(0.0, retreat_s),
                require_thinking=True,
                reason="骨外连续观测遮挡（%d 批）：沿轴微退至高可见度位姿 s=%.1f mm 恢复光学追踪"
                       % (int(st["consec_est_fail"]), min(0.0, retreat_s)),
            )

        # 3) 位姿临近过期 → 立即复观
        age = st.get("pose_age_s")
        max_age = float(st.get("max_pose_age_s") or 1.6)
        if age is not None and float(age) >= 0.85 * max_age:
            return self._issue(
                "STALE_OBS_REOBSERVE",
                recommended_action="REOBSERVE",
                mode="IMMEDIATE_PAIR",
                require_thinking=False,
                reason="位姿年龄 %.2fs 接近门限 %.2fs：立即采一对新帧刷新观测" % (float(age), max_age),
            )

        # 4) 护栏拦截 → 升级为深度思考并携带违背不变式重决策
        if st.get("shield_blocked"):
            return self._issue(
                "SHIELD_VETO_ADJUST",
                recommended_action="HOLD",
                require_thinking=True,
                reason="安全护栏拦截（%s）：切换 System-2 深度推理重新制定合规动作"
                       % ",".join(st.get("shield_violated") or []),
            )

        return {"needed": False, "fault": None, "action": "NONE", "reason": "NOMINAL"}

    def _issue(self, fault, recommended_action, target_s_mm=None,
               mode=None, require_thinking=True, reason=""):
        rem = self.remaining(fault)
        if rem <= 0:
            plan = {
                "needed": True,
                "fault": fault,
                "escalate": True,
                "action": "REVIEW",
                "target_s_mm": None,
                "mode": None,
                "require_thinking": True,
                "budget_left": 0,
                "reason": "恢复预算耗尽（%s）：转人工复核" % fault,
            }
            self.active_plan = plan
            self.history.append(dict(plan))
            return plan
        self.used[fault] = int(self.used.get(fault, 0)) + 1
        plan = {
            "needed": True,
            "fault": fault,
            "escalate": False,
            "action": recommended_action,
            "target_s_mm": target_s_mm,
            "mode": mode,
            "require_thinking": bool(require_thinking),
            "budget_left": self.remaining(fault),
            "reason": reason,
        }
        self.active_plan = plan
        self.history.append(dict(plan))
        return plan

    def clear_active(self):
        self.active_plan = None

    def stats(self):
        return {
            "budgets": dict(self.budgets),
            "used": dict(self.used),
            "total_triggers": len(self.history),
            "escalations": sum(1 for h in self.history if h.get("escalate")),
            "last_good_pose_s_mm": self.last_good_pose_s_mm,
        }
