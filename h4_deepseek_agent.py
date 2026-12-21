# -*- coding: utf-8 -*-
"""H4 DeepSeek-V4.1-Flash-1214 原生能力深度集成模块。

依据本地接口实测规范（`DeepSeek_API_调用规范.md`），深度挖掘 `deepseek-flash` 两项原生优势：
1. **双速认知路由（`CognitiveRouter`）**：
   - 利用请求体顶层 `"thinking": {"type": "disabled" | "enabled"}` 开关：
     * **System-1 快思考（`disabled`）**：常态骨外巡航、常规进给/撤回续推、例行专员复核，
       省去每轮 1500–4000 推理 token 与 10–18 s 延迟，从根源缓解 `STALE_EPOCH` 与授权超时。
     * **System-2 慢思考（`enabled`）**：术前阶段图规划、边界验证（`VERIFY` / 首次 `FEED` / `DONE`）、
       暂停会诊、阻断告警、安全护栏拦截、闭环恢复剧本与重试轮次自动升档，保高危决策推理深度。
   - 支持 `policy="adaptive" | "always_on" | "always_off"` 三档，直接支撑开题报告“思考模式与工具调用解耦消融”。
2. **并行手术诊断工具箱（`SurgicalToolBox` + `run_parallel_tool_loop`）**：
   - 提供 6 个确定性只读诊断工具（几何/配准/护栏/误差预算/相机 ROI/恢复剧本查询），
     遵循 OpenAI/DeepSeek 严格工具回环协议：
     * 原样回传 `assistant.tool_calls`；
     * 按 `tool_call_id` 顺序 1:1 返回 `role="tool"`；
     * 工具异常捕获为 `{"error": ...}` 永不崩溃；
     * 末轮移除 `tools` 并临时追加强制 JSON 提醒，请求后 `pop()` 保持消息历史干净；
     * 严守 `DSH_R5_ALLOW_API` 离线门控，离线自测零外网调用。
"""
import json
import time


class CognitiveRouter(object):
    """System-1 (thinking=disabled) / System-2 (thinking=enabled) 动态认知路由器。"""

    VALID_POLICIES = ("adaptive", "always_on", "always_off")

    def __init__(self, policy="adaptive"):
        p = str(policy or "adaptive").strip().lower()
        if p not in self.VALID_POLICIES:
            p = "adaptive"
        self.policy = p
        self.fast_calls = 0
        self.slow_calls = 0
        self.escalation_reasons = {}
        self.last_decision = None

    def decide(self, role="orchestrator", phase=None, zone=None,
               paused=False, blocking_warns=0, shield_blocked=False,
               recovery_active=False, retry_idx=0, has_anomaly=False,
               critical_action_hint=None, andon_open=False, prereq_denied=False,
               spc_drift=False, fmea_band="GREEN", gate_pending=False,
               challenge_open=False, llm_delegation=None):
        """决定本次请求使用 thinking='enabled' 还是 'disabled'，返回 (thinking_type, reason)。"""
        r = str(role or "orchestrator").strip().lower()
        ph = str(phase or "").strip().upper()
        zn = str(zone or "").strip().lower()
        hint = str(critical_action_hint or "").strip().upper()
        fb = str(fmea_band or "GREEN").strip().upper()
        ldel = str(llm_delegation or "").strip().upper()

        if self.policy == "always_on":
            mode, reason = "enabled", "POLICY_ALWAYS_ON"
        elif self.policy == "always_off":
            mode, reason = "disabled", "POLICY_ALWAYS_OFF"
        else:
            reasons = []
            if r == "planner":
                reasons.append("PLANNER_PHASE_DESIGN")
            if paused:
                reasons.append("PAUSED_CONSULT")
            if int(blocking_warns or 0) > 0:
                reasons.append("BLOCKING_WARN")
            if shield_blocked:
                reasons.append("SHIELD_VETO")
            if recovery_active:
                reasons.append("RECOVERY_PLAYBOOK")
            if andon_open and r == "orchestrator":
                reasons.append("ANDON_EXCEPTION")
            if prereq_denied and r == "orchestrator":
                reasons.append("PREREQ_FEEDBACK_CORRECTION")
            if spc_drift and r == "orchestrator":
                reasons.append("SPC_LEADING_DRIFT")
            if fb in ("ORANGE", "RED") and r == "orchestrator":
                reasons.append("FMEA_%s" % fb)
            if gate_pending and r == "orchestrator":
                reasons.append("WHO_DUAL_KEY_GATE")
            if challenge_open and r == "orchestrator":
                reasons.append("DEVILS_ADVOCATE_CHALLENGE")
            if ldel in ("L1", "L2") and r == "orchestrator":
                reasons.append("LLM_TIGHT_DELEGATION_%s" % ldel)
            if int(retry_idx or 0) > 0:
                reasons.append("RETRY_ATTEMPT")
            if has_anomaly:
                reasons.append("ANOMALY_REPORTED")
            if ph in ("VERIFY", "ENTRY_VERIFY", "BONE_ENTRY", "FINALIZE", "NEXT_TUNNEL") or hint in ("VERIFY", "DONE", "NEXT_TUNNEL"):
                reasons.append("BOUNDARY_GATE")
            if zn == "intra_bone" and r == "orchestrator" and hint == "FEED_FIRST":
                reasons.append("FIRST_INTRA_BONE_FEED")

            if reasons:
                mode = "enabled"
                reason = "+".join(reasons)
            else:
                mode = "disabled"
                reason = "ROUTINE_NOMINAL"

        if mode == "enabled":
            self.slow_calls += 1
            self.escalation_reasons[reason] = self.escalation_reasons.get(reason, 0) + 1
        else:
            self.fast_calls += 1
        self.last_decision = {"role": r, "thinking": mode, "reason": reason}
        return mode, reason

    def stats(self):
        total = self.fast_calls + self.slow_calls
        return {
            "policy": self.policy,
            "total_calls": total,
            "fast_calls": self.fast_calls,
            "slow_calls": self.slow_calls,
            "fast_ratio": round(self.fast_calls / total, 4) if total > 0 else 0.0,
            "escalation_reasons": dict(self.escalation_reasons),
            "last": self.last_decision,
        }


# DeepSeek-V4.1-Flash 并行工具调用 Schema 定义（明确单位、坐标系与必填项）
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "inspect_geometry",
            "description": "查询当前针尖与计划骨隧道轴线的实时几何状态（单位：mm / deg，骨体坐标系 B）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_vectors": {
                        "type": "boolean",
                        "description": "是否返回入口点与轴向 3D 向量（米）。",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_registration",
            "description": "查询当前光学配准状态：配准版本 reg_version、位姿年龄 pose_age_s、可见标识物数、Q 点残差与四点 SVD 条件数。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_safety_shield",
            "description": "预演检查某个候选动作是否会通过根信任安全护栏（SafetyShield）的时序不变式校验，返回 ALLOW/BLOCK 与安全余量。",
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_action": {
                        "type": "string",
                        "description": "待校验的动作名，如 ALIGN/ENTRY/VERIFY/FEED/WITHDRAW/HOLD/DONE。",
                    }
                },
                "required": ["candidate_action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_error_budget",
            "description": "查询当前六项误差预算分解（eps_calib/marker/triang/pnp/sync/exec，单位 mm）、RSS 总误差及主导误差项。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_camera_roi",
            "description": "对指定相机视口的归一化坐标 [u_norm, v_norm] 做局部高清 ROI 裁切与像素统计，用于局部遮挡或针尖接触核查。",
            "parameters": {
                "type": "object",
                "properties": {
                    "camera": {"type": "string", "description": "相机名：fixed_a / fixed_b / fixed_c"},
                    "u_norm": {"type": "number", "description": "水平归一化坐标 [0.0..1.0]"},
                    "v_norm": {"type": "number", "description": "垂直归一化坐标 [0.0..1.0]"},
                    "box_frac": {"type": "number", "description": "裁切边长占比，默认 0.30"},
                },
                "required": ["camera", "u_norm", "v_norm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "propose_recovery",
            "description": "查询 SRT-H 闭环纠偏恢复引擎对当前工况的诊断建议及各类剧本剩余重试预算。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_obstacle_plans",
            "description": "查询底层无真值避障规划器生成的全部候选路径（plan_id/策略/最小间隙/路径长度/推荐度）、当前授权状态、高频安全监测告警及未结案安灯工单。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_risk_posture",
            "description": "查询 H4.7 管理学风险治理态势：SPC 统计过程控制图（EWMA/趋势规则）、动态 FMEA 风险优先级（RPN=S×O×D 与绿/黄/橙/红态势）、当前权变授权档位（L1-L4 与 step_scale）、待审签 WHO 四眼双签门控清单及未结案魔鬼代言人质询单。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


class SurgicalToolBox(object):
    """8 个确定性只读手术诊断工具（零副作用，不修改控制器/物理状态）。"""

    def __init__(self, ctl):
        self.ctl = ctl
        self.call_count = 0
        self.calls_by_name = {}

    def schemas(self):
        return list(TOOL_SCHEMAS)

    def execute(self, name, arguments=None):
        """执行单个工具调用；任何异常均捕获为 {"error": ...} 返回，不中断工具回环。"""
        fn_name = str(name or "").strip()
        self.call_count += 1
        self.calls_by_name[fn_name] = self.calls_by_name.get(fn_name, 0) + 1
        try:
            if isinstance(arguments, str):
                args = json.loads(arguments) if arguments.strip() else {}
            elif isinstance(arguments, dict):
                args = dict(arguments)
            else:
                args = {}
            handler = getattr(self, "_tool_" + fn_name, None)
            if handler is None:
                return {"error": "UNKNOWN_TOOL(%s)" % fn_name}
            return handler(args)
        except Exception as exc:
            return {"error": "%s:%s" % (type(exc).__name__, exc)}

    def _tool_inspect_geometry(self, args):
        rt = self.ctl.rt
        st = rt.track_state() if hasattr(rt, "track_state") else None
        if st is None:
            return {"valid": False, "reason": "NO_TRACK_STATE"}
        out = {
            "valid": True,
            "unit_pos": "mm",
            "unit_ang": "deg",
            "s_mm": round(float(st.get("s_mm", 0.0)), 3),
            "r_mm": round(float(st.get("r_mm", 0.0)), 3),
            "plan_mm": round(float(st.get("plan_mm", 0.0)), 3),
            "ang_deg": round(float(st.get("ang_deg", 0.0)), 3),
            "in_bone": bool(float(st.get("s_mm", 0.0)) > 0.0),
            "depth_remaining_mm": round(float(st.get("plan_mm", 0.0)) - float(st.get("s_mm", 0.0)), 3),
        }
        if args.get("include_vectors"):
            for k in ("entry_B", "dir_B"):
                if st.get(k) is not None:
                    out[k] = [round(float(x), 5) for x in st[k]]
        return out

    def _now_wall(self):
        clk = getattr(self.ctl.rt, "clock", None)
        if clk is not None and hasattr(clk, "wall"):
            return float(clk.wall())
        return time.time()

    def _tool_inspect_registration(self, _args):
        rt = self.ctl.rt
        pose = getattr(rt, "pose", None)
        now = self._now_wall()
        age = None
        if pose is not None:
            try:
                import h3_auth as _A
                age = round(float(_A.pose_age(pose, now)), 3)
            except Exception:
                age = getattr(pose, "age_s", None)
        eb = getattr(self.ctl, "error_budget", None)
        last_svd = (eb.last or {}).get("svd") if (eb and eb.last) else None
        _reg = getattr(pose, "reg", None) if pose is not None else None
        _fit_rms = (getattr(_reg, "fit_rms_mm", None) if _reg is not None else None)
        if _fit_rms is None and pose is not None:
            _fit_rms = getattr(pose, "fit_rms_mm", None)
        _q_err = (getattr(_reg, "q_err_mm", None) if _reg is not None else None)
        if _q_err is None and pose is not None:
            _q_err = getattr(pose, "q_err_mm", None)
        return {
            "reg_version": int(getattr(rt.auth, "reg_version", 0)),
            "pose_valid": bool(pose is not None and getattr(pose, "valid", False)),
            "pose_age_s": age,
            "max_pose_age_s": float(rt.cfg.limits.max_pose_age_s),
            "n_markers": int(getattr(pose, "n_markers", 0) or 0) if pose is not None else 0,
            "fit_rms_mm": None if _fit_rms is None else round(float(_fit_rms), 4),
            "q_err_mm": None if _q_err is None else round(float(_q_err), 4),
            "entry_proof_valid": bool(getattr(rt, "entry_proof", None) is not None),
            "marker_svd": last_svd,
        }

    def _tool_inspect_safety_shield(self, args):
        act = str(args.get("candidate_action") or "").strip().upper()
        if not act:
            return {"error": "MISSING_CANDIDATE_ACTION"}
        shield = getattr(self.ctl, "shield", None)
        if shield is None:
            return {"enabled": False, "note": "SHIELD_NOT_ATTACHED"}
        # 预演检查：不污染正式拦截计数（使用临时浅拷贝核验逻辑）
        from h4_shield import SafetyShield
        probe = SafetyShield(cbf_gamma=shield.cbf_gamma)
        # 禁用日志写入（用轻量代理隔离 rt.log）
        v = _dry_run_shield_check(probe, act, self.ctl, self._now_wall())
        return v.to_dict()

    def _tool_inspect_error_budget(self, _args):
        eb = getattr(self.ctl, "error_budget", None)
        if eb is None:
            return {"available": False}
        return eb.summary()

    def _tool_inspect_camera_roi(self, args):
        cam = str(args.get("camera") or "fixed_a")
        u = float(args.get("u_norm", 0.5))
        v = float(args.get("v_norm", 0.5))
        frac = float(args.get("box_frac", 0.30))
        img = None
        if hasattr(self.ctl, "_cockpit_cam_images"):
            try:
                cams_map = self.ctl._cockpit_cam_images(now=self._now_wall())
                img = (cams_map or {}).get(cam)
            except Exception:
                img = None
        if img is None:
            rt = self.ctl.rt
            if hasattr(rt, "ring") and rt.ring is not None:
                try:
                    picks = rt.ring.recent(1)
                    if picks:
                        img = (picks[-1].get("cams") or {}).get(cam)
                except Exception:
                    img = None
        if img is None:
            return {"available": False, "camera": cam, "reason": "NO_IMAGE_AVAILABLE"}
        from h4_cockpit import crop_camera_roi
        import numpy as np
        crop, meta = crop_camera_roi(img, u, v, box_frac=frac, out_size=(256, 256))
        arr = np.asarray(crop, dtype=float)
        return {
            "available": True,
            "camera": cam,
            "u_norm": round(u, 4),
            "v_norm": round(v, 4),
            "roi_meta": meta,
            "mean_rgb": [round(float(x), 1) for x in arr.mean(axis=(0, 1))],
            "std_luma": round(float(arr.mean(axis=2).std()), 2),
        }

    def _tool_propose_recovery(self, _args):
        rec = getattr(self.ctl, "recovery", None)
        if rec is None:
            return {"available": False}
        return {
            "available": True,
            "active_plan": rec.active_plan,
            "stats": rec.stats(),
        }

    def _tool_inspect_obstacle_plans(self, _args):
        cands = list(getattr(self.ctl, "candidate_avoid_plans", None) or [])
        act = getattr(self.ctl, "active_avoid_plan", None)
        gov = getattr(self.ctl, "governance", None)
        hf = getattr(self.ctl, "hf_monitor", None)
        return {
            "available": True,
            "n_candidates": len(cands),
            "candidates": [c.to_summary() for c in cands],
            "active_plan": (act.to_summary() if act is not None else None),
            "open_andon": (gov.snapshot_view().get("open_andon") if gov is not None else []),
            "hf_monitor": (hf.stats() if hf is not None else {}),
            "vision_latest": getattr(self.ctl, "latest_vision", None),
        }

    def _tool_inspect_risk_posture(self, _args):
        gov = getattr(self.ctl, "governance", None)
        eb = getattr(self.ctl, "error_budget", None)
        if gov is None:
            return {"available": False, "reason": "GOVERNANCE_NOT_ATTACHED"}
        view = gov.snapshot_view()
        return {
            "available": True,
            "risk_posture": view.get("risk_posture"),
            "spc_detail": (eb.spc.summary() if (eb is not None and getattr(eb, "spc", None)) else {}),
            "pending_gate": view.get("pending_gate"),
            "active_challenge": view.get("active_challenge"),
            "open_andon": view.get("open_andon"),
            "recent_delegation_history": list(gov.delegation_history[-4:]),
        }

    def stats(self):
        return {
            "total_calls": self.call_count,
            "calls_by_name": dict(self.calls_by_name),
        }


def _dry_run_shield_check(probe_shield, action, ctl, now):
    """无日志副作用地对候选动作执行一次 SafetyShield.check_action 预演。"""
    class _QuietRT(object):
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, item):
            if item == "log":
                return _NullLog()
            return getattr(self._inner, item)

    class _NullLog(object):
        def write(self, *a, **kw):
            pass

    class _QuietCtl(object):
        def __init__(self, inner):
            self._inner = inner
            self.rt = _QuietRT(inner.rt)

        def __getattr__(self, item):
            return getattr(self._inner, item)

    return probe_shield.check_action(action, _QuietCtl(ctl), now, source="tool_probe")


def run_parallel_tool_loop(base_body, toolbox, transport_fn=None,
                           max_rounds=3, timeout_s=20.0, allow_api=None,
                           request_id=None):
    """严格遵循 DeepSeek_API_调用规范.md §3 的并行工具调用回环。

    参数
    ----
    base_body : dict
        含 model/messages/temperature/response_format/(可选 thinking) 的请求体。
    toolbox : SurgicalToolBox
        提供 schemas() 与 execute(name, arguments)。
    transport_fn : callable(body, timeout_s) -> (env_dict, meta_dict) | None
        可注入的传输函数（离线单测用假函数；为 None 时走真实 httpx，严格受 allow_network 门控）。
    max_rounds : int
        最多允许模型调用工具的轮数；超过后移除 `tools` 并追加末轮强制 JSON 提醒，请求后 `pop()`。
    request_id : str | None
        若提供，按 `h3_llm_client.send_body` 同一口径校验回包 `request_id` 一致性。

    返回
    ----
    (reply_dict, meta_dict, tool_calls_log)
    """
    import h3_llm_client as C

    if transport_fn is None:
        if not C.allow_network(allow_api):
            raise C.ClientOffline("DSH_R5_ALLOW_API != 1（并行工具回环已拦截外网）")

        def _real_transport(body_in, t_s):
            key = C.resolve_key()
            if not key:
                raise C.ClientError("NO_API_KEY(%s)" % C.KEY_FILE)
            import httpx
            t0 = time.time()
            resp = httpx.post(
                C.resolve_base_url() + "/chat/completions",
                headers={"Authorization": "Bearer " + key,
                         "Content-Type": "application/json"},
                content=C.canonical(body_in),
                timeout=float(t_s),
            )
            meta = {"http_status": resp.status_code,
                    "latency_s": round(time.time() - t0, 3),
                    "model_requested": body_in.get("model")}
            if resp.status_code != 200:
                meta["raw_text"] = resp.text[:2000]
                raise C.ClientError("HTTP_%d:%s" % (resp.status_code, resp.text[:200]),
                                    meta=meta)
            try:
                env = resp.json()
            except Exception as exc:
                meta["raw_text"] = resp.text[:4000]
                raise C.ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=meta) from exc
            meta["model_actual"] = env.get("model")
            meta["usage"] = env.get("usage")
            meta["response_id"] = env.get("id")
            meta["raw_text"] = json.dumps(env, ensure_ascii=False, sort_keys=True)
            return env, meta

        transport_fn = _real_transport

    messages = [dict(m) for m in base_body.get("messages") or []]
    tools = toolbox.schemas() if toolbox is not None else []
    tool_calls_log = []
    last_meta = {}
    final_content = ""
    rounds_used = 0
    max_r = max(1, int(max_rounds))
    # 跨工具调用多轮累计：绝不丢弃中间轮次的 token 用量、耗时与思考内容
    agg_usage = {
        "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
        "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 0,
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    has_any_usage = False
    agg_latency_s = 0.0
    reasoning_rounds = []
    round_metas = []

    for r_idx in range(max_r + 1):
        is_final_turn = (r_idx == max_r)
        req_body = dict(base_body)
        req_body["messages"] = list(messages)
        if not is_final_turn and tools:
            req_body["tools"] = tools
            req_body.setdefault("tool_choice", "auto")
        else:
            req_body.pop("tools", None)
            req_body.pop("tool_choice", None)

        pushed_reminder = False
        if is_final_turn:
            req_body["messages"].append({
                "role": "user",
                "content": "最后一次机会：请综合以上工具结果，只输出最终决策 JSON，禁止再调用任何工具。",
            })
            pushed_reminder = True

        try:
            env, meta = transport_fn(req_body, timeout_s)
        finally:
            if pushed_reminder:
                req_body["messages"].pop()
        rounds_used += 1
        last_meta = dict(meta or {})
        agg_latency_s += float(last_meta.get("latency_s") or 0.0)
        _u_raw = last_meta.get("usage") or (env.get("usage") if isinstance(env, dict) else None)
        if isinstance(_u_raw, dict):
            has_any_usage = True
            _pt = int(_u_raw.get("prompt_tokens") or 0)
            _ct = int(_u_raw.get("completion_tokens") or 0)
            _tt = int(_u_raw.get("total_tokens") or (_pt + _ct))
            _pdet = _u_raw.get("prompt_tokens_details") if isinstance(_u_raw.get("prompt_tokens_details"), dict) else {}
            _hit = int(_u_raw.get("prompt_cache_hit_tokens") if _u_raw.get("prompt_cache_hit_tokens") is not None else (_pdet.get("cached_tokens") or 0))
            _miss = int(_u_raw.get("prompt_cache_miss_tokens") if _u_raw.get("prompt_cache_miss_tokens") is not None else max(0, _pt - _hit))
            _cdet = _u_raw.get("completion_tokens_details") if isinstance(_u_raw.get("completion_tokens_details"), dict) else {}
            _rt = int(_cdet.get("reasoning_tokens") or 0)
            agg_usage["prompt_tokens"] += _pt
            agg_usage["completion_tokens"] += _ct
            agg_usage["total_tokens"] += _tt
            agg_usage["prompt_cache_hit_tokens"] += _hit
            agg_usage["prompt_cache_miss_tokens"] += _miss
            agg_usage["completion_tokens_details"]["reasoning_tokens"] += _rt

        try:
            msg = env["choices"][0]["message"]
        except Exception as exc:
            raise C.ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=last_meta) from exc

        tcalls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        rc_txt = msg.get("reasoning_content") or ""
        if rc_txt:
            reasoning_rounds.append({"round": rounds_used, "reasoning_content": rc_txt})
        round_metas.append({
            "round": rounds_used,
            "latency_s": last_meta.get("latency_s"),
            "usage": _u_raw,
            "n_tool_calls": len(tcalls),
            "reasoning_chars": len(rc_txt),
        })
        last_meta["reasoning_content"] = "\n\n".join(
            "[Round %d]\n%s" % (x["round"], x["reasoning_content"]) for x in reasoning_rounds
        ) if len(reasoning_rounds) > 1 else (reasoning_rounds[0]["reasoning_content"] if reasoning_rounds else "")
        last_meta["reasoning_rounds"] = list(reasoning_rounds)
        last_meta["round_metas"] = list(round_metas)
        if has_any_usage:
            last_meta["usage"] = dict(agg_usage)
        last_meta["latency_s"] = round(agg_latency_s, 3)
        last_meta["raw_text"] = json.dumps(env, ensure_ascii=False, sort_keys=True)

        if tcalls and not is_final_turn and toolbox is not None:
            # 严格按规范回传原样 assistant.tool_calls；开启 thinking 时同轮保留 reasoning_content
            asst_msg = {
                "role": "assistant",
                "content": content,
                "tool_calls": tcalls,
            }
            if rc_txt:
                asst_msg["reasoning_content"] = rc_txt
            messages.append(asst_msg)
            # 1:1 按顺序执行每个并行工具调用并返回 role="tool"
            for tc in tcalls:
                tc_id = tc.get("id") or ("call_%d" % len(tool_calls_log))
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                fn_args = fn.get("arguments")
                result = toolbox.execute(fn_name, fn_args)
                result_str = json.dumps(result, ensure_ascii=False, sort_keys=True)
                tool_calls_log.append({
                    "round": r_idx + 1,
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "arguments": fn_args,
                    "result": result,
                })
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "content": result_str,
                })
            continue

        final_content = content
        break

    try:
        reply = C.parse_reply(final_content)
    except C.ClientError as exc:
        raise C.ClientError(str(exc), meta=last_meta, visible_text=final_content) from exc

    if request_id is not None:
        rid = reply.get("request_id")
        if rid not in (None, "", str(request_id)):
            raise C.ClientError("MISMATCHED_RESULT(%s)" % rid,
                                meta=last_meta, visible_text=final_content)
        reply["request_id"] = request_id
    reply["_raw_text"] = final_content
    last_meta["tool_rounds"] = rounds_used
    last_meta["n_tool_calls"] = len(tool_calls_log)
    return reply, last_meta, tool_calls_log
