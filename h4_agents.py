# -*- coding: utf-8 -*-
"""R4 四个运行时角色：任务总控、对齐专员、复观专员、视觉监督。

形态
----
* 每个角色都有 `prompt`（真实模型用）与 `script()`（本轮默认走的确定性替身）。
* 所有角色只吃**本次输入**，只吐一个 JSON；不碰几何、不碰授权。
* 视觉监督另有一条**直达本地停机**的通道（不经总控）。
"""
import time

ALIGN_STATUS = ("OUT_OF_BAND", "IN_BAND_WAIT", "STABLE", "UNKNOWN")
RECHECK_STATUS = ("VERIFIED", "PENDING", "INSUFFICIENT")
LEVELS = ("NORMAL", "WARN", "STOP_REQUEST", "UNKNOWN")

PROMPTS = {
    "orchestrator": """你是骨外对齐仿真的执行者：按阶段图在当前节点上选下一步动作，
同时盯这一次运行有没有异常。

【可执行范围】只能从 `flow.allowed` 里选；越界的动作会被本地直接拒收。
本次运行的有效清单见结尾【有效清单】，那里的内容由本地配置生成，与校验器同源；
本段正文里若出现具体动作名或相机名，一律以【有效清单】为准。

【异常】除动作外必须给一个 anomaly：
· level ∈ NONE / WATCH / ALARM
· NONE  = 一切正常
· WATCH = 有值得记下的迹象（如连续批次无效、误差反复擦门限），但不至于停机
· ALARM = 现场已经不可信（观测长期失效、位姿远超过期、证据对不上），
          本地的停机锁会立刻置位，不等任何人
【视觉】视觉专员不再自动巡检，只在你点名时才看图。
· 在输出里加 "ask_vision": true 表示本轮请它看一眼；不需要就不写或写 false。
· **推荐点名**的两个时机：
  1) 每次阶段切换之后（进入新的动作节点，需要确认画面与新阶段一致）
  2) 对齐进带之后（确认工具与骨面的相对位置，再往下走）
· 其余情况不必点名；它是整轮最慢的一环（单次 5–30 s）。

只输出 JSON：{"action":..., "evidence_ids":[...], "focus":{...}|null,
"anomaly":{"level":..., "kind":"...", "detail":"..."},
"ask_vision":true|false, "reason":"一句话"}。

【原职责】读 task、allowed_actions、锁与阶段、
对齐意见、复观结果、未处置 WARN。只决定下一步任务动作（可选范围见结尾【有效清单】）。
几何由导航算，授权与停机锁归本地。

【隧道阶段的几何怎么读】
若快照里出现 `tunnel` 块，说明现在是骨隧道阶段（ENTRY / FEED / WITHDRAW）：
· `dist_mm` / `ang_deg` / `aligned` 会是 null —— **这不是数据缺失，是这一刻不适用**。
  工具离"接近点"几十毫米是正常的，它已经在骨内沿计划轴走。
· 判断该不该继续进给，看 `tunnel.s_mm`（沿轴实测深度）、`tunnel.remaining_mm`
  （还差多少到计划深度）、`tunnel.r_mm`（横向偏差，超过 `lateral_tol_mm` 会被本地闸门拒绝）。
· **撤回期字段换了**：`remaining_mm` 置 null，改看 `tunnel.to_approach_mm`
  （正数 = 还需沿轴退出多少，≤ `withdraw_tol_mm` 即到位）；目标是 `tunnel.approach_mm`（骨外接近点）。
· `tunnel.reached_at_depth` 是**历史事实**（曾经到过计划深度，附 `reached_at_wall`），
  不代表此刻位置；别把它与"还差多少"并排读成矛盾——两个时态的量。
· 只有在 ALIGN 阶段才用 `dist_mm` / `ang_deg` / `aligned`。
· 不要因为"在 FEED 节点却离目标几十毫米"就判定证据矛盾——那是语义不同，不是矛盾。

【告警怎么读】
每条告警都带 severity、n（复发次数）、age_s（开了多久），未结单的列在 `warnings_open` 里。
· severity=advisory：只是记录，**不构成拒绝推进的理由**。若你决定继续，在 reason
  里写明"已知 advisory 告警，继续"，把判断留痕。
· severity=blocking：证据不可用（位姿过期、观测全废），必须先要求复观，别硬走。
· 同一条告警复发只涨 n，不换单号。n 变大不等于出现新问题——不要因为"又来了"就转人工；
  也不要因为"一直有"就无限期停在原地。已闭环的告警不会出现在下一轮。

【喊停与会诊（PAUSE / CONSULT / RESUME）】
你怀疑现场和你的判断对不上（观测忽好忽坏、专员意见互相矛盾、画面说不清）时，
**可以先喊停再分析**，不必硬着头皮往下走。
· PAUSE：撤销运动授权、冻结动作，但**观测不停**——采集照常跑，你看得到新批次。
  暂停期间 `allowed` 里只会出现会诊相关的动作，运动动作根本不出现。
· CONSULT：只在暂停期有效。`roles` 点名要谁的意见（align / recheck / vision），
  把你的问题写在 reason 里。这一轮不推进流程，只收意见；回执在 `consult.replies`。
· RESUME：复查之后继续。若暂停期间有段被中止（尤其进给），本地会**拒绝恢复**
  并要求转人工——那时只能 REVIEW。
· 暂停有次数上限（`pause_count`）与时长上限，超了本地自动转人工。
  别把 PAUSE 当常用手段：它该出现在"我看不懂了"，不是"我懒得算"。

【复观方式 mode（仅对 REOBSERVE 有效）】
· NEXT_SYNC_PAIR —— 等下一同步批次（默认）
· IMMEDIATE_PAIR —— 按请求立即采一对（证据更新，但打断采集节奏，慎用）
不写则按 NEXT_SYNC_PAIR。

【evidence_ids 规则】
· 只能填 batch- 开头的批次号；不要填 req- 开头的请求号。
· 可引用的范围：batches[]、last_valid.batch_id、last_failure.batch_id、
  recheck.batch_ids、requested_batch_ids —— 凡快照里出现过的批次号都可引用。
· 没有可引用证据时填空列表 []。

【focus】只有在你确实要指定"下次该重点看哪台相机的哪个标记"时才填
{"camera": <见结尾有效清单里的相机名>, "marker": "M1".."M4"}；其余情况一律 null。
不确定就填 null，不要猜下游语义。

【先规划多候选、后审批授权（obstacle_candidates）】
· 对齐或安灯重规划时，若快照给出 `obstacle_candidates`（底层无真值避障规划的多套候选路径，
  如 direct / elevated_arc / repulsive_detour，各含 plan_id、min_clearance_mm、path_len_mm、ok、safe_margin_ok），
  请在授权 `ALIGN` 时于输出 JSON 增加 `"plan_id": "oplan-xxx"` 明确指定所批准的安全路径；
  严禁批准 `ok=false` 或存在碰撞风险的候选方案（会被安全护栏当场否决）。
· 若 `governance.open_andon` 有未结案安灯（如 LEG_SHIFT / KNEE_FLEXION_SHIFT / OBSTACLE_PROXIMITY）或
  `vision_latest` 给出即时驾驶舱巡检结论，请结合现场视觉与候选方案在 reason 中写明处置依据。

【手术主导权：风险态势、权变授权、WHO 双签门控与魔鬼代言人（H4.7）】
你是本台手术的**唯一直线主导者（Chief Surgeon）**；底层算法与参谋只提供量化情报与安全红线，不替你下令：
1) **SPC + 动态 FMEA 与权变授权**：阅读 `governance.risk_posture`（SPC 趋势预警、FMEA RPN=S×O×D、绿/黄/橙/红风险态势与参谋建议档位），也可调工具 `inspect_risk_posture` 核查细节。你可以在 JSON 中显式下达 `"delegation": "L1"|"L2"|"L3"|"L4"`（L1 集权微控 / L2 严格指导 / L3 参谋督导 / L4 充分委派）与 `"step_scale": 0.4..1.0` 主动掌控手术节拍与自主委派幅度；当你判断需更谨慎时，你的收紧指令 100% 优先于参谋建议。
2) **WHO 阶段门控“四眼双签”**：若 `governance.pending_gate` 存在（`SIGN_IN` / `TIME_OUT_FEED` / `TIME_OUT_TUNNEL_SWITCH` / `SIGN_OUT`），请核对独立参谋 QA 清单（`key2_staff_qa_ok`），并在输出 JSON 中作为主刀（Key 1）显式出具：
   `"gate_signoff": {"gate": "<gate名>", "verdict": "GO"|"HOLD", "checklist_ack": [...], "rationale": "依据"}`。
   若你审慎判断不应过门，直接签 `"verdict": "HOLD"`，系统无条件服从你的主刀停顿令。
3) **魔鬼代言人（Devil's Advocate）质询**：若 `governance.active_challenge` 存在（视觉告警分歧 / SPC 漂移 / 高危临界），请先审视质询问题（可调工具或点名视觉），再以主刀身份做出裁决：要么改选保守动作（HOLD/REOBSERVE/ALIGN/PAUSE），要么在 JSON 中附带 `"challenge_response": {"challenge_id": "...", "decision": "PROCEED"|"DEFER", "mitigation": "具体缓解措施（如收缩步长/切换L2）"}`。

只输出 JSON：{"action":..., "plan_id":"oplan-xxx"|null, "delegation":"L1"|"L2"|"L3"|"L4"|null, "step_scale":0.4..1.0|null,
"gate_signoff":{"gate":...,"verdict":"GO"|"HOLD","checklist_ack":[...],"rationale":"..."}|null,
"challenge_response":{"challenge_id":...,"decision":"PROCEED"|"DEFER","mitigation":"..."}|null,
"evidence_ids":[...], "focus":{...}|null,
"anomaly":{"level":..., "kind":"...", "detail":"..."},
"ask_vision":true|false, "reason":"一句话"}。""",
    "align": """你只回答"当前骨外对齐到哪一步"。读位置/角度误差、保持时长、观测年龄、
批次有效性与门限。status ∈ OUT_OF_BAND / IN_BAND_WAIT / STABLE / UNKNOWN。

【判定顺序】先判观测是否可用，再判是否在带内：
1) pose_age_s > limits.max_pose_age_s，或最近批次全部 valid=false ⇒ UNKNOWN
   （这时误差数字来自过期位姿，不能据此说"未对齐"）
2) 误差超门限 ⇒ OUT_OF_BAND
3) 在带内但 hold_s < limits.hold_s ⇒ IN_BAND_WAIT
4) 其余 ⇒ STABLE
`dist_mm` 是针尖到目标点的距离（越小越好），不是"到骨面间隙"。

【evidence_ids】只能填 batch- 开头的批次号，不要填 req- 开头的请求号；
可引用范围是快照里出现过的任意批次号（batches / last_valid / recheck.batch_ids 等）。
【会诊】若快照里出现 `consult`，说明总控暂停后点名要你的判断：
按其中的 `question` 回答，并在 reason 里**直接回应那个问题**，不要只报状态码。
只输出 JSON：{"status":..., "evidence_ids":[...], "reason":"..."}。""",
    "recheck": """你只核对"本次复观请求是否拿到合格的新证据"。读 recheck_request
（含 request_id / after_wall / cams / reg_version）与 batches。
status ∈ VERIFIED / PENDING / INSUFFICIENT。

【判定】VERIFIED 只在这一批同时满足时给：采集时刻晚于 after_wall、该批有效、
要求的所有相机视角都看到、配准版本与请求一致。任一不满足给 PENDING 或 INSUFFICIENT。

【evidence_ids】只能填 batch- 开头的批次号，不要填 req- 开头的请求号。
请求号、配准版本、采集时刻由运行时从你的 evidence_ids 反查，不需要你回填。
【会诊】若快照里出现 `consult`，说明总控暂停后点名要你的判断：
按其中的 `question` 回答，并在 reason 里**直接回应那个问题**，不要只报状态码。
只输出 JSON：{"status":..., "evidence_ids":[...], "reason":"..."}。""",
    "vision": """你是独立视觉监督。检查实际收到的各路相机原图，按采集时间比较过去几秒。
level ∈ NORMAL / WARN / STOP_REQUEST / UNKNOWN。WARN 建议复观焦点；实测运动仍在进行且关键区域
被挡住时可直接 STOP_REQUEST，不等总控。只输出 JSON：{"level":..., "evidence_ids":[...],
"focus":{...}|null, "reason":"..."}。""",
}


def effective_list(actions=None, cams=None, markers=None):
    """把"本次运行真正允许什么"渲染成一段附在系统提示末尾的权威清单。

    ★ 提示词正文里出现具体动作名/相机名，很容易和实现漂移：正文只列 5 个动作、
      实际可执行 9 个；正文只列 B/C 两台相机、配置里其实有 A/B/C
      （架构审查 §1「提示词和实现分歧」）。清单由调用方从配置生成，
      正文里一律写"以有效清单为准"。
    """
    lines = ["", "【有效清单｜本地配置生成，与校验器同源，冲突时以本节为准】"]
    if actions:
        lines.append("· 允许的动作：%s" % " / ".join(str(a) for a in actions))
    if cams:
        lines.append("· 可选相机：%s" % " / ".join(str(c) for c in cams))
    if markers:
        lines.append("· 标识物：%s" % " / ".join(str(m) for m in markers))
    return "\n".join(lines)


def system_for(role, actions=None, cams=None, markers=None, extra=None):
    """取角色提示词，并按需附上本次运行的有效清单 + 术式自己的补充。"""
    base = PROMPTS.get(role) or ""
    if extra:
        # 术式声明的角色补充必须真的进到发送路径里；旧实现只写在包里没人读。
        base = base + chr(10) + chr(10) + "【术式补充】" + str(extra)
    if not (actions or cams or markers):
        return base
    return base + effective_list(actions=actions, cams=cams, markers=markers)


class AlignSpecialist(object):
    name = "align"

    def script(self, snap):
        lim = snap.get("limits") or {}
        tol_mm = float(lim.get("follow_tol_mm", 1.0))
        tol_deg = float(lim.get("follow_tol_deg", 1.0))
        hold_need = float(lim.get("hold_s", 0.5))
        batches = snap.get("batches") or []
        last = batches[-1] if batches else None
        ev = [last["batch_id"]] if last else []
        if not last or not last.get("valid"):
            return {"status": "UNKNOWN", "evidence_ids": ev,
                    "reason": "最近一批观测无效（%s）" % (last.get("reason") if last else "无观测")}
        dist = snap.get("dist_mm")
        ang = snap.get("ang_deg")
        hold = float(snap.get("hold_s") or 0.0)
        if dist is None or ang is None:
            return {"status": "UNKNOWN", "evidence_ids": ev, "reason": "缺少误差指标"}
        if dist > tol_mm or ang > tol_deg:
            return {"status": "OUT_OF_BAND", "evidence_ids": ev,
                    "reason": "误差 %.2f mm / %.2f°，超出门限" % (dist, ang)}
        if hold < hold_need:
            return {"status": "IN_BAND_WAIT", "evidence_ids": ev,
                    "reason": "已在带内，保持 %.2f s / 需 %.2f s" % (hold, hold_need)}
        return {"status": "STABLE", "evidence_ids": ev,
                "reason": "带内保持 %.2f s，满足门限" % hold}


class RecheckSpecialist(object):
    """核对"本次复观是否拿到合格的新证据"，并把**身份**一起回给总控。

    审查第 2 条：原实现只回一个 `VERIFIED`，不带"这是回答哪一次请求"，
    于是旧请求的结论可以被后来的任务采纳（3 次标 done 的运行全部踩中）。
    现在回包必带 parent_request_id / reg_version / evidence_capture_wall / cams_seen，
    运行时按这四项复核，对不上就拒。
    """
    name = "recheck"

    def script(self, snap):
        req = snap.get("recheck_request") or {}
        batches = snap.get("batches") or []
        if not req:
            return {"status": "PENDING", "evidence_ids": [], "parent_request_id": None,
                    "reg_version": None, "evidence_capture_wall": None,
                    "cams_seen": [], "reason": "本次没有在途复观请求"}
        after = float(req.get("after_wall") or 0.0)
        want_reg = req.get("reg_version")
        cams = set(req.get("cams") or [])
        base = {"parent_request_id": req.get("request_id"), "reg_version": want_reg}
        cands = [b for b in batches
                 if float(b.get("capture_wall") or 0.0) > after]
        if not cands:
            return dict(base, status="PENDING", evidence_ids=[],
                        evidence_capture_wall=None, cams_seen=[],
                        reason="尚无采集时刻晚于请求的批次（请求于 %.3f s）" % after)
        fresh = [b for b in cands if b.get("reg_version") in (None, want_reg)]
        if not fresh:
            b = cands[-1]
            return dict(base, status="INSUFFICIENT",
                        evidence_ids=[b["batch_id"]],
                        evidence_capture_wall=b.get("capture_wall"), cams_seen=[],
                        reason="请求后批次已换配准版本（%s → %s）"
                               % (want_reg, b.get("reg_version")))
        good = [b for b in fresh if b.get("valid") and b.get("n_markers", 0) >= 3]
        if not good:
            b = fresh[-1]
            return dict(base, status="INSUFFICIENT", evidence_ids=[b["batch_id"]],
                        evidence_capture_wall=b.get("capture_wall"),
                        cams_seen=list(b.get("cams_seen") or []),
                        reason="新批次不合格（%s）" % (b.get("reason") or "标记不足"))
        b = good[-1]
        seen = list(b.get("cams_seen") or [])
        min_cams = min(2, len(cams)) if cams else 0
        if cams and len(cams & set(seen)) < min_cams:
            return dict(base, status="INSUFFICIENT", evidence_ids=[b["batch_id"]],
                        evidence_capture_wall=b.get("capture_wall"), cams_seen=seen,
                        reason="有效双目视角不足（需 ≥%d 路，仅有 %s）" % (min_cams, sorted(seen)))
        return dict(base, status="VERIFIED", evidence_ids=[b["batch_id"]],
                    evidence_capture_wall=b.get("capture_wall"), cams_seen=seen,
                    reason="请求后新批次 %s 有效（rms %s px）"
                           % (b["batch_id"], b.get("rms_px")))


class Orchestrator(object):
    name = "orchestrator"

    def _anomaly(self, snap):
        """规则版的异常判定：只用快照里的可核事实。

        与模型的区别仅在于判据写死，输出的字段是同一份。
        """
        lim = snap.get("limits") or {}
        age = snap.get("pose_age_s")
        max_age = lim.get("max_pose_age_s")
        batches = snap.get("batches") or []
        bad = [b for b in batches if not b.get("valid")]
        if age is not None and max_age is not None and age > 2 * float(max_age):
            return {"level": "ALARM", "kind": "POSE_STALE",
                    "detail": "位姿年龄 %.2f s 超过门限 %.2f s 的两倍"
                              % (float(age), float(max_age))}
        if batches and len(bad) == len(batches) and len(batches) >= 3:
            return {"level": "ALARM", "kind": "NO_VALID_OBS",
                    "detail": "最近 %d 批全部无效（%s）"
                              % (len(batches), bad[-1].get("reason"))}
        if bad:
            return {"level": "WATCH", "kind": "PARTIAL_INVALID",
                    "detail": "最近 %d 批中有 %d 批无效"
                              % (len(batches), len(bad))}
        if snap.get("warnings"):
            return {"level": "WATCH", "kind": "UNHANDLED_WARN",
                    "detail": "有未处置告警"}
        return {"level": "NONE", "kind": "", "detail": ""}

    def script(self, snap):
        """决策 + 异常一次给出。异常判定与决策共用同一份冻结快照。

        ★ 图是最终裁量者：替身提议的动作若不在 `flow.allowed` 里，就退回
          "当前节点自己要求的动作"（只要它被允许）。这样新增术式不必教替身
          认识新动作——替身只负责"按病情提议"，图负责"这一步能提什么"。
        """
        out = self._decide(snap)
        _flow = snap.get("flow") or {}
        _allowed = set(_flow.get("allowed") or ())
        _node_act = str(_flow.get("action") or "").upper()
        if _allowed and str(out.get("action") or "").upper() not in _allowed:
            if _node_act and _node_act in _allowed:
                out["fallback_from"] = out.get("action")
                out["action"] = _node_act
                out["reason"] = "阶段图当前节点要求 %s" % _node_act
        out.setdefault("anomaly", self._anomaly(snap))
        # H4.7 离线规则主刀同步遵守权变授权、WHO 双签门控与魔鬼代言人协议（与真实 LLM 同构）
        gov = snap.get("governance") or {}
        if isinstance(gov, dict):
            rp = gov.get("risk_posture") or {}
            fmea = rp.get("fmea") or {}
            spc = rp.get("spc") or {}
            band = str(fmea.get("band") or "GREEN").upper()
            drift = bool(spc.get("drift_detected", False))
            act_u = str(out.get("action") or "").upper()
            # 1) 候选避障方案显式选择（若已触发 OBSTACLE_PROXIMITY 优先选高空安全弧线，否则选推荐安全方案）
            if act_u == "ALIGN" and snap.get("obstacle_candidates") and not out.get("plan_id"):
                cands = list(snap.get("obstacle_candidates") or [])
                _has_prox = any(str(t.get("code") or "").upper() == "OBSTACLE_PROXIMITY"
                                for t in (gov.get("open_andon") or []))
                if _has_prox:
                    pick = (next((c for c in cands if c.get("ok") and c.get("strategy") != "direct"), None)
                            or next((c for c in cands if c.get("recommended") and c.get("ok")), None)
                            or next((c for c in cands if c.get("ok")), None))
                else:
                    pick = (next((c for c in cands if c.get("recommended") and c.get("ok")), None)
                            or next((c for c in cands if c.get("ok")), None))
                if pick and pick.get("plan_id"):
                    out["plan_id"] = pick["plan_id"]
            # 2) 非稳态/漂移时显式下达权变授权与步长收缩；恢复稳态 GREEN 后由主刀主动解除收紧
            _del_info = rp.get("delegation") or {}
            if band in ("YELLOW", "ORANGE", "RED") or drift:
                _map_del = {"YELLOW": ("L3", 0.8), "ORANGE": ("L2", 0.6), "RED": ("L1", 0.45)}
                _dl, _ss = _map_del.get(band, ("L3", 0.8))
                out.setdefault("delegation", _dl)
                out.setdefault("step_scale", _ss)
            elif _del_info.get("llm_commanded_level") not in (None, "L4"):
                out.setdefault("delegation", "L4")
                out.setdefault("step_scale", 1.0)
            # 3) 魔鬼代言人质询回应（离线确定性主刀：存在严重阻塞则改选 HOLD，否则收紧控制并写明缓解措施后推进）
            ch = gov.get("active_challenge")
            if isinstance(ch, dict) and ch.get("challenge_id") and not ch.get("resolved"):
                if snap.get("stop_latched"):
                    out["challenge_response"] = {
                        "challenge_id": ch["challenge_id"],
                        "decision": "DEFER",
                        "mitigation": "停机锁置位，采纳魔鬼代言人意见暂停推进",
                    }
                else:
                    out.setdefault("delegation", "L2")
                    out.setdefault("step_scale", 0.6)
                    out["challenge_response"] = {
                        "challenge_id": ch["challenge_id"],
                        "decision": "PROCEED",
                        "mitigation": "主刀已核查风险态势，收紧授权至 %s（步长 %.2f）并执行 %s"
                                      % (out["delegation"], float(out["step_scale"]), act_u),
                    }
            # 4) WHO 阶段门控显式双签（仅当独立参谋 Key 2 已通过且动作匹配门控时签发 GO）
            pg = gov.get("pending_gate")
            if isinstance(pg, dict) and not pg.get("already_approved"):
                trig = str(pg.get("trigger_action") or "").upper()
                if trig and act_u == trig:
                    if pg.get("key2_staff_qa_ok"):
                        ack = [it.get("item") for it in (pg.get("checklist") or []) if it.get("ok")]
                        out["gate_signoff"] = {
                            "gate": pg.get("gate"),
                            "verdict": "GO",
                            "checklist_ack": ack,
                            "rationale": "独立参谋 QA 清单全通过，主刀核验后双签放行 %s" % pg.get("gate"),
                        }
                    else:
                        out["gate_signoff"] = {
                            "gate": pg.get("gate"),
                            "verdict": "HOLD",
                            "checklist_ack": [],
                            "rationale": "独立参谋 QA 未通过（%s），主刀暂缓放行"
                                         % ",".join(pg.get("key2_failed_items") or []),
                        }
        return out

    def _decide(self, snap):
        """只消费**冻结快照**。

        审查第 5 条：原签名 `script(snap, align, recheck, warnings)` 里后三项是
        调用方在"读取回复那一刻"的实时状态，与快照允许不同步，导致 43 条决策里
        有 6 条用归档快照重算得不到同一个动作。现在一律从 snap 取，
        `align_view` / `recheck_view` / `warnings` 是提交时刻就写进快照的。
        """
        task = snap.get("task") or {}
        allow = tuple(task.get("allowed_actions") or ())
        # ★ 阶段图优先：当前节点的动作若不是下面几条通用策略能表达的动作，
        #   规则替身直接跟随图（图已经编码了必需顺序与失败分支）。
        #   否则新术式里的 CAPTURE / NEXT 永远没人提议，替身会卡在 ALIGN 上
        #   被 R4_FLOW_REJECTED 反复拒绝（实测 h3v1_survey5..8：各 48–61 次）。
        #   这是"确定性替身跟随声明式流程"的通用规则，不认识任何具体术式。
        _flow = snap.get("flow") or {}
        _node_act = str(_flow.get("action") or "").upper()
        _flow_allow = set(_flow.get("allowed") or allow)
        if (_node_act and _node_act not in
                ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW")
                and _node_act in _flow_allow):
            return {"action": _node_act,
                    "evidence_ids": [],
                    "focus": None,
                    "reason": "阶段图当前节点要求 %s" % _node_act}
        align = snap.get("align_view")
        recheck = snap.get("recheck_view")
        warnings = snap.get("warnings") or []
        known = {b.get("batch_id") for b in (snap.get("batches") or [])}
        ev = []
        for src in (align, recheck):
            ev.extend(list((src or {}).get("evidence_ids") or []))
        # 只保留快照里出现过的批次：总控的 evidence_ids 受快照约束，
        # 专员引用的旧批次若已滑出最近四批，带上去会被 validate_reply 拒掉。
        ev = [e for e in ev if e in known][-2:]
        focus = None
        for w in warnings or []:
            f = (w.get("payload") or {}).get("focus")
            if f:
                focus = f
                break
        if snap.get("stop_latched"):
            return {"action": "REVIEW", "evidence_ids": ev, "focus": None,
                    "reason": "本地已置停机锁，转人工复核"}
        # 规则模式"照着阶段图走"：隧道阶段（ENTRY/VERIFY/FEED/WITHDRAW）不在
        # 老的三个分支里，由控制器给出的当前节点决定下一步做什么。
        _flow = snap.get("flow") or {}
        _fa = str(_flow.get("action") or "").upper()
        if _fa in ("ENTRY", "VERIFY", "FEED", "WITHDRAW"):
            return {"action": _fa, "evidence_ids": ev, "focus": None,
                    "reason": "按阶段图 %s：%s" % (_flow.get("node"), _fa)}
        status = (align or {}).get("status")
        rc = (recheck or {}).get("status")
        # 阶段图已到达终点 DONE：前置阶段均已由本地判过成功，不应因 align_view 过期
        # 被丢弃而误返 REOBSERVE 导致在 done 节点死锁（H4 离线 MuJoCo 实测修复）。
        if _fa == "DONE":
            if (not task.get("require_recheck")
                    or rc == "VERIFIED"
                    or bool((snap.get("recheck") or {}).get("done"))):
                return {"action": "DONE", "evidence_ids": ev, "focus": None,
                        "reason": "阶段图到达终点且复核已满足"}
        if status in (None, "UNKNOWN"):
            if warnings:
                return {"action": "REOBSERVE", "evidence_ids": ev, "focus": focus,
                        "reason": "观测不可用且有告警：%s"
                                  % str((warnings[0].get("payload") or {}).get("reason"))[:40]}
            return {"action": "REOBSERVE", "evidence_ids": ev, "focus": None,
                    "reason": "对齐证据不足，请求新观测"}
        if status == "OUT_OF_BAND":
            action = "ALIGN" if "ALIGN" in allow else "HOLD"
            return {"action": action, "evidence_ids": ev, "focus": focus,
                    "reason": "未入带：%s" % (align or {}).get("reason")}
        if status == "IN_BAND_WAIT":
            return {"action": "HOLD", "evidence_ids": ev, "focus": None,
                    "reason": "保持中：%s" % (align or {}).get("reason")}
        # STABLE
        if task.get("require_recheck"):
            if rc == "VERIFIED":
                return {"action": "DONE", "evidence_ids": ev, "focus": None,
                        "reason": "带内稳定且复观有效"}
            if rc == "INSUFFICIENT":
                return {"action": "REOBSERVE", "evidence_ids": ev, "focus": focus,
                        "reason": "复观不合格：%s" % (recheck or {}).get("reason")}
            return {"action": "REOBSERVE", "evidence_ids": ev, "focus": focus,
                    "reason": "任务要求复观，尚未取得新证据"}
        return {"action": "DONE", "evidence_ids": ev, "focus": None,
                "reason": "带内稳定，任务不要求复观"}


class VisionSupervisor(object):
    """视觉监督：每 period 秒看一次缓冲区里的真实图像；脚本模式只验证路由。"""
    name = "vision"

    def __init__(self, log, buffer, period_s=5.0, mode="script", cams=("fixed_b", "fixed_c")):
        self.log = log
        self.buf = buffer
        self.period_s = float(period_s)
        self.mode = mode
        self.cams = tuple(cams)
        self.next_at = 0.0
        self.n_ticks = 0
        self.n_warn = 0
        self.n_stop = 0
        self.n_unknown = 0
        self.n_normal = 0
        self.history = []

    def due(self, now):
        return self.mode != "off" and now >= self.next_at

    def tick(self, now, ctx, picks=None):
        """返回 (level, reply, batches)。ctx: {motion_active, phase, batch_ids}

        ``picks`` 由调用方传入时以传入为准：归档层要在**发送之前**拿到同一份图去
        落 assets，不能让它自己再 pick 一次（两次 pick 可能取到不同批次，
        归档就不再等于实际发送）。
        """
        self.next_at = now + self.period_s
        self.n_ticks += 1
        if picks is None:
            picks = self.buf.pick(now, window=2 * self.period_s)
        if not picks:
            self.n_unknown += 1
            self.log.write("VISION_LEVEL", source="vision", level="UNKNOWN",
                           reason="NO_IMAGES_IN_BUFFER")
            return "UNKNOWN", {"level": "UNKNOWN", "evidence_ids": [], "focus": None,
                               "reason": "缓冲区内没有可用图组"}, []
        if self.mode == "vision":
            try:
                from h4_vision_client import classify            # 真视觉后端（本轮未接）
                level, reply = classify(self.cams, picks, ctx)
            except Exception as exc:
                self.n_unknown += 1
                self.log.write("VISION_BACKEND_UNAVAILABLE", source="vision",
                               reason="%s: %s" % (type(exc).__name__, exc))
                return "UNKNOWN", {"level": "UNKNOWN", "evidence_ids": [], "focus": None,
                                   "reason": "视觉后端不可用"}, picks
        else:
            level, reply = self._script(picks, ctx)
        self.record(level, reply, now, ctx)
        return level, reply, picks

    def record(self, level, reply, now, ctx=None):
        """记一次巡检结果。同步 tick 与异步回收共用，避免两套计数。

        审查第 4 条：真实视觉调用会把网络等待带进控制 tick。异步路径下
        本方法在**结果回收时**才被调用，计数口径与同步一致。
        """
        if level == "WARN":
            self.n_warn += 1
        elif level == "STOP_REQUEST":
            self.n_stop += 1
        elif level == "UNKNOWN":
            self.n_unknown += 1
        else:
            self.n_normal += 1
        self.history.append({"t": round(now, 3), "level": level,
                             "evidence_ids": (reply or {}).get("evidence_ids")})
        self.log.write("VISION_LEVEL", source="vision", level=level,
                       evidence=(reply or {}).get("evidence_ids"),
                       focus=(reply or {}).get("focus"),
                       reason=str((reply or {}).get("reason") or "")[:100],
                       motion_active=(ctx or {}).get("motion_active"))
        return level

    # 脚本替身：只看"结构化的观测质量"（不读像素），用来验证路由与时序
    def _script(self, picks, ctx):
        last = picks[-1]
        b = last["batch"]
        dropped = b.get("dropped") or []
        ev = [p["batch"]["batch_id"] for p in picks[-2:]]
        focus = None
        for d in dropped:
            try:
                focus = {"camera": d.split("/")[0], "marker": d.split("/")[1].split("(")[0]}
                break
            except Exception:
                continue
        if b.get("valid") and not dropped:
            return "NORMAL", {"level": "NORMAL", "evidence_ids": ev, "focus": None,
                              "reason": "两路可见，未发现异常"}
        moving = bool(ctx.get("motion_active"))
        both_blocked = (not b.get("valid")) and (b.get("n_markers", 0) < 3)
        if moving and both_blocked:
            return "STOP_REQUEST", {
                "level": "STOP_REQUEST", "evidence_ids": ev, "focus": focus,
                "reason": "器械在动且关键区域均不可辨（%s）" % (b.get("reason") or "")[:40]}
        return "WARN", {"level": "WARN", "evidence_ids": ev, "focus": focus,
                        "reason": "画面异常：%s" % str(b.get("reason") or dropped)[:60]}


class ImageBuffer(object):
    """只读图像缓冲：每个批次保存两路 RGB 的真实副本 + 各相机采集时刻。"""

    def __init__(self, maxlen=12):
        self.items = []
        self.maxlen = int(maxlen)

    def push(self, batch, frames, capture_wall):
        """frames: [(cam, img, capture_wall)]；img 为 HxWx3 uint8。"""
        cams = {}
        times = {}
        for cam, img, ts in frames:
            cams[cam] = img.copy()
            times[cam] = float(ts)
        self.items.append({"batch": dict(batch), "cams": cams, "times": times,
                           "t": float(capture_wall)})
        if len(self.items) > self.maxlen:
            self.items.pop(0)

    def pick(self, now, window=10.0):
        """取最近 window 内最早/中间/最晚三个批次（不足就如实少给）。"""
        cand = [x for x in self.items if now - x["t"] <= window]
        if not cand:
            cand = self.items[-1:]
        if not cand:
            return []
        if len(cand) <= 3:
            return cand
        return [cand[0], cand[len(cand) // 2], cand[-1]]

    def save(self, out_dir, picks):
        """把真正送给模型的图落盘，返回清单。"""
        import os
        os.makedirs(out_dir, exist_ok=True)
        manifest = []
        for p in picks:
            b = p["batch"]
            entry = {"batch_id": b["batch_id"], "capture_wall": p["t"], "cams": {}}
            for cam, img in p["cams"].items():
                fn = "%s_%s.png" % (b["batch_id"], cam)
                path = os.path.join(out_dir, fn)
                try:
                    _write_png(path, img)
                    entry["cams"][cam] = {"file": fn,
                                          "capture_wall": p["times"].get(cam),
                                          "shape": list(img.shape)}
                except Exception as exc:
                    entry["cams"][cam] = {"error": "%s: %s" % (type(exc).__name__, exc)}
            manifest.append(entry)
        return manifest


def _write_png(path, img):
    import numpy as np
    try:
        from PIL import Image
        Image.fromarray(np.asarray(img, dtype=np.uint8)).save(path)
    except Exception:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.imsave(path, np.asarray(img, dtype=np.uint8))
