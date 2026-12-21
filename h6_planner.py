# -*- coding: utf-8 -*-
"""WorkflowPlanner：让模型交一张阶段图，而不是交一个动作。

设计书（§流程规划与模型接口 · 可执行阶段图）
--------------------------------------------
* 输入：冻结的任务类型、CT 计划引用、已验证配准、可用阶段、规定的完成条件；
* 输出：`WorkflowPlan`，节点含动作、前置条件编号、成功与失败去向；
* 控制器校验可达性后才接收；不合法整份拒收。

失败不退化成"随便跑一张图"：没有合格图就保持静止，这是设计书定的。
冒烟测试可以显式允许兜底，但会留痕。
"""
import json

import h3_llm_client as C
import h6_workflow as WF

SCHEMA = "h6.planner/1"

SYSTEM = """你是骨隧道机器人仿真的**阶段规划器**。你不控制机械臂，也不判断几何；
你只给出一张离散阶段图，说明任务按什么顺序推进、失败往哪退。

【可用动作】全集是 ALIGN / HOLD / REOBSERVE / VERIFY / ENTRY / FEED / WITHDRAW / DONE / REVIEW。
**本次真正能用哪些，只看输入里的 `allowed_actions`**；不在里面的动作一律不要出现，
写了会被整份拒收。本节只是名词解释。

【节点字段】
· id             节点编号，字符串
· action         上面九个之一
· pre            前置节点 id 列表（可空）
· on_success     这一步成功后的去向（节点 id，终点留空串）
· on_fail        这一步失败后的去向
· budget         可选，这步最多重试几次；没写 budget 的环会被判为无预算循环而拒收
· zone           可选，风险分区：extra_bone（骨外自由空间）/ boundary（骨面复核边界）/ intra_bone（骨内穿透区）
· seg_mm         可选，本节点建议单段步长（mm），受输入 safety_envelope 硬上限约束
· stop_at_s_mm   可选，沿轴阶段的子目标边界（mm），例如骨内撤回节点可设 0.0（退到骨面即切换下一节点）
· auto_continue  可选，布尔值；本节点是否允许在单次授权内本地连续推进多个短段
· max_segs       可选，整数 1..20；开启 auto_continue 时单次高层授权最多连续推进的段数

【按手术自主划分骨内 / 骨外阶段】
你可以根据 `task`、`allowed_actions` 与 `case_plan`（含 `track_length_m` 骨内深度、`approach_m` 骨外退距）自主决定是否拆分骨内/骨外子阶段：
· 若手术包含骨内穿透（如含 FEED/WITHDRAW 且 `track_length_m > 0`、`approach_m > 0`），推荐：
  1) 骨外接近 `entry` 标 `zone="extra_bone"`、可设较大步长（如 `seg_mm: 20.0`）与 `auto_continue: true`；
  2) 入口复核 `verify_entry` 标 `zone="boundary"`，不得自动续行；
  3) 骨内进给 `feed` 必须标 `zone="intra_bone"`、`seg_mm <= intra_bone_seg_max_mm`、`auto_continue: false`；
  4) 撤回可拆成两段：先在必经节点 `withdraw` 前插入骨内撤回节点（如 `id="withdraw_intra"`, `action="WITHDRAW"`, `zone="intra_bone"`, `stop_at_s_mm=0.0`, `seg_mm: 10.0`, `auto_continue: true`, `on_success="withdraw"`），退出骨面后自动交回总控复核，再进入骨外撤回 `withdraw`（`zone="extra_bone"`, `seg_mm: 20.0`, `auto_continue: true`）。
· 若手术无骨内穿透（如纯对齐/复观/多目标取证），所有节点按 `extra_bone` 规划即可，不要生造骨内阶段。

【安全包络硬约束（违反任一条整份图拒收）】
· FEED 禁止标成 `extra_bone` 或 `boundary`，且禁止 `auto_continue: true`；
· VERIFY / DONE / REVIEW 禁止 `auto_continue: true`；
· `intra_bone` 节点 `seg_mm` 必须 ≤ `safety_envelope.intra_bone_seg_max_mm`；
· `extra_bone` 节点 `seg_mm` 必须 ≤ `safety_envelope.extra_bone_seg_max_mm`。

【硬性要求】
1. 必须包含任务要求的必经节点，一个不少。
   `required_nodes` 给的是**节点 id**，不是动作名；每个 id 该用什么动作，
   见输入里的 `required_node_actions`（同一张表里 id 与动作的对应关系）。
   例：id 叫 verify 的节点，动作可能是 REOBSERVE，而不是 VERIFY。
2. 起点到终点必须连通，不能有到不了终点的死路。
2b. **从起点到终点的每一条路径，都必须按顺序经过全部必需节点。**
    "图里包含了这个节点"不算数——只要存在任何一条绕开它的路径，整份图就拒收
    （判据叫 SHORTCUT_PATH）。所以失败分支也要接回这个顺序里：
    不要把 on_fail 指向能直接跳到终点的节点（如 REVIEW），否则那条就是捷径。
    实测反例：align→reobserve→review→done，绕过了 hold/entry/verify_entry/
    feed/withdraw 六个必需节点，被判捷径。
3. 终点的 action 必须是 DONE；
4. 不允许把 HOLD 当作终点；
5. 任何环都必须在环上至少有一个节点带 budget。

只输出 JSON：{"entry":"<起点 id>","goal":"<终点 id>","nodes":[...]}。"""


def _required_for(task_id):
    return WF.REQUIRED.get(task_id, ())


def build_prompt(task, case, reg, allowed_actions, required=None, ref_plan=None,
                 limits=None):
    """组一份"够规划、但不多给"的输入。不含几何真值。

    `required_node_actions` 是补上的一处歧义：必需阶段以前只给 id 列表，
    模型看到 ["align","hold","verify","done"] 会把它当动作名，于是给 verify
    节点填 VERIFY（那是对齐术式里不存在的动作），整份图被拒
    （实测 llm1：PLAN_INVALID:UNKNOWN_ACTION(VERIFY@verify)，回退参考图）。
    id 与动作的对应关系本来就写在参考图里，直接一起发过去。
    """
    _intra_max = (float(getattr(limits, "feed_seg_mm", 10.0) or 10.0)
                  if limits is not None else 10.0)
    _extra_max = (float(getattr(limits, "extra_bone_seg_max_mm", 25.0) or 25.0)
                  if limits is not None else 25.0)
    body = {
        "task": {"id": task.get("task_id"), "text": task.get("text"),
                 "require_recheck": bool(task.get("require_recheck"))},
        "case_plan": {"plan_id": getattr(case, "plan_id", ""),
                      "version": getattr(case, "version", 0),
                      "track_length_m": None if case is None
                      else (None if case.track_length_m() is None
                            else round(float(case.track_length_m()), 4)),
                      "approach_m": None if case is None
                      else round(float(case.approach_m or 0), 4),
                      "q_marker": getattr(case, "q_marker", ""),
                      "ready": bool(getattr(case, "ready", False))},
        "registration": None if reg is None else {
            "valid": bool(reg.valid), "independent": bool(reg.independent),
            "q_err_mm": None if reg.q_err_mm is None else round(reg.q_err_mm, 3),
            "reg_version": getattr(reg, "reg_version", 0),
            "calib_rev": getattr(reg, "calib_rev", 0)},
        "required_nodes": list(_required_for(task.get("task_id") or "")
                               if required is None else required),
        "allowed_actions": list(allowed_actions),
        "safety_envelope": {
            "zones": list(WF.ZONES),
            "intra_bone_seg_max_mm": _intra_max,
            "extra_bone_seg_max_mm": _extra_max,
            "feed_must_be_intra_bone": True,
            "feed_auto_continue_allowed": False,
        },
    }
    _by = ref_plan.by_id() if ref_plan is not None else {}
    body["required_node_actions"] = [
        {"id": str(n), "action": (_by.get(n) or {}).get("action")}
        for n in body["required_nodes"]]
    return body


def parse(text, plan_meta=None):
    """模型文本 -> WorkflowPlan。结构不对就抛 ValueError。"""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("EMPTY")
    s = C._strip_fence(text)
    try:
        obj = json.loads(s)
    except ValueError:
        obj = C._first_object(s, key_hint=("nodes",))
        if obj is None:
            raise ValueError("NOT_JSON")
    if not isinstance(obj, dict) or not isinstance(obj.get("nodes"), list):
        raise ValueError("BAD_SHAPE")
    # ★ 逐个节点查类型。`[dict(n) for n in obj["nodes"]]` 遇到 `null` 会抛
    #   `TypeError`（不是 `ValueError`），而调用方只接 `ValueError`：
    #   于是"提案里有一个空节点"会一路冒到控制器把 tick 打断，绕开
    #   "记录失败并退回参考图"的既有回退（复审第四轮 §收尾 第二条）。
    nodes = []
    for i, n in enumerate(obj["nodes"]):
        if not isinstance(n, dict):
            raise ValueError("BAD_NODE(%d:%s)" % (i, type(n).__name__))
        if not isinstance(n.get("id"), str) or not n.get("id"):
            raise ValueError("BAD_NODE_ID(%d)" % i)
        nodes.append(dict(n))
    meta = dict(plan_meta or {})
    return WF.WorkflowPlan(
        nodes=nodes,
        entry=str(obj.get("entry") or ""),
        goal=str(obj.get("goal") or ""),
        flow_version=int(meta.get("flow_version") or 1),
        plan_version=int(meta.get("plan_version") or 0),
        reg_version=int(meta.get("reg_version") or 0),
        source="model", note=str(obj.get("note") or ""))


def plan(rt, task, case, reg, allowed_actions, required=None, flow_version=1,
         model=None, timeout_s=40.0, allow_api=None, send=None, ref_plan=None,
         trace_body=None, thinking=None):
    """请求一次规划。返回 (plan, meta, error)。不合法时 plan 为 None。

    ★ 校验用的是**同一份** allowed_actions（任务级），不再用全局 ACTIONS。
      旧实现提示词给 9 个、校验也按 9 个放行，执行时却被任务白名单拒，
      等于规划和执行各说一套（架构审查 §3）。
    """
    allowed = tuple(allowed_actions or WF.ACTIONS)
    # 必需阶段由**调用方（术式）**给。按 task_id 查表会在第二个术式上返回空数组，
    # 于是"只有 DONE 的图"也能通过校验（复审 §3 第一项）。
    required = tuple(required if required is not None
                     else _required_for(task.get("task_id") or ""))
    if not required:
        return None, {}, "PLAN_NO_REQUIRED_NODES(术式没有声明必需阶段)"
    _lim = getattr(getattr(rt, "cfg", None), "limits", None)
    prompt = build_prompt(task, case, reg, allowed, required=required,
                          ref_plan=ref_plan, limits=_lim)
    body = C.build_body(SYSTEM, prompt, model=model, thinking=thinking)
    if callable(trace_body):
        try:
            trace_body(body, prompt)
        except TypeError:
            trace_body(body)
    # `send` 可注入：测试要能在不联网的情况下把"模型会回什么"喂进来，
    # 否则"错图能不能被装载"这件事只能靠读代码。
    _send = send or C.send_body
    try:
        reply, meta = _send(body, timeout_s=timeout_s, allow_api=allow_api)
    except Exception as exc:
        err = "%s: %s" % (type(exc).__name__, exc)
        meta_err = dict(getattr(exc, "meta", None) or {})
        _vis = getattr(exc, "visible_text", None)
        if _vis is not None:
            meta_err["visible_text"] = _vis
        meta_err["reply"] = {"error": err}
        return None, meta_err, err
    meta = dict(meta or {})
    text = (reply or {}).get("_raw_text") or ""
    if text:
        meta["visible_text"] = text
    try:
        p = parse(text, plan_meta={"flow_version": flow_version,
                                   "plan_version": getattr(case, "version", 0),
                                   "reg_version": getattr(reg, "reg_version", 0)})
    except ValueError as exc:
        err = "PLAN_PARSE:%s" % exc
        meta["reply"] = {"error": err}
        return None, meta, err
    except (TypeError, KeyError, AttributeError) as exc:
        # 结构畸形（null 节点、非字符串 id 之外的怪形状）也走同一条回退，
        # 不许把异常抛给控制循环（复审第四轮 §收尾 第二条）。
        err = "PLAN_PARSE:%s:%s" % (type(exc).__name__, exc)
        meta["reply"] = {"error": err}
        return None, meta, err
    v = WF.validate(p, allowed, required, limits=_lim)
    if not v.ok:
        err = "PLAN_INVALID:%s" % ",".join(v.issues[:3])
        meta["reply"] = {"error": err, "plan": p.to_dict()}
        return None, meta, err
    # ★ 节点名对、动作错也要拒。`WF.validate` 分开查两件事：节点 id 在不在必经序列里、
    #   动作在不在允许集合里。于是把 verify_entry 的动作从 VERIFY 悄悄改成 HOLD，
    #   整份图照样通过、照样被装载（审查 P1-09）。
    #   权威是术式规定的 id→动作映射，逐项比。
    if ref_plan is not None:
        _rby = ref_plan.by_id()
        _pby = p.by_id()
        _bad = []
        for _n in required:
            if _n not in _pby:
                continue
            _want = str((_rby.get(_n) or {}).get("action") or "").upper()
            _got = str(_pby[_n].get("action") or "").upper()
            if _want and _got != _want:
                _bad.append("%s:%s!=%s" % (_n, _got, _want))
        if _bad:
            err = "PLAN_NODE_ACTION_MISMATCH(%s)" % ",".join(_bad[:3])
            meta["reply"] = {"error": err, "plan": p.to_dict()}
            return None, meta, err
    # ★ 预算下限：结构合法 ≠ 运营可行。校验器只要求"环上至少有一个节点带 budget"，
    #   但模型不知道这条路要走多少段，可能给出小到根本走不完的预算
    #   （实测 llm3：全图 budget=2，align 走 3 次就 BUDGET 死，流程直接判死）。
    #   参考图里的预算是术式定的，把它当下限抬上去；抬了就留痕，不静默改。
    if ref_plan is not None:
        _ref = ref_plan.by_id()
        _clamped = []
        for n in p.nodes:
            r = (_ref.get(n.get("id")) or {}).get("budget")
            try:
                cur = int(n.get("budget") or 0)
            except (TypeError, ValueError):
                cur = 0
            if r is not None and cur < int(r):
                _clamped.append({"id": n.get("id"), "from": n.get("budget"),
                                 "to": int(r)})
                n["budget"] = int(r)
        if _clamped:
            meta["budget_clamped"] = _clamped
    meta["reply"] = p.to_dict()
    return p, meta, None
