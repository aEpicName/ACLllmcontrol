# -*- coding: utf-8 -*-
"""WorkflowPlan：把「每轮选一个动作」换成「一次交一张阶段图」。

设计书要求（§流程规划与模型接口 · 可执行阶段图）
------------------------------------------------
* 控制器为每种任务类型定义必经节点和允许的失败分支；
* 校验器逐条检查从起点到终点的路径；
* 跳过入口复核、引入未知动作、把保持当成达靶、无预算地循环复观 —— 整份提案拒收；
* 只有控制器能切换当前节点。

模型给的是一张图，不是一次动作。图不合法就整份拒收，绝不"跑一半发现错了"。
"""
import math
from dataclasses import dataclass, field

PLAN_SCHEMA = "h6.workflow/1"
ZONES = ("extra_bone", "boundary", "intra_bone")


@dataclass
class WorkflowPlan:
    nodes: list = field(default_factory=list)
    entry: str = ""
    goal: str = ""
    flow_version: int = 0
    plan_version: int = 0
    reg_version: int = 0
    source: str = "rules"          # rules | model | shadow
    note: str = ""

    def by_id(self):
        return {n.get("id"): n for n in self.nodes}

    def to_dict(self):
        return {"schema": PLAN_SCHEMA, "entry": self.entry, "goal": self.goal,
                "flow_version": self.flow_version, "plan_version": self.plan_version,
                "reg_version": self.reg_version, "source": self.source,
                "note": self.note, "nodes": [dict(n) for n in self.nodes]}


@dataclass
class Verdict:
    ok: bool = False
    issues: list = field(default_factory=list)
    issues_by_node: dict = field(default_factory=dict)


def _edges(node):
    out = []
    for k in ("on_success", "on_fail"):
        v = node.get(k)
        if v:
            out.append((k, v))
    return out


def _reachable(by, start, backwards=False):
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        if cur in seen or cur not in by:
            continue
        seen.add(cur)
        if backwards:
            for nid, n in by.items():
                if any(dst == cur for _k, dst in _edges(n)):
                    stack.append(nid)
        else:
            stack.extend(d for _k, d in _edges(by[cur]))
    return seen


def _cycles(by):
    """DFS 回边，返回环上节点集合的列表。"""
    color, stack, cycles = {}, [], []
    def dfs(u):
        color[u] = 1
        stack.append(u)
        for _k, v in _edges(by.get(u, {})):
            if v not in by:
                continue
            if color.get(v) == 1:
                i = stack.index(v)
                cycles.append(set(stack[i:]))
            elif color.get(v, 0) == 0:
                dfs(v)
        stack.pop()
        color[u] = 2
    for nid in by:
        if color.get(nid, 0) == 0:
            dfs(nid)
    return cycles


def _simple_paths(by, entry, goal, max_paths=4000, max_depth=None):
    """枚举 entry→goal 的所有简单路径。

    阶段图规模很小（≤ 8 节点），全枚举是可控的；上限只是防止畸形输入爆炸。
    返回路径列表，每条是节点 id 序列。
    """
    if max_depth is None:
        # 深度上限必须跟着图规模走：9 目标取证图有 36 个节点、必经路径 37，
        # 写死 32 会把合法图判成 NO_PATH_TO_GOAL（复审 §3）。
        max_depth = max(32, len(by) + 4)
    out, stack = [], [(entry, [entry], {entry})]
    while stack and len(out) < max_paths:
        cur, path, seen = stack.pop()
        if cur == goal:
            out.append(path)
            continue
        if len(path) >= max_depth:
            continue
        n = by.get(cur) or {}
        for _k, dst in _edges(n):
            if dst in by and dst not in seen:
                stack.append((dst, path + [dst], seen | {dst}))
    return out


def check_required_order(plan, required):
    """★ 每一条能成功结束的路径都必须**按序**经过全部必需节点。

    旧校验只看"必需节点可达、且不是死胡同"：在参考图上加一条 `align → done`
    的捷径边，`hold`/`verify` 仍然可达、仍然能通向终点，校验就通过了，
    可游标一步就能跳到最后（架构审查 §3「阶段图允许走捷径」）。
    """
    by = plan.by_id()
    if plan.entry not in by or plan.goal not in by:
        return ["BAD_ENTRY_OR_GOAL"]
    req = [n for n in required]
    paths = _simple_paths(by, plan.entry, plan.goal)
    if not paths:
        return ["NO_PATH_TO_GOAL"]
    issues = []
    for p in paths:
        seq = [n for n in p if n in req]
        if seq != req:
            issues.append("SHORTCUT_PATH(%s 只经过 %s，应经过 %s)"
                          % ("->".join(p), "->".join(seq) or "无", "->".join(req)))
            break                       # 一条就够，不必把同一类缺陷刷满
    return issues


def check_fail_edges_into_unmet_pre(plan):
    """★ 失败边不许跳进"前置已经不可能成立"的节点。

    图上的 `on_fail` 是"这一步没做成，接下来去哪"。如果它指向的节点 `v` 声明了
    `pre=["u"]`，而这条边正是 `u` 的失败边（或 `u` 的失败必然让 `pre` 里的某个
    节点再也做不成），那么一旦走这条边，`v` 就是在**前置从未成立**的状态下被执行：
    `hold` 失败 → 游标落到 `entry`（`entry.pre=["hold"]`）→ 动作名与节点一致、
    旧守卫放行 → ENTRY 段照样提交（复审第四轮 §2 就是这么过的）。

    做法：以"这一步失败的那个节点"为起点，求"从此再也做不成"的节点闭包
    （`w` 的 `pre` 里有闭包成员 ⇒ `w` 也做不成），再看失败边的目标是否被这个
    闭包否定。参考图不受影响：`hold` 的失败边去 `reob`，而 `reob.pre=[]`。
    """
    by = plan.by_id()
    issues = []
    pre_of = {mid: set(str(x) for x in (mn.get("pre") or []))
              for mid, mn in by.items()}
    for nid, n in by.items():
        dst = n.get("on_fail")
        if not dst or dst not in by:
            continue
        # 从"这一步失败"出发的不可成功闭包
        dead = {nid}
        changed = True
        while changed:
            changed = False
            for mid in by:
                if mid in dead:
                    continue
                if pre_of.get(mid) and (pre_of[mid] & dead):
                    dead.add(mid)
                    changed = True
        lost = pre_of.get(dst, set()) & dead
        if lost:
            issues.append("FAIL_EDGE_INTO_UNMET_PRE(%s.on_fail->%s，其 pre 已不可能成立：%s)"
                          % (nid, dst, ",".join(sorted(lost))))
    return issues


def validate(plan, allowed, required=(), goal_actions=("DONE",), max_nodes=64,
             limits=None):
    """逐条检查。任一条不过，整份提案作废。"""
    v = Verdict()
    by = plan.by_id()
    if not plan.nodes:
        v.issues.append("EMPTY_PLAN")
        return v
    if len(plan.nodes) > max_nodes:
        v.issues.append("TOO_MANY_NODES(%d>%d)" % (len(plan.nodes), max_nodes))
    if len(by) != len(plan.nodes):
        v.issues.append("DUPLICATE_NODE_ID")
    if plan.entry not in by:
        v.issues.append("BAD_ENTRY(%s)" % plan.entry)
    if plan.goal not in by:
        v.issues.append("BAD_GOAL(%s)" % plan.goal)

    _intra_max = (float(getattr(limits, "feed_seg_mm", 10.0) or 10.0)
                  if limits is not None else 10.0)
    _extra_max = (float(getattr(limits, "extra_bone_seg_max_mm", 25.0) or 25.0)
                  if limits is not None else 25.0)

    for nid, n in by.items():
        act = str(n.get("action") or "").upper()
        if act not in allowed:
            v.issues.append("UNKNOWN_ACTION(%s@%s)" % (act or "?", nid))
            v.issues_by_node.setdefault(nid, []).append("UNKNOWN_ACTION")
        for k, dst in _edges(n):
            if dst not in by:
                v.issues.append("DANGLING_EDGE(%s.%s->%s)" % (nid, k, dst))
        for p in (n.get("pre") or []):
            if p not in by:
                v.issues.append("UNKNOWN_PRECONDITION(%s@%s)" % (p, nid))
        # ★ 策划者可选声明的"风险分区 + 执行策略"必须落入本地硬安全包络：
        #   - FEED 绝不允许标成骨外或开启自动续行；
        #   - VERIFY / DONE / REVIEW 绝不允许自动续行；
        #   - intra_bone 段长不得超过 feed_seg_mm，extra_bone 不得超过 extra_bone_seg_max_mm。
        zone = n.get("zone")
        if zone is not None:
            zone = str(zone).strip().lower()
            if zone not in ZONES:
                v.issues.append("UNKNOWN_ZONE(%s@%s)" % (zone, nid))
                v.issues_by_node.setdefault(nid, []).append("UNKNOWN_ZONE")
            elif act == "FEED" and zone != "intra_bone":
                v.issues.append("UNSAFE_ZONE(FEED->%s@%s)" % (zone, nid))
                v.issues_by_node.setdefault(nid, []).append("UNSAFE_ZONE")
        if n.get("auto_continue") is not None:
            if not isinstance(n.get("auto_continue"), bool):
                v.issues.append("BAD_AUTO_CONTINUE(%s)" % nid)
                v.issues_by_node.setdefault(nid, []).append("BAD_AUTO_CONTINUE")
            elif (n.get("auto_continue") is True
                  and act in ("FEED", "VERIFY", "DONE", "REVIEW")):
                v.issues.append("UNSAFE_AUTO_CONTINUE(%s@%s)" % (act, nid))
                v.issues_by_node.setdefault(nid, []).append("UNSAFE_AUTO_CONTINUE")
        if n.get("seg_mm") is not None:
            try:
                _sm = float(n.get("seg_mm"))
                if not math.isfinite(_sm) or _sm <= 0.0:
                    raise ValueError()
            except Exception:
                v.issues.append("BAD_SEG_MM(%s@%s)" % (n.get("seg_mm"), nid))
                v.issues_by_node.setdefault(nid, []).append("BAD_SEG_MM")
            else:
                _cap = (_intra_max if (zone == "intra_bone" or act == "FEED")
                        else _extra_max)
                if _sm > _cap + 1e-9:
                    v.issues.append("SEG_LIMIT_EXCEEDED(%.2f>%.2f@%s)"
                                    % (_sm, _cap, nid))
                    v.issues_by_node.setdefault(nid, []).append("SEG_LIMIT_EXCEEDED")
        if n.get("stop_at_s_mm") is not None:
            try:
                _ss = float(n.get("stop_at_s_mm"))
                if not math.isfinite(_ss):
                    raise ValueError()
            except Exception:
                v.issues.append("BAD_STOP_S(%s@%s)" % (n.get("stop_at_s_mm"), nid))
                v.issues_by_node.setdefault(nid, []).append("BAD_STOP_S")
        if n.get("max_segs") is not None:
            _ms = n.get("max_segs")
            if (isinstance(_ms, bool) or not isinstance(_ms, int)
                    or _ms < 1 or _ms > 20):
                v.issues.append("BAD_MAX_SEGS(%s@%s)" % (_ms, nid))
                v.issues_by_node.setdefault(nid, []).append("BAD_MAX_SEGS")

    if v.issues:
        return v

    fwd = _reachable(by, plan.entry)
    bwd = _reachable(by, plan.goal, backwards=True)
    if plan.goal not in fwd:
        v.issues.append("GOAL_UNREACHABLE")
    for nid in required:
        if nid not in by:
            v.issues.append("MISSING_REQUIRED_NODE(%s)" % nid)
        elif nid not in fwd:
            v.issues.append("REQUIRED_UNREACHABLE(%s)" % nid)
        elif nid not in bwd:
            v.issues.append("REQUIRED_DEAD_END(%s)" % nid)

    goal_act = str(by[plan.goal].get("action") or "").upper()
    if goal_actions and goal_act not in goal_actions:
        v.issues.append("GOAL_ACTION_NOT_TERMINAL(%s)" % goal_act)

    for cyc in _cycles(by):
        if not any(by[n].get("budget") for n in cyc):
            v.issues.append("UNBOUNDED_LOOP(%s)" % ",".join(sorted(cyc)))

    # ★ 顺序校验：任何一条能成功结束的路径都必须按序覆盖全部必需节点。
    if required:
        for iss in check_required_order(plan, required):
            v.issues.append(iss)

    # ★ 失败边校验：失败边不许把游标带进"前置已不可能成立"的节点。
    for iss in check_fail_edges_into_unmet_pre(plan):
        v.issues.append(iss)

    v.ok = not v.issues
    return v


def sample_reference(task_id, flow_version=1):
    """参考图不再由本模块持有 —— 它属于术式包（`procedure_acl.reference_flow`）。

    这里保留同名入口只为兼容既有调用点（自测、规划器）；内容一律来自术式，
    避免"图有两份、改一份忘一份"。未知任务照样抛 KeyError。
    """
    import procedure_acl
    try:
        return procedure_acl.reference_flow(flow_version, task_id)
    except KeyError:
        raise KeyError("未知任务 %s（术式 acl 的模式：%s）"
                       % (task_id, list(procedure_acl.MODES)))


# REQUIRED 不再是硬编码表：它从术式包派生（见模块级 __getattr__）。
# 留这个名字是因为自测与规划器还在用它；内容只有一处真源。


ACTIONS = ("ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY", "FEED", "WITHDRAW",
           "DONE", "REVIEW")


def task_actions(task_id, registered=ACTIONS):
    """任务真正会用到的动作 = 术式声明的动作 ∩ 已注册动作。"""
    import procedure_acl
    try:
        mode = procedure_acl.norm_mode(task_id)
    except KeyError:
        return tuple(registered)
    used = procedure_acl.MODE_ACTIONS.get(mode, ())
    return tuple(a for a in registered if a in used)


def required(task_id):
    """必需阶段（按序）。来源同上，只有术式包一份。"""
    import procedure_acl
    try:
        return tuple(procedure_acl.REQUIRED.get(
            procedure_acl.norm_mode(task_id), ()))
    except KeyError:
        return ()


def __getattr__(name):
    """PEP 562：`WF.REQUIRED` 仍可用，但是**现算**的，不是第二份硬编码。"""
    if name == "REQUIRED":
        import procedure_acl
        return {m: tuple(procedure_acl.REQUIRED[m]) for m in procedure_acl.MODES}
    raise AttributeError("module %s has no attribute %s" % (__name__, name))


# ───────────────────────── 控制面动作 ───────────────────────── #
# 这几个不属于任何术式：术式说的是"这台手术要做什么"，这里管的是"能不能动"。
# 任何节点都放行，由控制器解释。
#   PAUSE   喊停：撤销运动授权、冻结动作，但**不停观测**——边看边分析
#   CONSULT 会诊：只在暂停期有效，点名要若干专员的意见
#   RESUME  复盘后继续（若暂停期间有段被中止，本地拒绝恢复，只能转人工）
#   REVIEW  转人工（原有）
CONTROL_ACTIONS = ("PAUSE", "CONSULT", "RESUME", "REVIEW")


class FlowRunner(object):
    """按阶段图推进的游标。

    设计书：「只有控制器能切换当前节点」。所以图给出**当前可用动作**，
    决策（规则或模型）只能在里面选；选完由这里推进，并扣预算。
    图上没有的动作一律不是候选，从结构上排除"跳过必经节点"。
    """

    def __init__(self, plan):
        self.plan = plan
        self.by = plan.by_id()
        self.cur = plan.entry
        self.used = {}
        self.history = []
        self.dead = False
        self.reason = ""
        # 暂停状态由控制器驱动（喊停是控制权，不是流程权）。放这里是因为
        # "当前允许哪些动作"必须由同一个地方回答，否则模型看到的集合会互相打架。
        self.paused = False
        # ★ 已由**本地判据**判定成功的阶段。转移到哪一步由这里的记录 + 当前阶段
        #   的本地结果决定，而不是"模型说了某个动作名"（审查 §3）。
        self.succeeded = set()
        self.rejected_jumps = 0

    def completed(self, required):
        """必需阶段里（除终点外）有哪个还没被本地判成功过。"""
        return [n for n in required
                if n != self.plan.goal and n not in self.succeeded]

    def node(self):
        return self.by.get(self.cur) or {}

    def allowed_actions(self):
        if self.dead:
            return ("REVIEW",)
        if self.paused:
            # 暂停期只放行"复盘相关"的动作：要新证据、要会诊、要继续、要转人工。
            # 运动动作不是"被拒"，而是**根本不出现**——模型不会误以为还能走。
            return ("REOBSERVE", "CONSULT", "RESUME", "REVIEW")
        n = self.node()
        acts = {n.get("action")}
        for k in ("on_success", "on_fail"):
            dst = n.get(k)
            if dst and dst in self.by:
                acts.add(self.by[dst].get("action"))
        acts.add("REVIEW")          # 任何状态都能转人工
        acts.add("PAUSE")           # 任何状态都能喊停
        return tuple(a for a in acts if a)

    def advance(self, action, success=True, count=True):
        """按动作推进。返回 (新节点 id, 说明)。

        `success` 由**本地判据**给：几何是否入带、保持是否达时长、复观是否通过、
        完成条件是否满足。动作名本身不代表成功——这是设计书里"本地核算"的分界。
        `success=None` 表示"还在进行中"，原地等，既不算成功也不算失败。
        """
        action = str(action or "").upper()
        n = self.node()
        if action == "REVIEW":
            self.dead = True
            self.reason = "REVIEW_REQUESTED"
            self.history.append((self.cur, action, "review"))
            return self.cur, "REVIEW"
        if action in ("PAUSE", "CONSULT", "RESUME"):
            # 控制面动作不移动游标、不扣预算：它们管"能不能动"，不管"走到哪"。
            if action == "PAUSE":
                self.paused = True
            elif action == "RESUME":
                self.paused = False
            self.history.append((self.cur, action, "control"))
            return self.cur, "CONTROL"
        if action == n.get("action"):
            if success is None:
                self.history.append((self.cur, action, "pending"))
                return self.cur, "PENDING"
            if count and success is False:
                # 只按**当前节点自己的失败尝试**扣重试预算。
                # "还在进行中"（None）不吃预算，别处动作的成功/失败也不吃。
                self.used[self.cur] = self.used.get(self.cur, 0) + 1
            cap = n.get("budget")
            if count and cap and self.used.get(self.cur, 0) > int(cap):
                self.dead = True
                self.reason = "BUDGET(%s)" % self.cur
                self.history.append((self.cur, action, "budget"))
                return self.cur, self.reason
            dst = n.get("on_success" if success else "on_fail")
            self.history.append((self.cur, action, "ok" if success else "fail"))
            if success:
                self.succeeded.add(self.cur)
            if dst and dst in self.by:
                self.cur = dst
            return self.cur, ("SUCCESS" if success else "FAIL")
        # 动作名不等于当前节点：只能沿**与本步成败相符**的那条边转移。
        # 旧实现把 on_success 先试一遍且不看 `success`：后继动作报告失败时，
        # 游标仍可能按动作名转入后继（审查 §3）。
        if success is None:
            self.history.append((self.cur, action, "pending-other"))
            return self.cur, "PENDING"
        k_want = ("on_success",) if success else ("on_fail",)
        for k in k_want:
            dst = n.get(k)
            if dst and dst in self.by and self.by[dst].get("action") == action:
                self.history.append((self.cur, action, k))
                # ★ 这里是**后继节点**的动作成功了，不是当前节点。
                #   旧实现把 self.cur 也记进 succeeded：在 align_0 上执行 HOLD 成功，
                #   会把 align_0 记成已成功，于是终态检查以为对齐做完了。
                self.cur = dst
                return self.cur, k.upper()
        self.rejected_jumps += 1
        self.history.append((self.cur, action, "rejected"))
        return self.cur, "NOT_ALLOWED"

    def state(self):
        n = self.node()
        out = {"flow_version": self.plan.flow_version,
               "node": self.cur, "action": n.get("action"),
               "goal": self.plan.goal, "dead": self.dead,
               "reason": self.reason,
               "used": dict(self.used),
               "succeeded": sorted(self.succeeded),
               "allowed": list(self.allowed_actions())}
        for k in ("zone", "seg_mm", "stop_at_s_mm", "auto_continue"):
            if n.get(k) is not None:
                out[k] = n.get(k)
        return out
