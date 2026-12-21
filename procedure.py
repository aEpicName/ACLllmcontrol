# -*- coding: utf-8 -*-
"""术式包契约：动作、参考流程、证据规则、完成判据、指标，都由术式声明。

为什么要有这一层
----------------
改造前，"这是什么手术"这件事散在八处：`h3_tasks.TASKS`、`h6_workflow.sample_reference`、
`h6_workflow.REQUIRED`、`h4_controller._on_orchestrator` 的 `elif action == ...` 链、
`_flow_autoadvance` 的成功条件、`_apply_done` 的终态判据（里面还有两处
`if task_id == "tunnel_sim"`）、`h4_agents` 的提示词、`h3_run.compute_metrics`。
加一个术式要改八处，而且"声明"和"实现"分居两个文件。

这一层把上面这些收成**一个包**：术式给出 `ProcedureDef`，主循环只看它。
共享件（消息总线 `h4_bus`、归档 `h5_trace`、授权 `h3_auth`）不动。

接口约定
--------
* `ActionSpec.run` / `.success` 写的是**控制器上的方法名**，不是绑定的函数对象。
  规格保持纯数据：可哈希、可深拷贝、可序列化进 metrics，也不会把控制器
  泄漏到模块级常量里。
* 动作（B）与分析（C）分开：`run` 只负责"提出这个动作"，`success` 只负责
  "本地判它成没成"，返回 `True / False / None`（None = 还在进行中）。
  动作名本身永远不代表成功 —— 这是"本地核算"的分界。
* `terminal` 只回答"现在能不能算完成"，不改状态；改状态是控制器的事。
"""
from dataclasses import dataclass, field

PROCEDURE_SCHEMA = "h3.procedure/1"


@dataclass(frozen=True)
class ActionSpec:
    """一个可被模型提议的动作。"""
    name: str                 # "ALIGN" —— 模型能提议的就是这个名字
    kind: str                 # 段类型：align / entry / feed / withdraw / travel / "-"
    phase: str                # 需要哪个阶段的授权；"" = 不需要授权
    run: str                  # 控制器方法名：_act_<run>
    success: str              # 控制器方法名：_succ_<success>
    evidence: str = "none"    # none / batch / fresh_batch —— 这条动作要求什么证据
    params: tuple = ()        # 接受哪些参数名（只用于校验与提示，不做魔法）
    label: str = ""           # 给模型看的一句话
    # True = "必须执行一次的命令"：没有本节点的执行记录就不许凭观察推进。
    # False = "观察条件"：条件成立即可自动前进（如"已入带""保持够久"）。
    # 换点、取证这类有副作用的动作必须为 True，否则游标会越过它却不发生效果。
    exec_required: bool = False

    def to_dict(self):
        return {"name": self.name, "kind": self.kind, "phase": self.phase,
                "evidence": self.evidence, "params": list(self.params),
                "label": self.label}


@dataclass
class ProcedureDef:
    """一个术式包。除了这里的字段，包只需要再提供病例数据。"""
    id: str
    version: int
    text: str
    mode: str = ""                 # 术式内部的模式名（如 acl 的 tunnel_sim）
    actions: tuple = ()            # tuple[ActionSpec]
    required_nodes: tuple = ()     # 必须按序经过的阶段（节点 id）
    goal_actions: tuple = ("DONE",)
    roles: dict = field(default_factory=dict)      # 角色提示补丁
    evidence_rules: dict = field(default_factory=dict)
    # 实时复观是否参与"推进门控"。一次性凭证型术式（骨隧道）设为 False：
    # 它的入口证据在签发那一刻就核过了（证据晚于最近一次运动结束），
    # 之后器械在隧道里继续走 77 mm 再撤回，实时 recheck 早已被新的保持窗口取代，
    # 再拿它反复复核只会把合格的手术判成未完成（实测 tun7）。
    recheck_gates_live: bool = True
    # 下面四个由包实现（写成普通函数即可，不走继承）
    reference_flow: object = None   # (flow_version) -> WorkflowPlan
    terminal: object = None         # (ctl) -> (ok: bool, why: str)
    metrics: object = None          # (ctl) -> dict
    load_case: object = None        # (cfg_path, plan_id) -> case 对象
    # 病例就绪后按病例**重新定型**术式（例如目标数决定参考图规模）。
    # 默认原样返回；需要按病例生成图/必需节点的术式覆盖它。
    configure: object = None        # (case) -> ProcedureDef

    def action(self, name):
        for a in self.actions:
            if a.name == str(name or "").upper():
                return a
        return None

    def action_names(self):
        return tuple(a.name for a in self.actions)

    def to_dict(self):
        return {"schema": PROCEDURE_SCHEMA, "id": self.id, "version": self.version,
                "text": self.text, "actions": [a.to_dict() for a in self.actions],
                "required_nodes": list(self.required_nodes),
                "goal_actions": list(self.goal_actions),
                "recheck_gates_live": bool(self.recheck_gates_live),
                "evidence_rules": dict(self.evidence_rules)}


# ───────────────────────────── 注册表 ───────────────────────────── #
_REGISTRY = {}


def register(proc):
    """登记一个术式包。重复 id 直接被拒：静默覆盖会让"到底跑的是哪一版"说不清。"""
    if proc.id in _REGISTRY:
        raise ValueError("术式 id 重复：%s" % proc.id)
    validate(proc)
    _REGISTRY[proc.id] = proc
    return proc


def get(proc_id):
    p = _REGISTRY.get(str(proc_id or ""))
    if p is None:
        raise KeyError("未知术式 %s（可选 %s）" % (proc_id, sorted(_REGISTRY)))
    return p


def all_ids():
    return tuple(sorted(_REGISTRY))


def validate(proc):
    """术式自检。跑得起来之前先把"声明是否自洽"查掉。"""
    problems = []
    if not proc.id:
        problems.append("MISSING_ID")
    if not proc.actions:
        problems.append("NO_ACTIONS")
    names = [a.name for a in proc.actions]
    if len(names) != len(set(names)):
        problems.append("DUPLICATE_ACTION")
    for a in proc.actions:
        if not a.run or not a.success:
            problems.append("ACTION_NEEDS_RUN_AND_SUCCESS(%s)" % a.name)
        if a.evidence not in ("none", "batch", "fresh_batch"):
            problems.append("BAD_EVIDENCE(%s:%s)" % (a.name, a.evidence))
    if not proc.required_nodes:
        problems.append("NO_REQUIRED_NODES")
    for fn in ("reference_flow", "terminal", "metrics", "load_case"):
        if not callable(getattr(proc, fn, None)):
            problems.append("MISSING_%s" % fn.upper())
    if problems:
        raise ValueError("术式 %s 声明不自洽：%s" % (proc.id or "?", problems))
    # 参考图必须自洽，且必须能按序覆盖必需阶段 —— 与运行时同一套校验
    import h6_workflow as WF
    plan = proc.reference_flow(1)
    v = WF.validate(plan, proc.action_names(), proc.required_nodes,
                    goal_actions=proc.goal_actions)
    if not v.ok:
        raise ValueError("术式 %s 的参考图不合法：%s" % (proc.id, v.issues))
    return True
