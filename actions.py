# -*- coding: utf-8 -*-
"""动作注册与调度：把术式声明的动作绑到控制器方法，并统一分派。

改造前，动作名在四处各写一遍：`ACTS` 常量、`_on_orchestrator` 的 `elif` 链、
`_flow_autoadvance` 的成功条件、`_apply_done` 的终态判据。加一个动作要改四处，
而且漏改一处不会报错，只会让"图允许但执行没有分支"这种静默不一致继续存在。

现在只有一张表：
  * 术式给 `ActionSpec`（名字、段类型、阶段、证据要求、执行方法与成功判据的方法名）
  * 这里把它绑成可调用对象，**绑定失败就是启动失败**（不在运行到一半时才发现）
"""


class BoundAction(object):
    __slots__ = ("spec", "run", "success")

    def __init__(self, spec, run, success):
        self.spec = spec
        self.run = run
        self.success = success

    @property
    def name(self):
        return self.spec.name

    def to_dict(self):
        return self.spec.to_dict()


class ActionTable(object):
    """一个术式在**本次运行**里的动作表。"""

    def __init__(self, proc, actions):
        self.proc = proc
        self._by_name = {a.name: a for a in actions}

    def names(self):
        return tuple(self._by_name)

    def get(self, name):
        return self._by_name.get(str(name or "").upper())

    def __contains__(self, name):
        return str(name or "").upper() in self._by_name

    def run(self, name, now, rep):
        """执行一个已授权的动作。返回 (是否找到, 处理器的返回值)。

        旧实现只要找到方法就返回 True，并把处理器的返回值丢掉 —— 于是
        "找到了但什么也没做"和"真的执行了"在调用方看来一样。
        现在把返回值原样交出去，调用方自己决定怎么解释。
        """
        a = self.get(name)
        if a is None:
            return False, None
        return True, a.run(now, rep)

    def success(self, name, now, rep=None):
        """本地判据：True / False / None（进行中）。"""
        a = self.get(name)
        if a is None:
            return False
        return a.success(now, rep)

    def state(self):
        return {"procedure": self.proc.id, "version": self.proc.version,
                "actions": [a.to_dict() for a in self._by_name.values()]}


def _resolve(ctl, ref, prefix, spec_name, kind):
    """`ref` 可以是控制器方法名（str），也可以是术式自带的可调用对象。

    允许 callable 是关键：新术式把它自己的执行器带进包，不必往控制器里加
    一个 `_act_next` 之类的方法 —— 否则"新增术式不改核心"只是句口号。
    """
    if callable(ref):
        return lambda *a, **k: ref(ctl, *a, **k)
    fn = getattr(ctl, prefix + str(ref), None)
    return fn


def bind(ctl, proc, strict=True):
    """把术式的 ActionSpec 绑到控制器方法或术式自带的可调用对象。

    `strict=True` 时，声明了却没有实现直接抛错 —— 这是"声明与实现分居两处"
    最容易出的事，必须在启动时暴露，而不是等模型恰好提议到它。
    """
    bound, missing = [], []
    for spec in proc.actions:
        run = _resolve(ctl, spec.run, "_act_", spec.name, "run")
        succ = _resolve(ctl, spec.success, "_succ_", spec.name, "success")
        if run is None:
            missing.append("%s.run(%s)" % (spec.name, spec.run))
        if succ is None:
            missing.append("%s.success(%s)" % (spec.name, spec.success))
        if run is None or succ is None:
            continue
        bound.append(BoundAction(spec, run, succ))
    if missing and strict:
        raise RuntimeError("术式 %s 声明的动作没有实现：%s"
                           % (proc.id, ", ".join(missing)))
    return ActionTable(proc, bound)
