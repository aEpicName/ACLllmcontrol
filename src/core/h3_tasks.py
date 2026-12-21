# -*- coding: utf-8 -*-
"""R3：任务定义、场景定义、动作集合与完成判据。

两种任务共用同一几何计划与误差带（位置 ≤1 mm、轴角 ≤1°，持续 0.5 s）：
* `align_hold`   —— 对齐并保持，稳定后结束；
* `align_recheck`—— 对齐后必须再做一次**请求之后**的新观测复核，复核通过才能结束。

场景只影响"观测质量"，主控看到的仍是同一套结构化观测（不含真值）。
"""
TASKS = {
    "align_hold": {
        "text": "在骨外对齐，稳定后结束，保持当前位置。",
        "require_recheck": False,
        "allow": ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"),
    },
    "align_recheck": {
        "text": "在骨外对齐。稳定后再采一次双视角观测，复核通过才结束。",
        "require_recheck": True,
        "allow": ("ALIGN", "HOLD", "REOBSERVE", "DONE", "REVIEW"),
        "recheck_note": "两路帧都必须采自本次复观请求之后；新估计有效且仍在误差带内。",
    },
    "tunnel_sim": {
        "text": "在骨外对齐并保持；随后沿已验证轴线定位到入口、停稳并取得入口复核，"
                "按计划深度进给到终点，再受控撤回至骨外接近点。",
        "require_recheck": True,
        "allow": ("ALIGN", "HOLD", "REOBSERVE", "VERIFY", "ENTRY", "FEED",
                  "WITHDRAW", "DONE", "REVIEW"),
        "recheck_note": "入口复核的两张证据帧都必须晚于复观请求与最近一次运动结束；"
                        "进入进给时原子消费，之后任何新的对齐或中断即注销。",
    },
}

# 场景：degrade = (t_start, t_end, camera, marker)，在该窗口内该相机的该标识物被"遮挡"
SCENARIOS = {
    "normal": {"degrade": None, "text": "无退化"},
    "recoverable": {"degrade": (2.5, 9.0, "fixed_b", "M3"), "text": "单相机单标识物遮挡 2 s 后恢复"},
    "persistent": {"degrade": (2.5, 999.0, "fixed_b", "M3"), "text": "遮挡持续到任务结束"},
    "blocked_both": {"degrade": [("fixed_b", "M3"), ("fixed_c", "M2")],
                     "text": "两路各遮一个标记（三角化只剩 2 点）"},
    "reg_change": {"degrade": None, "bump_reg_at": 5.0, "delay_s": 2.5, "r3_timeout_s": 45.0,
                   "text": "在途请求期间提升配准版本（A07 回归：规则主控延迟 2.5 s 回复）"},
}


def task(name):
    if name not in TASKS:
        raise KeyError("未知任务 %s（可选 %s）" % (name, list(TASKS)))
    return dict(TASKS[name])


def scenario(name):
    if name not in SCENARIOS:
        raise KeyError("未知场景 %s（可选 %s）" % (name, list(SCENARIOS)))
    return dict(SCENARIOS[name])
