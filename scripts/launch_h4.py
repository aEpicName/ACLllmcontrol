# -*- coding: utf-8 -*-
"""H4 统一启动入口：读取 `h4_user_config.json`（含 API Key 与全套消融参数）并启动仿真运行。

常用命令
--------
1. 检查当前配置（不启动仿真、不发请求，密钥自动脱敏）：
   python scripts/launch_h4.py --dry-run

2. 零 API 离线试跑（强制关闭联网、切为 rules/script，不消耗额度）：
   python scripts/launch_h4.py --offline --smoke-ticks 15

3. 离线跑完完整 align_recheck / survey / dual_tunnel 流程：
   python scripts/launch_h4.py --offline --procedure acl:dual_tunnel --run-id h4_offline_dual

4. 填好 `h4_user_config.json` 里的 `api.api_key` 且 `api.allow_api=true` 后直接联网运行：
   python scripts/launch_h4.py --run-id h4_api_01

5. 命令行临时覆盖消融档位（无需改 JSON）：
   python scripts/launch_h4.py --run-id h4_stream_01 --stream-sse --stream-prefix-cache --thinking-policy adaptive --parallel-tools
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
from src._paths import CONFIG_DIR, H4_ROOT, bootstrap as _bootstrap_h4, find_config_file  # noqa: E402
_bootstrap_h4()
HERE = H4_ROOT
DEFAULT_CONFIG_PATH = find_config_file("h4_user_config.json") if (H4_ROOT / "h4_user_config.json").is_file() or (CONFIG_DIR / "h4_user_config.json").is_file() else (H4_ROOT / "h4_user_config.json")
_KEY_PLACEHOLDERS = {
    "",
    "YOUR_DEEPSEEK_API_KEY_HERE",
    "YOUR_API_KEY_HERE",
    "sk-xxx",
    "sk-...",
    "REPLACE_ME",
}


def is_valid_api_key(key):
    s = str(key or "").strip()
    if not s:
        return False
    if s in _KEY_PLACEHOLDERS or s.upper().startswith("YOUR_"):
        return False
    return True


def mask_key(key):
    s = str(key or "").strip()
    if not is_valid_api_key(s):
        return "(未填写)"
    if len(s) <= 8:
        return s[:2] + "****"
    return s[:4] + "****" + s[-4:]


def load_user_config(path=None):
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if not p.is_file():
        raise SystemExit(
            "找不到配置文件：%s\n可先将 config/h4_user_config.example.json 复制为 h4_user_config.json 并填写 api_key。"
            % p
        )
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise SystemExit("配置文件 JSON 解析失败（%s）：%s" % (p, exc))
    if not isinstance(doc, dict):
        raise SystemExit("配置文件顶层必须是 JSON 对象：%s" % p)
    return doc, p


def apply_environment(doc, allow_api_final):
    """把场景路径与 API 环境变量注入当前进程（密钥仅留进程内存，绝不落盘到 runs/config.json）。"""
    api = doc.get("api") or {}
    scene = doc.get("scene") or {}

    # 1) 场景环境变量（空串不覆盖；markers_cfg 为空时清除旧环境变量以沿用 H2_markers_nc）
    src_xml = str(scene.get("e6c_src_xml") or "").strip()
    v2_xml = str(scene.get("v2_xml_out") or "").strip()
    mk_cfg = str(scene.get("markers_cfg") or "").strip()
    if src_xml:
        os.environ["E6C_SRC_XML"] = src_xml
    if v2_xml:
        os.environ["V2_XML_OUT"] = v2_xml
    if mk_cfg:
        os.environ["H3_MARKERS_CFG"] = mk_cfg
    else:
        os.environ.pop("H3_MARKERS_CFG", None)

    # 2) API 联网门控与模型参数
    os.environ["DSH_R5_ALLOW_API"] = "1" if allow_api_final else "0"
    base_url = str(api.get("base_url") or "").strip()
    if base_url:
        os.environ["DEEPSEEK_BASE_URL"] = base_url
    model = str(api.get("model") or "").strip()
    if model:
        os.environ["DEEPSEEK_MODEL"] = model
    vmodel = str(api.get("vision_model") or "").strip()
    if vmodel:
        os.environ["DEEPSEEK_VISION_MODEL"] = vmodel
    # 默认彻底清除 max_tokens 环境变量，避免推理链+JSON 在服务端被小上限截断
    os.environ.pop("DEEPSEEK_MAX_TOKENS", None)
    os.environ.pop("DEEPSEEK_VISION_MAX_TOKENS", None)
    if api.get("max_tokens") is not None and int(api.get("max_tokens") or 0) > 0:
        os.environ["DEEPSEEK_MAX_TOKENS"] = str(int(api["max_tokens"]))
    if isinstance(doc.get("pricing"), dict):
        os.environ["H4_PRICING_JSON"] = json.dumps(doc["pricing"], ensure_ascii=False)
    else:
        os.environ.pop("H4_PRICING_JSON", None)

    raw_key = str(api.get("api_key") or "").strip()
    if is_valid_api_key(raw_key):
        os.environ["DEEPSEEK_API_KEY"] = raw_key
        return raw_key
    # 配置未填时回落已有环境变量或 api_key.txt
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import h3_llm_client as C5
    return C5.resolve_key()


def build_run_config(doc, args):
    """合并 h4_user_config.json 与命令行覆盖项，构造 RunConfig 与最终 allow_api 标志。"""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import h3_config as CFG
    import procedure as P
    import procedure_acl as PA
    import procedure_acl_dual as PAD
    import procedure_survey as PS

    api = doc.get("api") or {}
    run_s = doc.get("run") or {}
    h4_s = doc.get("h4") or {}

    allow_api = bool(api.get("allow_api", False))
    if args.offline:
        allow_api = False
    elif args.allow_api:
        allow_api = True

    goal = str(run_s.get("goal") or "r5")
    policy = str(run_s.get("policy") or "follow")
    seed = int(run_s.get("seed", 0))
    run_id = (args.run_id or str(run_s.get("run_id") or "").strip()
              or ("h4_%s" % time.strftime("%Y%m%d_%H%M%S")))

    cfg = CFG.preset(goal, target_update=policy, seed=seed, run_id=run_id)
    cfg.allow_api = allow_api
    cfg.scenario = str(args.scenario or run_s.get("scenario") or "normal")
    cfg.r5_mode = str(run_s.get("r5_mode") or "active")

    # 术式与任务名统一解析
    proc_id = str(args.procedure or run_s.get("procedure") or "").strip()
    task_id = str(args.task or run_s.get("task") or "tunnel_sim").strip()
    if proc_id:
        if not P.all_ids():
            PA.register_all()
            PS.register()
        if "acl:dual_tunnel" not in P.all_ids():
            PAD.register()
        proc_obj = P.get(proc_id)
        cfg.procedure = proc_id
        cfg.task = getattr(proc_obj, "mode", "") or task_id
    else:
        cfg.task = task_id

    case_path = str(args.case_path or run_s.get("case_path") or "").strip()
    if not case_path and cfg.procedure == "survey":
        case_path = str(find_config_file("survey_case.json"))
    elif not case_path and cfg.procedure == "acl:dual_tunnel":
        case_path = str(find_config_file("acl_dual_tunnel_case.json"))
    if case_path:
        cfg.case_path = case_path
    if cfg.procedure == "acl:dual_tunnel":
        cfg.use_api6_cams = True
        cfg.dual_bone_scene = True

    # 离线模式安全切回 rules/script，避免误触发 llm_unavailable
    if args.offline:
        cfg.main.mode = "rules"
        cfg.planner_mode = "rules"
        cfg.supervisor_mode = "script"
    else:
        cfg.main.mode = str(args.main_mode or run_s.get("main_mode") or "llm")
        cfg.planner_mode = str(args.planner or run_s.get("planner_mode") or "llm")
        cfg.supervisor_mode = str(args.supervisor or run_s.get("supervisor_mode") or "vision")

    if api.get("model"):
        cfg.model = str(api["model"]).strip()
    if api.get("model_timeout_s") is not None:
        cfg.model_timeout_s = float(api["model_timeout_s"])
    if api.get("vision_timeout_s") is not None:
        cfg.vision_timeout_s = float(api["vision_timeout_s"])
    if api.get("model_max_retries") is not None:
        cfg.model_max_retries = int(api["model_max_retries"])

    if run_s.get("init_q_deg") is not None:
        cfg.init_q_deg = float(run_s["init_q_deg"])
    if "preposition_exec" in run_s:
        cfg.preposition_exec = bool(run_s["preposition_exec"])
    if "realtime_pace" in run_s:
        cfg.realtime_pace = bool(run_s["realtime_pace"])
    if args.offline:
        cfg.realtime_pace = False
        cfg.preposition_exec = bool(getattr(args, "preposition_exec", False))
    elif getattr(args, "preposition_exec", False):
        cfg.preposition_exec = True
    if getattr(args, "use_api6_cams", False):
        cfg.use_api6_cams = True
    if getattr(args, "pre_puncture_shift", None):
        parts = [float(x.strip()) for x in str(args.pre_puncture_shift).split(",") if x.strip()]
        if len(parts) == 3:
            cfg.motion.pre_puncture_shift_mm = tuple(parts)
    if getattr(args, "pre_puncture_rot", None) is not None:
        cfg.motion.pre_puncture_rot_deg = float(args.pre_puncture_rot)
    if getattr(args, "knee_flex_deg", None) is not None:
        cfg.motion.knee_flex_delta_deg = float(args.knee_flex_deg)
    if getattr(args, "inter_tunnel_flex_deg", None) is not None:
        cfg.motion.inter_tunnel_flex_deg = float(args.inter_tunnel_flex_deg)
    if args.run_budget is not None:
        cfg.run_budget_s = float(args.run_budget)
    elif run_s.get("run_budget_s") is not None:
        cfg.run_budget_s = float(run_s["run_budget_s"])

    cfg.smoke_ticks = (int(args.smoke_ticks) if args.smoke_ticks is not None
                       else int(run_s.get("smoke_ticks", 0) or 0))

    # H4 五大创新消融配置
    cfg.thinking_policy = str(args.thinking_policy or h4_s.get("thinking_policy") or "adaptive")
    cfg.cockpit_mode = str(args.cockpit_mode or h4_s.get("cockpit_mode") or "hybrid_vision")
    cfg.cockpit_ar_overlay = (False if args.no_cockpit_ar
                              else bool(h4_s.get("cockpit_ar_overlay", True)))
    cfg.use_parallel_tools = (True if args.parallel_tools
                              else bool(h4_s.get("use_parallel_tools", False)))
    cfg.parallel_tools_policy = str(
        getattr(args, "parallel_tools_policy", None)
        or h4_s.get("parallel_tools_policy")
        or ("always" if cfg.use_parallel_tools else "adaptive")
    )
    cfg.enable_shield = (False if args.no_shield
                         else bool(h4_s.get("enable_shield", True)))
    cfg.enable_recovery = (False if args.no_recovery
                           else bool(h4_s.get("enable_recovery", True)))
    # H4.7 / H4.8 精简治理 + Skydive 流式输入配置
    cfg.enable_spc_fmea = (False if getattr(args, "no_spc_fmea", False)
                           else bool(h4_s.get("enable_spc_fmea", True)))
    cfg.enable_dynamic_delegation = (False if getattr(args, "no_dynamic_delegation", False)
                                     else bool(h4_s.get("enable_dynamic_delegation", True)))
    _def_hro = (cfg.procedure == "acl:dual_tunnel")
    cfg.enable_devils_advocate = (False if getattr(args, "no_devils_advocate", False)
                                  else (True if getattr(args, "devils_advocate", False)
                                        else bool(h4_s.get("enable_devils_advocate", _def_hro))))
    cfg.enable_stream_input = (False if getattr(args, "no_stream", False)
                               else bool(h4_s.get("enable_stream_input", True)))
    cfg.enable_stream_sse = (False if getattr(args, "no_stream_sse", False)
                             else (True if getattr(args, "stream_sse", False)
                                   else bool(h4_s.get("enable_stream_sse", True))))
    cfg.stream_session_prefix_cache = (False if getattr(args, "no_stream_prefix_cache", False)
                                       else (True if getattr(args, "stream_prefix_cache", False)
                                             else bool(h4_s.get("stream_session_prefix_cache", True))))

    reuse = bool(args.reuse_run_dir or run_s.get("reuse_run_dir", False))
    return cfg, allow_api, reuse


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="H4 骨穿刺机器人大模型框架统一启动入口")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG_PATH),
                    help="用户配置文件路径（默认 h4_user_config.json）")
    ap.add_argument("--dry-run", action="store_true",
                    help="仅校验并打印脱敏后的启动配置，不启动仿真、不调用 API")
    ap.add_argument("--offline", action="store_true",
                    help="强制离线安全模式（关闭联网，切为 rules/script，零额度消耗）")
    ap.add_argument("--allow-api", action="store_true",
                    help="命令行临时允许联网（仍要求有效 API Key）")
    ap.add_argument("--run-id", default=None, help="运行编号（默认按时间戳生成）")
    ap.add_argument("--reuse-run-dir", action="store_true", help="允许覆盖已有同名 runs/<run_id>")
    ap.add_argument("--procedure", default=None, help="术式 id，如 acl:tunnel_sim / acl:align_recheck / survey")
    ap.add_argument("--task", default=None, help="任务别名，如 tunnel_sim / align_recheck")
    ap.add_argument("--scenario", default=None,
                    choices=["normal", "recoverable", "persistent", "blocked_both", "reg_change"])
    ap.add_argument("--case", dest="case_path", default=None, help="病例 JSON 路径")
    ap.add_argument("--main-mode", default=None, choices=["rules", "llm", "standin"])
    ap.add_argument("--planner", default=None, choices=["rules", "llm"])
    ap.add_argument("--supervisor", default=None, choices=["off", "script", "vision"])
    ap.add_argument("--run-budget", type=float, default=None, help="运行时间预算（秒）")
    ap.add_argument("--smoke-ticks", type=int, default=None, help=">0 时仅跑 N 个控制 tick 收尾")
    ap.add_argument("--thinking-policy", default=None,
                    choices=["adaptive", "always_on", "always_off", "omit"])
    ap.add_argument("--cockpit-mode", default=None,
                    choices=["off", "hybrid_vision"])
    ap.add_argument("--no-cockpit-ar", action="store_true", help="关闭驾驶舱 AR+SoM 叠加")
    ap.add_argument("--parallel-tools", action="store_true", help="开启 DeepSeek 并行诊断工具回环")
    ap.add_argument("--parallel-tools-policy", default=None,
                    choices=["off", "adaptive", "always"],
                    help="并行诊断工具触发策略（off / adaptive异常与门控自动启用 / always）")
    ap.add_argument("--no-shield", action="store_true", help="关闭安全护栏（消融对照用）")
    ap.add_argument("--no-recovery", action="store_true", help="关闭闭环恢复引擎（消融对照用）")
    ap.add_argument("--no-spc-fmea", action="store_true", help="关闭 SPC+动态FMEA（消融对照用）")
    ap.add_argument("--no-dynamic-delegation", action="store_true", help="关闭 LLM 主导权变授权与步长缩放")
    ap.add_argument("--devils-advocate", action="store_true", help="强制开启 HRO 魔鬼代言人质询")
    ap.add_argument("--no-devils-advocate", action="store_true", help="关闭 HRO 魔鬼代言人质询")
    ap.add_argument("--no-stream", action="store_true", help="关闭 Skydive 风格连续流式输入缓冲与关键帧门控")
    ap.add_argument("--stream-sse", action="store_true", help="强制开启可中途抢占 SSE 流式输出")
    ap.add_argument("--no-stream-sse", action="store_true", help="关闭 SSE 流式输出（回退普通阻塞 POST）")
    ap.add_argument("--stream-prefix-cache", action="store_true", help="开启常驻前缀缓存流会话")
    ap.add_argument("--no-stream-prefix-cache", action="store_true", help="关闭常驻前缀缓存流会话（回退每轮冷启动全量快照）")
    ap.add_argument("--preposition-exec", action="store_true", help="离线/在线均启用真实 90°→接近点行走")
    ap.add_argument("--use-api6-cams", action="store_true", help="启用 api6 解剖三相机外参布局")
    ap.add_argument("--pre-puncture-shift", default=None, help="穿刺前患者整腿平移 dx,dy,dz（mm），如 8,-6,5")
    ap.add_argument("--pre-puncture-rot", type=float, default=None, help="穿刺前患者整腿旋转角（度）")
    ap.add_argument("--knee-flex-deg", type=float, default=None, help="穿刺前大小腿相对屈膝角度变化（度）")
    ap.add_argument("--inter-tunnel-flex-deg", type=float, default=None, help="双隧道切换时新增大小腿屈膝角变化（度）")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    doc, cfg_path = load_user_config(args.config)
    cfg, allow_api, reuse = build_run_config(doc, args)
    resolved_key = apply_environment(doc, allow_api)

    summary = {
        "config_file": str(cfg_path),
        "run_id": cfg.run_id,
        "allow_api": allow_api,
        "api_key": mask_key(resolved_key),
        "base_url": os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "model": cfg.model or os.environ.get("DEEPSEEK_MODEL", "deepseek-flash"),
        "max_tokens": os.environ.get("DEEPSEEK_MAX_TOKENS") or "(omitted / server default)",
        "procedure": cfg.procedure or cfg.task,
        "scenario": cfg.scenario,
        "main_mode": cfg.main.mode,
        "planner_mode": cfg.planner_mode,
        "supervisor_mode": cfg.supervisor_mode,
        "init_q_deg": cfg.init_q_deg,
        "smoke_ticks": cfg.smoke_ticks,
        "run_budget_s": cfg.run_budget_s,
        "h4": {
            "thinking_policy": cfg.thinking_policy,
            "cockpit_mode": cfg.cockpit_mode,
            "cockpit_ar_overlay": cfg.cockpit_ar_overlay,
            "use_parallel_tools": cfg.use_parallel_tools,
            "enable_shield": cfg.enable_shield,
            "enable_recovery": cfg.enable_recovery,
            "enable_spc_fmea": cfg.enable_spc_fmea,
            "enable_dynamic_delegation": cfg.enable_dynamic_delegation,
            "enable_devils_advocate": cfg.enable_devils_advocate,
            "enable_stream_input": cfg.enable_stream_input,
            "enable_stream_sse": cfg.enable_stream_sse,
            "stream_session_prefix_cache": cfg.stream_session_prefix_cache,
        },
        "scene_xml": os.environ.get("E6C_SRC_XML", "(default)"),
    }
    print("[H4 Launcher] 启动摘要（密钥已脱敏）：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    _needs_api = (cfg.main.mode == "llm" or cfg.planner_mode == "llm"
                  or cfg.supervisor_mode == "vision")
    if (not allow_api) and _needs_api and (not args.offline):
        print(
            "[H4 Launcher] 注意：当前 allow_api=false，但配置启用了在线模型"
            "（main=%s / planner=%s / supervisor=%s）。\n"
            "              若要真正联网运行，请在 %s 中把 api.allow_api 改为 true，"
            "或在命令行追加 --allow-api；\n"
            "              若仅想离线零消耗试跑，请加 --offline。"
            % (cfg.main.mode, cfg.planner_mode, cfg.supervisor_mode, cfg_path)
        )

    if args.dry_run:
        if allow_api and not is_valid_api_key(resolved_key):
            print("[H4 Launcher] 提示：allow_api=true 但尚未填写有效 api_key，请在 %s 的 api.api_key 中填入。" % cfg_path)
            return 2
        print("[H4 Launcher] --dry-run 检查通过，未启动仿真。")
        return 0

    if allow_api and not is_valid_api_key(resolved_key):
        raise SystemExit(
            "[H4 Launcher] 已开启 allow_api=true，但未检测到有效 DeepSeek API Key！\n"
            "请打开 %s，将你的真实 Key 填入 api.api_key 后重试（或加 --offline 离线运行）。" % cfg_path
        )

    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import h3_run as R3
    met, out_dir = R3.run(cfg, allow_reuse=reuse)
    h4m = met.get("h4") or {}
    cu = met.get("cost_and_usage") or {}
    out_brief = {
        "run_id": met.get("run_id"),
        "outcome": met.get("outcome"),
        "phase_final": met.get("phase_final"),
        "segments": met.get("segments"),
        "decisions": met.get("decisions"),
        "frames": met.get("frames"),
        "cost_and_usage": {
            "api_attempts": cu.get("api_attempts"),
            "tokens": cu.get("tokens"),
            "thinking": {"n_with_reasoning": (cu.get("thinking") or {}).get("n_with_reasoning"),
                         "total_reasoning_chars": (cu.get("thinking") or {}).get("total_reasoning_chars")},
            "latency_s": cu.get("latency_s"),
            "cost": cu.get("cost"),
        } if cu else None,
        "h4_shield": h4m.get("shield"),
        "h4_cognitive": h4m.get("cognitive"),
        "h4_recovery": h4m.get("recovery"),
        "h4_cockpit": h4m.get("cockpit"),
        "output_dir": str(out_dir),
        "reports": {
            "metrics": str(Path(out_dir) / "metrics.json"),
            "run_report": str(Path(out_dir) / "run_report.md"),
            "api_ledger": str(Path(out_dir) / "api_ledger.jsonl"),
            "thinking_log": str(Path(out_dir) / "thinking_log.jsonl"),
            "experiments_index": str(Path(out_dir).parent / "EXPERIMENTS_INDEX.md"),
        },
    }
    print("[H4 Launcher] 运行完成：")
    print(json.dumps(out_brief, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
