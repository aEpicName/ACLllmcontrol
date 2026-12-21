# -*- coding: utf-8 -*-
"""R5 主控模型客户端：把一份**冻结快照**发出去，收回一个动作 JSON。

设计约束（与本轮的"零 API"事实一一对应）
----------------------------------------
* 默认**不联网**。只有 allow_network=True 或环境变量 ``DSH_R5_ALLOW_API=1``
  才发请求；否则抛 ``ClientOffline``，``LlmMain`` 记为
  ``BACKEND_ERROR:ClientOffline``，运行时转 HOLD。这样"没调"和"调了没答"
  在归档里是两件不同的事，不会静默当成"模型答了"。
* 模块顶层不 import httpx：离线自检、归档重放、组 B 影子重放都不需要网络库。
* **不含重试**。一次发送 = 一次 attempt；重试号由 ``h5_trace`` 的 a01/a02 记账，
  客户端自己重试会把真实发送次数抹平。
* **不做业务校验**。动作是否允许、证据编号是否存在、代次是否过期，是
  ``h3_main.validate_reply`` 的职责，客户端只保证"回包是个合法 JSON 对象"。
"""
import json
import os
import sys
from pathlib import Path

_H4_ROOT = Path(__file__).resolve().parents[2]
if str(_H4_ROOT) not in sys.path:
    sys.path.insert(0, str(_H4_ROOT))
from src._paths import CONFIG_DIR as _CONFIG_DIR, H4_ROOT as _H4_DIR, find_config_file as _find_cfg  # noqa: E402

HERE = str(_H4_DIR)
KEY_FILE = os.path.join(HERE, "api_key.txt")
DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_MAX_TOKENS = None  # 省略该字段：让服务端按模型默认上限；显式设置仍受环境变量覆盖
ENV_ALLOW = "DSH_R5_ALLOW_API"
SCHEMA = "r5.main-client/1"
_UNSET = object()


class ClientOffline(Exception):
    """明确的"未启用联网"，不是网络错误。"""


class ClientError(Exception):
    """回包不可用：不是 JSON、不是对象、缺 action。"""

    def __init__(self, msg, meta=None, visible_text=None):
        super().__init__(msg)
        self.meta = meta
        self.visible_text = visible_text


def allow_network(explicit=None):
    """显式参数优先，其次环境变量。默认 False。"""
    if explicit is not None:
        return bool(explicit)
    return os.environ.get(ENV_ALLOW, "").strip() in ("1", "true", "TRUE", "yes")


def _find_key_file():
    """凭据不一定和本脚本同目录：先看自己旁边，再向上找 `mujoco_align/api_key.txt`。"""
    here = os.path.abspath(HERE)
    probes = [os.path.join(here, "api_key.txt")]
    base = here
    for _ in range(5):
        base = os.path.dirname(base)
        if not base or base == os.path.dirname(base):
            break
        probes.append(os.path.join(base, "mujoco_align", "api_key.txt"))
        probes.append(os.path.join(base, "api_key.txt"))
    for p in probes:
        if os.path.isfile(p):
            return p
    return None


USER_CONFIG_FILE = str(_find_cfg("h4_user_config.json"))
_KEY_PLACEHOLDERS = {
    "", "YOUR_DEEPSEEK_API_KEY_HERE", "YOUR_API_KEY_HERE",
    "sk-xxx", "sk-...", "REPLACE_ME",
}


def _read_key_from_user_config(path=None):
    p = path or USER_CONFIG_FILE
    if not os.path.isfile(p):
        return ""
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        val = str(((doc or {}).get("api") or {}).get("api_key") or "").strip()
        if not val or val in _KEY_PLACEHOLDERS or val.upper().startswith("YOUR_"):
            return ""
        return val
    except Exception:
        return ""


def resolve_key():
    key = (os.environ.get("DEEPSEEK_API_KEY") or "").strip()
    if key:
        return key
    key = _read_key_from_user_config()
    if key:
        return key
    path = _find_key_file()
    if path:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip()
    return ""


def resolve_model(model=None):
    return (model or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip()


def resolve_base_url():
    return (os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")


def canonical(obj):
    """稳定的**线上字节**：归档、发送、重放共用同一份序列化。

    审查第 8 条：httpx 的 `json=` 参数会自己再序列化一次（默认分隔符无空格），
    与归档用的 `json.dumps` 不同，同一份 body 归档 3735 字节、实际发出 3720 字节。
    两边 JSON 内容相同，但"按字节对账"就失效了。这里固定分隔符，发送端直接发这批字节。
    """
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")


def build_messages(system, snapshot):
    """组一份可直接归档、也可直接重放的消息列表。

    快照整体作为一个 user 消息（不裁字段、不改键名），这样审计时
    ``input.json`` 与 ``snapshots/<sid>.json`` 能一对一核对。
    """
    if not isinstance(system, str) or not system.strip():
        raise ClientError("EMPTY_SYSTEM_PROMPT")
    if not isinstance(snapshot, dict) or not snapshot:
        raise ClientError("EMPTY_SNAPSHOT")
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(snapshot, ensure_ascii=False,
                                               sort_keys=True, indent=1)},
    ]


def resolve_max_tokens(max_tokens=_UNSET):
    """默认不发送 max_tokens；显式参数或环境变量才设置，传 None 也省略。"""
    if max_tokens is None:
        return None
    if max_tokens is not _UNSET:
        return int(max_tokens)
    env = (os.environ.get("DEEPSEEK_MAX_TOKENS") or "").strip()
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    return DEFAULT_MAX_TOKENS


def build_body(system, snapshot, model=None, max_tokens=_UNSET,
               thinking=None, tools=None, tool_choice=None):
    """完整请求体（不含 key）。归档、离线自检、影子重放都用这一份。

    H4 扩展（默认全 None，保持与 H3v1 请求体逐字节兼容）：
    - thinking: "enabled" | "disabled" | {"type": ...} -> 顶层 DeepSeek 思考模式开关
    - tools / tool_choice: DeepSeek 原生并行工具调用声明
    """
    body = {
        "model": resolve_model(model),
        "messages": build_messages(system, snapshot),
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    mt = resolve_max_tokens(max_tokens)
    if mt is not None and mt > 0:
        body["max_tokens"] = mt
    if isinstance(thinking, dict) and thinking.get("type") in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking["type"]}
    elif thinking in ("enabled", "disabled"):
        body["thinking"] = {"type": thinking}
    if tools:
        body["tools"] = list(tools)
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
    return body


_FENCE = ("```json", "```JSON", "```")


def _strip_fence(text):
    s = text.strip()
    for mark in _FENCE:
        if s.startswith(mark):
            s = s[len(mark):]
            break
    if s.endswith("```"):
        s = s[:-3]
    return s.strip()


def _first_object(text, key_hint=None):
    """从杂文本里捞第一个可解析的顶层 JSON 对象；捞不到返回 None。

    `key_hint`（如 ("level",) 或 ("nodes",)）用来避免外层 JSON 畸形/截断时
    误把内层子对象（如 findings[0] 或 nodes[0]）当成完整回包返回。
    """
    stripped = text.lstrip()
    starts_like_json = stripped.startswith("{")
    hint = tuple(key_hint) if key_hint else None
    fallback = None
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        end_idx = None
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = i
                    try:
                        obj = json.loads(text[start:i + 1])
                    except ValueError:
                        break
                    if isinstance(obj, dict):
                        if hint is None or any(k in obj for k in hint):
                            return obj
                        if fallback is None:
                            fallback = obj
                    break
        if end_idx is None:
            # 整串就是截断的 JSON 对象（以 { 开头且未闭合）：不要钻进内部捞子对象
            if starts_like_json and start == len(text) - len(stripped):
                break
            start = text.find("{", start + 1)
        else:
            # 外层闭合对象解析失败（如 api8/req-vision-003 内部语法错）：跳过该块，
            # 不要钻进它内部把 findings[0]/nodes[0] 误当顶层回包。
            start = text.find("{", end_idx + 1)
    return None if hint is not None else fallback


def parse_reply(text):
    """模型回包 -> 动作 dict。只保证结构，不判断对错。"""
    if not isinstance(text, str) or not text.strip():
        raise ClientError("EMPTY_REPLY")
    body = _strip_fence(text)
    obj = None
    try:
        obj = json.loads(body)
    except ValueError:
        obj = _first_object(body)
    if obj is None:
        raise ClientError("REPLY_NOT_JSON")
    if not isinstance(obj, dict):
        raise ClientError("REPLY_NOT_OBJECT")
    out = dict(obj)
    # 这里只做"通用结构"检查，不强制 action：
    # 总控回 action、专员回 status，同一个解析器服务两种协议。
    # 动作是否合法由 h3_main.validate_reply 判，状态由 validate_role_reply 判。
    action = obj.get("action")
    if action is not None:
        if not isinstance(action, str):
            raise ClientError("ACTION_NOT_STR")
        if action.strip():
            out["action"] = action.strip().upper()
        else:
            out.pop("action", None)
    ev = out.get("evidence_ids")
    if ev is None:
        out["evidence_ids"] = []
    elif not isinstance(ev, list):
        raise ClientError("EVIDENCE_NOT_LIST")
    focus = out.get("focus")
    if focus is not None and not isinstance(focus, dict):
        raise ClientError("FOCUS_NOT_OBJECT")
    out.setdefault("reason", "")
    return out


def send_body(body, timeout_s=20.0, allow_api=None, request_id=None):
    """发送一份已经构造好的请求体。返回 (reply, meta)。

    与 `h4_vision_client.send_body` 同一个约定：**构造只发生一次**，
    调用方把同一个 `body` 同时交给归档与发送端，审计才能按字节对账。
    """
    if not allow_network(allow_api):
        raise ClientOffline("DSH_R5_ALLOW_API != 1（本轮零 API）")
    key = resolve_key()
    if not key:
        raise ClientError("NO_API_KEY(%s)" % KEY_FILE)
    import time
    import httpx                                     # 延迟导入：离线路径不加载
    t0 = time.time()
    resp = httpx.post(resolve_base_url() + "/chat/completions",
                      headers={"Authorization": "Bearer " + key,
                               "Content-Type": "application/json"},
                      content=canonical(body), timeout=float(timeout_s))
    meta = {"http_status": resp.status_code,
            "latency_s": round(time.time() - t0, 3),
            "model_requested": body.get("model")}
    if resp.status_code != 200:
        meta["raw_text"] = resp.text[:2000]
        raise ClientError("HTTP_%d:%s" % (resp.status_code, resp.text[:200]),
                          meta=meta)
    try:
        env = resp.json()
    except Exception as exc:
        meta["raw_text"] = resp.text[:4000]
        raise ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=meta)
    meta["model_actual"] = env.get("model")
    meta["usage"] = env.get("usage")
    meta["response_id"] = env.get("id")
    try:
        _msg = env["choices"][0]["message"]
        content = _msg.get("content") or ""
    except Exception as exc:
        meta["raw_text"] = json.dumps(env, ensure_ascii=False)[:4000]
        raise ClientError("BAD_ENVELOPE:%s" % type(exc).__name__, meta=meta)
    # 审查第 6 条要的是「供应商原始回包」：这里存完整信封，不是解析后的正文。
    # 思考内容（reasoning_content）也一并留档，否则无法复核模型是怎么得出判断的。
    meta["reasoning_content"] = _msg.get("reasoning_content") or ""
    meta["raw_text"] = json.dumps(env, ensure_ascii=False, sort_keys=True)
    try:
        reply = parse_reply(content)
    except ClientError as exc:
        raise ClientError(str(exc), meta=meta, visible_text=content) from exc
    if request_id is not None:
        rid = reply.get("request_id")
        if rid not in (None, "", str(request_id)):
            raise ClientError("MISMATCHED_RESULT(%s)" % rid,
                              meta=meta, visible_text=content)
        reply["request_id"] = request_id
    reply["_raw_text"] = content
    return reply, meta


def ask_main(system, snapshot, model=None, timeout_s=20.0, allow_api=None,
             request_id=None):
    """组包 + 发送 -> 动作 dict。保留此入口给 LlmMain 与离线自检。"""
    body = build_body(system, snapshot, model=model)
    reply, _meta = send_body(body, timeout_s=timeout_s, allow_api=allow_api,
                             request_id=request_id)
    return reply
