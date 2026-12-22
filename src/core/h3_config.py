# -*- coding: utf-8 -*-
"""H3 运行配置：一次运行前冻结的全部参数（任务书 §6.4）。

设计约定
--------
* 所有可影响结果的量都在这里，运行前写成 `config.json` 落盘；运行记录引用该文件与哈希。
* 分组与任务书 §6.4 的四类配置项一一对应：
    场景与初值 / 运动与等待 / 有效观测与动作界限 / 比较与终止
* 阈值分两类：`sim_assumption=True` 的为仿真假设（未标定），验收表中如实标注。
"""
import hashlib
import json
import time
from dataclasses import dataclass, field, asdict


@dataclass
class Motion:
    """骨运动曲线（扰动注入端使用，独立于主控请求）。"""
    kind: str = "static"          # static | translate | rotate | step
    t_start_s: float = 2.0        # 相对 run 起点的墙钟时刻
    duration_s: float = 3.0       # 斜坡时长（step 忽略）
    amplitude_mm: float = 6.0     # 平移幅值（translate / step）
    axis: tuple = (0.0, 1.0, 0.0)  # 平移方向或旋转轴（世界系）
    angle_deg: float = 0.0        # 旋转幅值（rotate）
    center_mm: tuple = (0.0, 0.0, 0.0)  # 旋转中心相对骨体原点（世界系，mm）
    # H4.5 穿刺前患者腿部移位与大小腿屈膝角变化（均默认 0，不影响既有单骨场景）
    pre_puncture_shift_mm: tuple = (0.0, 0.0, 0.0)
    pre_puncture_rot_deg: float = 0.0
    pre_puncture_t0_s: float = 1.5
    pre_puncture_dur_s: float = 2.0
    knee_flex_delta_deg: float = 0.0
    knee_flex_t0_s: float = 1.8
    knee_flex_dur_s: float = 2.0
    inter_tunnel_flex_deg: float = 0.0


@dataclass
class Limits:
    """有效观测与动作界限（任务书 §6.4 第三行）。"""
    max_pose_age_s: float = 0.80      # 授权与短段允许使用的最老位姿
    # 同一帧组内各相机采集时刻最大差。两路相机是顺序渲染的，实测间隔
    # 0.078–0.141 s（均值 0.118），0.10 的门限比正常值还低，会把正常帧全判无效。
    # 取 0.20 留出余量；超过说明渲染被拖慢，那批的三角化确实不可信。
    # 三路是顺序渲染的，首末两路时差约两倍单路间隔（两路实测 0.078–0.156 s）
    max_frame_skew_s: float = 0.35
    # 独立核验：Q 点预测值与实测值之差的上限（设计书"靶区配准误差"）
    q_check_tol_mm: float = 2.0
    # 三点拟合的残差上限：拟合本身就不成立时不必再谈 Q
    fit_residual_tol_mm: float = 1.5
    # 隧道任务：深度与横向容差、进给分段、制动余量、撤回收敛
    depth_tol_mm: float = 0.5
    lateral_tol_mm: float = 1.0
    feed_seg_mm: float = 10.0
    feed_brake_margin_mm: float = 2.0
    withdraw_tol_mm: float = 2.0
    # 撤回也要分段：一次走到接近点会让段内轨迹远离直线（审查 P1-07），
    # 而且整段只有一个 SEGMENT_DONE，没有段级可观测性。
    withdraw_seg_mm: float = 10.0
    extra_bone_seg_max_mm: float = 25.0 # 骨外自由空间段长硬上限（策划者声明 extra_bone 节点不得超过此值）
    withdraw_speed_mm_s: float = 20.0   # 0 表示按执行器默认节奏走
    # ── 段长补偿（按实测达成率）──
    # 实测：命令 10 mm 的段，针尖只走到 8.47 mm（85%，规则与 LLM 后端一致）。
    # 于是"段数"由**兑现量**而不是命令量决定：226 mm 的撤回要走 27 段而不是 23 段。
    # 这里按最近几段的实测达成率把命令放大，使**实走**落在名义段长上。
    # 只对撤回默认开启：撤回段被中途停掉是良性的（继续退即可）；
    # 进给段被停会转复核（第四轮的规则），放大段长等于提高那种代价的发生概率。
    seg_comp_apply: tuple = ("withdraw",)
    seg_comp_max_factor: float = 1.35   # 命令最多放大到名义值的 1.35 倍
    seg_comp_min_rate: float = 0.50     # 达成率低于此值不补偿，按机器问题报警
    seg_comp_alpha: float = 0.40        # 实测达成率的 EWMA 权重
    seg_comp_warmup: int = 2            # 至少几段实测之后才开始补偿
    max_jump_mm: float = 15.0         # 相邻有效位姿的突移上限
    follow_tol_mm: float = 1.0        # 骨外跟随位置误差带
    follow_tol_deg: float = 1.0       # 骨外跟随轴角误差带
    hold_s: float = 0.5               # 进入误差带后需维持的时长
    contact_mm: float = 2.0           # 估计尖端到骨面的距离阈值（疑似接触）
    # ★ 这里原先还有一行重复的 `feed_seg_mm: float = 1.0`：同名字段定义两次，
    #   后一个默认值静默覆盖前一个（架构审查 §4）。旧版靠 r5 预设再设成 10 才没出事；
    #   现在只保留上面 45 行那一处定义，各预设的有效值由 selftest 明确断言。
    seg_waypoints: int = 5            # 每短段路点数
    # 每路点子步。原来 10 ⇒ 5×10×0.002s = 0.1 s/段，实测伺服跟不上：
    # q_cmd 与 q_meas 差到 0.0053 rad，三段只走了 0.7 mm（目标在 3.3 mm 外）。
    # 提到 40 ⇒ 0.4 s/段，给伺服足够时间跑完一段路径。
    # 代价：打断粒度从 0.1 s 变粗到 0.4 s。
    seg_substeps: int = 40
    clearance_mm: float = 2.0         # 提交短段前的路径最小间隙阈值
    brake_time_s: float = 0.15        # 撤销后允许的减速时间（用于停止判据）
    stop_vel_mm_s: float = 1.0        # 停止判据：尖端速度阈值
    eval_window_s: float = 2.0        # 停止后继续观测的窗口
    sim_assumption: bool = True       # 以上是否全部为仿真假设


@dataclass
class Gate:
    """采集与调度。"""
    # 三台固定视角。历史上有过两台与三台的方案：两路在近骨处必被机械臂挡住
    # 其中一路（tunnel ENTRY 实测 ESTIMATE_FAILED 217 次），三路留出冗余。
    cams: tuple = ("fixed_a", "fixed_b", "fixed_c")
    width: int = 1280
    height: int = 960
    capture_hz: float = 4.0
    control_hz: float = 20.0
    queue_max: int = 2
    drop_old_frames: bool = True


@dataclass
class Main:
    """主控（替身或真模型）。"""
    mode: str = "standin"        # standin | llm
    delay_s: float = 3.0         # 替身等待时长（模拟模型思考）
    policy: str = "scripted"     # scripted


@dataclass
class RunConfig:
    run_id: str = ""
    seed: int = 0
    pose: str = "poseA_Q0"
    goal: str = "p02"            # p01 | p02 | p03
    target_update: str = "follow"  # freeze | follow | detect_stop
    motion: Motion = field(default_factory=Motion)
    limits: Limits = field(default_factory=Limits)
    gate: Gate = field(default_factory=Gate)
    main: Main = field(default_factory=Main)
    task: str = "align_recheck"          # R3 任务：align_hold | align_recheck
    scenario: str = "normal"             # R3 场景：normal | recoverable | persistent | reg_change
    allow_api: bool = False              # 是否真正发起模型调用（默认关）
    model: str = None
    main_timeout_s: float = 8.0          # 主控请求期限
    r3_timeout_s: float = 25.0           # R3 单次任务时限
    supervisor_mode: str = "script"      # R4 视觉监督：off | script | vision
    vision_period_s: float = 5.0         # R4 巡检周期
    stop_at: float = None                # R4 注入式停机时刻（段内拍停验收）
    r5_mode: str = "active"              # R5：active（规则/真实后端主导）| shadow（规则主导，LLM 影子提案）
    reobserve_budget: int = 6            # 同一缺口最多请求几次复观；超了写 timeout 而不是无限重试
    warn_ttl_s: float = 180.0            # 告警工单：多久没再复发就自动销账（理由记 NO_RECURRENCE）
    max_pauses: int = 3                  # 总控一次运行最多喊几次停；超了只能转人工
    pause_max_s: float = 60.0            # 一次暂停最长多久；超时自动转人工
    max_consults_per_pause: int = 3      # 同一次暂停里最多追加几次会诊（每次会延长暂停）
    deadman_s: float = 4.0               # 观测持续失效多久后本地兜底停机
    smoke_ticks: int = 0                 # >0 时只跑这么多控制 tick 就收尾（冒烟用）
    planner_mode: str = "rules"          # rules | llm：阶段图由谁产出
    calib_bump_at: float = None          # 调试：墙钟到点提升标定版本
    model_timeout_s: float = 20.0        # 真实模型一轮的截止时间（带推理的模型 3 s 必超时）
    model_max_retries: int = 2           # 主控遇到可恢复错误时的有限重试次数（复用同 request_id）
    vision_timeout_s: float = 45.0       # 视觉多图 base64 发送超时（30 s 在真实链路易 WriteTimeout）
    # 高层阶段授权与底层短段伺服解耦：
    # 一次阶段决策拿到有效授权后，本地闭环在原授权余命充足且无新告警的前提下，
    # 连续推进多个短段（单段仍受 seg_mm 与全套本地安全闸门约束），避免每 10 mm 就停下问一次模型。
    auto_continue_phases: tuple = ("ENTRY", "WITHDRAW")
    auto_continue_max_segs: int = 8      # 单次高层决策最多连续本地推几段，之后交回模型复盘
    grant_ttl_s: float = 3.0
    preposition_mm: float = None     # 预置位离骨面的距离（None=入刺点 150 mm）
    init_q_deg: float = None         # 六个关节的初始角度（度）；None=模型默认
    sync_roles: bool = False         # True=所有专员回完话之前不许推进/决策
    sync_roles_max_s: float = 30.0   # 同步关卡的最长等待，超时放行并留痕
    run_budget_s: float = 60.0       # 从 RUN_START 起的运行预算（秒），不含建模与规划开销
    round_timeout_s: float = 25.0    # 一轮里等所有专员回话的上限
    preposition_exec: bool = False   # True=从初始姿态真的走预置位，不瞬移
    travel_speed_deg_s: float = 40.0 # 行走时的关节角速度上限（度/秒）
    approach_standoff_mm: float = 50.0  # 行走停在距目标多远处，交由决策继续
    align_move_mm: float = 20.0         # 一次决策走多远（不是段内细分）
    near_zone_mm: float = 50.0          # 剩余距离小于它算「靠近」
    far_speed_mm_s: float = 100.0       # 远处直线速度上限
    near_speed_mm_s: float = 8.0        # 靠近时直线速度上限（降速）
    one_move_per_grant: bool = True     # 一次授权只允许走一段
    realtime_pace: bool = True       # 段执行按墙钟节流，让 mm/s 在墙钟上也成立
    pace_factor: float = 1.0         # 节流倍率；>1 表示比仿真时间更慢
    procedure: str = ""             # 术式 id（acl:<mode> / survey）；空则按任务名推
    case_path: str = ""             # 病例文件；空则用 markers_acl90s.json
    vision_on_demand: bool = True    # 视觉不再按周期自跑，由总控点名
    segment_yield_steps: int = 64    # 段内每 N 个物理步交还一次控制权（回收已返回结果）
    segment_max_s: float = 6.0       # 单个短段的墙钟上限（超过即中止，留痕）
    planner_wait_s: float = 25.0     # 等配准就绪再规划的最长等待，超时用空配准上下文规划
    stop_frames_at: float = None     # A05：到点后停止交帧
    bump_reg_at: float = None        # A07：到点后提升配准版本
    inject_old_frame_at: float = None  # A06：到点后注入一帧乱序旧帧
    # ── H4 创新框架配置（零训练，支持论文各消融档位一键切换）──
    thinking_policy: str = "adaptive"  # adaptive(双速) | always_on | always_off | omit
    cockpit_mode: str = "off"          # off | hybrid_vision(单张1280x960时空流式驾驶舱)
    cockpit_ar_overlay: bool = True    # 驾驶舱 3 路相机是否叠加 AR+SoM+8帧轨迹残影（可一键消融）
    use_parallel_tools: bool = False   # 总控是否启用 DeepSeek 并行只读诊断工具回环
    enable_shield: bool = True         # 启用 RoboGuard 根信任安全护栏 + CBF + 幻觉复算闸门
    enable_recovery: bool = True       # 启用 SRT-H 有界闭环纠偏恢复引擎
    # ── H4.5 / H4.6 双隧道解剖重建 + 避障候选审批 + 异常停线联控 + 零真值严格模式 ──
    use_api6_cams: bool = False               # True 时使用三目优化布局（_acl90s_cam3search / api6）
    dual_bone_scene: bool = False             # True 时构建股骨+可动胫骨双刚体膝关节与 8 球双光学追踪
    obstacle_safe_clearance_mm: float = 10.0  # 骨外对齐/跨隧道避障规划安全间隙目标（mm）
    obstacle_hard_clearance_mm: float = 4.0   # 底层硬安全间隙红线（低于此值护栏禁止授权）
    strict_no_truth_fallback: bool = True     # True 时主闭环严禁退回场景真值 R0/x0
    travel_andon_halt: bool = True            # True 时预定位行走期检测动腿/屈膝即刻刹停并交由 LLM 重规划
    require_plan_authorization: bool = True   # True 时先生成多套候选避障轨迹，经总控 LLM 显式审批后再执行
    andon_triggers_vision: bool = True        # True 时高频监测拉安灯同步触发低频视觉 LLM 驾驶舱即刻巡检
    parallel_tools_policy: str = "off"        # off | adaptive(异常/门控自动开工具) | always
    keepout_obstacles_ct: list = field(default_factory=list)  # 骨外术中器械/牵开器禁飞球体（CT 系，按估计骨位姿投影）
    # ── H4.7 / H4.8 精简治理 + Skydive 风格连续流式输入与抢占式 SSE ──
    enable_spc_fmea: bool = True              # True 时运行 SPC 领先指标控制图与动态 FMEA(RPN=S×O×D)
    enable_dynamic_delegation: bool = True    # True 时启用 LLM 主导的 L1-L4 权变授权与步长缩放（step_scale）
    enable_devils_advocate: bool = False      # True 时在视觉冲突/漂移/临界灰区发起有界魔鬼代言人质询
    enable_stream_input: bool = True          # True 时启用连续流式感知缓冲、关键帧门控与时序轨迹残影
    enable_stream_sse: bool = False           # True 时在线 API 启用可中途抢占的 SSE 流式接收（默认 False 保持旧单测兼容）
    stream_session_prefix_cache: bool = False # True 时启用常驻前缀缓存流会话（仅增量发送 StreamDeltaPacket）
    stream_keyframe_l1_thresh: float = 1.8    # 视觉关键帧 L1 像素差分门限
    scenario_version: str = "h4.8-2026-12-22"
    notes: str = ""

    # ---------- 落盘 ---------- #
    def to_dict(self):
        d = asdict(self)
        d["frozen_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return d

    def write(self, path):
        text = json.dumps(self.to_dict(), ensure_ascii=False, indent=1, sort_keys=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def preset(goal, target_update="follow", seed=0, motion=None, run_id=None):
    """按任务书的 P0 顺序生成预设。"""
    rid = run_id or time.strftime("%Y%m%d_%H%M%S")
    cfg = RunConfig(run_id=rid, seed=seed, goal=goal, target_update=target_update)
    if goal == "p01":
        # 静态启动 + 采集到控制时序：不动骨
        cfg.motion = Motion(kind="static")
        cfg.main = Main(mode="standin", delay_s=0.0)
        cfg.gate = Gate(capture_hz=4.0)
    elif goal == "p02":
        # 骨外配对：等待模型返回期间骨在动
        # t_start_s < 0：由 MainStandin 在"长请求发出后"上发条（A03 要求请求与扰动重叠）
        cfg.motion = motion or Motion(kind="translate", t_start_s=-1.0,
                                      duration_s=4.0, amplitude_mm=6.0,
                                      axis=(0.0, 1.0, 0.0))
        cfg.main = Main(mode="standin", delay_s=6.0)
        cfg.grant_ttl_s = 9.0
        cfg.gate = Gate(capture_hz=4.0)
    elif goal == "r3":
        cfg.motion = Motion(kind="static")
        cfg.main = Main(mode="rules", delay_s=0.0)
        cfg.gate = Gate(capture_hz=4.0)
        cfg.limits.follow_tol_mm = 1.0
        cfg.limits.follow_tol_deg = 1.0
        cfg.limits.hold_s = 0.5
        # 实测采集端位姿年龄本身就是 0.77–0.80 s（三路顺序渲染 + 检测的处理延迟，
        # 与采集周期无关——capture_hz 从 4 提到 8 对此毫无改善）。
        # 1.2 s 只留 0.4 s 余量，与 0.4 s 的段长正好打平，每段都在段末被中止。
        cfg.limits.max_pose_age_s = 1.2
        cfg.grant_ttl_s = 9.0
        cfg.r3_timeout_s = 25.0
    elif goal == "r4":
        cfg.motion = Motion(kind="static")
        cfg.main = Main(mode="rules", delay_s=0.0)
        cfg.gate = Gate(capture_hz=4.0)
        cfg.limits.follow_tol_mm = 1.0
        cfg.limits.follow_tol_deg = 1.0
        cfg.limits.hold_s = 0.5
        cfg.limits.max_pose_age_s = 1.2
        cfg.grant_ttl_s = 9.0
        cfg.r3_timeout_s = 30.0
        cfg.supervisor_mode = "script"
        cfg.vision_period_s = 5.0
    elif goal == "r5":
        cfg.motion = Motion(kind="static")
        cfg.main = Main(mode="rules", delay_s=0.0)
        cfg.gate = Gate(capture_hz=4.0)
        cfg.limits.follow_tol_mm = 1.5      # 2026-11-23 按要求由 1.0 放宽到 1.5 mm
        cfg.limits.follow_tol_deg = 1.0
        cfg.limits.hold_s = 0.5
        # 实测采集端位姿年龄本身就是 0.77–0.80 s（三路顺序渲染 + 检测的处理延迟，
        # 与采集周期无关）；1.2 s 只留 0.4 s 余量，与 0.4 s 段长正好打平，
        # 每段都在段末被中止。1.6 s 给段留出完整余量——这是安全约束的松动。
        cfg.limits.max_pose_age_s = 1.6
        # 2026-11-23：一轮（专员回包 + 总控决策）实测 20–30 s，9 s 的授权必然在
        # 决策落地前就过期，回包全被 STALE_EPOCH 拒掉。放宽到 30 s。
        cfg.grant_ttl_s = 30.0
        cfg.r3_timeout_s = 30.0
        cfg.supervisor_mode = "script"
        cfg.vision_period_s = 5.0
        cfg.r5_mode = "active"
        cfg.reobserve_budget = 6
        cfg.limits.feed_seg_mm = 10.0
        cfg.limits.feed_brake_margin_mm = 2.0
        cfg.model_timeout_s = 20.0
    elif goal == "p03":
        # 进给中触发撤销
        # 复用 A03 的曲线：同方向、同幅值、同时长，只改启动时点（接触且在正向进给时）
        cfg.motion = motion or Motion(kind="translate", t_start_s=-1.0,
                                      duration_s=4.0, amplitude_mm=6.0,
                                      axis=(0.0, 1.0, 0.0))
        cfg.main = Main(mode="standin", delay_s=0.5)
        cfg.gate = Gate(capture_hz=4.0)          # 2 相机：近骨处 3 相机也挡不住遮挡
        cfg.limits.contact_mm = 3.0
        cfg.limits.feed_seg_mm = 10.0     # 伺服只能追上约一半，段长取 10 mm
        cfg.grant_ttl_s = 20.0           # 进给需要跨多帧，授权期限放宽
    return cfg
