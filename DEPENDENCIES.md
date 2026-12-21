# H3v1 的外部依赖（实测闭包，不是估计）

`H3v1` **不能单独搬走**。把本目录的 `.py` 复制到空目录后逐个 `import`，
补齐缺哪个模块就停一次，最终闭包如下（2026-11-24 实测）。

## 需要的模块（11 个，共 244.5 KB）

| 模块 | 位置 | 大小 |
|---|---|---|
| `h1_v3.py` | `experiments/results/H1_V3/` | 101.3 KB |
| `e6d_fourcam_v2.py` | `experiments/results/E6_handcamera_v2/` | 36.2 KB |
| `e6d_v3_tools.py` | `experiments/results/E6_handcamera_v2/` | 28.1 KB |
| `_v2_poses.py` | `experiments/results/E6_handcamera_v2/` | 16.9 KB |
| `e1c_obs.py` | `experiments/runners/` | 17.0 KB |
| `llm.py` | `experiments/` | 10.7 KB |
| `viewkit.py` | `experiments/` | 9.9 KB |
| `e6c_mount.py` | `experiments/runners/` | 7.7 KB |
| `base.py` | `experiments/` | 7.0 KB |
| `expkit.py` | `experiments/` | 6.5 KB |
| `config.py` | `mujoco_align/` | 2.7 KB |
| `markers.json` | `experiments/` | 0.5 KB（运行时按 cwd 读）|

## 怎么找到它们的

`h3_core.py` 顶部写死了四条 `sys.path.insert`：

```
_ROOT = _HERE.parents[1]                 # 项目1/experiments
sys.path.insert(0, _ROOT/"results"/"H1_V3")
sys.path.insert(0, _ROOT/"results"/"E6_handcamera_v2")
sys.path.insert(0, _ROOT/"runners")
sys.path.insert(0, _ROOT/"results"/"H2v2")
```

`h3_core` / `h3_exec` / `h3_nav` / `h3_run` 都依赖 `h1_v3`；`h3_nav` 还要 `e6d_v3_tools`。
`h1_v3` 自己再往下一层拉 `base` / `e1c_obs` / `e6d_v3_tools`，所以这不是"补三个文件"的事。

## 后果

1. **评审包里跑不起来**：包里只有 `H3v1/` 与 `H3/`，缺上面 12 个文件，
   `import h3_run` 就会 `ModuleNotFoundError`。包里 README 说的自检跑不通。
2. 删/改/移动 `H1_V3`、`E6_handcamera_v2`、`runners`、`mujoco_align` 任何一个，
   `H3v1` 全部测试会一起挂。
3. 换机器只拷 `H3v1` 目录 = 拷一个跑不起来的目录。

## 两个修法（按代价排序）

- **打包时连依赖一起收**：把 12 个文件按原相对目录结构放包内，`_ROOT` 的相对位置保持不变，
  然后才谈"开箱即跑"。代价：包变大 245 KB，方向是复制而不是改代码。
- **收编进本目录**：把 11 个模块搬进 `H3v1/`（或 `H3v1/vendor/`）并改 `sys.path`，
  让本目录自洽。代价：`h1_v3.py` 101 KB 会出现两个版本，后续谁改了哪份要有人管。
