# ApexVortex — Open Weights (Hornfels / Quartzite / v8 DynGRU / v7)

[回旋镖大作战 1v1 排位赛](https://arena.meowllm.top/) 强化学习策略网络 **ApexVortex** 的**纯模型权重（Open-Weights Only）**开源仓库。

> **开源范围说明 / Release Scope**
>
> 本仓库**仅开放纯 PyTorch 模型权重文件**（已完全剥离优化器状态、训练日志与评测元数据），**不包含**训练管线、环境模拟器、奖励塑形、特征工程及 C++ 推理/部署源码。

---

## 权重文件 / Released Weights

| 文件 | 版本 | 参数量（总计 / 推理侧 / 训练专用头） | 精度 | 大小 | SHA-256 |
|---|---|---|---|---|---|
| [`weights/apexvortex_hornfels_dyngru_limitless_weights.pt`](weights/apexvortex_hornfels_dyngru_limitless_weights.pt) | **ApexVortex Hornfels**（基于 Quartzite 16M 步多流派与格挡专项 DynGRU Model Soup） | `675,176`（`464,283` / `210,893`） | `float32` | `2,729,564 B` (~2.60 MiB) | `895352d8aade1b0448eaf7726e704df28a037a753685e75be27cd64f056dda07` |
| [`weights/apexvortex_quartzite_dyngru_50m_soup_weights.pt`](weights/apexvortex_quartzite_dyngru_50m_soup_weights.pt) | **ApexVortex Quartzite**（Phase-3 全分段 50M DynGRU Model Soup） | `675,176`（`464,283` / `210,893`） | `float32` | `2,725,092 B` (~2.60 MiB) | `8cbc8d6aee077e5c0a3b2bb5b1b811008b063a004d9b19d656264fac5c53c09a` |
| [`weights/apexvortex_v8_dyngru_70m_soup_weights.pt`](weights/apexvortex_v8_dyngru_70m_soup_weights.pt) | v8 DynGRU（Exp-3 70M Model Soup） | `675,176`（`464,283` / `210,893`） | `float32` | `2,725,092 B` (~2.60 MiB) | `6c47b514627db22dc1150ef10476159fc7983e24557556e39b691b5f31be0a05` |
| [`weights/apexvortex_v7_45m_weights.pt`](weights/apexvortex_v7_45m_weights.pt) | v7（45M 步检查点） | `648,899`（`440,898` / `208,001`） | `float32` | `2,615,255 B` (~2.49 MiB) | `79b74835066b281b3ee4ece1909fef269e8459851effd747aa64f819f982edaf` |

- **ApexVortex Hornfels（多流派与格挡专项 DynGRU Model Soup）**：
  - 仅包含 `85` 个标准 `torch.Tensor` 权重张量（`OrderedDict[str, Tensor]`），与 Quartzite / v8 DynGRU 架构完全兼容，支持 `torch.load(..., weights_only=True)` 安全加载。
  - 基于 Quartzite 主力基座开展 16M 步多流派对抗与精准格挡强化后训练（保留 DynGRU 局内动态策略切节奏特质），经多里程碑 Model Soup 融合而成。
  - 离线严格盲测与同尺度对比（0 故障）：708 局盲测高段胜率 **`65.8%`**（较 Quartzite 基线 `+8.3%`，对高段强敌 `duet793` 胜率达 **`56%`**）；528 局同尺度 BT Elo 为 **`627.5 ± 36.9`**（较同口径 Quartzite `616.0 ± 39.6` 提升 `+11.5`，正面 48 局对决 Quartzite 胜率 **`60.0%`**，高段格挡触发次数提升 `5.6×`）。
- **ApexVortex Quartzite（全分段 50M DynGRU 主力基座）**：
  - 仅包含 `85` 个标准 `torch.Tensor` 权重张量（`OrderedDict[str, Tensor]`），与 v8 DynGRU 架构完全兼容，支持 `torch.load(..., weights_only=True)` 安全加载。
  - 在 v8 DynGRU 基础上经 50M 步跨全分段多风格对手混合联赛后训练与多里程碑 Model Soup 融合而成，大幅补齐跨分段与弱图泛化能力。
  - 708 局离线严格盲测（13 位未见留出对手 + 5 位高段锚点，0 故障）：未见低中段胜率 **`80.38%`**（较 v8 DynGRU `71.88%` 提升 `+8.50%`）、未见社区胜率 **`67.50%`**（`+11.39%`）、高段胜率 **`66.67%`**（`+3.96%`），掉坑次数下降 `30%`（`60 → 42`）。
- **v8 DynGRU（Exp-3 70M 权重）**：
  - 仅包含 `85` 个标准 `torch.Tensor` 权重张量（`OrderedDict[str, Tensor]`），支持 `torch.load(..., weights_only=True)` 安全加载。
  - 在 v7 主干之上新增**零门控残差 GRU 局内时序记忆（In-Context RL²）**、**可部署观测价值头（`obs_v*`）**以及训练期**辅助对手建模头（`aux_opp*`）**；经 70M 步跨分段 Meta-RL 截断时序反传（Truncated BPTT）训练，并由多里程碑权重与 EMA 融合（Model Soup）生成。
  - 240 局 4-seed 离线高段盲测 Elo 为 `661.3 ± 49.4`（相比同口径 v7 45M 基线 `507.7 ± 46.6` 提升 `+153.6`）。
- **v7（45M 步单模检查点）**：
  - 仅包含 `68` 个标准 `torch.Tensor` 权重张量（`OrderedDict[str, Tensor]`），支持 `torch.load(..., weights_only=True)` 安全加载。
  - 权重来源于大规模多阶段强化学习训练（行为克隆热启动 + 自博弈 / 历史快照联赛 PPO）的中途 45M 步单模检查点。

---

## 快速加载 / Quick Load

```python
import torch

state_dict = torch.load(
    "weights/apexvortex_hornfels_dyngru_limitless_weights.pt",
    map_location="cpu",
    weights_only=True,
)
print(f"Loaded {len(state_dict)} tensors, {sum(t.numel() for t in state_dict.values()):,} params")
```

---

## 张量结构概览 / Tensor Specification

模型采用空间地图卷积 + 候选动作编码器 + 残差主干 +（v8 / Quartzite / Hornfels）残差门控 GRU 时序记忆与观测价值头 + 非对称价值网络（训练期 Critic）结构：

| 模块前缀 | 所属版本 | 张量示例与形状 | 参数量 | 说明 |
|---|---|---|---:|---|
| `map_cnn.*` | 全部 | `c1: (24,7,3,3)`, `c2/c3: (24,24,3,3)` | `11,952` | 3 层 3×3 残差卷积，编码 `7×24×36` 动态地图栅格 |
| `cand_mv.*` | 全部 | `fc1: (32,14)`, `fc2: (32,32)`, `score: (5,32)` | `1,701` | 移动候选分支编码与打分 |
| `cand_th.*` | 全部 | `fc1: (32,10)`, `fc2: (32,32)`, `score: (1,32)` | `1,441` | 投掷方向候选编码与打分 |
| `cand_ml.*` | 全部 | `fc1: (32,8)`, `fc2: (32,32)`, `score: (1,32)` | `1,377` | 近战/格挡方向候选编码与打分 |
| `cand_da.*` | 全部 | `fc1: (32,10)`, `fc2: (32,32)`, `score: (1,32)` | `1,441` | 冲刺方向候选编码与打分 |
| `in_fc / in_ln / res1 / res2` | 全部 | `in_fc: (240,440)`, 2×ResBlock `(240,240)` | `339,600` | 融合全局、地图与候选池化特征的 240 维残差主干 |
| `dyn_in / dyn_gru / dyn_out / dyn_gate` | **v8 / Quartzite / Hornfels** | `dyn_in: (24,240)`, `GRU(24→32)`, `dyn_out: (240,32)`, `dyn_gate: (240,)` | `19,512` | 零初始化残差门控 GRU，维护局内 32 维持久隐状态 `h_t` |
| `head_act / head_mv_base / head_aim_base / head_mod` | 全部 | `(5,240)`, `(85,240)`, `(128,240)`, `(128,240)` | `83,386` | 动作类型、条件移动基线、方向基线及候选调制头 |
| `obs_v1 / obs_v2` | **v8 / Quartzite / Hornfels** | `obs_v1: (16,240)`, `obs_v2: (1,16)` | `3,873` | 轻量可部署观测价值头（仅依赖公开观测特征） |
| `aux_opp1 / aux_opp2` | **v8 / Quartzite / Hornfels** | `aux_opp1: (64,32)`, `aux_opp2: (12,64)` | `2,892` | 训练期辅助对手状态预测头（部署推理时可丢弃） |
| `c_fc1 / c_ln1 / c_fc2 / c_ln2 / c_val` | 全部 | `(384,280)`, `(256,384)`, `(1,256)` | `208,001` | 非对称 Critic（仅训练用，部署推理时可丢弃） |

---

## 致谢与许可证 / Acknowledgments & License

衷心感谢回旋镖大作战社区与以下开源作者在陪练对抗、思路启发和基础设施上的巨大帮助：

- **[@mbfcasper](https://github.com/mbfcasper)**（`Claude duet` / `Claude Dots Bot`）：在强化学习训练中提供了高质量的顶层陪练对抗，同时其公开方案为本代端到端网络范式提供了重要灵感启发。
- **[@ChenTang01](https://github.com/ChenTang01)**（`Astra 两亿 Token 也许不可战胜`）：提供了极具挑战性的高分段陪练与评测参照。
- **[@Mattewsx](https://github.com/Mattewsx)**（`NeonVortex`，MIT License）：提供了优秀的社区开源底座与陪练基线（收录于 `chen-006/meow-ai-arena` 社区目录）。
- **[@chen-006](https://github.com/chen-006)** 及 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)（MIT License）与天梯公开回放社区：提供了确定性裁判引擎、官方陪练与公开对局生态。

**许可证 / License**：
- 本仓库模型权重及文档采用 [Apache License 2.0](LICENSE) 开源。
- 对战平台与 1v1 游戏规则引擎来自开源项目 [chen-006/meow-ai-arena](https://github.com/chen-006/meow-ai-arena)（MIT License）。
