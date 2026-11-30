# ApexVortex — v7 (45M) Open Weights

[回旋镖大作战 1v1 排位赛](https://arena.meowllm.top/) 强化学习策略网络 **ApexVortex v7** 的**纯模型权重（Open-Weights Only）**开源仓库。

> **开源范围说明 / Release Scope**
>
> 本仓库**仅开放纯 PyTorch 模型权重文件**（已完全剥离优化器状态、训练日志与评测元数据），**不包含**训练管线、环境模拟器、奖励塑形、特征工程及 C++ 推理/部署源码。

---

## 权重文件 / Released Weights

| 文件 | 版本 | 参数量（Actor / Critic） | 精度 | 大小 | SHA-256 |
|---|---|---|---|---|---|
| [`weights/apexvortex_v7_45m_weights.pt`](weights/apexvortex_v7_45m_weights.pt) | v7（45M 步检查点） | `648,899`（`440,898` / `208,001`） | `float32` | `2,615,255 B` (~2.49 MiB) | `79b74835066b281b3ee4ece1909fef269e8459851effd747aa64f819f982edaf` |

- 仅包含 `68` 个标准 `torch.Tensor` 权重张量（`OrderedDict[str, Tensor]`），支持 `torch.load(..., weights_only=True)` 安全加载。
- 权重来源于大规模多阶段强化学习训练（行为克隆热启动 + 自博弈 / 历史快照联赛 PPO）的中途 45M 步单模检查点。

---

## 快速加载 / Quick Load

```python
import torch

state_dict = torch.load(
    "weights/apexvortex_v7_45m_weights.pt",
    map_location="cpu",
    weights_only=True,
)
print(f"Loaded {len(state_dict)} tensors, {sum(t.numel() for t in state_dict.values()):,} params")
```

---

## 张量结构概览 / Tensor Specification

模型采用空间地图卷积 + 候选动作编码器 + 残差主干 + 非对称价值网络（训练期 Critic）结构：

| 模块前缀 | 张量示例与形状 | 参数量 | 说明 |
|---|---|---:|---|
| `map_cnn.*` | `c1: (24,7,3,3)`, `c2/c3: (24,24,3,3)` | `11,952` | 3 层 3×3 残差卷积，编码 `7×24×36` 动态地图栅格 |
| `cand_mv.*` | `fc1: (32,14)`, `fc2: (32,32)`, `score: (5,32)` | `1,701` | 移动候选分支编码与打分 |
| `cand_th.*` | `fc1: (32,10)`, `fc2: (32,32)`, `score: (1,32)` | `1,441` | 投掷方向候选编码与打分 |
| `cand_ml.*` | `fc1: (32,8)`, `fc2: (32,32)`, `score: (1,32)` | `1,377` | 近战/格挡方向候选编码与打分 |
| `cand_da.*` | `fc1: (32,10)`, `fc2: (32,32)`, `score: (1,32)` | `1,441` | 冲刺方向候选编码与打分 |
| `in_fc / in_ln / res1 / res2` | `in_fc: (240,440)`, 2×ResBlock `(240,240)` | `339,600` | 融合全局、地图与候选池化特征的 240 维残差主干 |
| `head_act / head_mv_base / head_aim_base / head_mod` | `(5,240)`, `(85,240)`, `(128,240)`, `(128,240)` | `83,386` | 动作类型、条件移动基线、方向基线及候选调制头 |
| `c_fc1 / c_ln1 / c_fc2 / c_ln2 / c_val` | `(384,280)`, `(256,384)`, `(1,256)` | `208,001` | 非对称 Critic（仅训练用，部署推理时可丢弃） |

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
