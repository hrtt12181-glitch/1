# Dynamic Targeted Personalized Influence Maximization (PyTorch Prototype)

这是一个 **Minimal Working Prototype**，用于验证“动态社交图上面向潜在兴趣用户群体的精准个性化影响力最大化”的端到端流程。

目标函数为：

```text
F(S) = sum_v P(v activated | S,c,t) * I_v(c,t)
```

其中模型先估计用户对目标内容 `c` 的潜在兴趣 `I_v(c,t)`，再估计面向目标兴趣用户的传播概率 `p_target(u,v,c,t)`，最后用贪心近似选择 `k` 个种子用户。

## 运行方式

```bash
python main.py
```

运行后会输出：

1. 每个用户的潜在兴趣分数 `I_v(c,t)`；
2. 当前时间片每条边的 `p_diff` 和 `p_target`；
3. 贪心选择的 top-k seed users 及近似目标函数值。


### 生成 toy 数据集文件

```bash
python generate_dataset.py --output data/toy_dataset.pt --seed 7
```

会生成可直接 `torch.load(...)` 的 `.pt` 文件。

## 项目结构

```text
project/
├── data/
│   └── toy_data.py
├── models/
│   ├── kg_encoder.py
│   ├── multi_interest.py
│   ├── lifecycle.py
│   ├── dynamic_graph_encoder.py
│   ├── interest_scorer.py
│   └── propagation.py
├── optimization/
│   └── seed_selection.py
├── utils/
│   └── metrics.py
├── main.py
└── README.md
```

## 模块说明

### 1. KG-enhanced Content Encoder

文件：`models/kg_encoder.py`

- 输入：
  - 用户历史内容文本 embedding：`[U, L, text_dim]`
  - 目标内容文本 embedding：`[text_dim]`
  - 历史内容实体：`[U, L, M]`
  - 目标内容实体：`[M]`
  - KG 三元组：`[T, 3]`
- 输出：
  - 目标内容表示 `q_c`：`[D]`
  - 历史内容表示：`[U, L, D]`
- 实现：实体 embedding + KG 邻居均值聚合 + MLP 融合随机文本 embedding。

### 2. Multi-Interest Extractor

文件：`models/multi_interest.py`

- 输入：用户历史内容表示序列 `V_u`，shape `[U, L, D]`
- 输出：`K` 个兴趣槽 `H_u`，shape `[U, K, D]`
- 实现：可学习 slot query 对历史序列做 attention pooling。

### 3. Interest Lifecycle Module

文件：`models/lifecycle.py`

- 输入：
  - 兴趣槽：`[U, K, D]`
  - 生命周期特征：`[U, 5]`，依次为 `recent_activity, frequency_trend, recency, interaction_interval, growth_slope`
- 输出：
  - `pi=[pi_rising, pi_stable, pi_declining]`，shape `[U, 3]`
  - 生命周期增强兴趣 `h_tilde`，shape `[U, K, D]`
- 公式：

```text
h_tilde = pi_r * M_r(h) + pi_s * M_s(h) + pi_d * M_d(h)
```

### 4. Potential Interest User Scorer

文件：`models/interest_scorer.py`

- 输入：`q_c, H_u, lifecycle score, KG similarity, activity, graph context g_u^t`
- 输出：
  - 潜在兴趣分数 `I_u(c,t)`：`[U]`，范围 `[0,1]`
  - 内容感知用户表示 `z_u^{c,t}`：`[U, D]`
- 实现：先计算目标内容和多个兴趣槽的最大 cosine 匹配度，再融合生命周期、KG 相似度、活跃度等特征。

### 5. Dynamic Social Graph Encoder

文件：`models/dynamic_graph_encoder.py`

- 输入：
  - 初始用户特征：`[U, D]`
  - 动态图边序列：`T` 个 `[2, E_t]`
  - 动态边权序列：`T` 个 `[E_t]`
- 输出：动态图用户表示 `g_u^t`，shape `[U, D]`
- 实现：每个时间片用 weighted GraphSAGE 聚合，再通过 GRU 融合时间序列。

### 6. Target-aware Propagation Probability

文件：`models/propagation.py`

- 输入：`g_u^t, g_v^t, z_u^{c,t}, z_v^{c,t}, w_uv^t, I_v(c,t)`
- 输出：
  - 通用扩散概率 `p_diff(u,v,c,t)`
  - 目标感知传播概率 `p_target(u,v,c,t) = p_diff(u,v,c,t) * I_v(c,t)`

### 7. Greedy Seed Selection

文件：`optimization/seed_selection.py`

- 输入：
  - 稠密传播概率矩阵：`[U, U]`
  - 潜在兴趣分数：`[U]`
  - 种子数量：`k`
- 输出：种子集合 `S` 和近似 `F(S)`
- 实现：使用 one-hop/two-hop 独立路径近似计算目标函数，并按边际收益贪心选点。

## Toy Dataset

文件：`data/toy_data.py`

当前实现只使用随机 embedding、小规模 KG 和 3 个动态社交图快照，目的是验证模型流程，不包含真实数据清洗、BERT 编码或大规模知识图谱处理。


## 使用你自己的数据集（步骤 B）

如果你已经有 `.pt` 数据集文件（可由 `torch.save(dict_obj, path)` 生成），可以直接：

```bash
python main.py --data_path data/real_dataset.pt --k 3 --num_interests 4
```

- `--data_path` 不传时，程序会回退到 toy 数据集。
- `--k` 控制种子数量。
- `--num_interests` 控制兴趣槽数量。

你提供的 `.pt` 文件应包含与 `data/toy_data.py` 相同的 key/shape 约定。
