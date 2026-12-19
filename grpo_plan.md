# 小模型 GRPO 动态归一化：理论设计与分阶段实验计划

> **文档定位**：本文件只回答一个问题——在 `proof/11`–`proof/28`、`FA_REPORT.md`、`goal/report.md` 已冻结的解析结论之上，如何为**小模型（0.6B–2B、小 $G$、低秩 LoRA、AdamW）**设计一套"既不锁死、也不饿死"的动态归一化方法，并用可判定的实验把它验证到能被审稿人接受的程度。
> **事实基线**：所有引用均来自本仓库可读文件与可运行脚本；**不引用、不依赖** `tutorial_full.tex` 中的 Lean 4 形式化章节与"纯 $\{0,1\}$ 在 $G\in\{2,3\}$ 全局免疫"这一未核验断言（见 §1.2 第 8 行）。
> **写作约定**：$K$ 为 prompt 数、$G$ 为群组大小、$A$ 为动作数、$\kappa_G=1-1/G$、$\mu\in\Delta_K^\circ$、$P$ 为对称半正定预条件子。所有"待证"标记的命题都给出了可检验的形式化目标与该被哪个脚本证伪。

---

## 1. 背景与现状诊断

### 1.1 已有理论的核心结论与可用抓手

**（a）漂移恒等式（`proof/11` 引理 11.1，`proof/21` 定理 21.1）**。只要权重 $w_q$ 与**当前群组无关**（是 $\theta$ 的确定性函数，或只依赖历史/独立 pilot），就有

$$
\mathbb E[g_q\mid\theta]=\kappa_G\,w_q\,\nabla_\theta J_q(\theta),\qquad \mathbb E[g\mid\theta]=\kappa_G\sum_{q=1}^{K}\mu_q w_q\nabla_\theta J_q .
$$

这条恒等式是全部设计的"合法性来源"：**任何群组相关的分母（样本 std）都会立刻让它失效**，而任何群组独立的权重都保证"每个 prompt 的更新方向不被扭曲，只被正标量缩放"。本计划的两个方向本质上都在争夺这个性质。

**（b）Sign Law（`proof/11` 定理 11.3、`proof/21` 定理 21.1、`proof/14` 定理 14.1）**。取 $w_q=1/\sigma_q$（population std），$u_q:=\nabla J_q/\sigma_q$，$M^P_{qr}:=\langle u_q,u_r\rangle_P$，则沿预条件流 $\dot\theta=P\,\mathbb E[g]$ 有

$$
\dot J=Q^P=\kappa_G\,\mu^\top D_\sigma M^P\mu .
$$

$M^P$ 半正定但 $D_\sigma M^P$ 非对称，故 $Q^P$ 是**不定二次型**：等尺度时 $Q^P\ge0$；$K=2$ 有精确阈值 $M^P_{12}<-T^P$；$K\ge3$ 存在开集反学习；等角池有闭式判据 $\operatorname{sgn}Q^P=\operatorname{sgn}\sum_q\mu_q\sigma_q(\mu_q-1/K)$。`proof/14` 进一步用惯性恒等式 $S^P\succeq0\iff M^P-D_tM^PD_t\succeq0$（$t_q=\tanh(\xi_q-\bar\xi)$，$\|D_t\|_\infty=\tau(\kappa)=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$）把"尺度异质"压成**一个标量** $\tau(\kappa)$，并给出可读的 Gershgorin 判据 $\|\hat M^P-I\|_2\le 2\sqrt\kappa/(\kappa+1)$。

**（c）全局尺度永远安全（`report.md` §4.1 定理 4.1、`proof/07`、`literature/DR_GRPO_RELATION_SURVEY_2026-12-19.md` §1.3）**。若 $w_q\equiv w_{\rm glob}=1/\sigma_{\rm glob}$，则 $\mathbb E[g]=\kappa_Gw_{\rm glob}\nabla J$，于是

$$
Q^P(w_{\rm glob})=w_{\rm glob}\,\|\nabla J\|_P^2\ \ge\ 0 .
$$

这给出一个**无条件安全的锚点**：任何全局（与 $q$ 无关的）正缩放都不改变符号。它同时解释了 Dr. GRPO 移除 std 为何在 population 层面有效——把 per-prompt 缩放退化成了全局缩放。

**（d）低秩瓶颈把"薄集"变成"开集"（`FA_REPORT.md` §1.2、`proof/24` 定理 24.1）**。在过参数化（$K\le r_{\rm eff}$）下，精确停滞集余维为 $d-K+1\ge1$，是实薄集，而 $Q^P<0$ 仍是开集；**一旦特征被限制在秩 $r_{\rm eff}<K$ 的瓶颈子空间（低秩 LoRA 正是如此），停滞条件 $0\in\operatorname{int}_{\mathcal V}\operatorname{conv}\{u_q\}$ 恢复为开集**（`r31` 实测 $200/200$ 扰动通过）。这是本计划把"小模型"单列为一节的直接理由：小模型不是"同一个理论的近似"，而是**落在更坏的参数区域**。

**（e）样本 std 的 $O(1/G)$ 偏置与符号迁移边界（`proof/15`）**。定理 15.5 给出三项展开

$$
\mathbb E[g]=\frac{\Pi r}{\sigma}-\frac{\Pi(x^3)}{2G\sigma^3}+\frac{3\,\Pi r\ \operatorname{Var}_\pi(x^2)}{8G\sigma^5}+O(G^{-2}),
$$

其中第二项是**转动**（方向偏置），第三项是纯缩放。定理 15.8 给出 $G=3$ 的有理数区间证书反例：$Q_{\rm pop}=+0.02776137>0$ 而 $Q_{\rm samp}=-0.00847845<0$，反转延续到 $G=4$、$G\ge5$ 恢复为正。注 15.8'' 明确机制：**不是 $s$ 暴涨，而是 pooling 近抵消**——$\nabla J$ 本身是两个大梯度的近抵消，$O(1/G)$ 的转动足以让小差变号。这正是"小 $G$ 场景"必须被单独处理的原因。

**（f）边界退化与幅度遗忘（`proof/27` 定理 27.1、`proof/25` 定理 25.3）**。在 $\varepsilon_{\max}\to0$ 的边界区，样本 std 的主导漂移退化为

$$
\mathbb E[g_q^{(S)}\mid\theta]=\sqrt{G-1}\,\varepsilon_q\sum_{b\in B_q:\Delta_{q,b}\ne0}y_{q,b}\operatorname{sgn}(\Delta_{q,b})\psi_{q,b}(\theta)+O(\varepsilon_q^2),
$$

即指数从 population 的 $3/2$ 变为 $2$，且 $|\Delta_{q,b}|$ **完全消去、只剩符号**（幅度遗忘），并产生精确冻结子流形 $\mathcal M_{\rm frz}$。同时 population std 下 $Q^P/\|\nabla J\|_P^2=\Theta(\pm\varepsilon_{\max}^{-1/2})$，边界上"正性判据"结构性失明；样本 std 反而因退化回落为 $O(1)$ 有界比值（`r32` §S3 实测 $+0.184$ 与 $-0.170$）。**结论：边界区里 population 与 sample 各有各的病，不能指望其中一个自动救另一个。**

**（g）三者构成的可用抓手**。把 (a)–(f) 折成一张设计台账：

| 抓手 | 精确内容 | 在本计划中的用途 |
| :--- | :--- | :--- |
| 群组独立性 | 引理 11.1：$w_q\perp$ 群组 $\Rightarrow\mathbb E[g_q]=\kappa_Gw_q\nabla J_q$ | 判据"一个估计器是否合法"的唯一硬标准 |
| 权重空间线性 | $Q^P(w)=\sum_q\mu_qw_qc_q^P$ 对 $w$ **线性** | 安全集是半空间；插值与投影都有闭式 |
| 全局锚点 | $w_{\rm glob}$ 使 $Q^P=w_{\rm glob}\|\nabla J\|_P^2$ | 任何门控的"保底项"与基线 |
| 尺度比标量 | $\tau(\kappa)$ 控制全部尺度异质性 | 相图的一个主坐标 |
| 有效秩 | $r_{\rm eff}<K$ 使停滞/反学习成为开集 | 小模型/LoRA 的风险判据 |
| 三阶矩 | $-\Pi(x^3)/(2G\sigma^3)$ 是唯一"转动"项 | 方向 2 要消掉的目标 |
| 边界指数 | $3/2\to2$ 与 $\operatorname{sgn}(\Delta)$ 遗忘 | 方向 2 的验收指标之一 |

### 1.2 历史实验失败与失效根因清单

下表只列**已在本仓库中可定位**的失败与其根因（含具体路径与可复现证据）。它不是"复盘感想"，而是本计划每条工程要求的来源。

| # | 现象 | 根因（路径 + 证据） | 对计划的硬性要求 |
| :-- | :--- | :--- | :--- |
| 1 | **AdamW 掩盖 Exp1**：$J_t$ 无法区分算法臂 | `experiments/rlvr/results_pro6k/e1_s0_{perprompt,drgrpo,globalstd}` 三臂在**同一个 eval 间隔内**从 $4.61$ 齐跳到 $12.88$ 并锁死；`all_same_frac` 在 $0.5$–$0.75$。而 SGD 下 `e1_sgd_s0_perprompt` 跌到 $0.88$、`drgrpo` $10.95$、`globalstd` $9.78$，反学习才可见 | 合成实验必须 `{SGD, AdamW}` 双臂；判据用 $Q^{P_t}$ 与逐 prompt $J_q$，不能用被天花板截断的 $J_t$ |
| 2 | **`popema` 未实现（半实现）** | `experiments/rlvr/synth/common.py` 的 `advantage_weights` **没有** `popema` 分支；`runner.py` 仅在 `train()` 内联实现，`fixed()` 走的 `group_adv` 也没有该分支，于是 `--arm popema --mode fixed` 静默回落到 `perprompt`（`delta` 照常生效） | 合成端改为**单一 arm 注册表**（`ARMS[q]` 返回权重），`train`/`fixed` 共用；新增 `pop_oracle`（直接取 `exact_grads` 的 $\sigma_q(\theta)$，无需额外 rollout） |
| 3 | **在线 $\hat Q_t/\cos_t$ 指标失效** | `experiments/rlvr/synth/runner.py::step_metrics` 把 $\kappa$ 硬编码为 `kappa = 1.0`（应为 $1-1/G$），且 `Qhat` 用**同一 batch** 的 `s_emp` 与 `gq_emp`，自相关；`experiments/rlvr/llm/train_llm.py::class_grads` 同样用同一 eval batch 的 `sig_ema` 与梯度。证据：`e1_s0_perprompt` 的 `cos_t` 出现 $1.001$（浮点越界）与成片 $0.0$（全 all-same），`Q_hat_t` 出现 $13$–$135$ 与 $J_t$ 矛盾 | $\hat c_q$ 必须用**留一/交叉拟合**梯度；$\kappa_G$ 显式入参；退化步（$s=0$）单独记 `degenerate=True` 而非写 $0$ |
| 4 | **`tasks.py` 长度门控混淆** | `experiments/rlvr/llm/tasks.py` 第 101 行 `if mid in nums and L >= 80:`、第 131 行 docstring "requires >=1 equation and L>=80 chars"，把正确性与**输出长度**绑定；这与 Dr. GRPO 的 length bias 直接混杂，也让"格式类 vs 数学类"的冲突无法归因 | 重写 verifier 为**长度中性**：只判正确性/格式，不设长度门槛；长度只作为被记录的协变量 |
| 5 | **Exp2 少数类触底** | `experiments/rlvr/README.md` 记录的 Exp2 机制（低 $\sigma$ 多数类先到位、归一化放大其梯度压垮少数类）在 `results_pro6k` 中表现为 $\varepsilon_{\min}$ 跌到 $10^{-3}$ 量级后 `all_same_frac→1`、$s=0$、更新恒零；`proof/26` 的双侧 Poisson 标度 $G\cdot p_-\to e^b\lambda^\star$ 说明 $G$ 越小触底越快 | 触底后不得继续当作"动力学样本"；必须按 Poisson 标度读出均衡值，并加入 $\varepsilon$ 下限/重置协议 |
| 6 | **Exp3 未进入近抵消区间** | `synth/runner.py::fixed` 只在 `--fixed_theta` 给定的 $\theta$ 上枚举；`synth/manifest.txt` 第 307–311 行的 exp3 命令**没有传** `--fixed_theta`，因此"近抵消"从未被构造性验证（`results_pro6k` 仅 1 个 `*_fixed_*.json`，`results_colab` 的 `e3ll_k1_d1e-1` 目录内只有一条 exp2 日志） | 先**解出**近抵消池（求 $\mu$ 或 $\theta$ 使 $\lvert Q_{\rm pop}\rvert/\lvert Q_{\rm glob}\rvert\le10^{-3}$），用精确枚举验证 $\lvert\mathbb E[g]\rvert/\sum_q\mu_q\lVert\nabla J_q\rVert\le10^{-2}$，把 $\theta$ 存成 fixture 再跑 |
| 7 | **远端 run 无统一聚合、schema 漂移** | `experiments/rlvr/results_pro6k/` 有 198 个目录、197 个 `*.jsonl`，step 网格 $45$ 与 $120$ 并存，LLM 行多出 `eval_J/eval_J_q`、合成行多出 `eps_q/gJ_norm/F_norm`；`analysis/aggregate.py::group_runs` 用**文件名** `parts[1]` 当 arm（实际文件形如 `e1_s0_perprompt`，`parts[1]` 是 `s0`），`curve_ci` 又把不等长 run 截断到 `min(len)` | JSONL 升到 `schema_version` 显式字段；聚合按记录内 `(exp, arm, G, opt, seed, config_hash)` 分组并按 step 重采样；跨 schema 拒绝合并 |
| 8 | **`tutorial_full.tex` 未核验内容排雷** | `tutorial_full.tex` 第 143、285、582–593 行声称"纯 $\{0,1\}$ 在 $G\in\{2,3\}$ 全局零反学习（免疫）"并挂 Lean 4 机器验证；该断言与 `proof/15` 定理 15.8 的 $G=3$ 反例（$\pi$ 非均匀）**不同设定**，且 Lean 章节**未在本仓库中可复现核验** | 本计划**不引用**该章；写作与实验中一律以 `proof/15`/`proof/27` 为准；如需使用，必须先独立复现再标注来源 |

> 补充说明（避免误读）：第 1 行的 AdamW 现象与第 5 行的触底现象都被 `experiments/rlvr/FIX_PLAN.md` 记录为"任务难度不合格"（组内 8 条奖励几乎相同、`all_same_frac≈1`）。因此本计划把"任务校准"（阶段 B 的 $p_0\in[0.15,0.45]$）当作**实验前置条件**而不是调参细节——否则任何算法对照都会退化成天花板效应。

---

## 2. 新理论与方法设计（面向小模型 GRPO）

**核心设计思想**：把两件互相打架的事**解耦**，再在权重空间里**统一**。

- **跨 prompt 冲突安全**只需要一个与 $q$ 无关的全局分母：$w_q\equiv w_{\rm glob}$ 时 $Q^P=w_{\rm glob}\|\nabla J\|_P^2\ge0$，与 $M^P$、$\kappa$、$K$ 全部无关。
- **组内无偏与低方差难度均衡**需要一个与群组独立的 per-prompt 分母：$w_q=1/\sigma_q$ 给出精确漂移 $\mathbb E[g_q]=\kappa_Gu_q$，从而难易 prompt 的贡献被等量化（这正是低方差题被放大的来源，也是它有用的来源）。
- 二者的冲突**只发生在权重向量 $w\in\mathbb R^K_{>0}$ 的一个线性泛函上**：$Q^P(w)=\sum_q\mu_qw_qc_q^P$。于是"安全"是 $w$ 空间里的一个**半空间**，"均衡"是一个**特定方向**，设计问题变成"在保证半空间约束下，尽可能靠近均衡方向"。

这个视角带来两个立刻可用的推论，构成本节全部方法的骨架：

$$
\mathcal C^P:=\Bigl\{w\in\mathbb R_{>0}^K:\ \sum_{q=1}^{K}\mu_qw_qc_q^P\ge0\Bigr\},\qquad w_{\rm glob}\mathbf 1\in\mathcal C^P\ \text{恒成立}.
$$

即：**安全锥在权重空间里就是一个过原点的半空间**（法向 $a=\mu\odot c^P$），$w_{\rm glob}\mathbf 1$ 永远在内侧，$w^{\rm pop}$ 可能在外侧。投影也有闭式

$$
w_{\rm proj}=w-\frac{\min\bigl(0,\ \langle a,w\rangle\bigr)}{\|a\|_2^2}\,a,\qquad a:=\mu\odot c^P .
$$

（注意 $w_{\rm proj}$ 可能落到非正分量，工程上需再 clip 到 $[\epsilon_w,\infty)$，这会带来一个可计算的二次损失；本计划采用"插值 + 逐点门控"而不用投影，正是为了绕开这个不可行性问题。）

### 2.1 方向一：梯度对齐驱动的在线安全锥重调（Safe-Cone / Alignment-Gated Normalization）

**基础形式**。对任意预处理度量 $P$（$P=I$ 的 SGD、$P=F^\dagger$ 的 NPG、$P_t=\operatorname{diag}(1/\sqrt{v_t+\epsilon})$ 的 Adam 都算），定义

$$
c_q^P:=\langle\nabla J,\nabla J_q\rangle_P,\qquad Q^P(w)=\sum_{q=1}^{K}\mu_qw_qc_q^P .
$$

由引理 11.1，把 $w$ 换成 $w(\theta)$ 不改变方向、只改标量，故 $Q^P(w)$ 就是"该权重方案的瞬时进度"。**方向一的全部工作就是用好这一个线性泛函。**

#### 方案 1A：全局标量安全锥插值

$$
w_q(\alpha)=(1-\alpha)w_{\rm glob}+\alpha\,\hat w_q^{\rm pop},\qquad \alpha\in[0,1].
$$

线性性给出 $Q^P(\alpha)=(1-\alpha)Q_{\rm glob}+\alpha Q_{\rm pop}$，其中 $Q_{\rm glob}=w_{\rm glob}\|\nabla J\|_P^2$、$Q_{\rm pop}=Q^P(\hat w^{\rm pop})$。若要求"至少保留基线安全水平的 $c$ 倍"（$c\in(0,1]$，例如 $c=0.5$），则

$$
\alpha^\star=\operatorname{clip}\!\left(\frac{(1-c)\,Q_{\rm glob}}{Q_{\rm glob}-Q_{\rm pop}},\,0,\,1\right),
$$

当 $Q_{\rm pop}\ge Q_{\rm glob}$ 时分母非正、约束恒满足，取 $\alpha^\star=1$（此时 per-prompt 严格支配全局）。**性质**：$\alpha^\star$ 是 $Q_{\rm pop}/Q_{\rm glob}$ 的单调函数，故可用**单标量**在线估计并做滑窗平滑；$\alpha^\star=0$ 时严格退回 global std，天然有"最坏情况不发生反学习"的保证。**代价**：这是一个**全局**退让——只要池里有一个 prompt 冲突，所有 prompt 的均衡增益一起被压低，这是 1A 的结构性缺陷，也是 1B 的动机。

#### 方案 1B：逐 prompt 对齐门控（推荐主线）

用留一估计 $\hat c_q$ 判定每个 prompt 是"对齐"（$\hat c_q\ge\tau_q$）还是"冲突"（$\hat c_q<\tau_q$），然后

$$
w_q^{\rm safe}=\begin{cases}\max\bigl(w_{\rm glob},\ \hat w_q^{\rm pop}\bigr), & \hat c_q\ge\tau_q,\\[2pt] w_{\rm glob}, & \hat c_q<\tau_q.\end{cases}
$$

**待证核心定理（逐点支配）**。对任意 $\theta$ 与任意 $P\succ0$，若对齐/冲突的划分与真实符号一致，则

$$
Q^P(w^{\rm safe})\ \ge\ Q^P(w_{\rm glob})=w_{\rm glob}\|\nabla J\|_P^2\ \ge\ 0 ,
$$

且等号成立当且仅当"所有对齐 prompt 的 $\hat w_q^{\rm pop}\le w_{\rm glob}$"或"所有对齐 prompt 的 $c_q=0$"。**证明是一行**：冲突项权重恰为 $w_{\rm glob}$ 故逐项不变；对齐项满足 $c_q\ge0$ 且权重 $\ge w_{\rm glob}$ 故逐项不减；求和即得。相比 1A，这条定理是**逐点（pointwise in $\theta$）**而非"在期望意义上"，并且它明确写出**增益项**

$$
\Delta Q^P:=\sum_{q:\,\hat c_q\ge0}\mu_q\bigl(w_q^{\rm safe}-w_{\rm glob}\bigr)c_q^P\ \ge\ 0 ,
$$

即"保留对齐低方差 prompt 的 population std 增益"是一个可测量、可归因的量，而不是口号。**这也给出一个诚实的天花板**：当所有对齐 prompt 的权重都不超过 $w_{\rm glob}$（即 $\sigma_q\ge\sigma_{\rm glob}$ 全体成立）时 $\Delta Q^P=0$，门控退化为 global std——这不是 bug，而是"该池本来就不需要 per-prompt 缩放"的正确识别。

**符号误判的代价（第二个待证定理）**。$\hat c_q$ 有 $O(1/\sqrt{KG})$ 的估计噪声，必有误判。设误判集合 $\mathcal F$（真实 $c_q<0$ 却被判为对齐）满足 $\lvert\hat w_q^{\rm pop}-w_{\rm glob}\rvert\le\eta_qw_{\rm glob}$，则

$$
Q^P(w^{\rm safe})\ \ge\ w_{\rm glob}\|\nabla J\|_P^2-\sum_{q\in\mathcal F}\mu_q\,\eta_qw_{\rm glob}\,\lvert c_q^P\rvert .
$$

因此工程判据是**单侧检验 + 保守阈值**：仅当 $\hat c_q\ge\lambda\cdot\widehat{\mathrm{se}}(\hat c_q)$（$\lambda\in[2,3]$）才判对齐，用 Hoeffding/自归一化界把 $\mathbb P(\mathcal F\ne\varnothing)$ 压到 $\delta$ 以下；同时**对齐门槛随 $\eta_q$ 反向收紧**（$w_q^{\rm pop}$ 比 $w_{\rm glob}$ 大得越多，越需要更强的证据）。这条"误判损失与增益同阶"的结构，是本方向最值得写进论文的部分：它不是"我们提出了一个 gate"，而是"gate 的最坏情况损失可以被显式界定"。

#### 工程实现细节（小模型可落地）

1. **$\hat c_q$ 的留一构造**。同一步内每个 prompt 已有 $g_q^{\rm raw}=\frac1G\sum_i(R_{q,i}-\bar R_q)S_{q,i}$，令 $\hat g_{-q}=\frac{1}{1-\mu_q}\sum_{r\ne q}\mu_rg_r^{\rm raw}$，则

$$
\hat c_q=\langle\hat g_{-q},\,g_q^{\rm raw}\rangle_{P_t},\qquad \hat Q_t^{P_t}=\sum_{q=1}^{K}\mu_q\hat w_q\,\hat c_q .
$$

留一是必须的：若用 $\hat g=\sum_r\mu_rg_r^{\rm raw}$，则 $\hat c_q$ 含自内积 $\mu_q\|g_q\|^2>0$，会系统性高估对齐度、把冲突误判成对齐。
2. **低秩 LoRA 内积**。只对 adapter 参数取内积（base 冻结、梯度为零），代价 $O\bigl(Kr(d_{\rm in}+d_{\rm out})\bigr)$，$r=4$–$16$ 时可忽略；不要拼接全参数梯度（0.6B 模型上会直接把显存吃满）。
3. **复用 AdamW 的 $m_{t-1},v_t$**。取 $P_t=\operatorname{diag}\bigl(1/\sqrt{\hat v_{t-1}+\epsilon}\bigr)$（**用上一步的 $v$**），并用同一 $P_t$ 同时算 $\hat c_q$ 与施加更新。原因见 §2.3：AdamW 的 $v_t$ 依赖当前 batch，若用它既算权重又算判据，$w$ 会变成群组相关，引理 11.1 失效，整个理论框架塌掉。**"冻结一步预条件"是这套方法能否声称有理论保证的分水岭。**
4. **每一步只多一次反向**：$g_q^{\rm raw}$ 用按 prompt 分组的 microbatch 反向（$K$ 次小反向或一次带 mask 的反向），不要为每个 $q$ 单独重跑前向。

### 2.2 方向二：保留 Population Std 优势的有限 $G$ 方差估计器（小 $G$ 场景）

小模型 GRPO 的现实是 $G\in\{4,8\}$：此时 `proof/15` 的 $O(1/G)$ 转动项不可忽略，$G=3,4$ 甚至能整体变号（定理 15.8）。方向二的目标不是"换掉 std"，而是**在保持 $\mathbb E[g_q]\propto\nabla J_q$ 的前提下把转动项消掉**。

#### 方案 2A：Cross-Fitted / Split-Group Std（零额外 rollout）

把 $G$ 拆成两半 $A,B$（各 $m=G/2\ge2$，故要求 $G\ge4$），**权重只来自另一半**：

$$
g_q^{(2A)}=\frac12\left[\frac{1}{s_{q,B}}\cdot\frac1m\sum_{i\in A}(R_{q,i}-\bar R_{q,A})S_{q,i}+\frac{1}{s_{q,A}}\cdot\frac1m\sum_{i\in B}(R_{q,i}-\bar R_{q,B})S_{q,i}\right].
$$

**待证核心定理（严格恢复引理 11.1 结构）**。因为 $s_{q,B}$ 与 $A$ 的样本独立，条件于 $B$ 后可用 baseline 恒等式，得

$$
\mathbb E\bigl[g_q^{(2A)}\bigr]=\Bigl(1-\frac1m\Bigr)\mathbb E\bigl[1/s_{q,B}\bigr]\nabla J_q=:c_{m,q}\nabla J_q,\qquad c_{m,q}>0 .
$$

要点有三：(i) **方向精确**——每个 prompt 的漂移是真实梯度的正标量倍，**没有任何转动项**，因此定理 15.5 的 $-\Pi(x^3)/(2G\sigma^3)$ 项被结构性消除，$G=3$ 型反转的机制不复存在（前提是 $\mathbb E[1/s_{q,B}]<\infty$，即必须 $\delta>0$ 或 $s_{q,B}>0$ 几乎必然成立；否则要用截断矩，$c_{m,q}$ 的表达式也要相应改写成截断版本）；(ii) **零额外 rollout 成本**——只是把已有的 $G$ 条样本重新分组；(iii) **代价是有效样本数减半**，$1/s$ 的重尾使权重方差上升（$m=2$ 时尤甚），因此工程上必须配 $\delta>0$ 或与 2B 的收缩组合。

**符号迁移的定量边际（可证且可测）**。写 $w_q^{\rm 2A}=w_q^{\rm pop}(1+\delta_q)$，由于 $s_{q,B}/\sigma_q$ 分布只依赖形状，$\lvert\delta_q\rvert\le\eta_m$ 有一个与尺度无关的界，于是

$$
\bigl\lvert Q^P(w^{\rm 2A})-Q_{\rm pop}\bigr\rvert\ \le\ \eta_m\max_r\bigl\lvert(D_\sigma M^P\mu)_r\bigr\rvert .
$$

所以"符号与 population 一致"的条件是 $\lvert Q_{\rm pop}\rvert>\eta_m\max_r\lvert(D_\sigma M^P\mu)_r\rvert$——这正是 `proof/15` 注 15.8'' 所说"近抵消池里 $O(1/G)$ 偏置足以变号"的定量版本：2A 把偏置从 $O(1/G)$ 的**转动**换成 $O(1)$ 的**正缩放散布** $\eta_m$，在**非近抵消**的池里大幅改善，在**近抵消**的池里仍需 $\eta_m$ 足够小（故需 $\delta$ 或收缩压住 $1/s$ 的尾部）。

**关于 $3/2\to2$ 与幅度遗忘，必须说清楚**。2A **不**消除幅度遗忘：$\operatorname{sgn}(\Delta)$ 遗忘是"尺度不变分母 + 固定 $G$"的离散性效应，任何 $1/s$ 型估计器都有。能缓解它的只有**非尺度不变的锚定**——$\delta>0$ 的地板项，或 2B 的全局先验 $\sigma_{\rm glob}$。因此实验验收必须把"方向偏置"与"幅度遗忘"拆成两个指标（见 §3.1 度量表），不能用一个 $Q$ 值混着说。

#### 方案 2B：Empirical-Bayes / 历史难度分桶 Shrinkage

$$
\hat\sigma_q^{\rm EB}=\sqrt{\frac{(G-1)s_q^2+\nu_0\sigma_{\rm glob,EMA}^2}{G-1+\nu_0}},\qquad w_q^{\rm EB}=1/\hat\sigma_q^{\rm EB}.
$$

其中 $\sigma_{\rm glob,EMA}$ 是**跨 prompt、跨历史步**的 stop-grad EMA（严禁含当前群组，否则破坏群组独立性）。三条可证性质：

1. **二阶矩精确**。由 $\mathbb E[s_q^2]=\frac{G-1}{G}\sigma_q^2$ 得 $\mathbb E[\hat\sigma_q^{\rm EB,2}]=\frac{(G-1)^2/G\cdot\sigma_q^2+\nu_0\sigma_{\rm glob}^2}{G-1+\nu_0}$，即"样本项 + 先验项"的凸组合，无隐藏偏置。
2. **偏置衰减**。$1/\hat\sigma$ 的 delta 法一阶偏置 $\propto\operatorname{Var}(\hat\sigma^2)/\hat\sigma^6$，而 $\operatorname{Var}(\hat\sigma^2)$ 被因子 $\bigl((G-1)/(G-1+\nu_0)\bigr)^2$ 压缩，故 $O(1/G)$ 偏置按该因子平方衰减；待证目标是把 $O(1/G)$ 收紧为 $O\bigl(1/(G+\nu_0)\bigr)$ 的形式并给出常数。
3. **边界不冻结阈值（闭式）**。$\varepsilon\to0$ 时 $s_q\to0$，但 $\hat\sigma_q^{\rm EB}\ge\sigma_{\rm glob}\sqrt{\nu_0/(G-1+\nu_0)}>0$，于是权重比有上界 $\sqrt{(G-1+\nu_0)/\nu_0}$。要求该上界不超过 $1+\gamma$（例如 $\gamma=0.5$）即得

$$
\nu_0\ \ge\ \frac{G-1}{(1+\gamma)^2-1}.
$$

$G=4,\gamma=0.5$ 给出 $\nu_0\ge2.4$。这条阈值的意义：它把"$1/\sigma_q$ 在边界上无界放大 → 冻结/幅度遗忘/正性失明"这一整条失效链**在分母层面切断**，而不需要改动力学。

**风险与对冲**：$\nu_0$ 过大时所有 prompt 的权重趋同、退化成 global std（安全但无均衡），故必须用 1B 的门控逻辑来选择 $\nu_0$ 的**有效工作区间**（相位边界由"$\lvert w_q^{\rm EB}/w_{\rm glob}-1\rvert>10\%$ 的 prompt 比例"定义）。

### 2.3 方向三：小模型低秩瓶颈（$r_{\rm eff}<K$）与 AdamW 预处理下的 Sign Law $Q^{P_t}$

**为什么旧 Exp1 里 AdamW 把信号吃掉了**。AdamW 的更新是 $P_t=\operatorname{diag}(1/\sqrt{v_t+\epsilon})$，其中 $v_t$ 是**池化梯度**的二阶矩 EMA。$P_t$ 是所有 prompt 共享的对角度量，但它**逐坐标**不同。于是有两件事同时发生：

1. 当某个 prompt 的奖励尺度远大于其他（Exp1 的 `math` 类 $20\times$），$v_t$ 被它主导，$P_t$ 在这些坐标上把大梯度压到 $O(1)$、把小梯度抬到 $O(1)$——这等价于一个**共享的全局归一化**，于是 $Q^{P_t}$ 被推向 $w_{\rm glob}$ 的安全侧，反学习消失；
2. 同时 per-prompt 的难度均衡也被抹平（各 prompt 的有效步长趋同），"Exp1 想看的差异"本身消失，$J_t$ 又撞天花板，最终三臂不可分——这正是 §1.2 第 1 行的观测。

**待证命题（$v_t$ 不能抵消 batch 内相对权重）**。$P_t$ 对**同一步**内所有 $g_q$ 是同一个线性映射，因此它**不改变** $w_q/w_r$；它改变的是 $M^{P_t}_{qr}=\langle u_q,u_r\rangle_{P_t}$ 的几何。把 $g_q$ 按参数块分解 $g_q=\sum_bg_q^{(b)}$，定义块重叠度

$$
\omega_{qr}:=\frac{\sum_b\|g_q^{(b)}\|\,\|g_r^{(b)}\|}{\|g_q\|\,\|g_r\|}\in[0,1],
$$

则直觉（也是要形式化的命题）是：**$\omega_{qr}\approx0$（冲突的两个 prompt 落在互不相交的 LoRA 模块/层）时，$P_t$ 退化为逐 prompt 正标量，不能改变相对几何，反学习在 AdamW 下存活；$\omega_{qr}\approx1$ 且尺度比 $\gg1$ 时，$P_t$ 在同一坐标内做白化，把近对径推向正交，反学习被消除。** 这给出一个可预注册的实验预言（§3.1 Exp-S3），也解释了为什么"换 AdamW 就好了"在不同模型上时灵时不灵。

**低秩瓶颈的判据**。设 $G_{\rm LoRA}=\bigl[\nabla J_1,\dots,\nabla J_K\bigr]\in\mathbb R^{d\times K}$，$r_{\rm eff}=\operatorname{rank}G_{\rm LoRA}$。由 `proof/24` 定理 24.1：$r_{\rm eff}<K$ 时 $0\in\operatorname{int}\operatorname{conv}\{u_q\}$ 是**开条件**，反学习/停滞不再是薄集。实操判据：

- $r_{\rm eff}<K$：必须用 1B 门控（或 1A 插值），且 $\nu_0$ 取 §2.2 的下界；
- $r_{\rm eff}\ge K$ 且 $\kappa\le1.5$：$\tau(\kappa)\le0.1$，由 `proof/14` 的 Gershgorin 判据 $\|\hat M^P-I\|_2\le2\sqrt\kappa/(\kappa+1)\approx0.98$，per-prompt 在实践中很少出事，可作为对照臂；
- $r_{\rm eff}\ge K$ 但 $\kappa\gg1$：风险由**尺度比**主导而非秩，重点看 $\kappa$ 与 $c_q$ 的符号分布；
- **$G$ 的维度**：$G$ 越小，$\hat c_q$ 与 $\hat w_q$ 的噪声越大，$\lambda$ 必须越大（$G=4$ 时建议 $\lambda\ge3$ 且强制配 $\delta$ 或 2B 收缩），否则门控的误判损失会吃掉全部增益；
- **任务异质性**：奖励尺度、奖励层数、每题 $\sigma_q$ 的分散度决定 $\kappa$ 与 $M^P_{qr}$，因此"异质难度"必须作为**实验自变量**（Exp-S1 的 `P-mixed`）而不是背景条件；同质池上任何门控都退化为恒等映射，不能用来证明方法有效。

**必须写进 open boundary 的三条**：(i) $v_t$ 依赖当前 batch ⟹ $w$ 群组相关 ⟹ 引理 11.1 不适用，全部结论只在"冻结一步预条件"下成立（这与 `FA_REPORT.md` §6 第 1 条"带动量优化器"的开放边界一致）；(ii) LoRA 的 $r$ 会改变 $r_{\rm eff}$，因此"小模型"与"低秩"是两个独立坐标；(iii) AdamW 的 $\epsilon$ 在边界区（梯度趋零）会成为主导项，等价于给所有坐标加一个共同地板——这本身是一种"防冻结"，需要在实验里显式扫。

### 2.4 创新定位与文献边界

以 `literature/DR_GRPO_RELATION_SURVEY_2026-12-19.md` 与 `literature/COLLISION_AUDIT.md` 为准，逐条切割：

| 已有工作 | 它的结论 | 本计划的区隔（可安全主张的部分） |
| :--- | :--- | :--- |
| Dr. GRPO（`2503.20783`） | per-prompt std 造成 question-level difficulty bias，移除 std + length | 同对象、不同层：它说"权重偏了"，本计划说"权重空间里安全集是半空间，且存在逐点支配的门控"。**不主张**"发现 std 有偏" |
| `2601.23135`（Why GRPO Needs Normalization） | 正交表示假设 $X_iX_j^\top=0$ 下 per-prompt std 是良性预条件 | 它是"正交 → 安全"的正面结果；本计划处理 $M^P_{qr}\ne0$ 的一般情形，并给出**门控**这一可执行中间态，两者不矛盾 |
| `2602.21189`（Prompt Interference） | 任意重加权 $w$ 的协方差恒等式，pass@k 冲突 | 它是**一般恒等式**；本计划的增量是把 $w=1/\sigma_q$ 在 softmax bandit 上精确求值、给出 $K=2$ 阈值/开集/等角闭式，并把"半空间 + 闭式 $\alpha^\star$ + 逐点支配"作为判据。**必须引用并明说不是首次发现"重加权会冲突"** |
| Bay & Yearick（`2607.00152`） | 单 prompt 二值、任意 $G$ 的精确恒等式 | 单 prompt 二值层面**已发表**；本计划只用它作为 2A/2B 的对照基线，不主张 |
| Thrampoulidis et al.（TMLR 2026）、`2609.38018` | 二值代理目标 / Fisher–Rao 弧长几何 | 单 prompt 几何；本计划是多 prompt 耦合 + 估计器设计，须致谢并切割 |
| SoftmaxGRPO（`2608.09271`） | 二值下 z-score 对简单题发散；$\ge3$ 奖励水平一般非保守 | 概念邻近（非保守性）；本计划的 1B 是**在保守/非保守之外**给出"逐点安全 + 增益"的构造，且不依赖潜在函数存在性 |
| REINFORCE++（`2501.03262`）、ScaleRL（`2510.13786`）、SIGNBALANCE（`2609.04063`） | global/batch-level 归一化 | **算法层撞车**：$w_{\rm glob}$ 不是新算法。本计划只把它当"安全锚点"，主张的是门控判据与偏差界，不主张算法新颖性 |
| MC-GRPO（`2601.22582`） | 小 $G$ 下 baseline 噪声导致 advantage 符号翻转 | 机制不同（随机 baseline vs 确定性尺度异质）；2A 的"消转动项"与它的"换 baseline"是正交的两条修法 |
| SALT（`2606.05800`） | 群组归一化下 per-rollout 梯度低秩、signed cancellation | 机制邻近（低秩/抵消）；本计划的 $r_{\rm eff}<K$ 开集判据与 §2.3 的 $\omega_{qr}$ 命题是定量的，不是聚合层重加权 |
| `2612.09851`（One Order, One Vote） | per-instance z-score 等价 inverse-volatility 加权，应用层成本损失 | 它给"改变目标"的证据；本计划给"改变方向（变号）"的判据 |
| `2505.03155`（Lin-SPG） | 线性 FA 下 Softmax PG 的 $O(1/T)$ 全局收敛 | 无 $1/\sigma_q$ 的经典对照；本计划的 $t^{-2}$/正性失明是"加归一化后如何坏掉"的互补图景 |

**一句话定位**：本计划**不提出新的归一化算法族**（global std 已撞车），提出的是**一个判据（半空间/逐点支配）、一个估计器修正（交叉拟合 + EB 收缩阈值）、一个失效边界（$r_{\rm eff}<K$ 与 Adam 的 $\omega_{qr}$ 二分）**，并用可精确枚举的合成平台把三者钉死。这个定位能同时防住两类审稿意见："这不就是已知恒等式"（→ 我们给阈值与构造）与"这只是又一个 gate"（→ 我们给最坏情况损失界与可证伪预言）。

---

## 3. 分阶段实验路线图

**度量定义（全阶段统一，避免"用 $J_t$ 讲一切"的老毛病）**：

| 指标 | 定义 | 回答什么问题 |
| :--- | :--- | :--- |
| `rev_rate` | $\hat Q_t^{P_t}<0$ 的步占比（bootstrap 95% CI） | 有没有反学习 |
| `safety_ratio` | $\hat Q_t^{P_t}/\hat Q_{\rm glob}$（$Q_{\rm glob}=w_{\rm glob}\|\hat\nabla J\|_{P_t}^2$） | 相比全局锚点赚了多少/亏了多少 |
| `min_Jq` | $\min_qJ_q(t)$ 相对该 prompt 可达上界的归一化值 | 有没有饿死少数/难 prompt |
| `forget_slope` | 固定 $\varepsilon$ 下 $\mathrm d\log\lvert\text{drift}\rvert/\mathrm d\log\Delta$ | 幅度遗忘有多重（1 = 无遗忘，0 = 全遗忘） |
| `degen_frac` | $s_q=0$ 的群组占比 | 有多少步其实没有梯度 |

### 3.1 阶段 A：精确 Oracle & 合成平台快速闭环（纯 CPU）

**前置修复（P0，必须先做完再谈实验）**

1. `experiments/rlvr/synth/common.py`：把 `advantage_weights` 改成 `ARMS` 注册表，统一注册 `perprompt / drgrpo / globalstd / hybrid / popema / pop_oracle / split_group / eb_shrink / safe_cone_alpha / align_gated`；`split_group` 与 `eb_shrink` 必须**只依赖"另一半/历史"**统计量（用显式参数把"用来算权重的样本索引"传进来，禁止隐式共享）。
2. `experiments/rlvr/synth/runner.py`：`train` 与 `fixed` 共用同一注册表；`step_metrics` 的 `kappa` 改为 $1-1/G$ 显式入参；`cos_t` 用独立 eval batch；`degenerate` 单独记布尔位。
3. `pop_oracle` 直接用 `exact_grads` 的 $\sigma_q(\theta)$（该函数已返回 `sigma_q`），**零额外采样**，作为所有臂的上界参照。
4. `--mode fixed` 的**近抵消池构造**：在给定 $\theta$ 上对 $\mu\in\Delta_K$ 做二维网格搜索，最小化 $\lvert Q_{\rm pop}\rvert/\lvert Q_{\rm glob}\rvert$，要求达到 $\le10^{-3}$；再用 `count_vectors` 精确枚举验证 $\lvert\mathbb E[g]\rvert/\sum_q\mu_q\|\nabla J_q\|\le10^{-2}$ 且 $\lvert\cos(\mathbb E[g],\nabla J)\rvert\le10^{-2}$；把 $\theta$ 与 $\mu$ 存成 `experiments/rlvr/synth/fixtures/near_cancel_*.json`，后续所有"边界/近抵消"实验只许从这个 fixture 出发。**验收：没有 fixture 就不许跑 Exp3 类实验**（这是 §1.2 第 6 行失败的直接补救）。

**Exp-S1：三类池上的全臂对比（5 arms + oracle）**

- 池：`P-conflict`（$K=3$，`scales=(1,1,20)`，`overlap=0.9`，即已锁定的反学习池）、`P-safe`（等尺度 `scales=(1,1,1)`）、`P-mixed`（$K=5$：两条正交异质难度 + 两条冲突 + 一条中性，用于检验"部分冲突 + 部分正交"下门控是否既不锁死也不饿死）。
- 臂：`perprompt / drgrpo / globalstd / safe_cone_alpha / align_gated`，加 `pop_oracle` 参考线。
- 网格：$G\in\{4,8,16\}$ × 20 seeds（对齐 `EXPERIMENT_PLAN.md` 的 $\ge20$ seeds 要求）× 600 步。
- 主要读数：`rev_rate`、`safety_ratio`、`min_Jq`、`degen_frac`；次要：$\alpha^\star$ 轨迹（1A）与"被判冲突的 prompt 集合"随步演化（1B，用于验证门控确实作用在"近对径的那一对"上）。
- 证伪条件：若 `align_gated` 在 `P-conflict` 上 `rev_rate` 不显著低于 `perprompt`，或 `P-safe` 上 `safety_ratio` 显著低于 `globalstd`，则方向一的核心机制被证伪。

**Exp-S2：有限 $G$ 精确枚举与边界测试**

- 用 `count_vectors` 对 $A=2$（$G+1$ 个计数向量）与 $A=3$（$O(G^2)$）做**精确** $\mathbb E[g]$，不依赖 Monte Carlo。
- 实例：`proof/15` 定理 15.8 的有理反例（$\pi=(2/3,1/6,1/6)$，$r_1=(-2,0,-3)$，$r_2=(-3,-5,4)$，$\mu=(13/20,7/20)$）；再加一个"边界逼近"任务：让 $\varepsilon$ 从 $10^{-1}$ 扫到 $10^{-5}$，测局部指数 $p(\varepsilon)$。
- 对比：`sample_std / pop_oracle / split_group / eb_shrink`（$\nu_0\in\{0,1,2.4,8\}$），枚举网格 $G\in\{3,4,8,16\}$；其中 `split_group` 只在 $G\ge4$ 有定义（$G=3$ 无法整数对半，强行取 $m=1$ 会让 $1/s$ 退化为病态），故 $G=3$ 只比 `sample_std` 与 `pop_oracle`，这一点必须在表注里写明，不能把"缺列"读成"更差"。
- 预注册预言（必须写进脚本断言，不许事后解释）：
  1. $G=3,4$ 时 `sample_std` 的 $Q$ 与 `pop_oracle` 反号（复现定理 15.8）；
  2. `split_group` 在 $G\in\{4,8,16\}$ 上全部与 `pop_oracle` 同号（由 §2.2 的正标量定理保证，除非进入近抵消池）；
  3. `eb_shrink` 的方向偏置按 $\bigl((G-1)/(G-1+\nu_0)\bigr)^2$ 衰减（$\log$-$\log$ 斜率检验，容许 $\pm15\%$）；
  4. $\nu_0\ge(G-1)/((1+\gamma)^2-1)$ 时权重比上界 $\le1+\gamma$（直接数值验证，不需统计）。
- 额外产出：`forget_slope` 四条曲线（四个估计器），这是"2A 不治幅度遗忘、$\delta$/先验才治"这一论断的直接证据。

**Exp-S3：AdamW × 低秩瓶颈相图**

- 坐标：瓶颈维度 $r\in\{2,4,8,16,64\}$ × {SGD, AdamW} × $G\in\{4,16\}$；特征用"块对角 + 可控重叠"构造（每 prompt 的梯度落在 $B$ 个块中的 $b$ 个，交错程度控制 $\omega_{qr}$），从而把 §2.3 的 $\omega_{qr}$ 从直觉变成自变量。
- 读数：$Q^{P_t}$ 的符号、`rev_rate`、$r_{\rm eff}=\operatorname{rank}[\nabla J_1,\dots,\nabla J_K]$、$\kappa$、以及 $\omega_{qr}$ 的实测值。
- 预注册预言：(i) $r<K$ 时 `rev_rate` 显著上升（开集效应）；(ii) AdamW 下 $\omega\approx1$ 且 $\kappa\gg1$ 的格子反学习消失，而 $\omega\approx0$ 的格子反学习存活。若 (ii) 不成立，则 §2.3 的机制解释必须改写——这正是它值得单独跑的理由。

**阶段 A 验收标准（Acceptance Criteria）**

1. P0 全部完成，`pytest`/脚本自检通过：`ARMS` 覆盖 10 个臂、`fixed` 与 `train` 同源、fixture 可复现（同 seed 同 hash 同输出）。
2. `P-conflict` 上 `perprompt` 的 `rev_rate` $\ge0.2$ 且 `min_Jq` 显著低于 `globalstd`（先复现旧结论，再谈改进）。
3. `align_gated` 在三个池上 `rev_rate` 的 95% CI 上界 $<0.05$，且 `P-safe`/`P-mixed` 上 `min_Jq` 不低于 `globalstd` 的 $0.95$ 倍。
4. `safe_cone_alpha` 的 `safety_ratio` 中位数 $\ge0.8$（说明"退让"没有退太多）。
5. Exp-S2 的四条预注册预言全部有明确结论（成立/不成立都记录，不成立即改写理论）。
6. Exp-S3 产出可发布的相图（$r\times$ 优化器，色标为 `rev_rate`），并给出 $\omega$ 分层的两张子图。

### 3.2 阶段 B：本地小模型诊断与任务/指标重构（`Qwen3-0.6B` / `Qwen3.5-0.8B`）

**B1. 重构 `experiments/rlvr/llm/tasks.py`**

- 删除第 101 行的 `L >= 80` 门控与第 131 行 docstring 中的长度要求；verifier 只判"答案/格式是否正确"，长度仅作协变量记录。
- 设计**格式/长度中性**的多尺度池：3 个难度层（单步 / 两步 / 三步）× 2 种输出格式（纯数字 / 结构化 JSON）× 2 种奖励尺度（$[0,1]$ / $[0,20]$），每层独立 verifier；用 `experiments/rlvr/llm/accept_check.py` 校准每个 prompt 的初始通过率 $p_0\in[0.15,0.45]$。
- 硬门槛：任何类别在初始 8 采样上 `all_same_frac>0.8` 即判池不合格（直接对应 `FIX_PLAN.md` §3 的"必须先验收再开跑"），必须调难度而不是调学习率。
- 异构性旋钮：同一池内显式混入 $1/3$ 近对径 prompt（格式类要求极简 vs 数学类奖励长推理）、$1/3$ 正交 prompt（不同技能）、$1/3$ 异质难度；每条 prompt 记录 $p_0$、$\sigma_q$、$\kappa$ 的初值，写进 `pool_manifest.json`。

**B2. 修复 `experiments/rlvr/llm/train_llm.py` 的在线诊断**

- $\hat c_q$ 用**训练流留一梯度**：对每步的 per-prompt microbatch 梯度 $g_q^{\rm raw}$ 做 $\hat g_{-q}$，得 $\hat c_q=\langle\hat g_{-q},g_q^{\rm raw}\rangle_{P_t}$；或对 $g_q$ 做跨步 EMA（$w$ 只依赖历史，群组独立性成立）。
- $\hat Q_t^{P_t}=\sum_q\mu_q\hat w_q\hat c_q$，并**同时**记录独立的 `Q_eval`（用另一组 seed 的 eval batch 计算 $\nabla J$ 与 $c_q$），两者之差就是自相关偏置的直接度量——旧实现里 `cos_t=1.001`、`Q_hat=13`–`135` 的病根就在这里。
- 提前预警能力验证：人为注入一个已知冲突的合成 run（`P-conflict` 移植到 LLM 池），要求 $\hat Q_t^{P_t}$ 在 $J_t$ 下降前至少 10 个 eval 点转负；做不到就说明诊断还不够快，必须改窗口而不是改阈值。

**B3. JSONL schema 与聚合**

- schema v2：`schema_version, run_id, git_sha, config_hash, step, seed, exp, arm, G, opt, lora_r, J_t, J_q, s_q, sigma_q, s_glob, all_same_frac, degenerate, Q_hat_t, Q_eval, c_q, alpha, bq, wall_t`；eval 相关嵌套到 `eval` 对象，避免"有的行有、有的行没有"。
- 重写 `experiments/rlvr/analysis/aggregate.py`：从**记录字段**而非文件名取 `(exp, arm, G, opt, seed, config_hash)`；按 step 对齐（不截断到 `min(len)`）；`schema_version` 不一致直接报错；输出 `summary.json` + 一张"臂 × 指标"的 Markdown 表。
- 验收：对 `results_pro6k` 历史数据能跑出正确分组（至少 `e1_sgd_s0_*` 四臂可辨），且新 run 的 `schema.py` 校验 100% 通过。

### 3.3 阶段 C：受控小模型 LLM 对比实验（0.8B / 2B，GPU）

**Exp-L1：混合难度/多技能真实收益对照**

- 池：$K=5$–$6$（2 冲突 + 2 正交异质 + 1 中性），$p_0$ 全部落在 $[0.15,0.45]$。
- 臂：`perprompt / drgrpo / globalstd / align_gated`（+ `safe_cone_alpha` 作为"只退让不门控"的对照）。
- 指标：held-out 总通过率、**逐技能通过率**（证明不饿死）、`min_Jq`、`forget_slope`、输出长度（证明没有用长度换分）。
- 成功判据：`align_gated` 的总通过率不低于 `globalstd` 且 `min_Jq` 显著更高（"同时避免锁死与饿死"）；`perprompt` 至少在一个种子上出现 `rev_rate>0` 且总通过率低于 `globalstd`。

**Exp-L2：真实训练配方对照**

- 网格：$G\in\{4,8\}$ × LoRA $r\in\{4,16\}$ × {AdamW 固定}，0.8B 为主、2B 为确认；$K=4$ 的小池（便于每步算 $\hat c_q$）。
- 关键实现：$P_t$ 用 $v_{t-1}$（冻结一步），per-prompt 梯度用分组 microbatch；额外开销目标 $<20\%$ wall-clock。
- 读数：$\hat Q_t^{P_t}$ 与 `Q_eval` 的一致性（验证诊断不是自欺）、$r_{\rm eff}$ 随训练演化（验证 LoRA 秩假设）、以及"门控在什么 $r_{\rm eff}/K$ 下开始频繁触发"。
- 若 Exp-L2 显示 $\hat Q$ 长期为正而 `perprompt` 也不掉点，则本计划的**应用价值**被削弱（理论仍成立但无实践收益）——这必须作为诚实的结论写出来，不能藏。

**成本控制与可复现规范**

- 3 seeds；每组 run 固定 `config_hash`（含 git sha + 池 manifest hash）；单个 `run_all.sh` 一键验收，禁止手工拼命令（`manifest.txt` 的教训）。
- 预算（粗估，按单卡 4090/A100 量级）：Exp-L1 0.8B $\approx$ $5\text{ arms}\times3\text{ seeds}\times2G\times2\text{h}\approx60$ GPU-h；Exp-L2 0.8B $\approx$ $2\times2\times2\times3\times2.5\text{h}\approx60$ GPU-h；2B 确认 $\approx40$ GPU-h。总计 $\approx160$ GPU-h，可按"阶段 A 通过后再花"的方式分批放行。
- 中止准则：阶段 A 的第 3、5 条验收任一失败，阶段 C 不启动（避免再出现"跑满 196 个远端 run 却无法聚合"的沉没成本）。

---

## 4. 风险与规避清单

| 类别 | 风险 | 触发信号 | 缓解 |
| :--- | :--- | :--- | :--- |
| 理论 | "半空间 + 插值"被审稿人视为已知恒等式的显然推论 | 审稿意见出现"trivial consequence of reweighting" | 把**逐点支配 + 误判损失界 + $\nu_0$ 闭式阈值**作为主贡献；`2602.21189` 必须在 Related Work 首段显式切割 |
| 理论 | 2A 的"正标量"性质被误当作"符号永远安全" | 近抵消池上 `split_group` 仍变号 | 预先写出边际条件 $\lvert Q_{\rm pop}\rvert>\eta_m\max_r\lvert(D_\sigma M\mu)_r\rvert$，实验里专门测近抵消格 |
| 理论 | AdamW 的 $v_t$ 使 $w$ 群组相关，引理 11.1 失效 | 用当前 batch 的 $v_t$ 同时算权重与判据 | 强制"冻结一步预条件"（$v_{t-1}$）并写进 open boundary；与 `FA_REPORT.md` §6 第 1 条对齐 |
| 估计 | $\hat c_q$ 噪声导致误判对齐 → 反学习借道门控复活 | `rev_rate` 只在 `align_gated` 上非零 | 单侧检验 $\lambda\cdot\mathrm{se}$ + 保守 $\eta_q$ 收紧 + 记录被判对齐集合以便事后审计 |
| 估计 | `eb_shrink` 的 $\sigma_{\rm glob,EMA}$ 含当前群组，破坏独立性 | 与 `pop_oracle` 的偏差随步数漂移 | EMA 只吃**其他 prompt**与**历史步**，代码层加断言（当前 batch 的 prompt id 不得出现在 EMA 输入里） |
| 估计 | $m=2$ 的半群 $1/s$ 重尾，方差爆炸 | `split_group` 的方差显著高于 `sample_std` | 配 $\delta>0$ 或与 `eb_shrink` 组合；报告"偏差-方差"二维而非单点 |
| 实验 | 任务难度不合格重演 `all_same_frac≈1` | 初始验收 `all_same_frac>0.8` | §3.2 的硬门槛；先跑 5 分钟 `accept_check.py` 再开训 |
| 实验 | 天花板效应掩盖差异（AdamW 教训） | 多个臂在 1–2 个 eval 点内同值锁死 | 目标函数改为"$\hat Q$ / `min_Jq`"，并把训练步数/学习率按下调至不撞顶；必要时空跑 `pop_oracle` 估上界 |
| 实验 | 少数类触底后仍被计入统计 | `min_Jq` 的 CI 异常宽、`degen_frac→1` | 触底后按 `proof/26` 的 Poisson 标度读均衡值，剩余步数不计入动力学拟合 |
| 数据 | schema 漂移使跨机聚合失效（196+ run 的教训） | `aggregate.py` 分组错误、`KeyError` | schema v2 + 校验器 + 拒绝跨版本合并 + 记录 `git_sha` |
| 环境 | 远端算力中断 / 模型下载失败 | 训练中断、checkpoint 缺失 | 单次脚本 + `--resume` + 每 25 步 checkpoint；产物落本地后再聚合（不在远端做分析） |
| 写作 | 误用 `tutorial_full.tex` 未核验的 Lean/免疫章节 | 正文出现"$G\in\{2,3\}$ 免疫"或"Lean 已验证" | 本计划与后续论文一律以 `proof/15`/`proof/27` 为准；该章仅作待核验材料隔离 |

---

## 5. 建议推进顺序与里程碑

### 5.1 三条线的依赖关系

**理论线**决定"值不值得跑"，**合成线**决定"跑出来的东西是不是机制"，**LLM 线**决定"有没有用"。合成线不通过就不进 LLM 线（§3.3 中止准则）。

### 5.2 Checklist

**理论线（T）**

- [ ] **T1**：写出并证明 1B 的逐点支配定理（含等号条件）与误判损失界；给出 $\mathbb P(\mathcal F\ne\varnothing)\le\delta$ 的显式界。
- [ ] **T2**：证明 $\alpha^\star$ 的最优性（在"最大化 $\alpha$ s.t. $Q\ge cQ_{\rm glob}$"意义下唯一），并给出 $\alpha^\star$ 对 $\hat Q_{\rm pop}$ 噪声的敏感性 $\partial\alpha^\star/\partial\hat Q_{\rm pop}$。
- [ ] **T3**：形式化 2A 的正标量定理与边际条件；给出 $\eta_m$ 的可计算上界（用 $\mathbb E[1/s]$ 的截断矩）。
- [ ] **T4**：完成 2B 的二阶矩恒等式、delta 法偏置衰减、$\nu_0\ge(G-1)/((1+\gamma)^2-1)$ 阈值；补一个 $\delta>0$ 的版本。
- [ ] **T5**：给出 §2.3 的 $\omega_{qr}$ 命题的**至少一个**严格版本（充分条件：$\omega=0$ ⟹ 符号不变；或反例：$\omega=0$ 且符号改变），否则明确降级为"经验假设"。
- [ ] **T6**：把"带动量/群组相关预条件"写成 open boundary，并与 `FA_REPORT.md` §6 的表述对齐（避免自相矛盾）。

**合成原型线（S）**

- [ ] **S0**：P0 修复（注册表、$\kappa_G$、留一、fixture 构造）全部落地，fixture 通过精确枚举验证。
- [ ] **S1**：Exp-S1 三池 × 6 臂 × 20 seeds 跑完，产出 `rev_rate / safety_ratio / min_Jq` 主表。
- [ ] **S2**：Exp-S2 精确枚举 + 边界扫描，四条预注册预言逐条判定（成立/不成立都留档）。
- [ ] **S3**：Exp-S3 相图（$r\times$ 优化器 × $\omega$），给出"反学习存活区"的边界。

**LLM 验证线（L）**

- [ ] **L0**：`tasks.py` 长度中性重写 + $p_0$ 校准 + `train_llm.py` 留一诊断 + schema v2 + `aggregate.py` 重写；对历史数据跑通。
- [ ] **L1**：0.8B 上混合池 5 臂对照（3 seeds），验证"不锁死也不饿死"。
- [ ] **L2**：$G\in\{4,8\}$ × $r\in\{4,16\}$ × AdamW 的真实配方对照，测 $\hat Q$ 与 `Q_eval` 一致性、$r_{\rm eff}$ 演化、开销。

### 5.3 里程碑与放行门

| 里程碑 | 内容 | 放行门（go/no-go） |
| :--- | :--- | :--- |
| **M1** | T1–T3 + S0 | S0 的 fixture 能稳定复现 $\lvert Q_{\rm pop}\rvert/\lvert Q_{\rm glob}\rvert\le10^{-3}$，否则不放行 S1 |
| **M2** | S1 + S2 | S1 第 3 条验收（`align_gated` 的 `rev_rate` CI 上界 $<0.05$）与 S2 第 2 条预言（`split_group` 同号）同时成立 |
| **M3** | S3 + T4 | 相图能清晰分出 $\omega\approx0$ 与 $\omega\approx1$ 两区；否则 §2.3 降级为经验观察，不再作为理论卖点 |
| **M4** | L0 + L1 | L1 上 `align_gated` 同时满足"总通过率不低于 globalstd"与"`min_Jq` 更高" |
| **M5** | L2 + 成稿 | L2 的 $\hat Q$ 与 `Q_eval` 相关性 $\ge0.6$（否则在线诊断不可信，必须先修诊断再写作） |

### 5.4 与现有冻结资产的关系

- **零修改**：`proof/11`–`proof/28`、`FA_REPORT.md`、`goal/report.md`、`goal/` 的 MD5 冻结文件均不动；本计划只新增 `grpo_plan.md`（以及阶段执行时按 §3 新建的脚本/fixture）。
- **可复用**：`experiments/rlvr/synth/common.py::exact_grads` 已返回 $\sigma_q$ 与 $\nabla J_q$，`pop_oracle` 与 $c_q$ 的真值都免费；`runner.py::count_vectors` 已能精确枚举，Exp-S2 不需要新数学工具。
- **必须重写**：`analysis/aggregate.py`、`llm/tasks.py` 的门控段、`synth/common.py` 的 arm 分派、`synth/runner.py::fixed` 的构造流程——这四处是 §1.2 里六条失败的直接产地。
