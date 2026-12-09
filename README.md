# GRPO 收敛性研究

> **纯理论交付说明**：本目录的交付是纯解析理论——`report.md` 的定理与 `proof/` 的证明；论证不依赖数值验证或实证实验。`experiments/sign_law_check.py` 与 `experiments/r2_checks.py` 只用于核对代数与复现文献中的数字，不作为定理证据（`r2_checks.py` 里的**区间算术**与**精确有理证书**是例外：它们是可复核的证书，不是拟合）。原 §6 的数值/实验材料已移至 `experiments/HISTORICAL-VERIFICATION.md`，仅为历史记录。

本目录研究 GRPO 的收敛性，主线是**一条符号律 / 三分定理 + 一条真实成本界 + 少量精确常数**（2026-11 按 `reviews/review-r1.md`、`review-r2.md`、`review-r3.md` 三轮重构；第三轮以**改错与降级**为主，见 `report.md` 的定理 13.5 与注 17.8-A0）。

入口：

- **最终报告**：`report.md`。§1 主定理（符号律、三分、边界动力学、安全锥、$\delta_{\rm hull}$ 字典）；§2 真实成本（样本均值恒等式 / 位置模型 van Trees / 角度分辨率）；§3 退化特例与精确常数（含**样本 std 的迁移** §3.8）；§4 修复与三条短件；§5 已移出主线的结果索引（1:1 落点）；§6 局限；§7 与已有工作的关系；§8 数值常数、DAG 与脚本。
- **证明**：
  - `proof/11-sign-law.md` — **主定理**：进度恒等式、符号律（等尺度 / $K=2$ 阈值 / $K\ge3$ 开集 / **等角池闭式判据**）、四分定理、**两项离散界**、显式有理数证书 $Q=-29/100$、零 drift 集的**开性**（$K\ge|A|$）。
  - `proof/12-statistical-resolution.md` — **真实成本**：drift 幅度 $\Theta(\delta^p)$ vs 噪声 $\Theta(1)$ ⇒ 方向分辨率 $N=\Theta(\delta^{-2p})$；**明确不是逐实例下界**（pool 已知时零方差估计量存在）；van Trees 只对位置族；$\Delta$ 族指数 $\Delta^{-2}$。
  - `proof/13-boundary-dynamics.md` — **边界动力学**：**定理 13.7**（正性判据刻画 $J$ 的单调性而非极限点 ⇒ 结构上无法排除顶点）、**定理 13.9′**（$120^\circ$ 池的无条件全局收敛）、**定理 13.10**（任意 $|A|,K$ 的吹起）；$\sigma_q=\Theta(\sqrt\varepsilon)$、正确的球面吹起（横截流 $\ne$ replicator）、径向指数 $\Lambda=\langle y,h\rangle+\langle y^2,h\rangle$、$t^{-2}$ 收敛率、$|A|=2$ 的完整 $\omega$-极限定理、顶点吸引判据（第三轮**撤回**了"正支不收敛到次优顶点"）、$|A|=3$ 实例在 $e_0$ 邻域内的 $139.400/t^2$ 速率（条件定理）。
  - `proof/14-safety-cone.md` — **安全锥**：$S\succeq0\iff M-D_tMD_t\succeq0$、谱/Gershgorin/$K=3$/余正定四个判据、随机球面方向的指数小概率界、margin 的两个正交方向。
  - `proof/15-sample-bias.md` — **样本 std 的迁移**：逐路径恒等式（**只在均匀 $\pi$ 非负**，非均匀反例 $-597/722$）、"置换 $\times$ 缩放"下的符号迁移定理、有限 $G$ 三项偏置展开、$G=3$ 的精确有理反例。
  - `proof/16-reductions.md` — **三条短件**：Trajectory-Level Reduction（bandit 模型精确覆盖 LLM outcome-reward GRPO）、成本轴重述、非可积性注。
  - `proof/99-archive.md` — **已移出主线**的条目（原样保留 + 移出理由 + 旧编号对照）；不是删除。
  - `proof/01`–`10` — 模型、单 prompt 估计量、带偏差 SA、clipping、bandit landscape、反例、主定理组装、镜像族技术库、非保守性、批量共振（支撑/已归档）。
- **核对脚本**：`experiments/sign_law_check.py`（第一轮；其 $G=6$ 行有已知浮点 bug，见 `proof/11` §11.5.3）、`experiments/r2_checks.py`（第二轮，精确有理 + 区间算术）。
- **验证脚本**：`experiments/r4_checks.py`（**第四轮，当前版本**；`report.md` 与 `proof/*` 中**每一个**数字都由它的 stdout 生成，输出存 `experiments/r4_checks.out`；文件头写明三处归一化约定）。`experiments/r3_checks.py` 保留原样作为第三轮记录（其 §A5 的 $h$ 漏了 $\kappa_G=1-1/G$，这就是第三轮 $\Lambda$ 差 $3/2$ 倍的根因）。
- **审查与回应**：`reviews/review-r1.md`、`reviews/response-r1.md`、`reviews/review-r2.md`（第二轮审稿）、`reviews/sage-a1.md`（更强模型的裁决；其中吹起流、偏离展开、$K=3$ 行列式三处被本文反驳）。
- **独立探索路径**：`paths/path-A.md` … `path-G.md`。

## 一句话结论

设 $K$ 个 prompt 共享 tabular softmax、per-prompt 权重为 population std $w_q=1/\sigma_q$（$\sigma_q=\mathrm{sd}_\pi(r_q)$），记 $v_q=\Pi r_q/\|\Pi r_q\|_\pi$、$\langle x,y\rangle_{\pi^2}=\sum_a\pi_a^2x_ay_a$。则期望 drift 与真实梯度的内积精确等于一个**不定二次型**

$$
\frac{\mathrm dJ}{\mathrm dH}=\Bigl(1-\frac1G\Bigr)\sum_{q,r}\mu_q\mu_r\,\sigma_q\,\langle v_q,v_r\rangle_{\pi^2},
$$

并且：**(i)** 等尺度时它 $\ge0$——病态的必要条件是**尺度异质**；**(ii)** $K=2$ 时负性 $\iff$ 尺度与权重反序**且**两方向近对径；**(iii)** $K\ge3$ 时负集有非空内部，$|A|=3,K=3$ 的 $120^\circ$ 实例给精确 $Q=-\frac{29}{100}(1-\frac1G)$、$\cos_\pi=-0.681$；**(iv)** 等角池有闭式判据 $Q=(1-\frac1G)\frac{K}{(K-1)|A|}\sum_q\mu_q\sigma_q(\mu_q-\frac1K)$。**四分**：$Q>0$ 单调前进 / $Q=0$ 时 $\dot J=0$ 但只有 $\mathbb E[g]=0$（$0\in\operatorname{conv}\{v_q\}$，$K\ge|A|$ 时是**开**条件）才精确停滞 / $Q<0$ 开集反学习 / $Q>0$ 但 $Q/\|\nabla J\|^2\to0$ 的退化带（增速由 $\delta_{\rm hull}$ 控制）。**边界**：$|A|=2$ 时符号律完全决定 $\omega$-极限（最优 vs **最差**顶点）；$e_a$ 被吸引 $\iff$ 约化流有稳定平衡 $y^\star$ 且 $\Lambda(y^\star)>0$；$|A|=3$ 的 $120^\circ$ 反例在 $e_0$ 邻域内 $1-\pi_0\sim139.400/t^2$（**条件定理**；全局收敛只有数值，第三轮撤回"正支排除次优顶点"）。**安全**：$S\succeq0\iff M-D_tMD_t\succeq0$ 给出谱/Gershgorin/余正定判据；随机球面下 $d\gtrsim K/c_0^2$（标准矩阵集中，第三轮替换了自设的 $K^2$）。**成本**：归一化把 drift 压到 $\Theta(\delta^p)$ 而噪声保持 $\Theta(1)$，故方向分辨率需 $N=\Theta(\delta^{-2p})$（**这是方差恒等式 + 角度分辨率的合成，不是逐实例下界**；旧稿的 $H=\Omega(1/\delta)$ 已被降级）。**样本 std**：逐路径恒等式只在均匀 $\pi$ 非负；对称结构下符号对所有 $G$ 成立，一般情形有 $O(1/G)$ 偏置且存在 $G=3$ 的精确反例。**不声称**：minimax 最优性、逐实例估计下界、"全局收敛到 $J^*$"、样本 std 与 population std 恒同号、对"标准 RLVR 二值 reward"的结论、global-std 在实践中更优。

## 验证方式（纯理论）

理论正确性由 `proof/` 中每个定理的完整推导与 `paths/SYNTHESIS-NOTES.md` 的独立复核保证。`experiments/sign_law_check.py` 是**核对脚本**（随机实例上验证恒等式到 $10^{-16}$、精确枚举有限 $G$、复现 `review-r1` §7 的数字），输出在 `experiments/sign_law_check.out`；它不构成任何定理的证据。

## 函数逼近（FA）推广交付索引

- **总报告**：[`FA_REPORT.md`](FA_REPORT.md)（含 Tabular → FA 逐条覆盖映射表、各模块主要定理、诚实开放边界、文献定位与可复现性总表）
- **证明文件**：
  - [`proof/21-general-param.md`](proof/21-general-param.md)（定理 21.1–21.3：一般参数化符号律、二值反学习与异策略非保守性）
  - [`proof/24-fa-trichotomy-sample-bias.md`](proof/24-fa-trichotomy-sample-bias.md)（定理 24.1–24.4：FA 三岔、有效秩余维、NPG 逐路径进度、$O(1/G)$ 展开与群等变符号迁移）
  - [`proof/25-fa-boundary-blowup.md`](proof/25-fa-boundary-blowup.md)（定理 25.1–25.4：平滑 FA 吹起 ODE、异质 Margin 幂律谱、正性失明与 State-Tied 序列分解）
  - [`proof/26-fa-basins-cones.md`](proof/26-fa-basins-cones.md)（定理 26.1–26.3, 推论 26.3a：特征预处理全图盆地、普适 $(H)$ 障碍、B&B 空隙恢复、任意 $(K,d)$ 二元坍缩锥、Poisson $1/G$ 标度与异偏置上下文全图盆地）
  - [`proof/27-fa-finite-g-stochastic.md`](proof/27-fa-finite-g-stochastic.md)（定理 27.1–27.3：FA 有限 $G$ 样本 std $3/2\to 2$ 退化、超越 $(H)$ 的 $K$-无关整片盆地、W2.5′ 随机吹起与 $d$-维线性 logistic 精确归约）
  - [`proof/28-fa-statistical-minimax.md`](proof/28-fa-statistical-minimax.md)（定理 28.1–28.2：$|A|$-无关且 $G$-无关方差界、高维分辨率与 $d$-维 Assouad Minimax 下界）
  - [`goal/proof/w4-c2-extensions.md`](goal/proof/w4-c2-extensions.md)（推论 W4.1a：一般参数无记忆更新冻结导致 $\alpha>1$ 分布收敛不可能性）
- **一键校验**：`python3 experiments/r36_fa_verify_all.py`（依次运行 `r28`, `r31`–`r35`, `r17_dag.py`，校验 FA 依赖拓扑无环、小数实证与全部 9 个冻结 `goal/` 文件 MD5）

## 无限状态/上下文空间、先验充要判据与正向随机收敛主定理扩展索引

- **总报告**：[`INFINITE_APRIORI_REPORT.md`](INFINITE_APRIORI_REPORT.md)（含无限空间推广、九类中间过程假设先验化对照表、反学习充要/最小见证判据与第三部分正向随机收敛主定理）
- **证明文件**：
  - [`proof/29-infinite-sign-law-apriori-iff.md`](proof/29-infinite-sign-law-apriori-iff.md)（定理 29.1–29.12：可分 Hilbert 与一般可测空间算子符号律、两类无限状态 MDP、$|\mathcal Q|$-无关紧 CV ReLU 充要阈值、反学习五重充要刻画、最小有限见证 $K_{\min}=r_{\rm eff}+1$、零 $\theta$ 先验锥/无穷远射线符号律、纯二值 $G\in\{2,3\}$ 精确免疫 vs $G\ge 4$ 相变与连续高斯/均匀解析相图）
  - [`proof/30-positive-stochastic-rates-infinite-context.md`](proof/30-positive-stochastic-rates-infinite-context.md)（引理/定理 30.1–30.11：无限上下文小批量 $B$ 的 $\alpha>1$ 普适不可能性、样本 std 固定步长零噪声地板超鞅性与非渐近双侧 $\Theta(1/(\eta\sqrt{G-1}\,n))$ 包络、衰减步长总体 std 最优率 $\Theta(n^{-1})$ 统一、无限连续上下文三档间隔尾速率谱 $\Theta(t^{-1})/\Theta((\log t)^\nu/t)/\Theta(t^{-\nu/(\nu+2)})$ 与全局非渐近驻点界）
  - [`proof/31-apriori-assumptions-infinite-basins-rkhs.md`](proof/31-apriori-assumptions-infinite-basins-rkhs.md)（引理/定理 31.1–31.13：九类中间假设全面先验化、NPG 全空间免球界、Lindeberg 条件 `(L)` 充要三分、对称池 SOS 恒等式与精确代数上确界 $\gamma_\infty=\sqrt{\frac{15+7\sqrt{7}}{32}}$、不可数分簇上下文尺度擦除盆地与 $\theta(0)=0$ 先验判据、无穷维 RKHS $\mathcal H_k$ 核积分符号律与免 $\mathcal U_{\rm col}$ 连续二元坍缩）
- **一键校验**：`python3 experiments/r40_infinite_apriori_verify_all.py`（依次执行 `r36_fa_verify_all.py` 与 `r37`–`r39`，校验新旧全部 DAG 拓扑无环、冻结文件 MD5 与报告小数逐字对齐）

## Lean 4 (`v4.35.0` + Mathlib4) 全仓库机器形式化交付索引

- **工程目录与总览**：[`lean/README.md`](lean/README.md)（共 **16,281 行** Lean 4 代码、**171** 个形式化定义/结构、**339** 条公开定理与引理，**0 `sorry`、0 `admit`、0 自定义 `axiom`**）
- **顶层入口与八大形式化模块**：
  - [`lean/GRPO.lean`](lean/GRPO.lean) & [`lean/GRPO/Prelude.lean`](lean/GRPO/Prelude.lean)（顶层汇总与公共算子基础）
  - [`lean/GRPO/SignLaw.lean`](lean/GRPO/SignLaw.lean)（群组基线漂移、Tabular/PSD/Bochner 符号律、$120^\circ$ 证书、等角池闭式律、离散两项界与两类无限状态 MDP）
  - [`lean/GRPO/SafetyCone.lean`](lean/GRPO/SafetyCone.lean)（双曲合同惯性恒等式、谱/Gershgorin/余正定判据、$|\mathcal Q|$-无关积分 CV 安全界与最小有限见证 $K_{\min}(d)=d+1$）
  - [`lean/GRPO/SampleBias.lean`](lean/GRPO/SampleBias.lean)（FA 逐路径协方差恒等式与 NPG 非负性、有限 $G$ 四指标协方差、群等变符号迁移、$G=3$ 反转证书、二值 RLVR $G\in\{2,3\}$ 精确免疫相变与 $K=2$ 指数坍缩带）
  - [`lean/GRPO/BoundaryBasins.lean`](lean/GRPO/BoundaryBasins.lean)（边界吹起与正性判据结构性失明、one-hot 显式 Lyapunov 下降、无界尺度擦除、对称池 SOS 恒等式、$\gamma_\infty=\sqrt{\frac{15+7\sqrt 7}{32}}<\sqrt{1.05}$ 紧化与特征预处理全图盆地）
  - [`lean/GRPO/StochasticRates.lean`](lean/GRPO/StochasticRates.lean)（无限上下文小批量冻结界与 $\alpha>1$ 测度论自相似不可能性、残差全局 Hessian 界、`(P)` 噪声地板 vs `(S)` 零地板真超鞅、非渐近双侧 $\Theta(1/(\eta\sqrt{G-1}\,n))$ 随机期望夹逼界、$\beta^\star=\frac12$ 最优衰减率统一、Tsybakov 尾次线性幂律与全局驻点界）
  - [`lean/GRPO/StatisticalMinimax.lean`](lean/GRPO/StatisticalMinimax.lean)（$|\mathcal A|$-无关与 $G$-无关逐路径 Cauchy–Schwarz 界与 Fisher 迹上界、镜像分辨率与临界步长、离散 Pinsker 与 $d$-维 Assouad 超立方体 Minimax 下界及值差距分离）
  - [`lean/GRPO/AprioriAssumptions.lean`](lean/GRPO/AprioriAssumptions.lean)（Popoviciu 跨度界与 NPG 全空间免球先验梯度相关性、双采样先验圆锥紧充要阈值、KL 紧球半径与先验 PL、Lindeberg 调和发散引理、无穷维高斯/余弦 RKHS 反学习见证与免 $\mathcal U_{\rm col}$ 全局二元坍缩）
- **一键内核级公理审计**：`python3 experiments/r41_lean_verify_all.py`（执行 `lake build` 并对全部 339 条公开定理逐一运行 Lean 4 内核 `#print axioms` 校验，存档于 [`experiments/r41_lean_verify_all.out`](experiments/r41_lean_verify_all.out)）
