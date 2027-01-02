# Lean 4 (`v4.35.0` + Mathlib4) 全仓库形式化验证套件

本目录提供 `grpo-convergence-dynamics` 全仓库（涵盖 Tabular 主报告 `report.md`、函数逼近总报告 `FA_REPORT.md`、`goal/` 有限 $G$ 随机动力学交付包，以及无限状态/上下文空间、纯先验充要判据与正向随机收敛主理论 `INFINITE_APRIORI_REPORT.md`，对应 `proof/11`–`proof/31` 与 `goal/proof/w1`–`w4`）的 **100% 零 `sorry`、零自定义 `axiom` 机器形式化验证**。

## 规模与内核审计统计

由内核审计脚本 [`../experiments/r41_lean_verify_all.py`](../experiments/r41_lean_verify_all.py)（输出存档 [`../experiments/r41_lean_verify_all.out`](../experiments/r41_lean_verify_all.out)）自动对全部公开定理执行 Lean 4 内核 `#print axioms` 审计：

| Lean 4 模块文件 | 代码行数 | 定义/结构数 | 公开定理/引理数 | 覆盖的原仓库证明模块 | 内核公理审计 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| [`GRPO/Prelude.lean`](GRPO/Prelude.lean) | 114 | 10 | 8 | 公共算子：$\kappa_G=1-1/G$、概率单纯形、策略方差/标准差、双曲标度 $\tau(\kappa)$ | 0 `sorryAx` |
| [`GRPO/SignLaw.lean`](GRPO/SignLaw.lean) | 1,644 | 20 | 58 | `proof/11, 16, 21, 24, 29`：群组基线漂移、Tabular/PSD 符号律二次型、$120^\circ$ 有理证书、等角池闭式律、离散两项 Euler 界、一般概率空间 Bochner 协方差分解、两类无限状态 MDP（结局对消 + 鞅正交 + 折扣 MDP 10 倍价值放大反学习） | 0 `sorryAx` |
| [`GRPO/SafetyCone.lean`](GRPO/SafetyCone.lean) | 1,648 | 11 | 33 | `proof/14, 21, 29`：双曲合同惯性恒等式、全空间半正定 vs 正锥余正定分离反例、谱/扰动/Gershgorin/$K=2,3$/单纯形余正定判据、$|\mathcal Q|$-无关积分 CV 安全界、正则 $(d+1)$-单纯形最小有限见证紧性定理 $K_{\min}(d)=d+1$ | 0 `sorryAx` |
| [`GRPO/SampleBias.lean`](GRPO/SampleBias.lean) | 2,645 | 50 | 59 | `proof/15, 21, 24, 26, 29`：普适 FA 逐路径协方差恒等式、NPG 可实现非负性与三项有理分离证书、有限 $G$ 四指标协方差恒等式、群等变符号迁移、两套 $G=3$ 符号反转证书、二值 RLVR $G\in\{2,3\}$ 精确全局免疫相变与 $G=4$ 畸变开启、$K=2$ 指数坍缩带 | 0 `sorryAx` |
| [`GRPO/BoundaryBasins.lean`](GRPO/BoundaryBasins.lean) | 2,805 | 32 | 24 | `proof/13, 17, 20, 22, 25, 26, 31`：顶点球面吹起与正性判据 $Q\ge c\|\nabla J\|^2$ 的结构性失明、$120^\circ$ 池坏顶点负发散、one-hot 平衡充要判据与显式 Lyapunov 下降、无界尺度函数 $R(q)$ 擦除、对称池 SOS 恒等式、精确代数常数链 $\frac{7}{4\sqrt 3}<\sqrt{\frac{15+7\sqrt 7}{32}}<\sqrt{1.05}$、特征预处理全图盆地与 $\theta(0)=0$ 闭式阈值 | 0 `sorryAx` |
| [`GRPO/StochasticRates.lean`](GRPO/StochasticRates.lean) | 2,244 | 3 | 46 | `goal/w1..w4, proof/27, 30`：无限上下文小批量 $B$ 的 Jensen–Bernoulli 冻结界与 $\alpha>1$ 自相似测度论不可能性、超越 $(H)$ 的 $K$-无关样本 std 盆地、全局残差 Hessian 算子界、`(P)` 噪声地板弹升下界 vs `(S)` 零地板真超鞅、离散 Riccati 与非渐近双侧 $\Theta(1/(\eta\sqrt{G-1}\,n))$ 随机期望夹逼界、衰减步长 $\beta^\star=1/2$ 最优率统一、Tsybakov 尾次线性幂律 $O(n^{-\nu/(\nu+2)})$ 与全局非渐近驻点界 | 0 `sorryAx` |
| [`GRPO/StatisticalMinimax.lean`](GRPO/StatisticalMinimax.lean) | 2,051 | 34 | 63 | `proof/12, 16, 18, 23, 28`：$|\mathcal A|$-无关与 $G$-无关逐路径 Cauchy–Schwarz 范数界与 Fisher 迹二阶矩界、镜像族信号压缩与临界步长 $\eta_{\max}$、单步相邻 KL 精确上界、从头证明的离散Pinsker 不等式与 $d$-维 Assouad 超立方体风险下界（Hamming $\ge d/4$、值差距 $\ge (c-1)/16$）及 Global-Std 并集界匹配上界 | 0 `sorryAx` |
| [`GRPO/AprioriAssumptions.lean`](GRPO/AprioriAssumptions.lean) | 3,120 | 11 | 48 | `proof/29, 31`：Popoviciu 方差跨度界与 NPG 全空间免参数球先验梯度相关性主定理、双采样对称化与先验圆锥紧充要阈值 $\tau(\kappa)\tan\vartheta\le 1$、KL 正则紧水平集球半径、相容转移先验 PL、Lindeberg 调和级数 Cauchy–Schwarz 发散引理、无穷维 RKHS 高斯 RBF（二重 Lebesgue 积分）与余弦 Mercer 反学习见证、逆耦合坐标速度与免 $\mathcal U_{\rm col}$ 全局二元坍缩定理 | 0 `sorryAx` |
| **合计（含入口 [`GRPO.lean`](GRPO.lean)）** | **16,281** | **171** | **339** | **全仓库理论支柱 100% 覆盖** | **仅标准公理 `{Classical.choice, Quot.sound, propext}`** |

## 构建与复现指南

确保已安装 [`elan`](https://github.com/leanprover/elan)（工具链版本由 [`lean-toolchain`](lean-toolchain) 自动锁定为 `leanprover/lean4:v4.35.0`，依赖由 [`lake-manifest.json`](lake-manifest.json) 精确锁定）：

```bash
cd lean
lake exe cache get   # 拉取预编译 Mathlib4 缓存（首次构建推荐）
lake build           # 编译全部 8 个 GRPO 形式化模块（0 warnings, 0 errors）
```

在仓库根目录运行全自动内核公理审计脚本（校验全库 `lake build`、源码零 `sorry`/`admit`/`axiom` 以及全部 339 条公开定理的 `#print axioms` 输出）：

```bash
python3 experiments/r41_lean_verify_all.py
```
