# 31. 中间过程假设的彻底先验化、不可数无限上下文反学习盆地与无穷维 RKHS 动力学

> **定位与原则**：本文档针对 `grpo-convergence-dynamics` 项目（不修改原仓库任何文件）完成三项核心理论闭环：
> 1. **全面审计并彻底消除中间过程假设（§1）**：系统梳理原项目第一部分（Tabular 主报告与随机吹起模块 `proof/03,05,07,11,12,13,14,17,20,22` 及 `goal/w2–w4`）与第三部分（函数逼近总报告 `FA_REPORT.md` 及 `proof/21,24,25,26,27,28`）中全部依赖轨迹/中间状态量的假设，建立逐条对照映射表，并给出仅依赖训练前模型原语 $\mathfrak P=(\mathcal Q,\mu,\mathcal A,\nu,\phi\text{ 或 }k,b,r,\theta_0,G,B,\eta,\delta,\beta,P)$ 的**纯先验充分/充要判据与严格证明**；
> 2. **不可数无限上下文空间 $(\mathcal Q,\mu)$ 上的异质反学习盆地与 $\sqrt{1.05}$ 精确紧化（§2）**：通过精确平方和（SOS）分解与一维极值归约，证明对称竞争池上 $M_\Lambda(\mu)\equiv\|\mu_{-0}\|_2$ 零间隙恒成立（一举关闭 `proof/17` §17.4 对 $M\ge 4$ 的遗留未证问题），给出任意 $M\ge 3$ 的精确最坏比值常数 $\gamma_\star(M-1)$（$M=3$ 闭式为 $\frac{7}{4\sqrt 3}\approx 1.010363$，全维上确界闭式为 $\gamma_\infty=\sqrt{\frac{15+7\sqrt 7}{32}}\approx 1.023478<\sqrt{1.05}$）及零优化先验分布感知因子 $\Gamma_{M-1}(\theta_\mu)$；将 `proof/26` 定理 26.1/26.3 与 `proof/27` 定理 27.2 完整推广至不可数无限上下文空间 $\mathcal Q=\bigsqcup_{c\in\mathcal A}\mathcal Q_c$（含任意可测无界悬殊奖励尺度 $R(q)>0$、特征微扰 $\Delta_\phi$ 与偏置微扰 $\Delta_b$），确立标准零初值 $\theta(0)=0$ 直接落入坏盆地的纯先验条件，并严格证明 $\Delta_\phi>0$ 在无界 $\mathbb R^d$ 上的内点反学习平衡分岔与有界球/投影捕获壳；
> 3. **无穷维再生核希尔伯特空间（RKHS）非参数流与无限上下文/动作二元坍缩（§3）**：推导乘积核 $k=k_{\mathcal Q}\otimes k_{\mathcal A}$ 无穷维 $\mathcal H_k$ 上的精确 Fréchet 策略梯度流与 $L^2(\mu)$ 符号律积分算子，证明解耦/零带宽极限 $\ell\to 0^+$ 的无反学习性质，给出正平滑宽度下开集反学习的纯先验核积分判据及两个精确闭式解析实例（高斯 RBF 核与无穷级数余弦/Sobolev Mercer 核）；同时将定理 26.2 推广至无限动作空间 $(\mathcal A,\nu)$ 与连续无穷上下文分布，证明 $r=2$ 对角占优相变边界 $|(G_\Psi)_{12}|\lessgtr\min((G_\Psi)_{11},(G_\Psi)_{22})$ 的充要锐利性，并给出从 $\theta(0)=0$ 与 $\theta^\star_J$ 出发必然坍缩的纯先验原语不等式。
>
> **可复核验证说明**：全文所有符号恒等式、50 位外向舍入区间证书（`mpmath.iv`）、随机压力测试与 ODE/PDE 数值核验均由同目录脚本 [[`experiments/r39_apriori_basins_rkhs.py`](../experiments/r39_apriori_basins_rkhs.py)](./verify_p3.py) 生成并存档于 [[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out)](./verify_p3.out)（退出码 `0`）。所有数值仅用于交叉核验或区间算术认证，不替代任何解析证明步骤。

---

## 31.0 模型原语（Purely A Priori Primitives）定义

为严格区分“训练前可直接计算的先验原语”与“依赖未知轨迹演化或中间策略状态的假设”，固定如下原语元组
$$
\mathfrak P := \bigl(\mathcal Q,\Sigma_{\mathcal Q},\mu,\ \mathcal A,\Sigma_{\mathcal A},\nu,\ \phi\ (\text{或核 }k),\ b,\ r,\ \theta_0,\ G,\ B,\ \eta,\ \delta,\ \beta,\ P,\ R_\Theta\bigr):
$$
1. **上下文与动作空间**：$(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为任意概率空间（允许不可数无限集，如连续统 $\mathcal Q=[0,1]$ 或 $[-1,1]$）；$(\mathcal A,\Sigma_{\mathcal A},\nu)$ 为有限动作集（基数 $|\mathcal A|=M<\infty$，配计数测度）或一般可测动作空间（配有限参考测度 $\nu(\mathcal A)=1$）。
2. **策略参数化原语**：
   - **参数化特征模型（$\theta\in\mathbb R^d$）**：条件策略 $\pi_\theta(a\mid q)=\frac{\exp(\langle\theta,\phi(q,a)\rangle+b(q,a))}{\sum_{a'\in\mathcal A}\exp(\langle\theta,\phi(q,a')\rangle+b(q,a'))}$，其中特征上界 $B_\phi:=\sup_{q,a}\|\phi(q,a)\|_2<\infty$、特征半跨度 $R_\phi:=\frac12\sup_{q,a,a'}\|\phi(q,a)-\phi(q,a')\|_2\le B_\phi$、偏置上界 $\Delta_b:=\sup_{q,a}|b(q,a)|<\infty$，预条件矩阵 $P(\theta)\in\mathbb S_+^d$（如自然策略梯度 $P(\theta)=F(\theta)^\dagger$ 或满足先验谱界 $p_- I_d\preceq P(\theta)\preceq p_+ I_d$ 的对称正定矩阵），初值 $\theta_0\in\mathbb R^d$，以及紧参数球半径 $R_\Theta\in(0,\infty]$（投影流、KL 正则化水平集或无界全空间 $R_\Theta=\infty$）。
   - **非参数无穷维 RKHS 模型（$f\in\mathcal H_k$）**：乘积正定核 $k((q,a),(q',a'))=k_{\mathcal Q}(q,q')k_{\mathcal A}(a,a')$，先验核上界 $\sup_q k_{\mathcal Q}(q,q)\le\kappa_{\mathcal Q}^2<\infty$、$\sup_a k_{\mathcal A}(a,a)\le\kappa_{\mathcal A}^2<\infty$，条件密度 $\pi_f(a\mid q)=e^{f(q,a)}/\int_{\mathcal A}e^{f(q,a')}\mathrm d\nu(a')$，初值 $f_0\in\mathcal H_k$（标准零初值为 $f_0\equiv 0$）。
3. **奖励与采样超参原语**：可测奖励 $r:\mathcal Q\times\mathcal A\to\mathbb R$，定义逐上下文先验半跨度 $R_{\rm span}:=\frac12\operatorname*{ess\,sup}_{q\in\mathcal Q}(\sup_a r(q,a)-\inf_a r(q,a))$、均匀动作方差下界 $v_{r,\min}:=\operatorname*{ess\,inf}_{q\in\mathcal Q}\operatorname{Var}_{a\sim\mathrm{Unif}(\mathcal A)}(r(q,a))$、最优动作回报间隙 $\Delta_{\rm gap}:=\operatorname*{ess\,inf}_{q\in\mathcal Q}\min_{b\ne a^\star(q)}(r(q,a^\star(q))-r(q,b))$ 及边界回报隔离度 $\Delta_{\min}^{\rm prior}:=\operatorname*{ess\,inf}_{q\in\mathcal Q}\min_{b\ne a^\star(q)}|r(q,a^\star(q))-r(q,b)|$；组大小 $G\ge 2$（记 $\kappa_G:=1-\frac1G$），每步上下文批大小 $B\ge 1$（或全期望流 $B=\infty$），步长 $\eta>0$，标准差平滑项 $\delta\ge 0$，KL 正则系数 $\beta\ge 0$。

凡仅由上述 $\mathfrak P$ 通过显式代数式、有限维已知单纯形极值或已知先验积分在训练开始前直接决定的条件，称为**纯先验（Purely A Priori）条件**。

---

## 31.1 原项目中间过程假设全面审计与纯先验化定理（问题 1）

### §1.1 第一部分至第三部分中间过程假设审计与纯先验判据对照总表

下表系统梳理原报告第一部分（Tabular 主报告 `report.md`、`proof/03–22` 及随机分析 `goal/w2–w4`）与第三部分（函数逼近总报告 `FA_REPORT.md`、`proof/21,24–28`）中全部依赖轨迹或中间状态量的假设，并映射至本文严格证明的纯先验替代判据：

| 序号 | 原项目出处 | 原“中间过程 / 轨迹依赖”假设表述 | 为何非先验（隐含中间状态依赖） | 本文纯先验（仅依赖 $\mathfrak P$）替代判据与对应定理 | 充分 / 充要属性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **A1** | 第一部分 `proof/11` 定理 11.4(a)；第三部分 `proof/24` 定理 24.1(a) | 沿整条轨迹满足梯度相关条件 $Q^P(\theta(t))\ge c\|\nabla_\theta J(\theta(t))\|_P^2$（$c>0$） | $Q^P(\theta)=\kappa_G\iint \sigma_q(\theta)\langle u_q(\theta),u_{q'}(\theta)\rangle_P\mathrm d\mu\mathrm d\mu$ 依赖随轨迹演化的未知策略方差 $\sigma_q(\theta)$ 与动态特征协方差 $F_q(\theta)$ | **(i) NPG $P(\theta)=F(\theta)^\dagger$ + 全局线性可实现奖励** $r(q,a)=\langle\psi_\star,\phi(q,a)\rangle+c(q)$：全空间 $\mathbb R^d$ 上对人口 std 与任意有限 $G\ge 2$ 样本 std（含 $\delta=0$）无条件成立 $c_{\rm prior}=\frac{\kappa_G}{R_{\rm span}+\delta}$（**定理 31.1(b)**）；<br>**(ii) 有界球 $\Theta_R$ 上欧氏/PSD 流**：先验尺度比 $\kappa_{\rm prior}<K_{F,\rm prior}:=\bigl(\frac{\sqrt{\kappa_{F,\rm prior}}+1}{\sqrt{\kappa_{F,\rm prior}}-1}\bigr)^2$（**定理 31.1(c)**）；<br>**(iii) 一般非线性奖励先验边向量锥对齐** $\langle v_\star,\zeta_q(a,a')\rangle_P\ge(\cos\vartheta)\|\zeta_q(a,a')\|_P$：$\vartheta\le\frac{\pi}{4}$ 时全空间无条件成立，$\vartheta\in(\frac{\pi}{4},\frac{\pi}{2})$ 时当且仅当 $\tau(\kappa_{\rm prior})\tan\vartheta<1$（**定理 31.1(d)**） | (i)(ii) 纯先验充分；(iii) 在该锥–尺度类上**先验充要** |
| **A2** | 第一部分 `proof/05` 定理 5.7、`proof/07` 推论 7.8；第三部分 `proof/24` 定理 24.1(a)(iii) | 假设迭代轨迹留在紧集 $\Theta_0$ 内，且沿轨迹满足梯度支配（PL）$\|\nabla_\theta J(\theta)\|_P\ge\mu_{\rm gd}(J^\star-J(\theta)-\varepsilon_{\rm approx})_+^\alpha$ | 传统软最大 PL 常数依赖 $\inf_{t,q}\pi_{\theta(t)}(a^\star(q)\mid q)>0$ 及动态 Fisher 矩阵最小特征值，未从初值与原语闭合 | **(i) 紧球 $\Theta_R$（或 KL 正则先验强制有界球 $R_\Theta(\beta,\theta_0)$，引理 31.2）+ 近似线性可实现 $\|r-r_{\rm lin}\|_\infty\le\varepsilon_{\rm mis}$**：由 $\chi^2_\mu(\pi^\star\|\pi_\theta)$ 相容转移引理直接给出 $\alpha=1$ 先验界，当 $\varepsilon_{\rm mis}=0$ 且 $\Delta_{\rm gap}>0$ 时升级为 **$\alpha=\frac12$ 指数收敛界** $\mu_{\rm gd}^{\rm NPG}=\sqrt{\pi_{\min}^{\rm prior}\Delta_{\rm gap}}$、$\mu_{\rm gd}^{\rm Euc}=\pi_{\min}^{\rm prior}\sqrt{M\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})\Delta_{\rm gap}}$；<br>**(ii) 无界 $\mathbb R^d$ 上 NPG 流**：由 $J(\theta(t))\ge J(\theta_0)$ 单调性，当先验满足 $J(\theta_0)>J^\star-\mu_{\min}\Delta_{\rm gap}(1-p_0)$ 时全轨迹自动满足 $\alpha=\frac12$（**定理 31.3**） | 纯先验充分 |
| **A3** | 第一部分 `proof/20` 定理 20-A/B、`proof/22` 定理 22.2；第三部分 `proof/26` 定理 26.1 | 吹起边界面最小径向特征量 $(H_\Lambda):\ \min_{y\in\overline{\Delta_{M-2}}}\Lambda(y)>0$（或保守松弛 $\mu_0>\sqrt{1.05}\|\mu_{-0}\|_2$） | $\Lambda(y)$ 定义在吹起流极限横截单纯形上，高维非凸极值未化为闭式，且 $\sqrt{1.05}$ 掩盖了对称池零间隙与有限维真常数 | **(i) 对称竞争权重 $\mu_1=\dots=\mu_{M-1}$**：精确 SOS 恒等式证明 $M_\Lambda(\mu)\equiv\|\mu_{-0}\|_2$，即 $(H_\Lambda)\iff(H):\mu_0>\frac{1}{1+\sqrt{M-1}}$；<br>**(ii) 一般 $\mu$ 精确一维归约与无优化先验判据**：$\mu_0>\Gamma_{M-1}(\theta_\mu)\|\mu_{-0}\|_2$，其中 $\gamma_\star(2)=\frac{7}{4\sqrt 3}$、全维精确上确界 $\gamma_\infty=\sqrt{\frac{15+7\sqrt 7}{32}}<\sqrt{1.05}$（**定理 31.8**） | 对称族与最坏比值常数**先验充要（精确紧致）**；一般 $\Gamma_{M-1}(\theta_\mu)$ 为纯先验闭式充分 |
| **A4** | 第三部分 `proof/26` 定理 26.2(b) | 中间初值属于多维上水平坍缩锥 $\theta(0)\in\mathcal U_{\rm col}$ | 直接对中间势函数值 $\tilde J(\theta(0))$ 设条件，未给出 $\theta(0)=0$ 或 $\theta^\star_J$ 何时必然坍缩的原语刻画，且遗漏 $\theta(0)\notin\mathcal U_{\rm col}$ 仍全局坍缩的区域 | **(i) 非负特征内积 $(G_\Psi)_{jk}\ge 0$（任意 $r\ge 1$）或 $r=2$ 严格对角占优 $|(G_\Psi)_{12}|<\min((G_\Psi)_{11},(G_\Psi)_{22})$**：无需 $\mathcal U_{\rm col}$，从**一切** $\theta(0)\in\mathbb R^d$（含 $\theta(0)=0$ 与 $\theta^\star_J$）无条件全坐标坍缩；<br>**(ii) 任意 $r\ge 2, G_\Psi\succ 0$**：给出 $\theta(0)=0$ 的纯先验偏置/测度积分不等式与 $\theta^\star_J$ 的闭式下界 $z_{k,J}^{\rm lb}$ 判据，并证明 $|(G_\Psi)_{12}|>\min((G_\Psi)_{11},(G_\Psi)_{22})$ 时反向逃逸锥确实存在（**定理 31.13**） | $r=2$ 全局无初值坍缩判据**先验充要**；一般 $r$ 为纯先验闭式充分 |
| **A5** | 第一部分 `proof/20,22`；第三部分 `proof/26` 定理 26.1/26.3、`proof/27` 定理 27.2 | 初值策略已在坏顶点邻域内：$1-\pi_0(\theta(0))<\varepsilon_{\rm crit}$（隐含中间态初值） | 标准训练从零参数 $\theta(0)=0$ 出发，未说明何时零初值本身已落入前向不变反学习盆地 | **(i) 零初值 + 零基线偏置（均匀初始策略 $\bar\pi(0)\equiv\frac1M$）**：人口 std 下 $\mu_0>\frac{M+1}{M+1+2\sqrt{M-1}}$（如 $M=3$ 时 $\mu_0>2-\sqrt 2\approx 0.5858$），样本 std 下 $\frac{\mu_0}{\mu_{\max}}>1+\frac12 G\sqrt{G-1}(M-1)M^{G-2}$；<br>**(ii) 零初值 + 先验参考策略偏置 $b_0(a)$**：$\beta_{\rm prior}:=b_0(0)-\max_{b\ne 0}b_0(b)>\log\frac{(M-1)(1-\varepsilon_{\rm crit})}{\varepsilon_{\rm crit}}$，且共享 $b_0$ 对 $C_{\rm bias}$ 零惩罚（**定理 31.9, 31.10**） | 在盆地判据内**先验充要** |
| **A6** | 第一部分 `goal/w2` 命题 W2.4、引理 W2.5′；第三部分 `proof/27` 定理 27.3 | 抽象一步矩条件 `(H1)–(H3')`、路径界 `(H3''')`、动态系数 $g_n\in[g_-,g_+], K_n\in[K_-,K_+]$ 及横截紧内点假设 $y\in[\delta,1-\delta]$ | 在原证明中把一步漂移/方差上下界与远离单纯形边界 $y_b\ge\delta$ 作为过程假设直接输入 W2.5′ | **(i) 样本 std（`(S)` 类，任意 $r$ 含 one-hot）** 与 **(ii) 人口 std（`(P)` 类 + 先验回报隔离 $\Delta_{\min}^{\rm prior}>0$）**：无需 $y\in[\delta,1-\delta]$，在整张闭单纯形 $\overline{\Delta_{M-2}}$ 上直接由 $(B_\phi,\Delta_b,G,B,\mu,G_{\Phi_0},\Delta_{\min}^{\rm prior})$ 给出 $(g_\pm,K_\pm,C_3,C_\ell,C_j,C_{\rm sat})$ 的显式闭式公式（**定理 31.4**） | 纯先验充分（且指出 one-hot `(P)` 在 $\Delta_{\min}^{\rm prior}=0$ 时边界真奇点） |
| **A7** | 第一部分 `goal/w3` 定理 W3.6′ | 对数残差鞅自归一 CLT 的显式中间 Lindeberg 条件 `(L): \max_{i\le n}|\Delta M_i|=o_P(\sqrt{\langle M\rangle_n})` | $\Delta M_i$ 与二次变差 $\langle M\rangle_n$ 均是随机轨迹泛函，原报告声明衰减瞬态下未能由路径界验证 `(L)` | **(i) 样本 std（`(S)` 类，$\delta\ge 0$）**：由调和级数 Cauchy–Schwarz 引理严格证明 $\sum_{i=1}^n\frac{\varepsilon_i}{\varepsilon_i+\varepsilon_{\rm ceil}}=\Omega_P(\log n)\to\infty$，故非退化特征下 `(L)` **从纯先验原语无条件成立**；<br>**(ii) 平滑人口 std（$\delta>0$）**：紧球/镜像族上 $\langle M\rangle_n\asymp\eta^2 n$，`(L)` 无条件成立；<br>**(iii) 无平滑人口 std（$\delta=0$）**：严格证明纯死亡边界链上 $n\to\infty$ 时 `(L)` **恒失效**（比值保持 $\Theta_P(1)$），仅在先验扩散视界 $n\le c_0\eta^{-3/2}$ 内成立（**定理 31.5**） | 按估计量类别给出**先验充要分界** |
| **A8** | 第一部分 `proof/13`；第三部分 `proof/25` 定理 25.1 | 吹起展开非退化条件 `(H0): s_q(y_q)\ge c_\delta>0$ 沿轨迹成立 | $s_q(y_q)=(\sum_{b\ne a_q^\star}y_{q,b}\Delta_{q,b}^2)^{1/2}$ 依赖横截极限方向 $y_q$ | 全闭图一致成立 $\min_{y_q\in\overline{\Delta_{B_q}}}s_q(y_q)\ge c_\delta>0$ **当且仅当** 先验目标动作回报严格隔离 $\Delta_{\min}^{\rm prior}:=\operatorname*{ess\,inf}_q\min_{b\ne a_q^\star}|r(q,a_q^\star)-r(q,b)|>0$（此时 $c_\delta=\Delta_{\min}^{\rm prior}$）（**命题 31.6(a)**） | **先验充要** |
| **A9** | 第一部分 `proof/03`、`07` `(A8b)`、`12` 引理 12.1(b)；第三部分 `proof/28` 定理 28.1(b) | 单提示/全局尺度 $\kappa_n\in[\kappa_{\min},\kappa_{\max}]$、总体漂移全局 Lipschitz `(A8b)`、镜像协方差下界 $\lambda_{\min}(\Sigma_\delta|_{\operatorname{im}(F_0)})\ge c_->0$ | 原文将 `(A8b)` 与协方差正下界 $c_-$ 作为存在性或独立平滑假设引用 | **(i) $\delta>0$ 有界特征 Softmax**：全局漂移精确满足 $L_{\rm drift}^{\rm prior}=\frac{2R_{\rm span}B_\phi^2}{\delta}\bigl(6+\frac{4R_{\rm span}^2}{\delta^2}\bigr)$（直接证明 `(A8b)`，无需额外假设！）；<br>**(ii) 协方差非退化 $c_->0$**：在 $\Theta_R$ 上由组内经验配对下界直接给出纯先验 $c_-^{\rm prior}>0$（**命题 31.6(b),(c)**） | 纯先验充分 |

---

### §1.2 无限上下文线性/特征 Softmax 的先验 Fisher 夹逼与先验梯度相关性（定理 31.1）

考虑任意概率上下文空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$、有限动作集 $\mathcal A$（$|\mathcal A|=M\ge 2$）与条件特征 Softmax 策略 $\pi_\theta(a\mid q)=\frac{\exp(\langle\theta,\phi(q,a)\rangle+b(q,a))}{\sum_{a'}\exp(\langle\theta,\phi(q,a')\rangle+b(q,a'))}$（$\theta\in\mathbb R^d$），其中 $\sup_{q,a}\|\phi(q,a)\|_2\le B_\phi<\infty$，$\sup_{q,a}|b(q,a)|\le\Delta_b<\infty$。记逐上下文奖励均值 $J_q(\theta)=\mathbb E_{\pi_\theta}[r(q,a)]$、中心化奖励 $x_q(a;\theta)=r(q,a)-J_q(\theta)$、标准差 $\sigma_q(\theta)=\operatorname{sd}_{\pi_\theta}(r(q,\cdot))$、score $S_q(a;\theta)=\phi(q,a)-\mathbb E_{\pi_\theta}[\phi(q,\cdot)]$、逐上下文 Fisher 矩阵 $F_q(\theta)=\mathbb E_{\pi_\theta}[S_q(a;\theta)S_q(a;\theta)^\top]$ 及边缘 Fisher 矩阵
$$
F(\theta) := \int_{\mathcal Q} F_q(\theta)\,\mathrm d\mu(q) \in \mathbb S_+^d, \qquad J(\theta) := \int_{\mathcal Q} J_q(\theta)\,\mathrm d\mu(q).
$$
对给定紧球 $\Theta_R:=\overline{B}(\theta_0,R_\Theta)=\{\theta\in\mathbb R^d:\|\theta-\theta_0\|_2\le R_\Theta\}$（$0\le R_\Theta<\infty$），定义纯先验常数：
$$
L_{\max}^{\rm prior}(R_\Theta) := \operatorname*{ess\,sup}_{q\in\mathcal Q}\max_{a,a'\in\mathcal A}\Bigl[\langle\theta_0,\phi(q,a)-\phi(q,a')\rangle + b(q,a)-b(q,a') + R_\Theta\|\phi(q,a)-\phi(q,a')\|_2\Bigr] \le 2(\|\theta_0\|_2+R_\Theta)B_\phi + 2\Delta_b,
$$
$$
\pi_{\min}^{\rm prior} := \frac{1}{1+(M-1)e^{L_{\max}^{\rm prior}(R_\Theta)}},\qquad
\pi_{\max}^{\rm prior} := \frac{e^{L_{\max}^{\rm prior}(R_\Theta)}}{e^{L_{\max}^{\rm prior}(R_\Theta)}+M-1},\qquad
\bar\Sigma_\phi^{\rm unif} := \int_{\mathcal Q}\operatorname{Cov}_{a\sim\mathrm{Unif}(\mathcal A)}\bigl(\phi(q,a)\bigr)\,\mathrm d\mu(q),
$$
其中活跃特征差分子空间记为 $\mathcal V_\phi:=\operatorname{im}(\bar\Sigma_\phi^{\rm unif})$，其在 $\mathcal V_\phi$ 上的最小正特征值与最大特征值分别记为 $\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})>0$ 与 $\lambda_{\max}(\bar\Sigma_\phi^{\rm unif})\le B_\phi^2$。

**定理 31.1（无限上下文先验梯度相关性主定理）.** 在上述设定下（组大小 $G\ge 2$，$\kappa_G=1-\frac1G$，平滑参数 $\delta\ge 0$，人口 std 权重 $w_q(\theta)\in\{(\sigma_q(\theta)+\delta)^{-1},\,(\sigma_q(\theta)^2+\delta^2)^{-1/2}\}$）：

1. **(a)（先验策略界、标准差夹逼与 Fisher 矩阵 Loewner 夹逼）** 对一切 $\theta\in\Theta_R$ 与 $\mu$-a.e. $q\in\mathcal Q$，逐点成立：
   $$
   \pi_{\min}^{\rm prior}\le\pi_\theta(a\mid q)\le\pi_{\max}^{\rm prior}\quad(\forall a\in\mathcal A),\qquad
   \sigma_{\min}^{\rm prior}:=\sqrt{M\pi_{\min}^{\rm prior}v_{r,\min}} \le \sigma_q(\theta) \le R_{\rm span},
   $$
   $$
   M\,\pi_{\min}^{\rm prior}\,\bar\Sigma_\phi^{\rm unif} \;\preceq\; F(\theta) \;\preceq\; M\,\pi_{\max}^{\rm prior}\,\bar\Sigma_\phi^{\rm unif}, \qquad
   \kappa_{\rm cond}\bigl(F(\theta)|_{\mathcal V_\phi}\bigr) \le \kappa_{F,\rm prior}:=\frac{\pi_{\max}^{\rm prior}\,\lambda_{\max}(\bar\Sigma_\phi^{\rm unif})}{\pi_{\min}^{\rm prior}\,\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})}. \tag{1.1}
   $$
2. **(b)（自然策略梯度预条件 $P(\theta)=F(\theta)^\dagger$ 下的全空间无条件先验梯度相关性——覆盖人口 Std 与有限 $G$ 样本 Std）** 设奖励在特征空间上**全局线性可实现**，即存在共享未知真参数 $\psi_\star\in\mathbb R^d$ 与任意可测上下文基线函数 $c:\mathcal Q\to\mathbb R$ 使 $r(q,a)=\langle\psi_\star,\phi(q,a)\rangle+c(q)$（故 $R_{\rm span}\le\|\psi_\star\|_2 R_\phi<\infty$）。则在**整个无界参数空间 $\theta\in\mathbb R^d$**（无需任何参数球半径 $R_\Theta$ 限制，直至任意边界 $\varepsilon\to 0$）上精确成立恒等式：
   $$
   \bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2 = \int_{\mathcal Q}\sigma_q(\theta)^2\,\mathrm d\mu(q),\qquad
   Q_{\rm pop}^{F(\theta)^\dagger}(\theta) = \kappa_G\int_{\mathcal Q}w_q(\theta)\,\sigma_q(\theta)^2\,\mathrm d\mu(q), \tag{1.2}
   $$
   从而对**一切** $\theta\in\mathbb R^d$、**一切** $G\ge 2$ 与**一切** $\delta\ge 0$，人口 std 与**有限 $G$ 样本 std**（含无平滑 $\delta=0$！）同时满足纯先验梯度相关性：
   $$
   Q_{\rm pop}^{F(\theta)^\dagger}(\theta) \ge c_{\rm prior}^{\rm NPG}\,\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2,\qquad
   Q_{\rm samp}^{F(\theta)^\dagger}(\theta) \ge c_{\rm prior}^{\rm NPG}\,\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2,\qquad
   c_{\rm prior}^{\rm NPG} := \frac{\kappa_G}{R_{\rm span}+\delta} > 0. \tag{1.3}
   $$
3. **(c)（有界参数球 $\Theta_R$ 上欧氏 / 一般 PSD 预条件流的 Kantorovich–Sylvester 双曲先验判据）** 在 (b) 的可实现奖励 $r(q,a)=\langle\psi_\star,\phi(q,a)\rangle+c(q)$ 与预条件 $p_- I_d\preceq P(\theta)\preceq p_+ I_d$ 下，记 $\Theta_R$ 上有效权重先验下界 $w_{\min}^{\rm prior}:=(R_{\rm span}+\delta)^{-1}$、先验上界 $w_{\max}^{\rm prior}:=(\sigma_{\min}^{\rm prior}+\delta)^{-1}$（加法平滑）或 $(\sigma_{\min}^{\rm prior,2}+\delta^2)^{-1/2}$（二次平滑；对更一般的正尺度异质可实现奖励 $r(q,a)=\alpha(q)\langle\psi_\star,\phi(q,a)\rangle+c(q)$，$\alpha(q)\in[\alpha_{\min},\alpha_{\max}]\subset(0,\infty)$，只需将 $\alpha(q)$ 并入有效权重 $\tilde w_q(\theta):=\alpha(q)w_q(\theta)\in[\alpha_{\min}w_{\min}^{\rm prior},\,\alpha_{\max}w_{\max}^{\rm prior}]$），以及有效条件数 $\tilde\kappa_{F,\rm prior}:=\frac{p_+}{p_-}\kappa_{F,\rm prior}$。只要满足**纯先验尺度–条件数双曲不等式**：
   $$
   \kappa_{w,\rm prior}:=\frac{w_{\max}^{\rm prior}}{w_{\min}^{\rm prior}} \;<\; K_{F,\rm prior}:=\left(\frac{\sqrt{\tilde\kappa_{F,\rm prior}}+1}{\sqrt{\tilde\kappa_{F,\rm prior}}-1}\right)^2, \tag{1.4}
   $$
   则对一切 $\theta\in\Theta_R$ 严格成立
   $$
   Q^P(\theta) \;\ge\; c_{\rm prior}^{\rm PSD}\,\bigl\|\nabla_\theta J(\theta)\bigr\|_P^2,\qquad
   c_{\rm prior}^{\rm PSD} := \kappa_G\,\frac{K_{F,\rm prior}\,w_{\min}^{\rm prior} - w_{\max}^{\rm prior}}{K_{F,\rm prior} - 1} > 0. \tag{1.5}
   $$
4. **(d)（一般非线性奖励下无限上下文先验边向量锥对齐充要定理）** 对任意一般奖励 $r(q,a)$ 与常正定度规 $P\succ 0$，定义纯先验定向边向量 $\zeta_q(a,a'):=(r(q,a)-r(q,a'))(\phi(q,a)-\phi(q,a'))\in\mathbb R^d$。设存在先验单位方向 $v_\star\in\mathbb R^d$（$\|v_\star\|_P=1$）与半顶角 $\vartheta\in[0,\frac{\pi}{2})$ 使对 $\mu$-a.e. $q\in\mathcal Q$ 及一切满足 $r(q,a)\ne r(q,a')$ 的动作对 $(a,a')$ 均有 $\langle v_\star,\zeta_q(a,a')\rangle_P\ge(\cos\vartheta)\|\zeta_q(a,a')\|_P$。记权重区间 $[w_{\min}^{\rm prior},w_{\max}^{\rm prior}]$ 的尺度比 $\kappa:=w_{\max}^{\rm prior}/w_{\min}^{\rm prior}\ge 1$ 及双曲压缩因子 $\tau(\kappa):=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\in[0,1)$。则：
   - **当 $0\le\vartheta\le\frac{\pi}{4}$ 时**：对**全空间一切 $\theta\in\mathbb R^d$**（无需 $\Theta_R$ 有界球，允许 $\kappa=\infty$）恒有
     $$
     Q_{\rm pop}^P(\theta) \;\ge\; \frac{\kappa_G}{R_{\rm span}+\delta}\,\bigl\|\nabla_\theta J(\theta)\bigr\|_P^2; \tag{1.6}
     $$
   - **当 $\frac{\pi}{4}<\vartheta<\frac{\pi}{2}$ 时**：在全体满足该半顶角 $\vartheta$ 与权重区间 $[w_{\min}^{\rm prior},w_{\max}^{\rm prior}]$ 的无限上下文测度类中，$Q_{\rm pop}^P(\theta)>0$ 恒成立（当 $\nabla_\theta J(\theta)\ne 0$）**当且仅当**
     $$
     \tau(\kappa)\,\tan\vartheta < 1 \quad\Longleftrightarrow\quad \kappa < K_\vartheta:=\left(\frac{\tan\vartheta+1}{\tan\vartheta-1}\right)^2, \tag{1.7}
     $$
     且在此条件下精确紧致下界为 $Q_{\rm pop}^P(\theta)\ge\kappa_G\,\frac{K_\vartheta w_{\min}^{\rm prior}-w_{\max}^{\rm prior}}{K_\vartheta-1}\,\|\nabla_\theta J(\theta)\|_P^2$。

### 证明

**(a)** 对任意 $\theta\in\Theta_R$ 与 $a,a'\in\mathcal A$，logit 差满足 $f_\theta(q,a)-f_\theta(q,a')\le L_{\max}^{\rm prior}(R_\Theta)$，故 $\pi_\theta(a\mid q)=\bigl(1+\sum_{a'\ne a}e^{f_\theta(q,a')-f_\theta(q,a)}\bigr)^{-1}\ge\pi_{\min}^{\rm prior}$；同理将单一动作置为最大其余 $M-1$ 个动作置为最小并利用单调性得 $\pi_\theta(a\mid q)\le\pi_{\max}^{\rm prior}$。对任意实值函数 $Z:\mathcal A\to\mathbb R$，由方差极小刻画 $\operatorname{Var}_{\pi_\theta}(Z)=\min_{m\in\mathbb R}\sum_{a\in\mathcal A}\pi_\theta(a\mid q)(Z(a)-m)^2$：
- 下界：$\sum_a\pi_\theta(a\mid q)(Z(a)-m)^2 \ge \pi_{\min}^{\rm prior}\sum_a(Z(a)-m)^2$，对 $m\in\mathbb R$ 取极小即得 $\operatorname{Var}_{\pi_\theta}(Z)\ge M\pi_{\min}^{\rm prior}\operatorname{Var}_{\mathrm{Unif}}(Z)$；
- 上界：取 $m=\bar Z_{\rm unif}:=\frac1M\sum_a Z(a)$，则 $\operatorname{Var}_{\pi_\theta}(Z)\le\sum_a\pi_\theta(a\mid q)(Z(a)-\bar Z_{\rm unif})^2\le \pi_{\max}^{\rm prior}\sum_a(Z(a)-\bar Z_{\rm unif})^2 = M\pi_{\max}^{\rm prior}\operatorname{Var}_{\mathrm{Unif}}(Z)$。

令 $Z(a)=r(q,a)$ 并结合 Popoviciu 方差不等式 $\operatorname{Var}_{\pi_\theta}(r(q,\cdot))\le\frac14(\max_a r-\min_a r)^2\le R_{\rm span}^2$ 即得 $\sigma_{\min}^{\rm prior}\le\sigma_q(\theta)\le R_{\rm span}$。令 $Z(a)=\langle v,\phi(q,a)\rangle$（$\forall v\in\mathbb R^d$），注意到 $v^\top F_q(\theta)v=\operatorname{Var}_{\pi_\theta}(\langle v,\phi(q,\cdot)\rangle)$，对 $\mu$ 积分即得 Loewner 夹逼 (1.1) 及条件数上界 $\kappa_{F,\rm prior}$。

**(b)** 当 $r(q,a)=\langle\psi_\star,\phi(q,a)\rangle+c(q)$ 时，中心化奖励为 $x_q(a;\theta)=\langle\psi_\star,S_q(a;\theta)\rangle$，故：
1. $\sigma_q(\theta)^2=\mathbb E_{\pi_\theta}[(\psi_\star^\top S_q)^2]=\psi_\star^\top F_q(\theta)\psi_\star$，且 $\nabla_\theta J_q(\theta)=\mathbb E_{\pi_\theta}[S_q(S_q^\top\psi_\star)]=F_q(\theta)\psi_\star$，积分得 $\nabla_\theta J(\theta)=F(\theta)\psi_\star$；
2. 代入 Moore–Penrose 伪逆性质 $F(\theta)F(\theta)^\dagger F(\theta)=F(\theta)$ 得 $\|\nabla_\theta J(\theta)\|_{F(\theta)^\dagger}^2=\psi_\star^\top F(\theta)\psi_\star=\int_{\mathcal Q}\sigma_q(\theta)^2\,\mathrm d\mu(q)$；
3. 因为 $F(\theta)=\int_{\mathcal Q}F_q(\theta)\,\mathrm d\mu(q)$ 且每个 $F_q(\theta)\succeq 0$，若 $v\in\ker(F(\theta))$ 则 $\int_{\mathcal Q}v^\top F_q(\theta)v\,\mathrm d\mu(q)=0$，故对 $\mu$-a.e. $q$ 有 $v^\top F_q(\theta)v=0\implies F_q(\theta)v=0$，即 $\operatorname{im}(F_q(\theta))\subseteq\operatorname{im}(F(\theta))$（且对每条采样路径 $S_q(a_i;\theta)\in\operatorname{im}(F_q(\theta))\subseteq\operatorname{im}(F(\theta))$，$\mu$-a.e.）。因此正交投影算子 $\Pi_{\operatorname{im}(F(\theta))}=F(\theta)F(\theta)^\dagger$ 满足 $F(\theta)F(\theta)^\dagger F_q(\theta)=F_q(\theta)$ 与 $F(\theta)F(\theta)^\dagger S_q(a_i;\theta)=S_q(a_i;\theta)$（$\mu$-a.e.）；
4. 对人口 std：$Q_{\rm pop}^{F(\theta)^\dagger}(\theta)=\kappa_G\int_{\mathcal Q}w_q(\theta)\psi_\star^\top F(\theta)F(\theta)^\dagger F_q(\theta)\psi_\star\,\mathrm d\mu(q)=\kappa_G\int_{\mathcal Q}w_q(\theta)\sigma_q(\theta)^2\,\mathrm d\mu(q)$。因 $0\le\sigma_q(\theta)\le R_{\rm span}$，不论 $w_q=(\sigma_q+\delta)^{-1}$ 还是 $(\sigma_q^2+\delta^2)^{-1/2}$ 恒有 $w_q(\theta)\ge(R_{\rm span}+\delta)^{-1}$，积分即得 $Q_{\rm pop}^{F(\theta)^\dagger}\ge\frac{\kappa_G}{R_{\rm span}+\delta}\|\nabla_\theta J\|_{F^\dagger}^2$；
5. 对任意有限 $G\ge 2$ 样本 std（含 $\delta=0$）：在任意上下文 $q$ 的任意群组样本 $(a_1,\dots,a_G)$ 上，由 $F(\theta)F(\theta)^\dagger g_q^{(S)}=g_q^{(S)}$（$\mu$-a.e.），逐路径精确成立
   $$
   \bigl\langle g_q^{(S)},\nabla_\theta J(\theta)\bigr\rangle_{F(\theta)^\dagger} = \bigl\langle g_q^{(S)},\psi_\star\bigr\rangle = \frac{w_q}{G}\sum_{i=1}^G(R_{q,i}-\bar R_q)\langle S_q(a_i;\theta),\psi_\star\rangle = \frac{w_q}{G}\sum_{i=1}^G(x_q(a_i)-\bar X_q)^2 = w_q s_q^2 \ge 0.
   $$
   再由经验分布上的 Popoviciu 不等式知逐路径 $0\le s_q\le R_{\rm span}$！因此无论 $\delta>0$ 还是 **$\delta=0$**（当 $s_q=0$ 时两端皆为 $0$；当 $s_q>0$ 时 $s_q+\delta\le R_{\rm span}+\delta$），逐路径恒有 $w_q s_q^2 \ge \frac{s_q^2}{R_{\rm span}+\delta}$。对群组采样取条件期望并利用无偏方差公式 $\mathbb E[s_q^2\mid\theta,q]=(1-\frac1G)\sigma_q(\theta)^2=\kappa_G\sigma_q(\theta)^2$，再对 $q\sim\mu$ 积分即得
   $$
   Q_{\rm samp}^{F(\theta)^\dagger}(\theta) \ge \frac{\kappa_G}{R_{\rm span}+\delta}\int_{\mathcal Q}\sigma_q(\theta)^2\,\mathrm d\mu(q) = \frac{\kappa_G}{R_{\rm span}+\delta}\,\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2.
   $$

**(c)** 作度规白化变换 $\tilde\phi=P(\theta)^{1/2}\phi$（不改变参数化概率，将 $P$-内积归约为活跃子空间 $\tilde{\mathcal V}_\phi:=P(\theta)^{1/2}\mathcal V_\phi$ 上的标准欧氏内积，此时变换后边缘 Fisher $\tilde F=P^{1/2}FP^{1/2}$ 在 $\tilde{\mathcal V}_\phi$ 上的条件数满足 $\kappa_{\rm cond}(\tilde F)\le\frac{p_+}{p_-}\kappa_{F,\rm prior}=\tilde\kappa_{F,\rm prior}$）。记 $\tilde z:=P^{1/2}\nabla_\theta J(\theta)=\tilde F(P^{-1/2}\psi_\star)\in\tilde{\mathcal V}_\phi$ 与加权矩阵 $\tilde F_w:=\int_{\mathcal Q}w_q(\theta)\tilde F_q\,\mathrm d\mu(q)$。由 $w_q(\theta)\in[w_{\min}^{\rm prior},w_{\max}^{\rm prior}]$ 知 $w_{\min}^{\rm prior}\tilde F\preceq\tilde F_w\preceq w_{\max}^{\rm prior}\tilde F$。令 $H:=\tilde F^{-1/2}\tilde F_w\tilde F^{-1/2}\in\mathbb S_{++}(\tilde{\mathcal V}_\phi)$ 及 $y:=\tilde F^{-1/2}\tilde z$，则 $w_{\min}^{\rm prior}I\preceq H\preceq w_{\max}^{\rm prior}I$，$\|\nabla_\theta J\|_P^2=\|\tilde z\|_2^2=y^\top\tilde F y$，且
$$
Q^P(\theta) - \kappa_G c_0\|\nabla_\theta J(\theta)\|_P^2 = \kappa_G\,y^\top\left[\frac12\bigl(\tilde F(H-c_0 I)+(H-c_0 I)\tilde F\bigr)\right]y.
$$
取 $\tilde{\mathcal V}_\phi$ 的一组正交基使 $\tilde F=\operatorname{diag}(f_1,\dots,f_r)$ 对角化（$f_{\max}/f_{\min}\le\tilde\kappa_{F,\rm prior}$），并对对角正定矩阵 $\tilde F$ 与对称正定矩阵 $\tilde H:=H-c_0 I$（取 $c_0=\frac{K_{F,\rm prior}w_{\min}^{\rm prior}-w_{\max}^{\rm prior}}{K_{F,\rm prior}-1}\in(0,w_{\min}^{\rm prior})$）应用 `proof/14` 定理 14.1 的双曲合同恒等式：$\frac12(\tilde F\tilde H+\tilde H\tilde F)\succeq 0 \iff \tilde H - D_t\tilde H D_t\succeq 0$，其中 $\|D_t\|_\infty=\frac{\sqrt{f_{\max}/f_{\min}}-1}{\sqrt{f_{\max}/f_{\min}}+1}\le\frac{\sqrt{\tilde\kappa_{F,\rm prior}}-1}{\sqrt{\tilde\kappa_{F,\rm prior}}+1}=K_{F,\rm prior}^{-1/2}$。再由 `proof/14` 推论 14.2，因 $\frac{\lambda_{\max}(\tilde H)}{\lambda_{\min}(\tilde H)}\le\frac{w_{\max}^{\rm prior}-c_0}{w_{\min}^{\rm prior}-c_0}=K_{F,\rm prior}$，即得 $\tilde H-D_t\tilde H D_t\succeq 0$，从而 (1.5) 严格成立。

**(d)** 利用恒等式 $\nabla_\theta J_q(\theta)=\frac12\sum_{a,a'\in\mathcal A}\pi_\theta(a\mid q)\pi_\theta(a'\mid q)\zeta_q(a,a')$，对 $\mu$-a.e. $q$ 有
$$
\langle v_\star,\nabla_\theta J_q(\theta)\rangle_P = \frac12\sum_{a,a'}\pi_\theta(a\mid q)\pi_\theta(a'\mid q)\langle v_\star,\zeta_q(a,a')\rangle_P \ge (\cos\vartheta)\frac12\sum_{a,a'}\pi_\theta(a\mid q)\pi_\theta(a'\mid q)\|\zeta_q(a,a')\|_P \ge (\cos\vartheta)\|\nabla_\theta J_q(\theta)\|_P.
$$
记 $g_q:=\nabla_\theta J_q(\theta)$、$g:=\int_{\mathcal Q}g_q\,\mathrm d\mu(q)$、$\tilde g:=\int_{\mathcal Q}w_q g_q\,\mathrm d\mu(q)$。若 $g=0$ 不等式平凡成立；设 $g\ne 0$，写出 $g=A v_\star + B_\perp e_\perp$（$A\ge(\cos\vartheta)\|g\|_P>0$，$B_\perp\ge 0$，$\|e_\perp\|_P=1$，$e_\perp\perp_P v_\star$），记二维平面 $\mathcal P_2:=\operatorname{span}\{v_\star,e_\perp\}$ 及其 $P$-正交投影 $\Pi_{\mathcal P_2}^P$。因 $g\in\mathcal P_2$，有 $\langle g,\tilde g\rangle_P=\langle g,\Pi_{\mathcal P_2}^P\tilde g\rangle_P$。对每个 $q\in\mathcal Q$，分解 $g_q=\|g_q\|_P(c_q v_\star+s_q e_q)$（$c_q\ge\cos\vartheta$，$c_q^2+s_q^2=1$，$e_q\perp_P v_\star$），则 $\Pi_{\mathcal P_2}^P g_q = \|g_q\|_P(c_q v_\star + s_q\langle e_q,e_\perp\rangle_P e_\perp)$ 满足横向斜率比 $\frac{s_q|\langle e_q,e_\perp\rangle_P|}{c_q}\le\tan\vartheta$！因此每一个 $\Pi_{\mathcal P_2}^P g_q$ 都唯一表为二维锥两条极射线 $u_\pm:=(\cos\vartheta)v_\star \pm (\sin\vartheta)e_\perp$（$\|u_\pm\|_P=1$，$\langle u_+,u_-\rangle_P=\cos(2\vartheta)$）的非负线性组合：$\Pi_{\mathcal P_2}^P g_q=\beta_{q,+}u_+ + \beta_{q,-}u_-$（$\beta_{q,\pm}\ge 0$）。对 $\mu$ 积分令 $M_\pm:=\int_{\mathcal Q}\beta_{q,\pm}\,\mathrm d\mu(q)\ge 0$ 与 $\tilde M_\pm:=\int_{\mathcal Q}w_q\beta_{q,\pm}\,\mathrm d\mu(q)$：
1. 当 $0\le\vartheta\le\frac{\pi}{4}$ 时，$\cos(2\vartheta)\ge 0$，且对一切 $q$ 有 $w_q\ge w_{\min}:=(R_{\rm span}+\delta)^{-1}$，故 $\tilde M_\pm - w_{\min}M_\pm\ge 0$。直接展开：
   $$
   \langle g,\tilde g\rangle_P - w_{\min}\|g\|_P^2 = \sum_{\tau,\tau'\in\{+,-\}}M_\tau\bigl(\tilde M_{\tau'}-w_{\min}M_{\tau'}\bigr)\langle u_\tau,u_{\tau'}\rangle_P \ge 0,
   $$
   即得全空间无条件界 (1.6)。
2. 当 $\frac{\pi}{4}<\vartheta<\frac{\pi}{2}$ 时，对 $M_\pm>0$ 令有效权重 $\bar w_\pm:=\tilde M_\pm/M_\pm\in[w_{\min}^{\rm prior},w_{\max}^{\rm prior}]$。对 $c_0\in(0,w_{\min}^{\rm prior})$，二次型 $\sum_{\tau,\tau'}M_\tau M_{\tau'}(\bar w_{\tau'}-c_0)\langle u_\tau,u_{\tau'}\rangle_P\ge 0$ 对一切 $M_\pm\ge 0$ 成立，由 `proof/14` 推论 14.4（$2\times 2$ 精确判据）充要于 $|\cos(2\vartheta)|=-\cos(2\vartheta)\le\frac{2\sqrt{(\bar w_+-c_0)(\bar w_--c_0)}}{(\bar w_+-c_0)+(\bar w_--c_0)}$，代数化简恰为 $\frac{\max(\bar w_+,\bar w_-)-c_0}{\min(\bar w_+,\bar w_-)-c_0}\le\bigl(\frac{\tan\vartheta+1}{\tan\vartheta-1}\bigr)^2=K_\vartheta$。取最坏端点 $\kappa=w_{\max}^{\rm prior}/w_{\min}^{\rm prior}<K_\vartheta$（等价于 $\tau(\kappa)\tan\vartheta<1$）即得紧致常数 $c_0=\frac{K_\vartheta w_{\min}^{\rm prior}-w_{\max}^{\rm prior}}{K_\vartheta-1}$；反之若 $\kappa>K_\vartheta$，直接取支撑在两条极射线 $u_+,u_-$ 上的两点测度并令 $M_+=1/\sqrt\kappa, M_-=1, w_+=w_{\max}^{\rm prior}, w_-=w_{\min}^{\rm prior}$，立得 $Q_{\rm pop}^P<0$。$\square$

> **交叉核验（[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out) §S1a–§S1b）**：连续统 $\mathcal Q=[0,1]$ 上恒等式 (1.2) 最大数值残差 $1.563\times 10^{-13}$，人口 std 与 $G=4,\delta=0$ 样本 std 最小比值分别为 $1.3398\ge 1$ 与 $1.4439\ge 1$；2,000 次双曲判据与 2,000 次双射线锥判据最小松弛分别为 $8.418\times 10^{-4}\ge 0$ 与 $3.523\times 10^{-4}\ge 0$，且超越阈值见证（$\vartheta=\frac{\pi}{3}, K_\vartheta=13.9282, \kappa=16$）精确给出 $Q=-0.125000<0$。

---

### §1.3 先验相容转移梯度支配（PL）定理与 KL 强制有界半径（定理 31.3）

下面彻底消除 `proof/05` 定理 5.7、`proof/07` 推论 7.8 与 `proof/24` 定理 24.1(a)(iii) 中“轨迹留在某集合 $\Theta_0$ 内且沿轨迹满足梯度支配”的中间过程假设。

**引理 31.2（KL 正则化的纯先验紧水平集半径）.** 设目标为前向或反向 KL 正则化目标，例如前向参考正则 $J_{\rm reg}(\theta):=J(\theta)-\beta\int_{\mathcal Q}\mathrm{KL}\bigl(\pi_{\rm ref}(\cdot\mid q)\,\|\,\pi_\theta(\cdot\mid q)\bigr)\,\mathrm d\mu(q)$（$\beta>0$，$\pi_{\rm ref}(a\mid q)=\pi_{\theta_0}(a\mid q)$，且假设 $\theta-\theta_0\in\mathcal V_\phi$，这在 $\theta(0)=\theta_0$ 且更新 $\hat g\in\mathcal V_\phi$ 时自动保持）。记均匀策略在 $\theta_0$ 处的先验最小概率 $p_{\rm ref,\min}:=\pi_{\min}^{\rm prior}(0)>0$。则任意使 $J_{\rm reg}(\theta)\ge J_{\rm reg}(\theta_0)$ 的水平集点（特别是梯度相关连续流的全轨迹）必自动落在先验紧球 $\Theta_{R_{\rm KL}}=\overline{B}(\theta_0, R_{\rm KL})$ 内，其中
$$
R_{\rm KL}(\beta,\theta_0) := \frac{B_\phi}{2\,p_{\rm ref,\min}\,\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})}\left(\frac{2R_{\rm span}}{\beta} + \log\frac{1}{p_{\rm ref,\min}}\right) < \infty. \tag{1.8}
$$

**证明.** 若 $\theta=\theta_0$ 结论平凡；设 $\theta\in\Theta\setminus\{\theta_0\}$ 且 $\theta-\theta_0\in\mathcal V_\phi$。由 $J_{\rm reg}(\theta)\ge J_{\rm reg}(\theta_0)=J(\theta_0)$ 及 $|J(\theta)-J(\theta_0)|\le 2R_{\rm span}$，有 $\int_{\mathcal Q}\mathrm{KL}(\pi_{\theta_0}(\cdot\mid q)\,\|\,\pi_\theta(\cdot\mid q))\,\mathrm d\mu(q)\le \frac{2R_{\rm span}}{\beta}$。对固定 $q$，记 $h_q(a):=\langle\theta-\theta_0,\phi(q,a)\rangle$、$h_{\max}:=\max_a h_q(a)=h_q(a_{\max})$、$h_{\min}:=\min_a h_q(a)=h_q(a_{\min})$ 及振幅 $\mathrm{osc}_a(h_q):=h_{\max}-h_{\min}$。因 $\pi_\theta(a\mid q)=\frac{\pi_{\theta_0}(a\mid q)e^{h_q(a)}}{\sum_{a'}\pi_{\theta_0}(a'\mid q)e^{h_q(a')}}$，利用 $\sum_{a'}\pi_{\theta_0}(a'\mid q)e^{h_q(a')}\ge\pi_{\theta_0}(a_{\max}\mid q)e^{h_{\max}}\ge p_{\rm ref,\min}e^{h_{\max}}$ 与 $\sum_a\pi_{\theta_0}(a\mid q)h_q(a)\le p_{\rm ref,\min}h_{\min}+(1-p_{\rm ref,\min})h_{\max}=h_{\max}-p_{\rm ref,\min}\mathrm{osc}_a(h_q)$，逐点精确成立
$$
\mathrm{KL}\bigl(\pi_{\theta_0}(\cdot\mid q)\,\|\,\pi_\theta(\cdot\mid q)\bigr) = \log\sum_{a'}\pi_{\theta_0}(a'\mid q)e^{h_q(a')} - \sum_a\pi_{\theta_0}(a\mid q)h_q(a) \;\ge\; p_{\rm ref,\min}\,\mathrm{osc}_a(h_q) - \log\frac{1}{p_{\rm ref,\min}}.
$$
另一方面，由 Popoviciu 方差不等式与 $\mathrm{osc}_a(h_q)\le 2B_\phi\|\theta-\theta_0\|_2$，有 $\operatorname{Var}_{\mathrm{Unif}}(h_q)\le\frac14\bigl(\mathrm{osc}_a(h_q)\bigr)^2\le\frac{B_\phi}{2}\|\theta-\theta_0\|_2\,\mathrm{osc}_a(h_q)$。对 $q\sim\mu$ 积分得
$$
\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})\,\|\theta-\theta_0\|_2^2 \;\le\; \int_{\mathcal Q}\operatorname{Var}_{\mathrm{Unif}}(h_q)\,\mathrm d\mu(q) \;\le\; \frac{B_\phi}{2}\|\theta-\theta_0\|_2\int_{\mathcal Q}\mathrm{osc}_a(h_q)\,\mathrm d\mu(q) \;\le\; \frac{B_\phi}{2p_{\rm ref,\min}}\left(\frac{2R_{\rm span}}{\beta} + \log\frac{1}{p_{\rm ref,\min}}\right)\|\theta-\theta_0\|_2,
$$
两边约去 $\|\theta-\theta_0\|_2>0$ 即得纯先验紧球界 (1.8)。$\square$

**定理 31.3（无限上下文先验相容转移梯度支配定理）.** 设存在可测最优策略 $\pi^\star(\cdot\mid q)$（使得 $J^\star:=\int_{\mathcal Q}J_q(\pi^\star)\,\mathrm d\mu(q)=\sup_\pi\int_{\mathcal Q}J_q(\pi)\,\mathrm d\mu(q)$），且奖励近似线性可实现：存在 $\psi_\star\in\mathbb R^d$ 与可测 $c(q)$ 使 $\sup_{q,a}|r(q,a)-\langle\psi_\star,\phi(q,a)\rangle-c(q)|\le\varepsilon_{\rm mis}$。

1. **(a)（紧球 $\Theta_R$ 上的先验 $\alpha=1$ 与 $\alpha=\frac12$ 梯度支配）** 记先验卡方集中系数 $C_{\chi^2}^{\rm prior}:=\frac{1-\pi_{\min}^{\rm prior}}{\pi_{\min}^{\rm prior}}$ 与先验 Fisher 下界 $\lambda_{F,\min}^{\rm prior}:=M\pi_{\min}^{\rm prior}\lambda_{\min}^+(\bar\Sigma_\phi^{\rm unif})>0$。则对一切 $\theta\in\Theta_R$：
   - **一般近似可实现（$\varepsilon_{\rm mis}\ge 0,\ \alpha=1$）**：
     $$
     \bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger} \ge \bigl(C_{\chi^2}^{\rm prior}\bigr)^{-1/2}\Bigl(J^\star - J(\theta) - \varepsilon_{\rm approx}^{\rm prior}\Bigr)_+,\qquad
     \varepsilon_{\rm approx}^{\rm prior} := \Bigl(2+\sqrt{C_{\chi^2}^{\rm prior}}\Bigr)\varepsilon_{\rm mis}; \tag{1.9}
     $$
   - **精确可实现且具正最优回报间隙（$\varepsilon_{\rm mis}=0,\ \Delta_{\rm gap}>0,\ \alpha=\frac12$）**：指数由 $1$ 严格提升至 $\frac12$（对应定理 24.1(a)(iii) 的**全局指数收敛率**）：
     $$
     \bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger} \ge \sqrt{\pi_{\min}^{\rm prior}\,\Delta_{\rm gap}}\,\bigl(J^\star - J(\theta)\bigr)^{1/2}; \tag{1.10}
     $$
   - **向欧氏与一般 $P(\theta)\succeq p_- I_d$ 度规的直接传递**：对上述两式右端分别乘以先验因子 $\sqrt{p_-\,\lambda_{F,\min}^{\rm prior}}$ 即得 $\|\nabla_\theta J(\theta)\|_{P(\theta)}$ 的纯先验梯度支配界。
2. **(b)（无界 $\mathbb R^d$ 上 NPG 流免紧球先验指数收敛）** 在 $\varepsilon_{\rm mis}=0,\ \Delta_{\rm gap}>0$ 及有限簇（或离散提示 $\mu_{\min}:=\min_q\mu_q>0$）下，若初值 $\theta_0$ 满足纯先验条件 $J(\theta_0) > J^\star - \mu_{\min}\Delta_{\rm gap}(1-p_0)$（某 $p_0\in(0,1)$），则沿 NPG-GRPO 连续流 $\dot\theta=F(\theta)^\dagger F_{\rm drift}(\theta)$（其由定理 31.1(b) 满足 $\dot J\ge 0$），**全轨迹自动在无界 $\mathbb R^d$ 上保持** $\inf_{t\ge 0}\min_q\pi_{\theta(t)}(a^\star(q)\mid q)\ge p_0$，从而满足全局无界 PL 界 $\|\nabla_\theta J(\theta(t))\|_{F(\theta(t))^\dagger}\ge\sqrt{p_0\Delta_{\rm gap}}(J^\star-J(\theta(t)))^{1/2}$，并给出纯先验指数收敛：
   $$
   J^\star - J(\theta(t)) \;\le\; \bigl(J^\star - J(\theta_0)\bigr)\exp\!\left(-\frac{\kappa_G\,p_0\,\Delta_{\rm gap}}{R_{\rm span}+\delta}\,t\right)\qquad(\forall t\ge 0). \tag{1.11}
   $$

### 证明

**(a)** 设 $r(q,a)=r_{\rm lin}(q,a)+\delta r(q,a)$，其中 $r_{\rm lin}(q,a)=\langle\psi_\star,\phi(q,a)\rangle+c(q)$，$|\delta r(q,a)|\le\varepsilon_{\rm mis}$。记 $\hat w(\theta):=F(\theta)^\dagger\nabla_\theta J(\theta)=\Pi_{\operatorname{im}(F(\theta))}\psi_\star + F(\theta)^\dagger\nabla_\theta J_{\delta r}(\theta)$。对每个 $q$，$J_q(\pi^\star)-J_q(\pi_\theta)=\mathbb E_{a\sim\pi^\star(\cdot\mid q)}[x_q(a;\theta)]$。因为 $\langle\Pi_{\operatorname{im}(F(\theta))}\psi_\star,S_q(a;\theta)\rangle=\langle\psi_\star,S_q(a;\theta)\rangle=x_{q,\rm lin}(a;\theta)$（$\mu$-a.e.），有 $|x_q(a;\theta)-\langle\psi_\star,S_q(a;\theta)\rangle|=|\delta r(q,a)-\mathbb E_{\pi_\theta}[\delta r(q,\cdot)]|\le 2\varepsilon_{\rm mis}$。故
$$
J^\star - J(\theta) \le 2\varepsilon_{\rm mis} + \int_{\mathcal Q}\mathbb E_{a\sim\pi^\star(\cdot\mid q)}\bigl[\langle\hat w(\theta) - F(\theta)^\dagger\nabla_\theta J_{\delta r}(\theta),\, S_q(a;\theta)\rangle\bigr]\,\mathrm d\mu(q).
$$
对任意向量 $h\in\mathbb R^d$，利用零均值性 $\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[S_q(a;\theta)]=0$ 做测度变换并应用 Cauchy–Schwarz：
$$
\left|\int_{\mathcal Q}\mathbb E_{a\sim\pi^\star}[\langle h,S_q\rangle]\,\mathrm d\mu(q)\right|
= \left|\int_{\mathcal Q}\mathbb E_{a\sim\pi_\theta}\!\left[\Bigl(\frac{\pi^\star(a\mid q)}{\pi_\theta(a\mid q)}-1\Bigr)\langle h,S_q(a;\theta)\rangle\right]\mathrm d\mu(q)\right|
\le \sqrt{\chi^2_\mu(\pi^\star\,\|\,\pi_\theta)}\cdot\sqrt{h^\top F(\theta)h},
$$
其中 $\chi^2_\mu(\pi^\star\|\pi_\theta):=\int_{\mathcal Q}\bigl(\sum_a\frac{\pi^\star(a\mid q)^2}{\pi_\theta(a\mid q)}-1\bigr)\,\mathrm d\mu(q)$。又由 Popoviciu 不等式知 $\operatorname{Var}_{\pi_\theta}(\delta r(q,\cdot))\le\varepsilon_{\rm mis}^2$，故对一切 $u\in\mathbb R^d$ 有 $|\langle u,\nabla_\theta J_{\delta r}(\theta)\rangle|\le\varepsilon_{\rm mis}\sqrt{u^\top F(\theta)u}$，即 $\|\nabla_\theta J_{\delta r}(\theta)\|_{F(\theta)^\dagger}\le\varepsilon_{\rm mis}$。结合 $\|\hat w(\theta)\|_{F(\theta)}=\|\nabla_\theta J(\theta)\|_{F(\theta)^\dagger}$ 得普适主不等式：
$$
J^\star - J(\theta) \;\le\; 2\varepsilon_{\rm mis} + \sqrt{\chi^2_\mu(\pi^\star\,\|\,\pi_\theta)}\,\Bigl(\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger} + \varepsilon_{\rm mis}\Bigr). \tag{1.12}
$$
在 $\Theta_R$ 上，由 $\pi_\theta(a\mid q)\ge\pi_{\min}^{\rm prior}$ 得 $\chi^2_\mu(\pi^\star\|\pi_\theta)\le\frac{1}{\pi_{\min}^{\rm prior}}-1=C_{\chi^2}^{\rm prior}$，代入 (1.12) 即得 (1.9)。当 $\varepsilon_{\rm mis}=0$ 且确定性最优动作 $a^\star(q)$ 满足回报间隙 $\Delta_{\rm gap}>0$ 时，令 $\varepsilon_q(\theta):=1-\pi_\theta(a^\star(q)\mid q)$，则 $J^\star-J(\theta)\ge\Delta_{\rm gap}\int_{\mathcal Q}\varepsilon_q(\theta)\,\mathrm d\mu(q)$，从而
$$
\chi^2_\mu(\pi^\star\,\|\,\pi_\theta) = \int_{\mathcal Q}\frac{\varepsilon_q(\theta)}{1-\varepsilon_q(\theta)}\,\mathrm d\mu(q) \le \frac{1}{\pi_{\min}^{\rm prior}}\int_{\mathcal Q}\varepsilon_q(\theta)\,\mathrm d\mu(q) \le \frac{J^\star - J(\theta)}{\pi_{\min}^{\rm prior}\,\Delta_{\rm gap}}.
$$
将其代入 (1.12)（$\varepsilon_{\rm mis}=0$）并消去 $\sqrt{J^\star-J(\theta)}$ 立得 (1.10)。最后因 $\nabla_\theta J(\theta)\in\mathcal V_\phi$，在 $\Theta_R$ 上由 $P(\theta)\succeq p_- I_d$ 与 $F(\theta)|_{\mathcal V_\phi}\succeq\lambda_{F,\min}^{\rm prior}I_{\mathcal V_\phi}$ 得 $F(\theta)^\dagger\preceq(\lambda_{F,\min}^{\rm prior})^{-1}\Pi_{\mathcal V_\phi}$，故 $\|\nabla_\theta J(\theta)\|_P\ge\sqrt{p_-}\|\nabla_\theta J(\theta)\|_2\ge\sqrt{p_-\lambda_{F,\min}^{\rm prior}}\|\nabla_\theta J(\theta)\|_{F(\theta)^\dagger}$。

**(b)** 由定理 31.1(b)，$\frac{\mathrm d}{\mathrm dt}J(\theta(t))=Q_{\rm pop}^{F(\theta)^\dagger}(\theta(t))\ge\frac{\kappa_G}{R_{\rm span}+\delta}\|\nabla_\theta J(\theta(t))\|_{F(\theta)^\dagger}^2\ge 0$，故 $J(\theta(t))\ge J(\theta_0)$ 对一切 $t\ge 0$ 成立。于是对任意提示 $q$，$\mu_{\min}\Delta_{\rm gap}(1-\pi_{\theta(t)}(a^\star(q)\mid q))\le J^\star-J(\theta(t))\le J^\star-J(\theta_0)<\mu_{\min}\Delta_{\rm gap}(1-p_0)$，迫使 $\pi_{\theta(t)}(a^\star(q)\mid q)>p_0$ 沿整条无界轨迹恒成立！将 $\pi_{\min}^{\rm prior}$ 替换为 $p_0$ 代入 (1.10) 并结合定理 24.1(a)(iii) 的 $\alpha=\frac12$ Grönwall 积分即得 (1.11)。$\square$

> **交叉核验（[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out) §S1c）**：在连续统 $\mathcal Q=[0,1]$ 模型上，$\Delta_{\rm gap}=0.47009$，先验常数 $\mu_{\rm gd}^{\rm NPG}=0.16011,\ \mu_{\rm gd}^{\rm Euc}=0.04206$，200 次随机检验最小比值分别为 $5.2094\ge 1$ 与 $15.1147\ge 1$。

---

### §1.4 随机吹起引理 W2.5′、Lindeberg 条件 `(L)` 与其余中间假设的先验化（定理 31.4, 31.5 & 命题 31.6）

**定理 31.4（引理 W2.5′ 一步矩假设 `(H1)–(H3')` 与 `(H3''')` 的纯先验闭式验证）.** 考虑 §2 的分簇/one-hot 或一般先验盆地模型中由离散预条件随机链 $\theta_{n+1}=\theta_n+\eta P_n\hat g_n$（$p_- I_d\preceq P_n\preceq p_+ I_d$，每步独立抽取 $B\ge 1$ 个上下文 $q_1,\dots,q_B\stackrel{\mathrm{iid}}{\sim}\mu$，每个上下文抽取 $G\ge 2$ 个动作，或全批加权和）驱动的标量参考残余过程 $X_n:=\bar\varepsilon(\theta_n)=1-\bar\pi_{\theta_n}(0)$，且初始满足 $X_0<\varepsilon_{\rm basin}^{\rm prior}$（定理 31.9 / 31.10 的先验盆地半径，在 $\Delta_\phi=0$ 下全局成立）。

1. **(a) 样本 std（`(S)` 类，$\delta=0,\ p=2$，无需 $y\in[\delta,1-\delta]$）**：只要步长满足纯先验上限 $\eta \le \eta_{\max}^{(S)}:=\frac{1}{8 B_\phi^2 p_+}$，则在扩散区 $X_n\in[\varepsilon_{\rm sat}^{(S)}, X_0]$ 上无需任何横截内点紧集假设，整张闭单纯形 $\overline{\Delta_{M-2}}$ 上一致满足引理 W2.5′ 的 `(H1)`, `(H3')`, `(H3''')` 及方差上界 $K_n\le K_+^{(S)}$，其中纯先验常数为：
   $$
   C_{j,\rm prior}^{(S)} := 8 B_\phi^2 p_+,\qquad
   g_-^{(S)} := C_-^{\rm samp}(\varepsilon_0)\ (\text{定理 31.10}),\qquad
   K_+^{(S)} := \frac{1-\frac1G}{B_{\rm eff}}\,e^{2\hat\Delta}p_+^2(\alpha+\|E_0\|_2)B_\phi^2\cdot 16,\qquad
   C_3^{(S)} := (C_{j,\rm prior}^{(S)})^3,
   $$
   （其中独立抽取 $B$ 个提示时 $B_{\rm eff}=B$，固定全提示加权时 $\frac{1}{B_{\rm eff}}=\sum_c\mu_c^2$），且当先验满足 $\alpha>\|E_0\|_2$（即 $G_{\Phi_0}$ 在 $\mathbf 1_M^\perp$ 上严格正定）时，一步条件方差同时具有全闭图严格正先验下界 $K_-^{(S)}:=\frac{1-1/G}{B_{\rm eff}}e^{-2\hat\Delta}(\alpha-\|E_0\|_2)p_-^2/(M-1) > 0$。
2. **(b) 人口 std（`(P)` 类，$\delta=0,\ p=\frac32$）的闭图先验充要隔离判据**：
   - 在整张闭单纯形 $\overline{\Delta_{M-2}}$ 上一致满足一步跳跃界 `(H3''')` $|\Delta\log X_n|\le C_\ell\eta X_n^{-1/2}$ 与有界方差 $K_n\le K_+^{(P)}<\infty$ **当且仅当** 先验回报隔离条件 $\Delta_{\min}^{\rm prior}:=\operatorname*{ess\,inf}_{q\in\mathcal Q}\min_{b\ne a^\star(q)}|r(q,a^\star(q))-r(q,b)|>0$ 成立（例如 $120^\circ$ 池满足 $\Delta_{\min}^{\rm prior}>0$，此时 $s_q(y)\ge\Delta_{\min}^{\rm prior}>0$ 处处成立，$C_{\ell,\rm prior}^{(P)}=\frac{8R_{\rm span}B_\phi^2 p_+ e^{\hat\Delta}}{\Delta_{\min}^{\rm prior}}$，完全消除了 `goal/w2` 命题 W2.4 的中间紧内点假设 $y\in[\delta,1-\delta]$；反之纯 one-hot 奖励在 $c(q)\ne 0$ 上有 $r(q,0)=r(q,b)=0\ (b\notin\{0,c(q)\})$，故 $\Delta_{\min}^{\rm prior}=0$，在面 $y_{c(q)}\to 0$ 上 $1/\sigma_q\propto y_{c(q)}^{-1/2}$ 确实发散）。

**证明.** **(a)** 由 `proof/27` 定理 27.3(a) 与 `proof/28` 定理 28.1(a)，对任意实现有 $\|\hat g_n^{(S)}\|_2\le 2B_\phi$，故 $|\Delta\log X_n|\le 2\|\Phi_0\|_2\eta\|P_n\hat g_n^{(S)}\|_2\le 4B_\phi^2 p_+\eta\le\frac12$。利用 $|e^u-1|\le 2|u|$（$|u|\le\frac12$）即得路径界 $|\Delta X_n|\le 8B_\phi^2 p_+\eta X_n = C_{j,\rm prior}^{(S)}\eta X_n$（即 `(H3''')`）。对 $X_{n+1}=\bar\varepsilon(\theta_n+\eta P_n\hat g_n)$ 关于 $\eta$ 作带积分余项二阶 Taylor 展开：一阶条件期望即为定理 31.10 的连续时间漂移 $\eta\dot{\bar\varepsilon}(\theta_n)\le -\eta g_-^{(S)}X_n^2$；由 $\|\nabla_\theta^2\bar\varepsilon(\theta)\|_2\le 4B_\phi^2\bar\varepsilon(\theta)$ 及定理 27.1(a) 的 $k=1$ 条件二阶矩 $\mathbb E[\|\hat g_n^{(S)}\|_2^2\mid\mathcal F_n]=O(X_n)$（具体上界 $\le 4B_\phi^2 G e^{2\hat\Delta}X_n$），二阶均值移位为 $O(\eta^2 X_n^2)$（相对主项 $-\eta g_-^{(S)}X_n^2$ 为 $O(\eta)$），验证 `(H1)`；一步条件方差与三阶矩分别由定理 27.1(a) 的 $k=1$ 层精确公式直接对 $\bar y\in\overline{\Delta_{M-2}}$ 取最大/最小给出 $K_\pm^{(S)}$（用 $\sum_{b\ne 0}\bar y_b(1+\bar y_b)^2\ge\frac{1}{M-1}$）与 $C_3^{(S)}$，完全不依赖 $y\in[\delta,1-\delta]$。**(b)** 由 $s_q(y)^2=\sum_{b\ne a^\star(q)}y_b(r(q,a^\star(q))-r(q,b))^2$ 在紧集 $\overline{\Delta_{M-2}}$ 上的最小值恰好等于 $\min_{b\ne a^\star(q)}|r(q,a^\star(q))-r(q,b)|^2$，故全闭图一致远离零充要于 $\Delta_{\min}^{\rm prior}>0$；代入 $|\hat g_q^{(P)}|_2\le\frac{2R_{\rm span}B_\phi}{\sigma_q}$ 与 $\sigma_q\ge e^{-\hat\Delta}\Delta_{\min}^{\rm prior}\sqrt{X_n}(1-O(X_n))$ 即得 $C_{\ell,\rm prior}^{(P)}$ 及有界 $K_+^{(P)}$。$\square$

---

**定理 31.5（对数残差鞅自归一 CLT 的 Lindeberg 条件 `(L)` 的纯先验充要分类）.** 考虑离散随机 GRPO 链的对数残差鞅 $M_n:=\sum_{i=0}^{n-1}(\Delta\log X_i - \mathbb E[\Delta\log X_i\mid\mathcal F_i])$ 及其预测二次变差 $\langle M\rangle_n:=\sum_{i=0}^{n-1}\operatorname{Var}(\Delta\log X_i\mid\mathcal F_i)$，考察 `goal/w3` 定理 W3.6′ 的显式 Lindeberg 条件 `(L): \max_{0\le i<n}|\Delta M_i| = o_P(\sqrt{\langle M\rangle_n})$（固定步长 $\eta>0,\ n\to\infty$）：

1. **(a)（样本 std `(S)` 类，$\delta\ge 0$：纯先验无条件成立）** 设特征有界 $\|\phi(q,a)\|_2\le B_\phi$、步长满足 $4B_\phi^2 p_+\eta\le\frac12$，且存在先验阈值 $\varepsilon_{\rm ceil}\in(0,\frac12]$ 与 $c_{\rm var}^{\rm prior}>0$ 使一步条件对数方差满足非退化下界 $\operatorname{Var}(\Delta\log X_i\mid\mathcal F_i)\ge c_{\rm var}^{\rm prior}\eta^2\min\{X_i,\varepsilon_{\rm ceil}\}$（对 $A=2$ 镜像/单提示链及 $G_{\Phi_0}|_{\mathbf 1^\perp}\succ 0$ 的多动作链自动成立）及一步上漂移控制 $\mathbb E[X_i - X_{i+1}\mid\mathcal F_i]\le C_+^{\rm prior}\eta X_i^2$（定理 27.1(a) 保证样本 std 边界漂移至多二阶 $O(X_i^2)$）。则**对任意初值 $X_0\in(0,1)$，无需任何轨迹假设**，必有
   $$
   \sum_{i=1}^n \min\{X_i,\varepsilon_{\rm ceil}\} = \Omega_P(\log n) \xrightarrow[n\to\infty]{P} +\infty,\qquad
   \frac{\max_{0\le i<n}|\Delta M_i|}{\sqrt{\langle M\rangle_n}} \le \frac{8B_\phi^2 p_+}{\sqrt{c_{\rm var}^{\rm prior}\sum_{i=0}^{n-1}\min\{X_i,\varepsilon_{\rm ceil}\}}} = O_P\bigl((\log n)^{-1/2}\bigr) \xrightarrow[n\to\infty]{P} 0, \tag{1.13}
   $$
   即 `(L)` 与自归一鞅 CLT $M_n/\sqrt{\langle M\rangle_n}\xrightarrow{d}\mathcal N(0,1)$ **无条件成立**！
2. **(b)（正平滑人口 std `(P)` 类，$\delta>0$：紧球/非吸收链先验成立）** 当 $\delta>0$ 时，$|\Delta M_i|\le\frac{8R_{\rm span}B_\phi^2 p_+\eta}{\delta}$ 确定性一致有界；若链处于先验紧球 $\Theta_R$（如投影流、KL 正则流或对称镜像链）且条件方差非退化 $\operatorname{Var}(\Delta\log X_i\mid\mathcal F_i)\ge c_-(\delta)\eta^2>0$，则 $\langle M\rangle_n\ge c_-(\delta)\eta^2 n$，从而 $\max_{i<n}|\Delta M_i|/\sqrt{\langle M\rangle_n}=O(n^{-1/2})\to 0$，`(L)` 无条件成立。
3. **(c)（无平滑人口 std `(P)` 类，$\delta=0$：渐近 $n\to\infty$ 失效与先验扩散视界）** 在 $\delta=0$ 的 `(P)` 类纯死亡边界链（如 $A=2, K=1$）上，当 $n\to\infty$（固定 $\eta>0$）时，$\langle M\rangle_n\asymp\eta^2 n$，而第 $n$ 步前的末次跳幅满足 $\max_{i<n}|\Delta M_i|=\Theta_P(\eta\sqrt n)$，故比值 $\max_{i<n}|\Delta M_i|/\sqrt{\langle M\rangle_n}=\Theta_P(1)\not\xrightarrow{P}0$，**`(L)` 渐近必然失效**；仅在先验扩散时间视界 $n\le N_{\rm diff}^{\rm prior}(\eta):=\lfloor c_0\eta^{-3/2}\rfloor$（$\eta\to 0,\ \eta n\to\infty$）内满足 $\max_{i<n}|\Delta M_i|/\sqrt{\langle M\rangle_n}=O_P(\eta^{1/4})\to 0$。

### 证明

**(a)** 首先由 $|\Delta\log X_i|\le 4B_\phi^2 p_+\eta\le\frac12$ 知 $|\Delta M_i|\le 8B_\phi^2 p_+\eta$ 逐路径确定性成立，且相对增量 $u_i:=(X_{i+1}-X_i)/X_i = e^{\Delta\log X_i}-1\in[-1+e^{-1/2}, e^{1/2}-1]\subset[-\frac12, 1]$。令 $Y_i:=1/X_i$。利用精确初等不等式 $\frac{1}{1+u}\le 1 - u + 2u^2$（对一切 $u\ge -\frac12$ 成立，因 $(1+u)(1-u+2u^2)-1 = u^2(1+2u)\ge 0$！），取条件期望并结合 $\mathbb E[-u_i\mid\mathcal F_i]\le C_+^{\rm prior}\eta X_i$ 与 $\mathbb E[u_i^2\mid\mathcal F_i]\le K_{\rm rel}^{\rm prior}\eta^2 X_i$（由定理 27.1(a) 的一步方差 $O(\eta^2 X_i^3)$ 除以 $X_i^2$ 得到），立得
$$
\mathbb E[Y_{i+1}-Y_i\mid\mathcal F_i] \;\le\; Y_i\bigl(C_+^{\rm prior}\eta X_i + 2K_{\rm rel}^{\rm prior}\eta^2 X_i\bigr) = \bigl(C_+^{\rm prior}+2\eta K_{\rm rel}^{\rm prior}\bigr)\eta =: \bar C\,\eta\qquad(\forall i\ge 0)!
$$
对 $i$ 归纳求和即得确定性期望线性上界 $\mathbb E[Y_i]\le Y_0 + \bar C\eta i$（$\forall i\ge 1$）。现在令 $Z_i:=\frac{X_i+\varepsilon_{\rm ceil}}{X_i}=1+\varepsilon_{\rm ceil}Y_i$，并利用 $\min\{X_i,\varepsilon_{\rm ceil}\}\ge\frac{\varepsilon_{\rm ceil}X_i}{X_i+\varepsilon_{\rm ceil}}=\frac{\varepsilon_{\rm ceil}}{Z_i}$。在有限调和级数上应用**关键 Cauchy–Schwarz 不等式**：
$$
(\log n)^2 \;\le\; \left(\sum_{i=1}^n\frac{1}{i}\right)^2 = \left(\sum_{i=1}^n \frac{1}{\sqrt{Z_i}}\cdot\frac{\sqrt{Z_i}}{i}\right)^2 \;\le\; \left(\sum_{i=1}^n\frac{1}{Z_i}\right)\left(\sum_{i=1}^n\frac{Z_i}{i^2}\right)!
$$
对右端第二因子取无条件期望：
$$
\mathbb E\!\left[\sum_{i=1}^n\frac{Z_i}{i^2}\right] \le \sum_{i=1}^n\frac{1+\varepsilon_{\rm ceil}(Y_0+\bar C\eta i)}{i^2} \le \frac{\pi^2}{6}(1+\varepsilon_{\rm ceil}Y_0) + \varepsilon_{\rm ceil}\bar C\eta(1+\log n) = O(\log n).
$$
对任意 $\beta\in(0,1)$，由 Markov 不等式，以至少 $1-\beta$ 的概率有 $\sum_{i=1}^n\frac{Z_i}{i^2}\le\frac{C'\log n}{\beta}$，在该事件上 $\sum_{i=1}^n\min\{X_i,\varepsilon_{\rm ceil}\}\ge\varepsilon_{\rm ceil}\sum_{i=1}^n\frac{1}{Z_i}\ge\frac{\beta\varepsilon_{\rm ceil}}{C'}\log n\to+\infty$！代入 $\langle M\rangle_n\ge c_{\rm var}^{\rm prior}\eta^2\sum_{i=0}^{n-1}\min\{X_i,\varepsilon_{\rm ceil}\}$ 即证 (1.13)。

**(b)** 由 `w_q \le 1/\delta` 直接给出有界增量与线性增长二次变差。**(c)** 在 $A=2, K=1$（`goal/w3` §W3.1, W3.3）对数几率坐标 $z_i=\operatorname{logit}(1-X_i)$ 下，当 $z_i\gg 1$ 时 $m=1$ 发生率 $p_i\sim G e^{-z_i}$，跳幅 $\Delta\log X_i\approx -2\eta\frac{G-1}{G^2}e^{z_i/2}$，故每步条件方差 $\operatorname{Var}(\Delta\log X_i\mid\mathcal F_i)\sim G e^{-z_i}\cdot\frac{4\eta^2(G-1)^2}{G^4}e^{z_i}=\frac{4(G-1)^2}{G^3}\eta^2$ 为严格正常数，给出 $\sqrt{\langle M\rangle_n}\sim\frac{2(G-1)}{G^{3/2}}\eta\sqrt n$；但由 `goal/w3` 定理 W3.3′ 的等待时间几何律，前 $n$ 步内发生跳跃的最大位置满足 $G e^{-z_k}\asymp\frac1n$（即 $e^{z_k/2}\asymp\sqrt{Gn}$），产生跳幅 $|\Delta M|\asymp\eta\sqrt n\asymp\sqrt{\langle M\rangle_n}$，使比值不趋于 $0$；仅当限制在 $n\le c_0\eta^{-3/2}$ 时（此时由停时下界 $X_i\ge c'\eta^{1/2}$ 保持高概率成立），$|\Delta M_i|\le C\eta X_i^{-1/2}\le C'\eta^{3/4}$ 而 $\sqrt{\langle M\rangle_n}\asymp\eta\sqrt n$，当 $n=\Theta(\eta^{-3/2})$ 时比值为 $O(\eta^{3/4}/\eta^{1/4})=O(\eta^{1/2})\to 0$（一般 $\eta^{-1}\ll n\le c_0\eta^{-3/2}$ 时比值 $\le O(\eta^{1/4})\to 0$）。$\square$

---

**命题 31.6（`(H0)`、`proof/03` `(A8b)` 与 `proof/28` 协方差下界 $c_-$ 的纯先验化）.**
1. **(a) 吹起非退化 `(H0)` 的充要条件**：同定理 31.4(b)，在全闭图上 $\inf_{y_q\in\overline{\Delta_{B_q}}}s_q(y_q)>0 \iff \Delta_{\min}^{\rm prior}>0$，且此时 $c_\delta=\Delta_{\min}^{\rm prior}$。
2. **(b) 总体漂移全局 Lipschitz 性 `(A8b)` 的直接先验证明**：对任意 $\delta>0$ 的平滑人口或样本 std（如 $w_q=(\sigma_q^2+\delta^2)^{-1/2}$）与有界特征 Softmax（$\|\phi(q,a)\|_2\le B_\phi$），无需额外假设 `(A8b)`，总体漂移 $G(\theta):=\mathbb E[g(\theta)]$ 在**全空间 $\mathbb R^d$** 上精确可微且全局 $L_{\rm drift}^{\rm prior}$-Lipschitz！事实上，因 $\|D_\theta\nabla_\theta J_q(\theta)\|_2\le 6R_{\rm span}B_\phi^2$、$\|\nabla_\theta J_q(\theta)\|_2\le 2R_{\rm span}B_\phi$ 及 $\|\nabla_\theta(\sigma_q^2)\|_2=\|\mathbb E_{\pi_\theta}[(x_q^2-\sigma_q^2)S_q]\|_2\le 8R_{\rm span}^2 B_\phi$，链式法则直接给出纯先验常数
   $$
   L_{\rm drift}^{\rm prior} := \frac{2R_{\rm span}B_\phi^2}{\delta}\left(3 + \frac{4R_{\rm span}^2}{\delta^2}\right) < \infty.
   $$
3. **(c) 镜像族方向分辨率协方差下界 $c_->0$ 的纯先验闭式**：在 `proof/28` 定理 28.1(b) 的镜像族与紧球 $\Theta_R$ 上，设基提示存在一对动作 $(a_+,a_-)$ 使 $|r_0(a_+)-r_0(a_-)|\ge\Delta_{r,0}>0$ 且先验单位方向 $e_\perp\perp m_\delta$ 满足 $|\langle\phi_0(a_+)-\phi_0(a_-),e_\perp\rangle|\ge\gamma_\perp>0$。考察基提示上的两个互斥采样群组事件：$E_1$ 为采样到 $(G-1)$ 个 $a_+$ 与 $1$ 个 $a_-$（特定槽位，概率 $\mathbb P(E_1)\ge(\pi_{\min}^{\rm prior})^G$），$E_2$ 为 $G$ 个采样动作全为 $a_+$（概率 $\mathbb P(E_2)\ge(\pi_{\min}^{\rm prior})^G$）。在 $E_1$ 上，沿 $e_\perp$ 的单群组估计投影模长满足 $|z_1|\ge\frac{\sqrt{G-1}}{G}\frac{\Delta_{r,0}}{\Delta_{r,0}+\delta\sqrt{G/(G-1)}}|\langle S_0(a_+)-S_0(a_-),e_\perp\rangle|\ge\frac{\sqrt{G-1}}{G}\frac{\Delta_{r,0}\gamma_\perp}{\Delta_{r,0}+\delta\sqrt{G/(G-1)}}=:\xi_{\rm prior}>0$；而在 $E_2$ 上奖励经验方差为零故 $z_2=0$。对投影随机变量 $Z:=\langle g_0^{(S)},e_\perp\rangle$ 应用两点方差不等式 $\operatorname{Var}(Z)\ge\frac{\mathbb P(E_1)\mathbb P(E_2)}{\mathbb P(E_1)+\mathbb P(E_2)}(z_1-z_2)^2$（结合镜像对采样权重 $1/2$），立得纯先验正下界：
   $$
   c_-^{\rm prior} := \frac{1}{4}\bigl(\pi_{\min}^{\rm prior}\bigr)^{2G}\,\xi_{\rm prior}^2 > 0. \qquad\square
   $$

---

## 31.2 不可数无限上下文空间 $(\mathcal Q,\mu)$ 上的分簇异质反学习盆地与 $\sqrt{1.05}$ 精确紧化（问题 2）

### §2.1 设定与逐上下文可测无界尺度擦除引理

设不可数无限上下文概率空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 被可测划分为 $M=|\mathcal A|\ge 3$ 个簇（记 $\mathcal A=\{0,1,\dots,M-1\}$，$m:=M-1\ge 2$）：
$$
\mathcal Q = \bigsqcup_{c\in\mathcal A}\mathcal Q_c,\qquad \mu(\mathcal Q_c) = \mu_c > 0,\qquad \sum_{c=0}^{M-1}\mu_c = 1.
$$
对每个簇 $c\in\mathcal A$ 及其中每个上下文 $q\in\mathcal Q_c$（记 $c(q):=c$），奖励函数为
$$
r(q,a) = R(q)\,\mathbf 1[a = c(q)] + r_0(q), \tag{2.1}
$$
其中可测正尺度函数 $R:\mathcal Q\to(0,\infty)$ 允许在各簇内**任意悬殊甚至局部无界变化**（仅需满足簇可积性 $\bar R_c:=\int_{\mathcal Q_c}R(q)\,\mathrm d\mu(q)\in(0,\infty)$ 以使总体真目标良定），$r_0\in L^1(\mathcal Q,\mu)$ 为任意可测上下文基线（记 $\bar r_0:=\int_{\mathcal Q}r_0\,\mathrm d\mu$）。策略采用带上下文特征微扰与上下文偏置的预条件 Softmax：
$$
\pi_\theta(a\mid q) = \frac{\exp\bigl(\langle\theta,\phi(q,a)\rangle + b(q,a)\bigr)}{\sum_{a'\in\mathcal A}\exp\bigl(\langle\theta,\phi(q,a')\rangle + b(q,a')\bigr)}, \qquad \dot\theta = P\,F_{\rm drift}(\theta)\ \ (p_- I_d\preceq P\preceq p_+ I_d),
$$
其中特征与偏置分解为共享主干加有界异质微扰：
$$
\phi(q,a) = \phi_0(a) + \delta\phi(q,a),\quad \sup_{q\in\mathcal Q,a\in\mathcal A}\|\delta\phi(q,a)\|_2 \le \Delta_\phi;\qquad
b(q,a) = b_0(a) + \delta b(q,a),\quad \sup_{q\in\mathcal Q,a\in\mathcal A}|\delta b(q,a)| \le \Delta_b. \tag{2.2}
$$
（标准情形 $b_0\equiv 0$ 即直接对应 $|b(q,a)|\le\Delta_b$；保留共享先验偏置 $b_0(a)$ 用于零初值 $\theta(0)=0$ 的无损嵌入。）定义共享参考策略 $\bar\pi_\theta(a):=\frac{\exp(\langle\theta,\phi_0(a)\rangle+b_0(a))}{\sum_{a'}\exp(\langle\theta,\phi_0(a')\rangle+b_0(a'))}$、参考残余质量 $\bar\varepsilon(\theta):=1-\bar\pi_\theta(0)\in(0,1)$、参考横截坐标 $\bar y_b(\theta):=\bar\pi_\theta(b)/\bar\varepsilon(\theta)\in\overline{\Delta_{m-1}}$（$b=1,\dots,m$，$\bar S_2:=\sum_{b=1}^m\bar y_b^2$），以及主干特征 Gram 矩阵 $G_{\Phi_0}:=\Phi_0 P\Phi_0^\top = \alpha I_M + \rho\mathbf 1_M\mathbf 1_M^\top + E_0$（$\alpha>0, E_0=E_0^\top$）。进一步记零和子空间 $\mathbf 1_M^\perp$ 上的精确算子范数
$$
\|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2 := \sup_{v\perp\mathbf 1_M,\,\|v\|_2=1} v^\top G_{\Phi_0} v \;\le\; \alpha + \|E_0\|_2,
$$
它对任意特征平移 $\phi_0(a)\mapsto\phi_0(a)+v_{\rm shift}$（即对任意大的 $\rho\in\mathbb R$）**精确不变**。

**引理 31.7（可测无界尺度 $R(q)$ 的逐点完全擦除与最差动作开锥）.**
1. **逐上下文精确擦除**：对**每一个** $q\in\mathcal Q$，无论在无平滑（$\delta=0$）人口 std 归一化梯度 $u_q(\theta)=\nabla_\theta J_q(\theta)/\sigma_q(\theta)$ 中，还是在任意有限 $G\ge 2$ 样本 std 估计量 $g_q^{(S)}$ 的**每一条采样路径** $(a_1,\dots,a_G)$ 上，$R(q)>0$ 与 $r_0(q)$ 均**逐点恒等消去**：
   $$
   u_q(\theta) = \sqrt{\frac{\pi_\theta(c(q)\mid q)}{1-\pi_\theta(c(q)\mid q)}}\,S_q(c(q);\theta),\qquad
   g_q^{(S)}(a_{1:G};\theta) = \begin{cases}
   0, & n_{c(q)}\in\{0,G\},\\[4pt]
   \dfrac{1}{G\sqrt{\hat p_{c(q)}(1-\hat p_{c(q)})}}\sum_{i=1}^G\bigl(\mathbf 1[a_i=c(q)]-\hat p_{c(q)}\bigr)S_q(a_i;\theta), & 1\le n_{c(q)}\le G-1.
   \end{cases}
   $$
2. **真实目标下的严格最差动作**：真实总体目标为 $J(\theta)=\bar r_0 + \sum_{c=0}^{M-1}\int_{\mathcal Q_c}R(q)\pi_\theta(c\mid q)\,\mathrm d\mu(q)$。在可积正函数锥中定义非空开半空间交
   $$
   \mathcal K_{\rm worst}^{\infty}(\mu) := \left\{R\in L^1_+(\mathcal Q,\mu) : R(q)>0\ \mu\text{-a.e.},\ \ \int_{\mathcal Q_0}R(q)\,\mathrm d\mu(q) < \min_{1\le c\le M-1}\int_{\mathcal Q_c}R(q)\,\mathrm d\mu(q)\right\},
   $$
   则对一切 $R\in\mathcal K_{\rm worst}^{\infty}(\mu)$，纯动作 $0$ 策略达到严格最低的常动作期望回报 $\bar r_0+\bar R_0 < \bar r_0+\min_{c\ne 0}\bar R_c$，而 GRPO 的人口/样本 std 动力学流对 $R\in\mathcal K_{\rm worst}^{\infty}(\mu)$ 的选取**完全失明**。

**证明.** 在 $r(q,a)=R(q)\mathbf 1[a=c]+r_0(q)$ 下，$x_q(a;\theta)=R(q)(\delta_{ac}-\pi_q(c))$、$\sigma_q(\theta)=R(q)\sqrt{\pi_q(c)(1-\pi_q(c))}$；利用 $\sum_a\pi_q(a)S_q(a;\theta)=0$ 得 $\nabla_\theta J_q(\theta)=R(q)\pi_q(c)S_q(c;\theta)$，除以 $\sigma_q(\theta)>0$ 消去 $R(q)$。样本 std 下 $R_{q,i}-\bar R_q=R(q)(\mathbf 1[a_i=c]-\hat p_c)$ 且 $s_q=R(q)\sqrt{\hat p_c(1-\hat p_c)}$，当 $1\le n_c\le G-1$ 时 $R(q)>0$ 在分子分母逐路径精确约去。第 2 条由积分线性性直接得出。$\square$

---

### §2.2 $(H)$ 与 $(H_\Lambda)$ 之间常数 $\sqrt{1.05}$ 的精细分析：精确 SOS 恒等式、一维归约与紧致闭式判据（定理 31.8）

回忆在纯 tabular one-hot 流中（$m=M-1\ge 2$，$y\in\overline{\Delta_{m-1}}$，$S_k(y):=\sum_{c=1}^m y_c^k$），径向吹起指数为 $\Lambda(y)=\kappa_G(1+S_2(y))(\mu_0-R_\mu(y))$，其中
$$
R_\mu(y) := \frac{\sum_{c=1}^m \mu_c\sqrt{y_c}(1+y_c)}{1 + S_2(y)},\qquad M_\Lambda(\mu) := \max_{y\in\overline{\Delta_{m-1}}} R_\mu(y).
$$
原 `proof/20` 注 20.4 与 `proof/22` 定理 22.2 使用粗略多项式上界给出了 $M_\Lambda(\mu)\le\sqrt{1.05}\|\mu_{-0}\|_2\approx 1.024695\|\mu_{-0}\|_2$。下面的定理彻底厘清 $M_\Lambda(\mu)/\|\mu_{-0}\|_2$ 的精确代数与几何结构：

**定理 31.8（径向包络 $M_\Lambda(\mu)$ 的精确 SOS 分解、紧致普适常数与分布感知闭式判据）.** 设 $M=m+1\ge 3$，$\mu_{-0}=(\mu_1,\dots,\mu_m)\in\mathbb R^m_{>0}$。

1. **(a)（精确平方和 SOS 恒等式与对称竞争池的零间隙充要定理）** 对一切 $m\ge 2$ 与一切 $y\in\overline{\Delta_{m-1}}$，精确成立如下初等平方和（SOS）分解：
   $$
   \sqrt{m}\Bigl(1 + \sum_{c=1}^m y_c^2\Bigr) - \sum_{c=1}^m\sqrt{y_c}(1+y_c) \;=\; \frac{1}{2\,m^{3/2}}\sum_{c=1}^m\bigl(\sqrt{m y_c}-1\bigr)^2\Bigl(2 m y_c + 2\sqrt{m y_c} + m + 1\Bigr) \;\ge\; 0, \tag{2.3}
   $$
   且等号成立**当且仅当** $y=(\frac1m,\dots,\frac1m)$ 为重心。特别地：
   - 当竞争者权重对称（$\mu_1=\dots=\mu_m=\frac{1-\mu_0}{m}$）时，**对一切 $M\ge 3$ 精确成立 $M_\Lambda(\mu)\equiv\|\mu_{-0}\|_2=\frac{1-\mu_0}{\sqrt{M-1}}$**，即 $(H_\Lambda)\iff(H)\iff\mu_0>\frac{1}{1+\sqrt{M-1}}$ **零间隙等价**；
   - 作为直接推论，当全权重均匀 $\mu_0=\mu_1=\dots=\mu_m=\frac{1}{M}$（$M\ge 3$）时，在**整张闭单纯形 $\overline{\Delta_{m-1}}$ 的每一点（含全部内点与边界平衡点）**上严格成立 $\Lambda(y)\le\kappa_G(1+S_2)\bigl(\frac{1}{M}-\frac{M-1}{M\sqrt{M-1}}\bigr)<0$（从而用 4 行纯代数彻底证明了 `proof/17` §17.4 对 $M\ge 4$ 仅数值枚举而未获证明的结论：“均匀权重下任意 $M\ge 3$ 的所有图平衡点皆满足 $\Lambda<0$”）。
2. **(b)（任意 $M\ge 3$ 最坏比值常数 $\gamma_\star(m)$ 的精确一维归约与闭式代数解）** 定义固定维度 $M=m+1$ 下的精确紧致最坏比值常数 $\gamma_\star(m):=\sup_{\mu_{-0}\in\mathbb R^m_{>0}}\frac{M_\Lambda(\mu)}{\|\mu_{-0}\|_2}$。则：
   - **(i) 精确一维归约**：对一切 $m\ge 2$，$\gamma_\star(m)$ 在单参数曲线 $y^{(m)}(u):=\bigl(u,\frac{1-u}{m-1},\dots,\frac{1-u}{m-1}\bigr)$（$u\in[\frac1m,1]$）上精确达到：
     $$
     \gamma_\star(m) = \max_{y\in\overline{\Delta_{m-1}}}\sqrt{1 + \frac{S_3(y)-S_2(y)^2}{(1+S_2(y))^2}} = \max_{u\in[\frac1m,1]}\sqrt{1 + \frac{S_3(y^{(m)}(u)) - S_2(y^{(m)}(u))^2}{\bigl(1 + S_2(y^{(m)}(u))\bigr)^2}}, \tag{2.4}
     $$
     且在极值点 $y^\star$ 处取 $\mu_c\propto\sqrt{y_c^\star}(1+y_c^\star)$ 即精确取等；
   - **(ii) $M=3$（$m=2$）精确代数闭式**：在 $u_\star=\frac{1}{2}+\frac{\sqrt{21}}{14}\approx 0.827327$（即 $u(1-u)=\frac17$）处达到精确最大值
     $$
     \gamma_\star(2) = \sqrt{\frac{49}{48}} = \frac{7}{4\sqrt{3}} = 1.010362971081845\dots \quad\bigl(\text{较 }\sqrt{1.05}\text{ 超额部分压缩 }58.0\%\bigr); \tag{2.5}
     $$
   - **(iii) 严格维度递增性与全维精确上确界 $\gamma_\infty$**：序列 $m\mapsto\gamma_\star(m)$ 严格递增，且对一切 $M\ge 3$ 的全维上确界在 $u_\infty=\sqrt{7}-2\approx 0.645751$ 处具有**精确闭式代数解**：
     $$
     \gamma_\infty := \sup_{m\ge 2}\gamma_\star(m) = \lim_{m\to\infty}\gamma_\star(m) = \sqrt{\frac{15 + 7\sqrt{7}}{32}} = 1.023478431280005\dots < \sqrt{1.05}. \tag{2.6}
     $$
3. **(c)（零优化纯先验分布感知闭式上界 $\Gamma_m(\theta_\mu)$）** 记竞争权重向量 $\mu_{-0}$ 与全 $1$ 方向 $\mathbf 1_m$ 的先验夹角余弦与正弦为
   $$
   \cos\theta_\mu := \frac{\sum_{c=1}^m\mu_c}{\sqrt{m}\,\|\mu_{-0}\|_2}\in\Bigl[\frac{1}{\sqrt m},1\Bigr],\qquad \sin\theta_\mu := \sqrt{1-\cos^2\theta_\mu}.
   $$
   则对任意固定闭式上界 $\bar\gamma\in\{\gamma_\star(m),\ \gamma_\infty\}$（无需对 $y$ 做任何优化；若完全不用一维求值可直接取纯根式常数 $\bar\gamma=\gamma_\infty=\sqrt{\frac{15+7\sqrt 7}{32}}$），恒有 $M_\Lambda(\mu)\le\Gamma(\theta_\mu;\bar\gamma)\,\|\mu_{-0}\|_2$，其中
   $$
   \Gamma(\theta_\mu;\bar\gamma) := \begin{cases}
   \cos\theta_\mu + \sqrt{\bar\gamma^2 - 1}\,\sin\theta_\mu, & \text{若 }\cos\theta_\mu \ge \dfrac{1}{\bar\gamma},\\[8pt]
   \bar\gamma, & \text{若 }\cos\theta_\mu < \dfrac{1}{\bar\gamma}.
   \end{cases} \tag{2.7}
   $$
   特别地，当 $\theta_\mu=0$（对称竞争池）时 $\Gamma(0;\gamma_\infty)\equiv 1$ **自动退回精确值 $\|\mu_{-0}\|_2$**；对一切池均有 $\Gamma(\theta_\mu;\gamma_\star(m))\le\Gamma(\theta_\mu;\gamma_\infty)<\sqrt{1.05}$，可直接替换定理 22.2 与定理 26.1 中的 $M_\Lambda^{(a)}$ 使解析盆地半径严格扩大！

### 证明

**(a)** 令 $s_c:=\sqrt{m y_c}\ge 0$（故 $y_c=s_c^2/m$，且单纯形约束 $\sum_{c=1}^m y_c=1$ 等价于 $\sum_{c=1}^m(s_c^2-1)=0$）。将左端加上恒为零的项 $\frac{m-1}{2\sqrt m}\bigl(\sum_{c=1}^m y_c - 1\bigr)$ 并逐坐标整理：
$$
\sqrt{m}\Bigl(1+\sum_{c=1}^m y_c^2\Bigr)-\sum_{c=1}^m\sqrt{y_c}(1+y_c) + \frac{m-1}{2\sqrt m}\sum_{c=1}^m\Bigl(\frac{s_c^2}{m}-1\Bigr)
= \frac{1}{2m^{3/2}}\sum_{c=1}^m\Bigl[2s_c^4 - 2s_c^3 + (m-1)s_c^2 - 2ms_c + (m+1)\Bigr].
$$
直接展开右端因式：$(s_c-1)^2(2s_c^2+2s_c+m+1)=(s_c^2-2s_c+1)(2s_c^2+2s_c+m+1)=2s_c^4+(2-4)s_c^3+(m+1-4+2)s_c^2+(-2m-2+2)s_c+(m+1) = 2s_c^4-2s_c^3+(m-1)s_c^2-2ms_c+(m+1)$，逐项恒等！因 $s_c\ge 0$ 且 $m\ge 2$，第二个因式 $\ge m+1\ge 3>0$，故非负性及等号充要条件 $s_1=\dots=s_m=1\iff y_c\equiv\frac1m$ 得证。当 $\mu_c\equiv\bar\mu$ 时 $\|\mu_{-0}\|_2=\sqrt m\bar\mu$，(2.3) 给出 $R_\mu(y)\le\|\mu_{-0}\|_2$ 且在 $y_c\equiv\frac1m$ 取等，即 $M_\Lambda(\mu)=\|\mu_{-0}\|_2$。

**(b)** 先交换上确界次序并对 $\mu_{-0}$ 用 Cauchy–Schwarz（注意 $y_c\ge 0$ 使极值向量分量非负，闭包上可逼近正权重）：
$$
\gamma_\star(m) = \max_{y\in\overline{\Delta_{m-1}}}\frac{\|\sqrt{y}\odot(1+y)\|_2}{1+S_2(y)} = \max_{y\in\overline{\Delta_{m-1}}}\frac{\sqrt{\sum_{c=1}^m y_c(1+2y_c+y_c^2)}}{1+S_2(y)} = \max_{y\in\overline{\Delta_{m-1}}}\sqrt{1 + \frac{S_3(y)-S_2(y)^2}{(1+S_2(y))^2}},
$$
这里用了 $\sum_c y_c=1$ 与 $1+2S_2+S_3=(1+S_2)^2 + (S_3-S_2^2)$。固定任意 $S_2\in[\frac1m,1)$（$S_2=1$ 时 $S_3=1$，分式为 $0$），在紧集 $\{y\in\overline{\Delta_{m-1}}:\sum_c y_c^2=S_2\}$ 上最大化 $S_3(y)=\sum_c y_c^3$：
1. 设某极大点 $y^\star$ 的正支撑集为 $S=\{c:y_c^\star>0\}$，记 $k:=|S|\in\{2,\dots,m\}$（因 $S_2<1$ 必有 $k\ge 2$，且 $S_2>\frac1k$ 否则 $y_c^\star\equiv\frac1k$）。在开单纯形面 $\Delta_S^\circ$ 上由 Lagrange 乘子法存在 $\lambda,\nu\in\mathbb R$ 使对一切 $c\in S$ 有 $3(y_c^\star)^2 = 2\lambda y_c^\star + \nu$。该二次方程至多有两个不同正根 $u > v > 0$！
2. 设 $y^\star$ 在 $S$ 上取 $r$ 个 $u$ 与 $k-r$ 个 $v$（$1\le r\le k-1$），记 $d:=S_2-\frac1k>0$。由 $ru+(k-r)v=1$ 与 $ru^2+(k-r)v^2=S_2$ 解出 $u=\frac1k+\sqrt{\frac{k-r}{rk}d}$、$v=\frac1k-\sqrt{\frac{r}{(k-r)k}d}$，直接代入 $ru^3+(k-r)v^3$ 得
   $$
   S_3 = \frac{1}{k^2} + \frac{3d}{k} + \frac{k-2r}{\sqrt{r(k-r)k}}\,d^{3/2}.
   $$
   因 $r\mapsto\frac{k-2r}{\sqrt{r(k-r)}}$ 在 $\{1,\dots,k-1\}$ 上严格递减，**必取 $r=1$**！
3. 当 $r=1$ 时，令 $t:=\frac1k\in[\frac1m,\min(\frac12,S_2))$，则 $S_3$ 写为 $f(t):=3t S_2 - 2t^2 + \frac{1-2t}{\sqrt{1-t}}(S_2-t)^{3/2}$。对 $t$ 求导并作代换 $w:=\sqrt{\frac{S_2-t}{1-t}}\in(0,1)$（因 $t<S_2<1$），精确因式分解为（并经 [`experiments/r39_apriori_basins_rkhs.py`](../experiments/r39_apriori_basins_rkhs.py) §S2a 符号核验残差为 $0$）：
   $$
   f'(t) = -\,\frac{(1-w)^2\,\bigl[2t(1-w)+3w\bigr]}{2} \;<\; 0!
   $$
   因此 $f(t)$ 关于 $t=\frac1k$ 严格递减，即关于支撑基数 $k$ **严格递增**，故最大值必在 $k=m, r=1$ 处（即一维曲线 $y^{(m)}(u)$，$u\in[\frac1m,1]$）达到，证毕 (2.4)，且同时证明 $m\mapsto\gamma_\star(m)$ 严格递增！
4. 当 $m=2$ 时，$y=(u,1-u)$，令 $p:=u(1-u)\in[0,\frac14]$，则 $S_2=1-2p,\ S_3=1-3p,\ S_3-S_2^2=p(1-4p),\ 1+S_2=2(1-p)$。对 $\frac{p(1-4p)}{4(1-p)^2}$ 求导得 $\frac{1-7p}{4(1-p)^3}=0\iff p_\star=\frac17\in(0,\frac14)$，代入得最大增量 $\frac{(1/7)(3/7)}{4(6/7)^2}=\frac{1}{48}$，即 $\gamma_\star(2)=\sqrt{1+\frac{1}{48}}=\frac{7}{4\sqrt 3}$。
5. 对全维极限：一方面对任意 $m$ 与 $y\in\overline{\Delta_{m-1}}$，由 $\ell_3\le\ell_2$ 范数单调性恒有 $S_3(y)\le S_2(y)^{3/2}$；令 $t=\sqrt{S_2}\in(0,1]$，考察 $\psi(t):=\frac{t^3(1-t)}{(1+t^2)^2}$，求导得 $\psi'(t)=\frac{t^2(3-4t-t^2)}{(1+t^2)^3}$，其在 $(0,1]$ 内唯一驻点为二次方程 $t^2+4t-3=0$ 的正根 $t_\star=\sqrt 7-2$。利用 $1+t_\star^2=4(1-t_\star)$ 代入化简得
   $$
   \psi(t_\star) = \frac{t_\star^3}{16(1-t_\star)} = \frac{(\sqrt 7-2)^3(3+\sqrt 7)}{32} = \frac{7\sqrt 7 - 17}{32},
   $$
   故 $\gamma_\star(m)<\sqrt{1+\frac{7\sqrt 7-17}{32}}=\sqrt{\frac{15+7\sqrt 7}{32}}=\gamma_\infty$；另一方面沿 $y^{(m)}(t_\star)$ 令 $m\to\infty$，有 $S_2\to t_\star^2,\ S_3\to t_\star^3$，即 $\lim_{m\to\infty}\gamma_\star(m)=\gamma_\infty$。

**(c)** 记向量 $w(y)_c:=\frac{\sqrt{y_c}(1+y_c)}{1+S_2(y)}$ 与投影标量 $a(y):=\langle w(y),\frac{\mathbf 1_m}{\sqrt m}\rangle$。由 (a) 知 $a(y)\in(0,1]$，由 (b) 知 $\|w(y)\|_2\le\bar\gamma$，故正交分量满足 $\|w(y)-a(y)\frac{\mathbf 1_m}{\sqrt m}\|_2\le\sqrt{\bar\gamma^2-a(y)^2}$。将单位化竞争向量正交分解为 $\frac{\mu_{-0}}{\|\mu_{-0}\|_2}=(\cos\theta_\mu)\frac{\mathbf 1_m}{\sqrt m}+(\sin\theta_\mu)e_\mu$（$e_\mu\perp\mathbf 1_m,\ \|e_\mu\|_2=1$），由 Cauchy–Schwarz 得 $\frac{R_\mu(y)}{\|\mu_{-0}\|_2}\le h(a(y)):=a(y)\cos\theta_\mu+\sqrt{\bar\gamma^2-a(y)^2}\sin\theta_\mu$。凹函数 $h(a)$ 在 $[0,\bar\gamma]$ 上的无约束极大点为 $a_{\rm unc}=\bar\gamma\cos\theta_\mu$（极大值 $\bar\gamma$）；当 $\cos\theta_\mu\ge 1/\bar\gamma$ 时 $a_{\rm unc}\ge 1$，故 $h$ 在区间 $[0,1]$ 上严格递增，最大值在右端点 $a=1$ 处取到 $h(1)=\cos\theta_\mu+\sqrt{\bar\gamma^2-1}\sin\theta_\mu$；当 $\cos\theta_\mu<1/\bar\gamma$ 时在 $a_{\rm unc}\in(0,1)$ 处取到 $\bar\gamma$，证毕 (2.7)。$\square$

---

### §2.3 无限上下文 Population Std 全图反学习吸引盆地、$O(t^{-2})$ 冻结率与 $\Delta_\phi>0$ 内点分岔定理（定理 31.9）

在 §2.1 的无限上下文设定下，固定参数球半径 $R_\Theta\in(0,\infty]$（**当 $\Delta_\phi=0$ 时取 $R_\Theta=\infty$ 且约定 $R_\Theta\Delta_\phi:=0$，结论在无界全空间 $\mathbb R^d$ 上全局成立**；当 $\Delta_\phi>0$ 时 $R_\Theta<\infty$ 为投影球或无投影轨线逃逸前的先验半径）。定义有效上下文 logit 振幅与两个纯先验扰动常数：
$$
\hat\Delta := 2(R_\Theta\Delta_\phi + \Delta_b),\qquad \eta_{\hat\Delta}:=e^{\hat\Delta}-1,\qquad \kappa_{2\hat\Delta}:=e^{2\hat\Delta}-1,
$$
$$
C_{\rm bias}(\mu,\hat\Delta) := \eta_{\hat\Delta}\left(\mu_0 + \sqrt{\frac{2(M-1)}{M}}\|\mu_{-0}\|_2\right) + e^{\hat\Delta}\kappa_{2\hat\Delta}\bigl(\mu_0 + \|\mu_{-0}\|_2\bigr), \tag{2.8}
$$
$$
C_{\rm score}(\mu,\Delta_\phi,\hat\Delta) := 2\Delta_\phi\sqrt{p_+}\left(\mu_0 e^{\frac32\hat\Delta} + \sqrt{\frac{M-1}{M}}\,e^{\hat\Delta}\|\mu_{-0}\|_2\right), \tag{2.9}
$$
以及平移不变的紧致临界半径（记 $\widehat M_\Lambda(\mu):=\Gamma(\theta_\mu;\gamma_\star(M-1))\|\mu_{-0}\|_2$ 或纯根式 $\Gamma(\theta_\mu;\gamma_\infty)\|\mu_{-0}\|_2$，$B_\Phi(\mu):=\sqrt{\mu_0^2+\frac{M-1}{M}\max_{b\ne 0}\mu_b^2}$）：
$$
\varepsilon_{\rm crit}^{\infty\text{-pop}} := \frac{\alpha\bigl(\mu_0 - \widehat M_\Lambda(\mu)\bigr) - \|E_0\|_2 B_\Phi(\mu) - \|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2 C_{\rm bias}(\mu,\hat\Delta) - \sqrt{\|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2}\,C_{\rm score}(\mu,\Delta_\phi,\hat\Delta)}{\alpha\bigl(\mu_0 - \frac12\widehat M_\Lambda(\mu)\bigr)}. \tag{2.10}
$$

**定理 31.9（无限上下文 Population Std 全图反学习吸引盆地与 $\Delta_\phi>0$ 分岔结构）.**

1. **(a)（无限上下文扰动紧界与 $\Delta_\phi=0$ 下的全空间 $O(t^{-2})$ 最差动作冻结）** 设 $(H):\mu_0\ge\|\mu_{-0}\|_2$ 成立。记参考残余衰减率 $g_{\rm ctx,\phi}(\theta):=-\dot{\bar\varepsilon}/\bar\varepsilon^{3/2}$ 与零扰动基准流 $g_{G_{\Phi_0}}(\bar\varepsilon,\bar y)$（定理 26.1）。则对 $\Theta_R$ 内一切 $\theta$ 恒成立：
   $$
   \frac{\bigl|g_{\rm ctx,\phi}(\theta) - g_{G_{\Phi_0}}(\bar\varepsilon,\bar y)\bigr|}{\kappa_G(1+\|\bar y\|_2^2)\sqrt{1-\bar\varepsilon}} \;\le\; \|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2\,C_{\rm bias}(\mu,\hat\Delta) + \sqrt{\|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2}\,C_{\rm score}(\mu,\Delta_\phi,\hat\Delta). \tag{2.11}
   $$
   特别地，当 $\Delta_\phi=0$（允许任意不可数无穷上下文、任意可测悬殊奖励尺度 $R\in\mathcal K_{\rm worst}^\infty(\mu)$ 及任意有界异质偏置 $|b(q,a)-b_0(a)|\le\Delta_b$）且 $\varepsilon_{\rm crit}^{\infty\text{-pop}}>0$ 时，**全图开区域 $\mathcal B_{\rm pop}^\infty:=\{\theta\in\mathbb R^d:\bar\varepsilon(\theta)<\varepsilon_{\rm crit}^{\infty\text{-pop}}\}$ 前向不变**：从其中任意初值出发，均有 $\bar\varepsilon(t)\le(\bar\varepsilon(0)^{-1/2}+\frac{c_-}{2}t)^{-2}=O(t^{-2})$ 严格单调降至 $0$，全测度空间一致锁死最差动作 $\operatorname*{ess\,inf}_{q\in\mathcal Q}\pi_{\theta(t)}(0\mid q)\to 1$，真实回报坍缩至 $\lim_{t\to\infty}J(\theta(t))=\bar r_0+\bar R_0 < \bar r_0+\min_{c\ne 0}\bar R_c$。
2. **(b)（$\Delta_\phi>0$ 时的有界球单调捕获壳 vs 无界 $\mathbb R^d$ 上的内点平衡分岔反例）**
   - **投影/紧球捕获壳**：当 $\Delta_\phi>0$ 时，取纯先验半径 $R_\Theta=\frac{\tau_0}{2\Delta_\phi}$（如 $\tau_0=0.05$，使 $2R_\Theta\Delta_\phi=\tau_0$ 与 $\Delta_\phi$ 无关），只要对应 $\varepsilon_{\rm crit}^{\infty\text{-pop}}>0$，则在球 $\Theta_R$ 内的投影流（或到达球面 $\|\theta\|_2=R_\Theta$ 之前的原流）严格单调以 $O(t^{-2})$ 衰减至指数小反学习底板 $\bar\varepsilon_{\rm floor}\le (M-1)\exp\bigl(-c_{\Phi_0}/\Delta_\phi + O(1)\bigr)$；
   - **无界 $\mathbb R^d$ 上 $\varepsilon(t)\not\to 0$ 的严格分岔反例**：一旦允许 $\Delta_\phi>0$ 且 $\theta\in\mathbb R^d$ 无界，**不存在**使一切 $\|\delta\phi(q,a)\|_2\le\Delta_\phi$ 均满足 $\varepsilon_q(t)\to 0$ 的全局零收敛定理！具体地，取 $d=2, M=3$，满秩零和主干 $\Phi_0=[(1,1),(-1,0),(0,-1)]^\top$，$\mu=(0.6,0.2,0.2)$，任意小 $\delta\in(0,1)$，令 $\mathcal Q_0$ 上 $\Phi(q)=(1+\delta)\Phi_0$、$\mathcal Q_{1,2}$ 上 $\Phi(q)=(1-\delta)\Phi_0$（故 $\Delta_\phi=\sqrt 2\delta$）。则在对称线 $\theta=(s,s)$（$s>0$）上，精确存在**唯一全局吸引的有限内点反学习平衡点** $\theta^\star=(s^\star,s^\star)\in\mathbb R^2$（$F_{\rm drift}(\theta^\star)=0$），满足 $s^\star = \frac{1}{3\delta}\log\frac{\mu_0(1+\delta)}{\sqrt 2\mu_1(1-\delta)} + O(1)$，使所有轨迹最终冻结在严格正的指数小错误率 $\varepsilon_q(\theta^\star)=\Theta\bigl((\mu_1/\mu_0)^{\frac{1-\delta}{\delta}}\bigr)>0$ 处（策略以 $1-e^{-\Theta(1/\Delta_\phi)}$ 概率锁死最差动作 $0$，但不再满足 $t^{-2}\to 0$）。

### 证明

**(a)** 由引理 31.7，对每个 $q\in\mathcal Q_c$，将 score 拆为 $S_q(c;\theta)=\Phi_0^\top(e_c-\pi_q)+\delta S_q(c;\theta)$，其中 $\delta S_q(c;\theta)=\delta\phi(q,c)-\sum_{a'}\pi_q(a')\delta\phi(q,a')$。同时将 $\pi_q$ 相对参考分布 $\bar\pi_\theta$ 的 logit 差中心化为 $\hat b_{q,a}(\theta):=\langle\theta,\delta\phi(q,a)-\delta\phi(q,0)\rangle+\delta b(q,a)-\delta b(q,0)$，满足 $\hat b_{q,0}=0$ 且 $\sup_{q\in\mathcal Q,b\ne 0}|\hat b_{q,b}|\le\hat\Delta=2(R_\Theta\Delta_\phi+\Delta_b)$。
1. **第一部分（$\Phi_0^\top(e_c-\pi_q)$ 项）**：对固定 $c\in\mathcal A$ 与任意 $q\in\mathcal Q_c$，定理 26.3(b) 的逐点界给出 $\|v^{(c)}(\pi_q)-v^{(c)}(\bar\pi)\|_2\le(\eta_{\hat\Delta}+e^{\hat\Delta}\kappa_{2\hat\Delta})\sqrt{1-\bar\varepsilon}\sqrt{1+\bar S_2}$（当 $c=0$）以及对 $c\ne 0$ 按 $\mu_c$ 求和后的 Bochner 积分三角不等式：
   $$
   \frac{1-\bar\varepsilon}{\sqrt{1+\bar S_2}}\left\|\int_{\mathcal Q}\bigl(v^{(c(q))}(\pi_q)-v^{(c(q))}(\bar\pi)\bigr)\,\mathrm d\mu(q)\right\|_2 \le \sqrt{1-\bar\varepsilon}\,C_{\rm bias}(\mu,\hat\Delta).
   $$
   又因 $u(\bar y)^\top\mathbf 1_M=0$ 且 $\mathbf 1_M^\top v^{(c)}(\pi)=0$，双线性型 $u(\bar y)^\top G_{\Phi_0}\Delta\hat v$ 仅通过零和子空间限制 $G_{\Phi_0}|_{\mathbf 1^\perp}$ 作用，由 $\|u(\bar y)\|_2=\sqrt{1+\bar S_2}$ 即给出 (2.11) 右端第一项。
2. **第二部分（直接特征梯度微扰 $\delta S_q$ 项）**：记 $\delta u_q(\theta):=\sqrt{\frac{\pi_q(c)}{1-\pi_q(c)}}\delta S_q(c;\theta)$。
   - 当 $q\in\mathcal Q_0$（$c=0$）：利用 $1-\pi_q(0)=\varepsilon_q$，有 $\delta S_q(0;\theta)=\varepsilon_q(\delta\phi(q,0)-\sum_{b\ne 0}y_{q,b}\delta\phi(q,b))$，故 $\|\delta S_q(0;\theta)\|_2\le 2\Delta_\phi\varepsilon_q$。从而 $\bar\varepsilon^{-1/2}\|\delta u_q(\theta)\|_2\le 2\Delta_\phi\sqrt{\frac{\pi_q(0)\varepsilon_q}{\bar\varepsilon}} = 2\Delta_\phi\frac{\sqrt{W_q}}{Z_q}\sqrt{1-\bar\varepsilon}\le 2\Delta_\phi e^{\frac32\hat\Delta}\sqrt{1-\bar\varepsilon}$（因 $W_q\le e^{\hat\Delta}, Z_q\ge e^{-\hat\Delta}$）；
   - 当 $q\in\mathcal Q_c$（$c\ne 0$）：$\|\delta S_q(c;\theta)\|_2\le 2\Delta_\phi$，且 $\bar\varepsilon^{-1/2}\sqrt{\frac{\pi_q(c)}{1-\pi_q(c)}}=\alpha_q\le e^{\hat\Delta}\sqrt{\frac{\bar y_c}{1-\bar\varepsilon}}$。在 $\mathcal Q_c$ 上求积分并对 $c\ne 0$ 求和，用 $\sum_{c\ne 0}\mu_c\sqrt{\bar y_c}\le\|\mu_{-0}\|_2$ 与 $(1+\bar S_2)^{-1/2}\le\sqrt{\frac{M-1}{M}}$，结合 $|\langle\Phi_0^\top u(\bar y), P\delta u\rangle|\le\|\Phi_0^\top u(\bar y)\|_P\|P^{1/2}\delta u\|_2\le\sqrt{\|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2(1+\bar S_2)p_+}\|\delta u\|_2$，即精确给出 (2.11) 右端第二项。

最后将定理 26.1(e) 下界中的 $M_\Lambda^{(a)}$ 升级为定理 31.8 的紧致上界 $\widehat M_\Lambda(\mu)$，减去 (2.11) 即得在 $0<\bar\varepsilon<\varepsilon_{\rm crit}^{\infty\text{-pop}}$ 上 $g_{\rm ctx,\phi}(\theta)\ge c_->0$，积分 $\dot{\bar\varepsilon}\le -c_-\bar\varepsilon^{3/2}$ 即得全部结论。

**(b)** 投影球部分由切锥投影不增到球心的距离及沿球内 $\dot{\bar\varepsilon}\le -c_-\bar\varepsilon^{3/2}$ 直接得出。下面严格证明二维无界分岔反例：由置换对称性（$\mu_1=\mu_2=0.2$，$\Phi_1=\Phi_2=(1-\delta)\Phi_0$，且 $\Phi_0$ 关于第 1、2 坐标对称），对角线子空间 $\mathcal D:=\{\theta=(s,s):s\in\mathbb R\}$ 对流 $\dot\theta=F_{\rm drift}(\theta)$ 精确不变！在 $\theta=(s,s)$（$s>0$）上，计算各簇策略：
- 对 $c=0$：logits 为 $(1+\delta)(2s, -s, -s)$。记 $\eta_0:=e^{-3(1+\delta)s}$，则 $\pi_0(0)=\frac{1}{1+2\eta_0}$、$\varepsilon_0(s)=\frac{2\eta_0}{1+2\eta_0}$，中心化特征为 $\phi(0,0)-\bar\phi_0=(1+\delta)\frac{3\eta_0}{1+2\eta_0}(1,1)$，乘以归一化因子 $\sqrt{\frac{\pi_0(0)}{1-\pi_0(0)}}=\frac{1}{\sqrt{2\eta_0}}$ 得 $\langle(1,1),u_0(s,s)\rangle = \frac{3\sqrt 2(1+\delta)\sqrt{\eta_0}}{1+2\eta_0}$，当 $s\to+\infty$ 时精确渐近为 $3\sqrt 2(1+\delta)e^{-\frac32(1+\delta)s} > 0$；
- 对 $c=1,2$：logits 为 $(1-\delta)(2s,-s,-s)$，记 $\eta_1:=e^{-3(1-\delta)s}$，则 $\pi_1(1)=\frac{\eta_1}{1+2\eta_1}$，$\langle(1,1),\phi(1,1)-\bar\phi_1\rangle = (1-\delta)\bigl(-1 - \frac{2-2\eta_1}{1+2\eta_1}\bigr) = -\frac{3(1-\delta)}{1+2\eta_1}$，乘 $\sqrt{\frac{\pi_1(1)}{1-\pi_1(1)}}=\sqrt{\frac{\eta_1}{1+\eta_1}}$ 得 $\langle(1,1),u_1\rangle = -\frac{3(1-\delta)\sqrt{\eta_1}}{(1+2\eta_1)\sqrt{1+\eta_1}}$，在 $s\to+\infty$ 时渐近为 $-3(1-\delta)e^{-\frac32(1-\delta)s} < 0$！

相加得对称线标量速度 $\dot s = \frac12\langle(1,1),\dot\theta\rangle = \frac{3\kappa_G}{2}\Bigl[\frac{\sqrt 2\mu_0(1+\delta)e^{-\frac32(1+\delta)s}}{1+2\eta_0} - \frac{2\mu_1(1-\delta)e^{-\frac32(1-\delta)s}}{(1+2\eta_1)\sqrt{1+\eta_1}}\Bigr]$：
- 当 $s=0$ 时（因 $\mu_0=0.6,\mu_1=0.2,\delta\in(0,0.4)$），方括号为 $\frac{\sqrt 2\cdot 0.6(1+\delta)}{3}-\frac{0.4(1-\delta)}{3\sqrt 2}=\frac{1.2(1+\delta)-0.4(1-\delta)}{3\sqrt 2}>0$；
- 当 $s\to+\infty$ 时，因 $e^{-\frac32(1+\delta)s}/e^{-\frac32(1-\delta)s} = e^{-3\delta s}\to 0$，负项严格占优，故 $\dot s < 0$！

由连续函数介值定理（且比值因子严格单调递减），在 $(0,\infty)$ 内存在**唯一有限稳定不动点 $s^\star\in(0,\infty)$** 使 $F_{\rm drift}(s^\star,s^\star)=0$，任何对称初值均单调收敛至 $(s^\star,s^\star)$ 而非 $+\infty$。$\square$

---

### §2.4 无限上下文有限 $G$ 样本 Std 超越 $(H)$ 的整片盆地、$\Theta(t^{-1})$ 速率与零初值 $\theta(0)=0$ 先验条件（定理 31.10）

**定理 31.10（无限上下文有限 $G$ 样本 Std 超越 $(H)$ 整片盆地与标准零初值先验判据）.** 在 §2.1 设定下，设 $G\ge 2$，$\mu_{\max}:=\max_{1\le c\le M-1}\mu_c$，记 $\hat\Delta:=2(R_\Theta\Delta_\phi+\Delta_b)$（$\Delta_\phi=0$ 时 $R_\Theta=\infty,\ R_\Theta\Delta_\phi=0$）与 $G_\perp:=\|G_{\Phi_0}|_{\mathbf 1^\perp}\|_2$。假设满足超越 $(H)$ 的**纯先验频率–扰动条件**：
$$
A_{\rm samp}^{\infty} := \sqrt{G-1}\left[\alpha\bigl(\mu_0 e^{-2\hat\Delta} - \mu_{\max}e^{2\hat\Delta}\bigr) - \|E_0\|_2\mu_0 e^{2\hat\Delta} - 2\Delta_\phi\sqrt{\frac{M-1}{M}p_+ G_\perp}\,(\mu_0+\mu_{\max})e^{2\hat\Delta}\right] > 0, \tag{2.12}
$$
并定义高阶余项系数：
$$
B_{\rm samp}^{\infty} := 2(G-1)^{3/2}\sinh(2\hat\Delta)e^{2\hat\Delta}\left[\alpha\mu_{\max}+\|E_0\|_2\mu_0 + 2\Delta_\phi\sqrt{\frac{M-1}{M}p_+ G_\perp}(\mu_0+\mu_{\max})\right]
$$
$$
\qquad\qquad + \frac{G(G-1)}{2}e^{4\hat\Delta}\left[\alpha\mu_{\max} + \sqrt 2\|E_0\|_2\Bigl(\frac{\mu_0}{2}+\mu_{\max}\Bigr) + 2\Delta_\phi\sqrt{\frac{M-1}{M}p_+ G_\perp}(\mu_0+2\mu_{\max})\right]. \tag{2.13}
$$
则：
1. **(a)（$M$-无关一致微分不等式）** 对 $\Theta_R$ 内一切满足 $\bar\varepsilon(\theta)\in(0,e^{-2\hat\Delta})$ 的 $\theta$ 及一切 $\bar y\in\overline{\Delta_{M-2}}$，有限 $G$ 样本 std 期望流满足
   $$
   \dot{\bar\varepsilon} \;\le\; -\,\bar\varepsilon^2(1-\bar\varepsilon)\bigl(1+\|\bar y\|_2^2\bigr)\Bigl[A_{\rm samp}^\infty\bigl(1-e^{2\hat\Delta}\bar\varepsilon\bigr)^{G-1} - B_{\rm samp}^\infty\,\bar\varepsilon\Bigr]. \tag{2.14}
   $$
2. **(b)（超越 $(H)$ 的显式全图盆地与双侧 $\Theta(t^{-1})$ 包络）** 方程 $\frac{\bar\varepsilon}{(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}}=\frac{A_{\rm samp}^\infty}{B_{\rm samp}^\infty}$ 在 $(0,e^{-2\hat\Delta})$ 内有唯一正根 $\varepsilon_1^{\rm samp,\infty}$（满足闭式有理下界 $\varepsilon_1^{\rm samp,\infty}\ge\frac{A_{\rm samp}^\infty}{B_{\rm samp}^\infty + (G-1)e^{2\hat\Delta}A_{\rm samp}^\infty}$）。当 $\Delta_\phi=0$ 时，对一切满足 $\bar\varepsilon(0)<\varepsilon_1^{\rm samp,\infty}$ 的初值，即使 $(H)$ 条件失败（$\mu_0<\|\mu_{-0}\|_2$），均有 $\dot{\bar\varepsilon}<0$ 严格单调收敛、$\operatorname*{ess\,inf}_{q\in\mathcal Q}\pi_{\theta(t)}(0\mid q)\to 1$，且存在显式常数 $0<C_-\le C_+<\infty$ 使 $\frac{1}{\bar\varepsilon(0)^{-1}+C_+ t}\le\bar\varepsilon(t)\le\frac{1}{\bar\varepsilon(0)^{-1}+C_- t}$（$\forall t\ge 0$）。
3. **(c)（标准零初始化 $\theta(0)=0$ 直接落入坏盆地的两条纯先验判据——彻底消除中间初值假设）**
   - **(i) 零初值 + 零基线偏置（$b_0\equiv 0$，即初始均匀策略 $\bar\pi_0\equiv\frac1M$）**：$\theta(0)=0$ 直接满足 $\bar\varepsilon(0)=\frac{M-1}{M}<\varepsilon_{\rm crit}$ 的纯先验充分条件为：
     - **Population Std（$E_0=0,\ \Delta_\phi=\Delta_b=0,\ \mu_{-0}$ 对称）**：**当且仅当** $\mu_0 > \frac{M+1}{M+1+2\sqrt{M-1}}$（例如 $M=3$ 时 $\mu_0>2-\sqrt 2\approx 0.585786$；对一般非零扰动只需将 $\bar\varepsilon(0)=\frac{M-1}{M}<\varepsilon_{\rm crit}^{\infty\text{-pop}}$ 直接化为 $\mu_0$ 的线性不等式）；
     - **Sample Std（$E_0=0,\ \Delta_\phi=\Delta_b=0$）**：**当且仅当** $\frac{\mu_0}{\mu_{\max}} > 1 + \frac12 G\sqrt{G-1}(M-1)M^{G-2}$；
   - **(ii) 零初值 + 先验参考策略偏置 $b_0(a)$（覆盖任意接近阈值的 $\mu_0>\mu_{\max}$）**：由于共享偏置 $b_0(a)$ 不进入 $\dot{\bar z}=\Phi_0\dot\theta$ 且对 $\hat\Delta$ **零贡献**，对任意满足 $\varepsilon_{\rm crit}\in\{\varepsilon_{\rm crit}^{\infty\text{-pop}}, \varepsilon_1^{\rm samp,\infty}\}\subset(0,1)$ 为正的池，标准零初值 $\theta(0)=0$ 落入全图反学习盆地**当且仅当**
     $$
     \sum_{b=1}^{M-1}\exp\bigl(b_0(b)-b_0(0)\bigr) < \frac{\varepsilon_{\rm crit}}{1-\varepsilon_{\rm crit}} \qquad\Bigl(\text{充分条件：}\beta_{\rm prior}:=b_0(0)-\max_{b\ne 0}b_0(b) > \log\frac{(M-1)(1-\varepsilon_{\rm crit})}{\varepsilon_{\rm crit}}\Bigr). \tag{2.15}
     $$

### 证明

**(a)** 对每个 $q\in\mathcal Q_c$，由 $Z_q=(1-\bar\varepsilon)+\bar\varepsilon W_q\in[e^{-\hat\Delta},e^{\hat\Delta}]$，有 $\pi_q(b)\in[e^{-2\hat\Delta},e^{2\hat\Delta}]\bar\varepsilon\bar y_b$（$\forall b\ne 0$）、$\varepsilon_q\in[e^{-2\hat\Delta},e^{2\hat\Delta}]\bar\varepsilon$ 及 $(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}\le\pi_q(0)^{G-1}\le(1-e^{-2\hat\Delta}\bar\varepsilon)^{G-1}$。利用中值定理不等式
$$
(1-e^{-2\hat\Delta}\bar\varepsilon)^{G-1} - (1-e^{2\hat\Delta}\bar\varepsilon)^{G-1} \le (G-1)(e^{2\hat\Delta}-e^{-2\hat\Delta})\bar\varepsilon = 2(G-1)\sinh(2\hat\Delta)\,\bar\varepsilon,
$$
将 $\mathbb E[g_q^{(S)}\mid\theta]=\Phi_0^\top(F_1^{(c)}(\pi_q)+F_2^{(c)}(\pi_q)) + \delta g_q^{(S)}$ 按四块估计：
1. **$\alpha I_M$ 在 $F_1$ 上**：$u(\bar y)^\top F_1^{(0)}(\pi_q)=\sqrt{G-1}\pi_q(0)^{G-1}\sum_{b\ne 0}\pi_q(b)(1+\bar y_b)\ge\sqrt{G-1}e^{-2\hat\Delta}(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}\bar\varepsilon(1+\bar S_2)$；对 $c\ne 0$，$-u(\bar y)^\top F_1^{(c)}(\pi_q)=\sqrt{G-1}\pi_q(0)^{G-1}\pi_q(c)(1+\bar y_c)\le\sqrt{G-1}e^{2\hat\Delta}[(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}+2(G-1)\sinh(2\hat\Delta)\bar\varepsilon]\bar\varepsilon\bar y_c(1+\bar y_c)$，按 $\mu_c\le\mu_{\max}$ 求和得系数 $\mu_{\max}$；
2. **$E_0$ 在 $F_1$ 上**：$\int_{\mathcal Q}F_1^{(c(q))}(\pi_q)\,\mathrm d\mu(q) = \sqrt{G-1}\sum_{c=1}^{M-1}\gamma_c(e_0-e_c)$，其中 $|\gamma_c|\le\max(\mu_0,\mu_c)(1-e^{-2\hat\Delta}\bar\varepsilon)^{G-1}e^{2\hat\Delta}\bar\varepsilon\bar y_c = \mu_0 e^{2\hat\Delta}[(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}+2(G-1)\sinh(2\hat\Delta)\bar\varepsilon]\bar\varepsilon\bar y_c$（因 $A_{\rm samp}^\infty>0\implies\mu_0>\mu_{\max}$），结合 $\|\sum_c\bar y_c(e_0-e_c)\|_2=\sqrt{1+\bar S_2}$ 与 $\|u(\bar y)\|_2=\sqrt{1+\bar S_2}$ 即得 $\|E_0\|_2$ 项；
3. **$\alpha I_M$ 与 $E_0$ 在 $F_2$（$k\ge 2$）上**：与 `goal/w4` 定理 W4.2(2) 相同，对 $q\in\mathcal Q_0$ 每条路径仍有 $-u(\bar y)^\top v_0(n)\le 0$（符号仅取决于样本计数 $n$ 而与 $\pi_q$ 无关！）；对 $q\in\mathcal Q_c$（$c\ge 1$），$\mathbb P_{\pi_q}(n_c\ge 1, k_n\ge 2)\le G(G-1)\varepsilon_q\pi_q(c)\le G(G-1)e^{4\hat\Delta}\bar\varepsilon^2\bar y_c$，且对 $q\in\mathcal Q_0$ 有 $\mathbb P_{\pi_q}(k_n\ge 2)\le\frac12 G(G-1)\varepsilon_q^2\le\frac12 G(G-1)e^{4\hat\Delta}\bar\varepsilon^2$，乘以 $\|v_q(n)\|_2\le\frac{1}{\sqrt 2}$ 即得 $e^{4\hat\Delta}$ 放大的 $F_2$ 界；
4. **直接特征微扰 $\delta g_q^{(S)}$ 项**：$k_n=1$ 层向量的 $\delta\phi$ 部分范数 $\le\frac{2\sqrt{G-1}}{G}\Delta_\phi$，乘触发概率上界 $G(1-e^{-2\hat\Delta}\bar\varepsilon)^{G-1}e^{2\hat\Delta}\bar\varepsilon$（在 $\mathcal Q_0$ 上）及 $\cdot\bar y_c$（在 $\mathcal Q_c$ 上）；$k_n\ge 2$ 层逐路径 $\|\delta g_q^{(S)}\|_2\le 2\Delta_\phi$（定理 28.1(a)），乘上述 $k_n\ge 2$ 概率上界并对 $c$ 求和；最后乘 $|\langle\Phi_0^\top u(\bar y), P v\rangle|\le\sqrt{\frac{M-1}{M}p_+ G_\perp}(1+\bar S_2)\|v\|_2$ 即精确合并出 $A_{\rm samp}^\infty$ 与 $B_{\rm samp}^\infty$ 中的全部系数！

**(b)–(c)** 单调性与双侧积分同定理 27.2(c)；其中唯一根的闭式有理下界由 Bernoulli 不等式 $(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}\ge 1-(G-1)e^{2\hat\Delta}\bar\varepsilon$ 直接给出：在 $\bar\varepsilon=\frac{A_{\rm samp}^\infty}{B_{\rm samp}^\infty+(G-1)e^{2\hat\Delta}A_{\rm samp}^\infty}<\frac{1}{(G-1)e^{2\hat\Delta}}$ 处有 $\frac{\bar\varepsilon}{(1-e^{2\hat\Delta}\bar\varepsilon)^{G-1}}\le\frac{\bar\varepsilon}{1-(G-1)e^{2\hat\Delta}\bar\varepsilon}=\frac{A_{\rm samp}^\infty}{B_{\rm samp}^\infty}$，结合左端严格递增性即得 $\varepsilon_1^{\rm samp,\infty}\ge\frac{A_{\rm samp}^\infty}{B_{\rm samp}^\infty+(G-1)e^{2\hat\Delta}A_{\rm samp}^\infty}$。(c)(i) 将 $\bar\varepsilon(0)=\frac{M-1}{M}$ 直接代入 $\frac{\mu_0-M_\Lambda}{\mu_0-\frac12 M_\Lambda}>\frac{M-1}{M}$（其中 $M_\Lambda=\frac{1-\mu_0}{\sqrt{M-1}}$）与 $\frac{(M-1)/M}{(1/M)^{G-1}}<\frac{2(\mu_0-\mu_{\max})}{G\sqrt{G-1}\mu_{\max}}$ 解出；(c)(ii) 直接计算 $\bar\varepsilon(0)=\frac{\sum_{b\ne 0}e^{b_0(b)}}{e^{b_0(0)}+\sum_{b\ne 0}e^{b_0(b)}}<\varepsilon_{\rm crit}$ 即得 (2.15)。$\square$

> **交叉核验（[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out) §S2a–§S2c）**：
> - `K4_sym` 零优化闭式 $\varepsilon_{\rm crit}=0.236292$（优于旧 `0.202389` 甚至超越 `proof/22` 50 位 B&B 证书 `0.235913`）；`K3_witness` 提升至 `0.426952`；
> - 5,000 次无限上下文人口 std 随机测试最大比值 $0.011197\le 1.0$；3,000 次无限上下文样本 std 随机测试最小余量 $8.563\times 10^{-5}\ge 0$；
> - 零初值 + 零基线偏置 ODE（$\theta(0)=0, b_0\equiv 0$，含无界奇异尺度 $R(q)\propto x^{-1/3}$）：$\bar\varepsilon(0)=0.666667 < \varepsilon_{\rm crit}=0.691609$，$\bar\varepsilon(2000)=9.962\times 10^{-6}$，$J$ 由 $2.0600$ 坍缩至 $0.1800$；
> - 超越 $(H)$ 池 $\mu=(0.36,0.22,0.21,0.21)$ 样本 std $G=4$ 零初值 ODE（$\beta_{\rm thresh}=3.6974$）：$\bar\varepsilon(3000)=9.997\times 10^{-4}\le 1.778\times 10^{-2}$；
> - $\Delta_\phi>0$ 二维分岔验证：精确收敛至内点 $\theta^\star=(2.35528,2.35528)$（$\|F(\theta^\star)\|_2=1.228\times 10^{-13}$，$\varepsilon^\star=(5.91\times 10^{-4}, 4.90\times 10^{-3}, 4.90\times 10^{-3})>0$）。

---

## 31.3 无穷维再生核希尔伯特空间（RKHS）非参数流与无限上下文/动作二元坍缩（问题 3）

### §3.1 无穷维 RKHS $\mathcal H_k$ 上的 Fréchet 梯度流、符号律算子与解耦无反学习定理（定理 31.11）

设上下文概率空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 与动作概率参考空间 $(\mathcal A,\Sigma_{\mathcal A},\nu)$（$\nu(\mathcal A)=1$，二者均可为不可数连续统），$k_{\mathcal Q}:\mathcal Q\times\mathcal Q\to\mathbb R$ 与 $k_{\mathcal A}:\mathcal A\times\mathcal A\to\mathbb R$ 为可测对称正定核，满足先验有界性 $\sup_q k_{\mathcal Q}(q,q)\le\kappa_{\mathcal Q}^2<\infty$、$\sup_a k_{\mathcal A}(a,a)\le\kappa_{\mathcal A}^2<\infty$。令乘积核 $k((q,a),(q',a')):=k_{\mathcal Q}(q,q')k_{\mathcal A}(a,a')$，对应无穷维张量积再生核希尔伯特空间 $\mathcal H_k=\mathcal H_{k_{\mathcal Q}}\widehat\otimes\mathcal H_{k_{\mathcal A}}$（$\dim\mathcal H_k=\infty$，内积 $\langle\cdot,\cdot\rangle_{\mathcal H_k}$）。对任意 $f\in\mathcal H_k$，由再生性质 $|f(q,a)|=|\langle f,k_{(q,a)}\rangle_{\mathcal H_k}|\le\kappa_{\mathcal Q}\kappa_{\mathcal A}\|f\|_{\mathcal H_k}<\infty$，配分函数 $Z_f(q):=\int_{\mathcal A}e^{f(q,a')}\,\mathrm d\nu(a')\in[e^{-\kappa_{\mathcal Q}\kappa_{\mathcal A}\|f\|_{\mathcal H_k}},e^{+\kappa_{\mathcal Q}\kappa_{\mathcal A}\|f\|_{\mathcal H_k}}]$ 严格正且光滑，定义关于 $\nu$ 的条件策略密度 $\pi_f(a\mid q):=e^{f(q,a)}/Z_f(q)$。设奖励 $r:\mathcal Q\times\mathcal A\to\mathbb R$ 满足 $|r(q,a)|\le R_{\max}<\infty$，记 $J_q(f):=\int_{\mathcal A}r(q,a)\pi_f(a\mid q)\,\mathrm d\nu(a)$、$J(f):=\int_{\mathcal Q}J_q(f)\,\mathrm d\mu(q)$、$x_f(q,a):=r(q,a)-J_q(f)$、$\sigma_f(q):=(\int_{\mathcal A}x_f(q,a)^2\pi_f(a\mid q)\,\mathrm d\nu(a))^{1/2}>0$。

**定理 31.11（无穷维 RKHS 核积分 GRPO 流、符号律积分算子与解耦安全性）.**

1. **(a)（精确 Fréchet 梯度、核积分 PDE 与 $L^2(\mu)$ 符号律算子）** 泛函 $J_q:\mathcal H_k\to\mathbb R$ 在 $\mathcal H_k$ 上 $C^\infty$-Fréchet 可微，其 Riesz 梯度与归一化方向分别为 Bochner 积分：
   $$
   \nabla_{\mathcal H_k}\log\pi_f(a\mid q) = k_{\mathcal Q,q}\otimes\Bigl(k_{\mathcal A,a}-\int_{\mathcal A}k_{\mathcal A,a'}\pi_f(a'\mid q)\,\mathrm d\nu(a')\Bigr),\qquad
   u_f(q):=\frac{\nabla_{\mathcal H_k}J_q(f)}{\sigma_f(q)} = k_{\mathcal Q,q}\otimes\hat g_{\mathcal A}(q;f), \tag{3.1}
   $$
   其中 $\hat g_{\mathcal A}(q;f):=\frac{1}{\sigma_f(q)}\int_{\mathcal A}x_f(q,a)k_{\mathcal A,a}\,\pi_f(a\mid q)\,\mathrm d\nu(a)\in\mathcal H_{k_{\mathcal A}}$。函数空间 Population-Std GRPO 流 $\frac{\mathrm df_t}{\mathrm dt}=\mathcal F_{\rm GRPO}(f_t):=\kappa_G\int_{\mathcal Q}u_{f_t}(q')\,\mathrm d\mu(q')\in\mathcal H_k$ 在逐点坐标下等价于精确非线性核积分微分方程：
   $$
   \frac{\partial f_t(q,a)}{\partial t} = \kappa_G\int_{\mathcal Q}\int_{\mathcal A} k_{\mathcal Q}(q,q')\,k_{\mathcal A}(a,a')\,\frac{r(q',a')-J_{q'}(f_t)}{\sigma_{f_t}(q')}\,\pi_{f_t}(a'\mid q')\,\mathrm d\nu(a')\,\mathrm d\mu(q'). \tag{3.2}
   $$
   定义动作核相关性 $G_{\mathcal A,f}(q,q'):=\langle\hat g_{\mathcal A}(q;f),\hat g_{\mathcal A}(q';f)\rangle_{\mathcal H_{k_{\mathcal A}}}$、半正定核 $M_f(q,q'):=k_{\mathcal Q}(q,q')G_{\mathcal A,f}(q,q')$ 以及 $L^2(\mathcal Q,\mu)$ 上的自伴 Hilbert–Schmidt **符号律积分算子** $(\mathcal S_f\varphi)(q):=\int_{\mathcal Q}\frac{\sigma_f(q)+\sigma_f(q')}{2}M_f(q,q')\varphi(q')\,\mathrm d\mu(q')$，则瞬时目标进展精确等于：
   $$
   \frac{\mathrm d}{\mathrm dt}J(f_t) = Q^{\mathcal H_k}(f_t) := \kappa_G\,\langle\mathbf 1_{\mathcal Q},\mathcal S_{f_t}\mathbf 1_{\mathcal Q}\rangle_{L^2(\mu)} = \kappa_G\iint_{\mathcal Q\times\mathcal Q}\sigma_{f_t}(q)\,k_{\mathcal Q}(q,q')\,G_{\mathcal A,f_t}(q,q')\,\mathrm d\mu(q)\,\mathrm d\mu(q'). \tag{3.3}
   $$
2. **(b)（同尺度安全、正相关安全与上下文核解耦 / 零带宽极限 $\ell\to 0^+$ 无反学习定理）**
   - **(i) 同尺度安全**：若 $\sigma_f(q)\equiv\sigma_0$（$\mu$-a.e.），则 $Q^{\mathcal H_k}(f)=\kappa_G\sigma_0\bigl\|\int_{\mathcal Q}u_f(q)\,\mathrm d\mu(q)\bigr\|_{\mathcal H_k}^2\ge 0$；
   - **(ii) 正核同向安全**：若 $k_{\mathcal Q}(q,q')\ge 0$ 且 $G_{\mathcal A,f}(q,q')\ge 0$（$(\mu\times\mu)$-a.e.），或上下文空间按奖励同向簇分块解耦（跨异向簇 $k_{\mathcal Q}(q,q')=0$ 且各簇内同尺度或 $G_{\mathcal A,f}\ge 0, k_{\mathcal Q}\ge 0$，特别地离散正交核 $k_{\mathcal Q}(q,q')=\lambda_q\delta_{qq'}$），则对**任意**可测尺度异质 $\sigma_f(q)$ 恒有 $Q^{\mathcal H_k}(f)\ge 0$；
   - **(iii) 连续上下文核平滑宽度 $\ell\to 0^+$ 解耦极限**：设 $\mathcal Q\subset\mathbb R^p$ 为有界开集（光滑有界密度 $\mathrm d\mu(q)=\rho_{\mathcal Q}(q)\,\mathrm dq$），缩放核 $k_{\mathcal Q,\ell}(q,q'):=K_0\bigl(\frac{q-q'}{\ell}\bigr)$（其中 $K_0\in L^1(\mathbb R^p)$ 非负偶函数，$\int_{\mathbb R^p}K_0(z)\,\mathrm dz=c_0>0$，$\int_{\mathbb R^p}\|z\|_2 K_0(z)\,\mathrm dz<\infty$）。若 $q\mapsto\sigma_f(q)\rho_{\mathcal Q}(q)$ 与 $q\mapsto\hat g_{\mathcal A}(q;f)\rho_{\mathcal Q}(q)$ 在 $\mathcal Q$ 上有界连续，则无论跨区域奖励如何反号或尺度如何悬殊，恒有
     $$
     \lim_{\ell\to 0^+}\,\ell^{-p}\,Q^{\mathcal H_{k_\ell}}(f) \;=\; \kappa_G\,c_0\int_{\mathcal Q}\sigma_f(q)\,\bigl\|\hat g_{\mathcal A}(q;f)\bigr\|_{\mathcal H_{k_{\mathcal A}}}^2\,\rho_{\mathcal Q}(q)^2\,\mathrm dq \;\ge\; 0, \tag{3.4}
     $$
     且只要 $\|\hat g_{\mathcal A}(q;f)\|_{\mathcal H_{k_{\mathcal A}}}\rho_{\mathcal Q}(q)$ 不恒为零，即存在纯先验阈值 $\ell_0>0$ 使对一切 $\ell\in(0,\ell_0)$ 严格有 $Q^{\mathcal H_{k_\ell}}(f)>0$（无反学习）！

### 证明

**(a)** 对任意扰动 $h\in\mathcal H_k$，$\frac{\mathrm d}{\mathrm d\epsilon}\big|_{\epsilon=0}\log\pi_{f+\epsilon h}(a\mid q)=h(q,a)-\int_{\mathcal A}h(q,a')\pi_f(a'\mid q)\,\mathrm d\nu(a')=\langle h, S_f(q,a)\rangle_{\mathcal H_k}$，因 $\|k_{(q,a)}\|_{\mathcal H_k}\le\kappa_{\mathcal Q}\kappa_{\mathcal A}$，Bochner 积分良定且给出 (3.1) 第一式。对 $J_q(f)$ 求导并用 $\int_{\mathcal A}x_f(q,a)\pi_f(a\mid q)\,\mathrm d\nu(a)=0$ 消去不含 $a$ 的条件核均值项，得 $\nabla_{\mathcal H_k}J_q(f)=k_{\mathcal Q,q}\otimes\int_{\mathcal A}x_f(q,a)k_{\mathcal A,a}\pi_f(a\mid q)\,\mathrm d\nu(a)$，除以 $\sigma_f(q)$ 得 $u_f(q)$。用再生核性质 $\partial_t f_t(q,a)=\langle\mathcal F_{\rm GRPO}(f_t), k_{\mathcal Q,q}\otimes k_{\mathcal A,a}\rangle_{\mathcal H_k}$ 展开张量内积即得 (3.2)；用 $\nabla_{\mathcal H_k}J(f)=\int_{\mathcal Q}\sigma_f(q)u_f(q)\,\mathrm d\mu(q)$ 与 $\mathcal F_{\rm GRPO}(f)$ 做 $\mathcal H_k$-内积并对 $(q,q')$ 对称化即得 (3.3)。因 $|M_f(q,q')|\le\kappa_{\mathcal Q}^2\kappa_{\mathcal A}^2$ 且 $\sigma_f(q)\le R_{\max}$，核 $\frac12(\sigma_f(q)+\sigma_f(q'))M_f(q,q')\in L^2(\mu\times\mu)$，故 $\mathcal S_f$ 为自伴 Hilbert–Schmidt 算子。

**(b)** (i) 由 $M_f(q,q')=\langle u_f(q),u_f(q')\rangle_{\mathcal H_k}$ 半正定直接得出；(ii) 被积函数逐点非负或按块分解后各块非负；(iii) 作变量代换 $q'=q-\ell z$，记 $H(q,q'):=\sigma_f(q)G_{\mathcal A,f}(q,q')\rho_{\mathcal Q}(q)\rho_{\mathcal Q}(q')$，则 $|H(q,q-\ell z)|\le R_{\max}\kappa_{\mathcal A}^2\|\rho_{\mathcal Q}\|_\infty^2\mathbf 1_{\mathcal Q}(q-\ell z)$，由控制收敛定理逐点令 $\ell\to 0^+$ 得 $H(q,q-\ell z)\to \sigma_f(q)\|\hat g_{\mathcal A}(q;f)\|_{\mathcal H_{k_{\mathcal A}}}^2\rho_{\mathcal Q}(q)^2$，对 $z\in\mathbb R^p$ 与 $q\in\mathcal Q$ 积分即得 (3.4)。$\square$

---

### §3.2 无穷维 RKHS 开集反学习的纯先验核积分判据与两个精确解析实例（定理 31.12）

**定理 31.12（无穷维 RKHS 开球反学习纯先验判据、高斯 RBF 核与无穷级数余弦核闭式相变）.** 在 §3.1 设定下，设 $\mathcal Q=\mathcal Q_+\sqcup\mathcal Q_-$，奖励具有异号方向与可测尺度异质：
$$
r(q,a) = R(q)\,s(q)\,r_\star(a) + c(q),\qquad s(q)=\begin{cases}+1,&q\in\mathcal Q_+,\\-1,&q\in\mathcal Q_-,\end{cases}\qquad 0<R_{\min}\le R(q)\le R_{\max}<\infty,
$$
其中基奖励 $r_\star\in L^\infty(\mathcal A,\nu)$ 满足 $\sigma_\star:=\operatorname{sd}_\nu(r_\star)>0$ 及正动作核能量
$$
\gamma_{\mathcal A} := \frac{1}{\sigma_\star^2}\iint_{\mathcal A\times\mathcal A}\bigl(r_\star(a)-\bar r_\star\bigr)\,k_{\mathcal A}(a,a')\,\bigl(r_\star(a')-\bar r_\star\bigr)\,\mathrm d\nu(a)\,\mathrm d\nu(a') > 0
$$
（对高斯 RBF 等普适严格正定核，任意非常数 $r_\star$ 自动满足 $\gamma_{\mathcal A}>0$）。定义**纯先验核平滑符号势**：
$$
K_s(q) := \int_{\mathcal Q} k_{\mathcal Q}(q,q')\,s(q')\,\mathrm d\mu(q') = \int_{\mathcal Q_+}k_{\mathcal Q}(q,q')\,\mathrm d\mu(q') - \int_{\mathcal Q_-}k_{\mathcal Q}(q,q')\,\mathrm d\mu(q'). \tag{3.5}
$$

1. **(a)（零初值 $f_0\equiv 0$ 纯先验核积分充要判据与无穷维 $\mathcal H_k$ 显式开球反学习）** 在标准零初值 $f_0\equiv 0\in\mathcal H_k$（此时 $\pi_0(\cdot\mid q)\equiv 1$）处，精确成立单重积分公式：
   $$
   Q^{\mathcal H_k}(0) = \kappa_G\,\sigma_\star\,\gamma_{\mathcal A}\int_{\mathcal Q} R(q)\,s(q)\,K_s(q)\,\mathrm d\mu(q). \tag{3.6}
   $$
   因此 $Q^{\mathcal H_k}(0)<0$ **当且仅当** 纯先验核积分不等式 $\int_{\mathcal Q_-}R(q)K_s(q)\,\mathrm d\mu(q) > \int_{\mathcal Q_+}R(q)K_s(q)\,\mathrm d\mu(q)$ 成立！进一步，记先验常数 $C_{\rm osc}:=\operatorname{osc}(r_\star):=\sup_a r_\star(a)-\inf_a r_\star(a)$，在无穷维 Hilbert 球 $\mathcal B_{\mathcal H_k}(0,\rho):=\{f\in\mathcal H_k:\|f\|_{\mathcal H_k}<\rho\}$ 上泛函 $f\mapsto Q^{\mathcal H_k}(f)$ 满足显式 Fréchet Lipschitz 连续性；特别地，只要 $Q^{\mathcal H_k}(0)<0$，取纯先验半径
   $$
   \rho_{\rm prior} := \min\left\{\frac{1}{2\kappa_{\mathcal Q}\kappa_{\mathcal A}},\ \frac{|Q^{\mathcal H_k}(0)|}{24\,\kappa_G\,R_{\max}\,C_{\rm osc}^3\,\sigma_\star^{-2}\,\kappa_{\mathcal Q}^3\,\kappa_{\mathcal A}^3\,e^{3}}\right\} > 0, \tag{3.7}
   $$
   则在无穷维开球 $\mathcal B_{\mathcal H_k}(0,\rho_{\rm prior})\subset\mathcal H_k$（$\dim\mathcal H_k=\infty$）上处处严格成立 $\dot J(f)=Q^{\mathcal H_k}(f)\le\frac12 Q^{\mathcal H_k}(0)<0$！
2. **(b)（显式闭式解析实例 I：$\mathcal Q=[-1,1],\ \mathcal A=[-1,1]$ 上的无穷维高斯 RBF 乘积核）** 取 $\mathcal Q_-=[-1,0),\ \mathcal Q_+=[0,1]$，分片均匀密度 $\mathrm d\mu(q)=(\mu_-\mathbf 1_{[-1,0)}(q)+\mu_+\mathbf 1_{[0,1]}(q))\,\mathrm dq$（$\mu_++\mu_-=1$），$\mathcal A=[-1,1]$ 配均匀概率测度 $\mathrm d\nu(a)=\frac12\mathrm da$，$r_\star(a)=a$（$\sigma_\star=\frac{1}{\sqrt 3}$），分片常尺度 $R(q)=R_-\mathbf 1_{[-1,0)}(q)+R_+\mathbf 1_{[0,1]}(q)$，以及无穷维高斯 RBF 乘积核 $k_{\mathcal Q}(q,q')=e^{-\frac{(q-q')^2}{2\ell^2}},\ k_{\mathcal A}(a,a')=e^{-\frac{(a-a')^2}{2\ell_{\mathcal A}^2}}$（$\ell,\ell_{\mathcal A}>0,\ \dim\mathcal H_k=\infty$）。则全部积分具有**精确初等/`erf` 闭式**：
   $$
   I_L(\ell):=\int_0^L\!\!\int_0^L e^{-\frac{(x-y)^2}{2\ell^2}}\,\mathrm dx\,\mathrm dy = \sqrt{2\pi}\,\ell L\,\operatorname{erf}\!\left(\frac{L}{\sqrt 2\,\ell}\right) - 2\ell^2\Bigl(1-e^{-\frac{L^2}{2\ell^2}}\Bigr),\qquad
   I_1(\ell):=I_{1}(\ell),\qquad I_{\rm cross}(\ell):=\frac12 I_2(\ell)-I_1(\ell), \tag{3.8}
   $$
   $$
   \gamma_{\mathcal A}(\ell_{\mathcal A}) = \frac12\sqrt{2\pi}\,\ell_{\mathcal A}\,\operatorname{erf}\!\left(\frac{\sqrt 2}{\ell_{\mathcal A}}\right) - \frac32\ell_{\mathcal A}^2\Bigl(1-e^{-\frac{2}{\ell_{\mathcal A}^2}}\Bigr) + \frac12\ell_{\mathcal A}^4\left[1-\Bigl(1+\frac{2}{\ell_{\mathcal A}^2}\Bigr)e^{-\frac{2}{\ell_{\mathcal A}^2}}\right] > 0, \tag{3.9}
   $$
   $$
   Q^{\mathcal H_k}(0) = \kappa_G\,\frac{\gamma_{\mathcal A}(\ell_{\mathcal A})}{\sqrt 3}\,\Bigl[R_+\mu_+\bigl(\mu_+ I_1(\ell)-\mu_- I_{\rm cross}(\ell)\bigr) + R_-\mu_-\bigl(\mu_- I_1(\ell)-\mu_+ I_{\rm cross}(\ell)\bigr)\Bigr]. \tag{3.10}
   $$
   由此得到**精确闭式充要相图**：因对一切 $\ell\in(0,\infty)$ 有 $I_1(\ell)>I_{\rm cross}(\ell)>0$，存在尺度比 $R_-/R_+>0$ 使 $Q^{\mathcal H_k}(0)<0$ **当且仅当** $\frac{\mu_+}{\mu_-}>\frac{I_1(\ell)}{I_{\rm cross}(\ell)}$，且此时当且仅当 $\frac{R_-}{R_+}>\frac{\mu_+(\mu_+ I_1(\ell)-\mu_- I_{\rm cross}(\ell))}{\mu_-(\mu_+ I_{\rm cross}(\ell)-\mu_- I_1(\ell))}$ 时发生无穷维开球反学习（例如 $\ell=0.8,\ \ell_{\mathcal A}=0.6,\ G=4,\ \mu=(0.75,0.25),\ R=(1,20)$ 时精确给出 $Q^{\mathcal H_k}(0)=-0.03410734<0$；而当 $\ell\to 0^+$ 时 $\frac{I_1(\ell)}{I_{\rm cross}(\ell)}\sim\frac{\sqrt{2\pi}}{\ell}\to+\infty$，与定理 31.11(b)(iii) 完美吻合）。
3. **(c)（显式闭式解析实例 II：无穷级数余弦 / Sobolev Mercer 核）** 在同上 $(\mathcal Q,\mu,\mathcal A,\nu,r)$ 下，取无穷维正定余弦 Mercer 核（所有无穷多个特征值严格为正，$\alpha_c\in(0,\frac{24}{\pi^2})$）：
   $$
   k_{\mathcal Q}^{\rm cos}(q,q') := 1 + \alpha_c\sum_{n=1}^\infty \frac{1}{n^2}\cos\!\left(\frac{n\pi(q+1)}{2}\right)\cos\!\left(\frac{n\pi(q'+1)}{2}\right)\qquad(q,q'\in[-1,1]). \tag{3.11}
   $$
   则块积分具有**纯有理–$\pi$ 精确闭式**
   $$
   I_1^{\rm cos} = 1 + \alpha_c\,\frac{\pi^2}{24},\qquad I_{\rm cross}^{\rm cos} = 1 - \alpha_c\,\frac{\pi^2}{24}, \tag{3.12}
   $$
   故当 $\frac{\mu_+}{\mu_-}>\frac{24+\alpha_c\pi^2}{24-\alpha_c\pi^2}$ 且 $\frac{R_-}{R_+}$ 超过同形阈值时精确发生无穷维开球反学习（如 $\alpha_c=0.5,\ \mu=(0.75,0.25),\ R=(1,20)$ 时 $Q^{\mathcal H_k}(0)=-0.112904<0$）。

### 证明

**(a)** 在 $f_0\equiv 0$ 处 $\pi_0(a\mid q)\equiv 1$，故 $J_q(0)=R(q)s(q)\bar r_\star+c(q)$、$x_0(q,a)=R(q)s(q)(r_\star(a)-\bar r_\star)$、$\sigma_0(q)=R(q)\sigma_\star$，从而 $\hat g_{\mathcal A}(q;0)=s(q)\hat g_\star$（其中 $\|\hat g_\star\|_{\mathcal H_{k_{\mathcal A}}}^2=\gamma_{\mathcal A}$）与 $G_{\mathcal A,0}(q,q')=s(q)s(q')\gamma_{\mathcal A}$，代入 (3.3) 先对 $q'$ 积分即得 (3.6)。对局部 Lipschitz 半径 (3.7)：当 $\|f\|_{\mathcal H_k}<\rho\le\frac{1}{2\kappa_{\mathcal Q}\kappa_{\mathcal A}}$ 时，$\|f\|_\infty\le\frac12$，故对一切 $(q,a)$ 有 $e^{-1}\le\pi_f(a\mid q)\le e^{+1}$。由此同定理 31.1(a) 得 $\sigma_f(q)\ge e^{-1/2}R(q)\sigma_\star$；对映射 $t\mapsto Q^{\mathcal H_k}(tf)$（$t\in[0,1]$）求导，因 $\|\partial_t\pi_{tf}(\cdot\mid q)\|_{L^\infty(\nu)}\le 2e\kappa_{\mathcal Q}\kappa_{\mathcal A}\|f\|_{\mathcal H_k}$、$\|\partial_t(\sigma_{tf}(q)^2)\|\le 2e C_{\rm osc}^2 R(q)^2\kappa_{\mathcal Q}\kappa_{\mathcal A}\|f\|_{\mathcal H_k}$，逐项用商的导数法则合并上界即得 $|Q^{\mathcal H_k}(f)-Q^{\mathcal H_k}(0)|\le 12\kappa_G R_{\max}C_{\rm osc}^3\sigma_\star^{-2}\kappa_{\mathcal Q}^3\kappa_{\mathcal A}^3 e^3\|f\|_{\mathcal H_k}\le\frac12|Q^{\mathcal H_k}(0)|$。

**(b)** 作平移对称代换 $u=x-y$，在 $[0,L]^2$ 上被积函数仅依赖 $|x-y|$，三角形雅可比给出 $I_L(\ell)=2\int_0^L(L-u)e^{-u^2/(2\ell^2)}\,\mathrm du$，分拆为高斯误差函数积分与精确全微分 $\int_0^L u e^{-u^2/(2\ell^2)}\,\mathrm du=\ell^2(1-e^{-L^2/(2\ell^2)})$ 即得 (3.8)；再由 $[-1,1]^2=[-1,0)^2\sqcup[0,1]^2\sqcup([-1,0)\times[0,1])\sqcup([0,1]\times[-1,0))$ 对称性得 $I_2(\ell)=2I_1(\ell)+2I_{\rm cross}(\ell)$。对 $\gamma_{\mathcal A}(\ell_{\mathcal A})$：因 $\sigma_\star^2=\frac13$、$(\frac12)^2=\frac14$，有 $\gamma_{\mathcal A}=\frac34\iint_{[-1,1]^2}a a' e^{-(a-a')^2/(2\ell_{\mathcal A}^2)}\,\mathrm da\,\mathrm da'$；固定 $u=a-a'\in[0,2]$，先对 $a'\in[-1,1-u]$ 积分得 $\int_{-1}^{1-u}a'(a'+u)\,\mathrm da'=\frac{4-6u+u^3}{6}$，再乘偶对称因子 $2$ 得 $\gamma_{\mathcal A}=\frac14\int_0^2(4-6u+u^3)e^{-u^2/(2\ell_{\mathcal A}^2)}\,\mathrm du$，由分部积分 $\int_0^2 u^3 e^{-u^2/(2\ell^2)}\,\mathrm du=2\ell^4[1-(1+\frac{2}{\ell^2})e^{-2/\ell^2}]$ 合并即证 (3.9)。最后注意 $I_1(\ell)-I_{\rm cross}(\ell)=2I_1(\ell)-\frac12 I_2(\ell) = \int_0^1\int_0^1 [e^{-(x-y)^2/(2\ell^2)} - e^{-(x+y)^2/(2\ell^2)}]\,\mathrm dx\,\mathrm dy > 0$（因在 $(0,1)^2$ 上 $(x-y)^2<(x+y)^2$ 处处严格成立！），故 $I_1(\ell)>I_{\rm cross}(\ell)>0$ 恒真。

**(c)** 对每个模态 $n\ge 1$，直接积分 $a_n^-:=\int_{-1}^0\cos\frac{n\pi(q+1)}{2}\,\mathrm dq = \frac{2\sin(n\pi/2)}{n\pi}$ 与 $a_n^+:=\int_0^1\cos\frac{n\pi(q+1)}{2}\,\mathrm dq = \frac{2[\sin(n\pi)-\sin(n\pi/2)]}{n\pi} = -a_n^-$！当 $n$ 为偶数时 $a_n^\pm=0$；当 $n=2k+1$（$k\ge 0$）为奇数时，$(a_{2k+1}^+)^2 = -a_{2k+1}^+ a_{2k+1}^- = \frac{4}{(2k+1)^2\pi^2}$。由一致收敛逐项积分并代入经典级数恒等式 $\sum_{k=0}^\infty\frac{1}{(2k+1)^4}=\frac{15}{16}\zeta(4)=\frac{\pi^4}{96}$：
$$
\sum_{n=1}^\infty \frac{(a_n^+)^2}{n^2} = \frac{4}{\pi^2}\sum_{k=0}^\infty\frac{1}{(2k+1)^4} = \frac{4}{\pi^2}\cdot\frac{\pi^4}{96} = \frac{\pi^2}{24},\qquad
\sum_{n=1}^\infty \frac{a_n^+ a_n^-}{n^2} = -\frac{\pi^2}{24},
$$
立即证得 (3.12)。$\square$

> **交叉核验（[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out) §S3a–§S3b）**：高斯 RBF 闭式与数值二重积分误差 $<10^{-14}$，完整二维 RKHS PDE 从 $f_0\equiv 0$ 演化的初始斜率误差 $4.16\times 10^{-17}$ 且 $J(t)$ 严格下降至 $-0.216161$；无穷级数余弦核闭式 $1\pm\alpha_c\frac{\pi^2}{24}$ 与 50,000 项级数误差为 `0.00e+00`。

---

### §3.3 无限动作空间与连续无穷上下文二元坍缩：锐利相变边界与纯先验零初值 / 真最优坍缩判据（定理 31.13）

现在同时推广 `proof/26` 定理 26.2 到**无限动作空间 $(\mathcal A,\nu)$ 二值验证器**与**连续无穷上下文分布 $(\mathcal Q,\mu)$**，并彻底消除中间初值条件 $\theta(0)\in\mathcal U_{\rm col}$。

设动作空间 $(\mathcal A,\Sigma_{\mathcal A},\nu)$ 具有参考概率测度 $\nu(\mathcal A)=1$，对每个上下文 $q\in\mathcal Q$，二值验证器给出正确动作可测子集 $\mathcal A_+(q)\subset\mathcal A$（满足先验正确测度 $\nu_+(q):=\nu(\mathcal A_+(q))\in(0,1)$），奖励为 $r(q,a)=R(q)\mathbf 1_{a\in\mathcal A_+(q)}+r_0(q)$（$R(q)>0$ 可测可积）。设策略具有二值验证器对齐特征（或集合指示基）：$\pi_\theta(a\mid q)\propto\exp(\langle\theta,\phi_q\rangle\mathbf 1_{a\in\mathcal A_+(q)}+b_{\rm act}(q)\mathbf 1_{a\in\mathcal A_+(q)})$（关于参考测度 $\nu$ 的密度）。记合并有效偏置 $b(q):=b_{\rm act}(q)+\log\frac{\nu_+(q)}{1-\nu_+(q)}$！直接对 $\mathcal A_+(q)$ 与 $\mathcal A\setminus\mathcal A_+(q)$ 求 $\nu$-积分即得**无限动作空间精确归约**：正确率 $p_q(\theta):=\pi_\theta(\mathcal A_+(q)\mid q)=\sigma(\langle\theta,\phi_q\rangle+b(q))$，且对一切 $G\ge 2,\ \delta=0$，样本与人口 std 估计量逐路径精确归约为有限二元公式（先验测度比 $\frac{\nu_+(q)}{1-\nu_+(q)}$ 自然生成难度偏置！）。

进一步设连续无穷上下文空间可测划分为 $r$ 对竞争簇（$1\le r\le d$）：
$$
\mathcal Q = \bigsqcup_{j=1}^r\bigl(\mathcal Q_{j,+}\sqcup\mathcal Q_{j,-}\bigr),\qquad \mu(\mathcal Q_{j,\pm})=\mu_{j,\pm}>0,\qquad \sum_{j=1}^r(\mu_{j,+}+\mu_{j,-})=1,
$$
行满秩方向矩阵 $\Psi=[\psi_1,\dots,\psi_r]^\top\in\mathbb R^{r\times d}$ 具有 Gram 矩阵 $G_\Psi:=\Psi P\Psi^\top\succ 0$（记 $z:=\Psi\theta\in\mathbb R^r$）。在 $\mathcal Q_{j,+}$ 上 $\phi_q=+\psi_j$、连续偏置为可测有界函数 $b_{j,+}(q)\in[b_{j,+}^{\min},b_{j,+}^{\max}]$（故 $p_q(\theta)=\sigma(z_j+b_{j,+}(q))$）；在 $\mathcal Q_{j,-}$ 上 $\phi_q=-\psi_j$、连续偏置为 $b_{j,-}(q)\in[b_{j,-}^{\min},b_{j,-}^{\max}]$（故 $p_q(\theta)=\sigma(b_{j,-}(q)-z_j)$）。假设对每对 $j\in\{1,\dots,r\}$ 满足连续分布坍缩带纯先验条件：
$$
b_{j,+}^{\min}+b_{j,-}^{\min} > 0,\qquad
\frac{\mu_{j,-}}{\mu_{j,+}} \le \exp\!\left(-\frac{b_{j,+}^{\max}+b_{j,-}^{\max}}{2}\right),\qquad
\int_{\mathcal Q_{j,-}}R(q_-)e^{b_{j,-}(q_-)}\,\mathrm d\mu(q_-) > \int_{\mathcal Q_{j,+}}R(q_+)e^{-b_{j,+}(q_+)}\,\mathrm d\mu(q_+). \tag{3.13}
$$

**定理 31.13（连续无穷上下文与无限动作二元坍缩：锐利对角占优分界与纯先验初值判据）.** 在条件 (3.13) 与人口 std 流 $\dot\theta = P F_{\rm pop}(\theta) = \kappa_G P\nabla_\theta\tilde J_\mu(\theta)$（其中全局实解析守恒势为 $\tilde J_\mu(\theta):=\int_{\mathcal Q}2\arcsin\sqrt{p_q(\theta)}\,\mathrm d\mu(q)=\sum_{j=1}^r\tilde J_{\mu,j}(z_j)$）下：

1. **(a)（连续分布真最优内点存在性与单调代理势）** 对每对 $j$，真实目标分量 $J_j(z_j):=\int_{\mathcal Q_{j,+}}R(q)\sigma(z_j+b_{j,+}(q))\,\mathrm d\mu(q)+\int_{\mathcal Q_{j,-}}R(q)\sigma(b_{j,-}(q)-z_j)\,\mathrm d\mu(q)$ 在有限实轴内达到全局极大值 $J_j^\star > \bar R_{j,+}:=\int_{\mathcal Q_{j,+}}R\,\mathrm d\mu$，而代理势导数 $\tilde J_{\mu,j}'(z_j)>0$ 在整条 $\mathbb R$ 上处处严格为正。
2. **(b)（免 $\mathcal U_{\rm col}$ 全局无初值坍缩定理与 $r=2$ 充要相变边界）**
   - **(i) 任意 $r\ge 1$ 非负特征耦合**：若 $(G_\Psi)_{jk}\ge 0$ 对一切 $1\le j,k\le r$ 成立，则**无需任何初值条件**，从全空间**任意** $\theta(0)\in\mathbb R^d$（特别地包含标准零初值 $\theta(0)=0$ 与任意真最优解 $\theta^\star_J$）出发，必有 $\lim_{t\to\infty}z_j(t)=+\infty$（$\forall j=1,\dots,r$），全部少数簇在全连续统上一致坍缩 $\sup_{q\in\mathcal Q_{j,-}}p_q(\theta(t))\to 0$，真实回报跌至 $\lim_{t\to\infty}J(\theta(t))=\sum_{j=1}^r\bar R_{j,+}<J^\star$！
   - **(ii) $r=2$ 负相关特征的充要锐利分界**：设 $r=2$ 且 $(G_\Psi)_{12}<0$。
     - **若严格对角占优 $|(G_\Psi)_{12}|<\min\bigl((G_\Psi)_{11},(G_\Psi)_{22}\bigr)$ 成立**（特别地包含任意等范数非共线特征 $\|\psi_1\|_P=\|\psi_2\|_P$）：即便 $\theta(0)=0\notin\mathcal U_{\rm col}$，从**全空间一切 $\theta(0)\in\mathbb R^d$**（含 $\theta(0)=0$ 与 $\theta^\star_J$）出发，依然无条件发生全坐标坍缩 $\lim_{t\to\infty}z_1(t)=\lim_{t\to\infty}z_2(t)=+\infty$；
     - **反之若 $|(G_\Psi)_{12}|>\min\bigl((G_\Psi)_{11},(G_\Psi)_{22}\bigr)$**（不妨设 $-(G_\Psi)_{12}>(G_\Psi)_{22}$）：存在显式非空开逃逸锥（可通过平移偏置在 $\theta(0)=0$ 处实现），使得轨迹严格以反向逃逸 $\lim_{t\to\infty}z_1(t)=-\infty,\ \lim_{t\to\infty}z_2(t)=+\infty$ 发散（证明对于一般非对称负耦合，非平凡初值/原语条件确属**必要**！）。
3. **(c)（任意 $r\ge 2$、任意非正交 $G_\Psi\succ 0$ 下从 $\theta(0)=0$ 与 $\theta^\star_J$ 必然坍缩的纯先验闭式判据）**
   - **(i) 标准零初始化 $\theta(0)=0$ 的纯先验判据**：只要先验原语满足积分不等式
     $$
     \sum_{k=1}^r\left(\int_{\mathcal Q_{k,+}}2\arcsin\sqrt{\sigma(b_{k,+}(q))}\,\mathrm d\mu(q) + \int_{\mathcal Q_{k,-}}2\arcsin\sqrt{\sigma(b_{k,-}(q))}\,\mathrm d\mu(q)\right) \;>\; \pi\max_{1\le j\le r}\Bigl(\mu_{j,-}+\sum_{k\ne j}\mu_{k,+}\Bigr) \tag{3.14}
     $$
     （其零积分初等充分条件为 $\sum_{k=1}^r[\mu_{k,+}\cdot 2\arcsin\sqrt{\sigma(b_{k,+}^{\min})}+\mu_{k,-}\cdot 2\arcsin\sqrt{\sigma(b_{k,-}^{\min})}] > \pi\max_j(\mu_{j,-}+\sum_{k\ne j}\mu_{k,+})$），则从 $\theta(0)=0$ 出发必使全体 $j=1,\dots,r$ 坍缩至 $z_j(t)\to+\infty$；
   - **(ii) 真最优解 $\theta(0)=\theta^\star_J$ 的纯先验闭式下界判据**：记 $\bar R_{k,\pm}:=\int_{\mathcal Q_{k,\pm}}R\,\mathrm d\mu$ 与回报比 $\rho_{k,R}:=\bar R_{k,-}/\bar R_{k,+}$。若 $\frac{1}{\cosh^2((b_{k,-}^{\min}+b_{k,+}^{\max})/2)}\le\rho_{k,R}\le\frac{\cosh^2((b_{k,-}^{\min}+b_{k,+}^{\min})/2)}{\cosh^2((b_{k,+}^{\max}-b_{k,+}^{\min})/2)}$（此时下界落在 $[-b_{k,+}^{\min},b_{k,-}^{\min}]$ 内；若不加该窗口，对任意 $\rho_{k,R}\in(e^{-(b_{k,+}^{\max}+b_{k,-}^{\max})},e^{b_{k,+}^{\min}+b_{k,-}^{\min}})$ 亦有全实轴无条件先验下界 $\tilde z^{\rm lb}_{k,J}:=\log\frac{e^{b_{k,-}^{\min}/2}-\sqrt{\rho_{k,R}}e^{-b_{k,+}^{\min}/2}}{\sqrt{\rho_{k,R}}e^{b_{k,+}^{\max}/2}-e^{-b_{k,-}^{\max}/2}}$），则任意全局真最优解 $z^\star_{k,J}$ 严格满足闭式先验下界：
     $$
     z^\star_{k,J} \;\ge\; z^{\rm lb}_{k,J} := \log\frac{e^{b_{k,-}^{\min}/2} - \sqrt{\rho_{k,R}}\,e^{-b_{k,+}^{\max}/2}}{\sqrt{\rho_{k,R}}\,e^{b_{k,+}^{\max}/2} - e^{-b_{k,-}^{\min}/2}} \qquad(\text{簇内常偏置时取精确等号 }z^\star_{k,J}=z^{\rm lb}_{k,J}!), \tag{3.15}
     $$
     从而只要纯先验闭式和满足 $\sum_{k=1}^r\bigl[\mu_{k,+}\cdot 2\arcsin\sqrt{\sigma(z^{\rm lb}_{k,J}+b_{k,+}^{\min})} + \mu_{k,-}\cdot 2\arcsin\sqrt{\sigma(b_{k,-}^{\min}-z^{\rm lb}_{k,J})}\bigr] > \pi\max_j(\mu_{j,-}+\sum_{k\ne j}\mu_{k,+})$，从 $\theta^\star_J$ 出发必全维度坍缩！

### 证明

**(a)** 对任意 $z\in\mathbb R$，利用 $\sqrt{\sigma'(u)}=\frac{1}{2\cosh(u/2)}$ 将 $\tilde J_{\mu,j}'(z)$ 写成乘积测度积分：
$$
\tilde J_{\mu,j}'(z) = \frac{1}{\mu_{j,-}}\iint_{\mathcal Q_{j,+}\times\mathcal Q_{j,-}}\sqrt{\sigma'(b_{j,-}(q_-)-z)}\left[\frac{\cosh\bigl((b_{j,-}(q_-)-z)/2\bigr)}{\cosh\bigl((z+b_{j,+}(q_+))/2\bigr)} - \frac{\mu_{j,-}}{\mu_{j,+}}\right]\mathrm d\mu(q_+)\,\mathrm d\mu(q_-).
$$
固定 $(q_+,q_-)$，令 $\tilde z:=z+b_{j,+}(q_+)$ 与 $\tilde b:=b_{j,+}(q_+)+b_{j,-}(q_-)\ge b_{j,+}^{\min}+b_{j,-}^{\min}>0$。由定理 26.2(b) 知 $u\mapsto\frac{\cosh((\tilde b-u)/2)}{\cosh(u/2)}$ 在 $\mathbb R$ 上严格递减且下确界为 $e^{-\tilde b/2}\ge e^{-(b_{j,+}^{\max}+b_{j,-}^{\max})/2}\ge\frac{\mu_{j,-}}{\mu_{j,+}}$，因此对一切有限 $z\in\mathbb R$ 方括号严格大于零，即 $\tilde J_{\mu,j}'(z)>0$！另一方面，当 $z\to-\infty$ 时 $J_j(z)\to\bar R_{j,-}$，当 $z\to+\infty$ 时 $e^z J_j'(z)\to\int_{\mathcal Q_{j,+}}R(q_+)e^{-b_{j,+}(q_+)}\,\mathrm d\mu(q_+)-\int_{\mathcal Q_{j,-}}R(q_-)e^{b_{j,-}(q_-)}\,\mathrm d\mu(q_-)<0$（由 (3.13) 第三式），且 (3.13) 第二式结合第三式（或当 $z\to-\infty$ 时检查导数变号；若 $\bar R_{j,-}\ge\bar R_{j,+}$ 更直接有 $\sup_{\mathbb R}J_j>\bar R_{j,+}$）保证 $J_j(z)$ 在高 $z$ 处严格从上方逼近 $\bar R_{j,+}$，故存在有限内点极大 $z^\star_{j,J}\in\mathbb R$ 使 $J_j(z^\star_{j,J})>\bar R_{j,+}$。

**(b)** 沿流 $\dot z = \kappa_G G_\Psi\nabla_z\tilde J_\mu(z)$，作线性坐标变换 $w(t):=(\kappa_G G_\Psi)^{-1}z(t)$，则精确成立解耦正速度恒等式：
$$
\dot w_k(t) = \tilde J_{\mu,k}'(z_k(t)) > 0 \qquad(\forall t\ge 0,\ \forall k=1,\dots,r)! \tag{3.16}
$$
同时因 $\tilde J_\mu$ 有界（$\in(0,\pi)$）且梯度全局 Lipschitz，Barbalat 引理给出 $\lim_{t\to\infty}\tilde J_{\mu,k}'(z_k(t))=0$（即 $|z_k(t)|\to+\infty$，$\forall k$）。
1. **(i) $(G_\Psi)_{jk}\ge 0$**：由 (3.16) 知对一切 $t\ge 0$ 有 $w(t)\ge w(0)$，左乘非负矩阵 $\kappa_G G_\Psi$ 立得 $z_j(t)\ge z_j(0)>-\infty$（$\forall t\ge 0,\forall j$），结合 $|z_j(t)|\to+\infty$ 与连续性必有 $z_j(t)\to+\infty$！
2. **(ii) $r=2$ 严格对角占优 vs 反向逃逸**：设 $G_\Psi=\begin{pmatrix}g_{11}&-g\\-g&g_{22}\end{pmatrix}\succ 0$（$g>0$）。
   - **当 $g<\min(g_{11},g_{22})$ 时**：由 (3.16)，单调增函数 $w_1(t)\uparrow w_1^\infty\in(w_1(0),+\infty]$、$w_2(t)\uparrow w_2^\infty\in(w_2(0),+\infty]$，且不可能二者皆有限（否则 $z(t)$ 收敛至有限点，与 $|z_k(t)|\to\infty$ 矛盾）。若其中之一有限，不妨设 $w_1^\infty<\infty$ 而 $w_2^\infty=+\infty$，则当 $t$ 充分大时 $z_2(t)=\kappa_G(g_{22}w_2(t)-g w_1(t))=\kappa_G g_{22}w_2(t)+O(1)\to+\infty$ 且 $z_1(t)=-\kappa_G g w_2(t)+O(1)\to-\infty$。由首阶双曲渐近 $\tilde J_{\mu,2}'(z_2)\le C_2^+ e^{-z_2/2}$ 与 $\tilde J_{\mu,1}'(z_1)\ge C_1^- e^{+z_1/2}$（因 $\frac{\mu_{1,-}}{\mu_{1,+}}\le e^{-(b_{1,+}^{\max}+b_{1,-}^{\max})/2}<1<e^{(b_{1,+}^{\min}+b_{1,-}^{\min})/2}$ 保证 $z_1\to-\infty$ 时正系数 $C_1^->0$），有
     $$
     \frac{\mathrm d w_1}{\mathrm d w_2} = \frac{\dot w_1(t)}{\dot w_2(t)} \ge C'\exp\!\left(\frac{\kappa_G(g_{22}-g)}{2}\,w_2(t)\right).
     $$
     因 $g_{22}-g>0$，右端关于 $w_2\in[w_2(0),+\infty)$ 积分发散至 $+\infty$，迫使 $w_1^\infty=+\infty$，矛盾！对称地 $w_2^\infty<\infty$ 亦不可能，故必有 $w_1(t)\uparrow+\infty$ 且 $w_2(t)\uparrow+\infty$。于是和坐标满足 $z_1(t)+z_2(t)=\kappa_G[(g_{11}-g)w_1(t)+(g_{22}-g)w_2(t)]\to+\infty$！由于连续函数 $|z_1(t)|\to+\infty$ 且 $|z_2(t)|\to+\infty$，后期符号固定；若 $z_1(t)\to-\infty$ 且 $z_2(t)\to+\infty$，则由 $z_1(t)+z_2(t)\to+\infty$ 知 $\frac{\dot w_1(t)}{\dot w_2(t)}\asymp e^{(z_1(t)+z_2(t))/2}\to+\infty$，故最终 $\dot z_1(t)=\kappa_G(g_{11}\dot w_1 - g\dot w_2)>0$，与 $z_1(t)\to-\infty$ 矛盾！因此必有 $z_1(t)\to+\infty$ 且 $z_2(t)\to+\infty$。
   - **当 $g>g_{22}$ 时（反向逃逸锥严格自举证明）**：取初值使 $w_1(0)=0$ 且 $w_2(0)=W_0>0$ 充分大，令停时 $\mathcal T:=\inf\{t\ge 0:w_1(t)\ge 1\}$。在 $[0,\mathcal T)$ 上 $w_1(t)\in[0,1]$，故 $z_2(t)\ge\kappa_G(g_{22}w_2(t)-g)$、$z_1(t)\le\kappa_G(g_{11}-g w_2(t))$，从而 $\frac{\mathrm dw_1}{\mathrm dw_2}\le C''\exp\bigl(-\frac{\kappa_G(g-g_{22})}{2}w_2(t)\bigr)$。因 $g-g_{22}>0$，从 $W_0$ 到 $\infty$ 积分得 $w_1(t)\le\frac{2C''}{\kappa_G(g-g_{22})}e^{-\frac12\kappa_G(g-g_{22})W_0}$；取 $W_0$ 充分大使其 $\le\frac12<1$，由连续性自举得 $\mathcal T=+\infty$，故 $w_1(t)\le\frac12$ 永恒有界而 $w_2(t)\to+\infty$，迫使 $z_1(t)\to-\infty,\ z_2(t)\to+\infty$！

**(c)** 对连续无穷上下文势函数 $\tilde J_\mu$，每项满足 $\lim_{z_k\to+\infty}\tilde J_{\mu,k}(z_k)=\mu_{k,+}\pi$ 与 $\lim_{z_k\to-\infty}\tilde J_{\mu,k}(z_k)=\mu_{k,-}\pi$，故定理 26.2(b) 的上水平集单调排斥论证逐字推广为 $\{\theta:\tilde J_\mu(\theta)>\pi\max_j(\mu_{j,-}+\sum_{k\ne j}\mu_{k,+})\}$；在 $\theta(0)=0$（$z=0$）处直接代入即得 (3.14)。对 $\theta^\star_J$，将导数写成乘积测度积分：
$$
4\bar R_{k,-}\,J_k'(z) = \iint_{\mathcal Q_{k,+}\times\mathcal Q_{k,-}}\frac{R(q_+)R(q_-)}{\cosh^2((b_{k,-}(q_-)-z)/2)}\left[\left(\frac{\cosh((b_{k,-}(q_-)-z)/2)}{\cosh((z+b_{k,+}(q_+))/2)}\right)^2 - \rho_{k,R}\right]\mathrm d\mu(q_+)\,\mathrm d\mu(q_-).
$$
首先对无条件全实轴下界 $\tilde z^{\rm lb}_{k,J}$，由恒等式 $\frac{\cosh((b_--z)/2)}{\cosh((z+b_+)/2)}\equiv\frac{e^{b_-/2}+e^{-b_-/2}e^z}{e^{-b_+/2}+e^{b_+/2}e^z}$，对任意 $z<\tilde z^{\rm lb}_{k,J}$ 恒有 $e^z(\sqrt{\rho_{k,R}}e^{b_+/2}-e^{-b_-/2}) \le \max\{0,\,e^z(\sqrt{\rho_{k,R}}e^{b_{k,+}^{\max}/2}-e^{-b_{k,-}^{\max}/2})\} < e^{b_{k,-}^{\min}/2}-\sqrt{\rho_{k,R}}e^{-b_{k,+}^{\min}/2} \le e^{b_-/2}-\sqrt{\rho_{k,R}}e^{-b_+/2}$，故方括号对一切 $(q_+,q_-)$ 严格为正。其次在窗口 $\frac{1}{\cosh^2((b_{k,-}^{\min}+b_{k,+}^{\max})/2)}\le\rho_{k,R}\le\frac{\cosh^2((b_{k,-}^{\min}+b_{k,+}^{\min})/2)}{\cosh^2((b_{k,+}^{\max}-b_{k,+}^{\min})/2)}$ 下，$z^{\rm lb}_{k,J}\in[-b_{k,+}^{\min},b_{k,-}^{\min}]$ 恰为 $\frac{\cosh((b_{k,-}^{\min}-z)/2)}{\cosh((z+b_{k,+}^{\max})/2)}=\sqrt{\rho_{k,R}}$ 的唯一根；对任意 $z<z^{\rm lb}_{k,J}$，分三段检验：(1) 若 $z\in[-b_{k,+}^{\min},z^{\rm lb}_{k,J})$，则 $0\le z+b_+\le z+b_{k,+}^{\max}$ 且 $b_--z\ge b_{k,-}^{\min}-z\ge 0$，故 $\frac{\cosh((b_--z)/2)}{\cosh((z+b_+)/2)}\ge\frac{\cosh((b_{k,-}^{\min}-z)/2)}{\cosh((z+b_{k,+}^{\max})/2)}>\sqrt{\rho_{k,R}}$；(2) 若 $z\in[-b_{k,+}^{\max},-b_{k,+}^{\min})$，则 $|z+b_+|\le b_{k,+}^{\max}-b_{k,+}^{\min}$ 且 $b_--z>b_{k,-}^{\min}+b_{k,+}^{\min}>0$，比值 $>\frac{\cosh((b_{k,-}^{\min}+b_{k,+}^{\min})/2)}{\cosh((b_{k,+}^{\max}-b_{k,+}^{\min})/2)}\ge\sqrt{\rho_{k,R}}$；(3) 若 $z<-b_{k,+}^{\max}$，令 $u:=-z-b_+>0$，则 $b_--z\ge u+b_{k,+}^{\min}+b_{k,-}^{\min}$，故 $\frac{\cosh((b_--z)/2)}{\cosh((z+b_+)/2)}\ge\cosh\frac{b_{k,+}^{\min}+b_{k,-}^{\min}}{2}+\tanh\frac{u}{2}\sinh\frac{b_{k,+}^{\min}+b_{k,-}^{\min}}{2}>\cosh\frac{b_{k,+}^{\min}+b_{k,-}^{\min}}{2}\ge\sqrt{\rho_{k,R}}$。因此对一切 $z<z^{\rm lb}_{k,J}$ 恒有 $J_k'(z)>0$，故任意全局极大点必满足 $z^\star_{k,J}\ge z^{\rm lb}_{k,J}$；再由 $\tilde J_{\mu,k}$ 严格单调递增即得 $\tilde J_\mu(\theta^\star_J)\ge\sum_{k=1}^r\tilde J_{\mu,k}(z^{\rm lb}_{k,J})$，证毕。$\square$

> **交叉核验（[`experiments/r39_apriori_basins_rkhs.out`](../experiments/r39_apriori_basins_rkhs.out) §S3c）**：
> - 对角占优但越出 $\mathcal U_{\rm col}$ 见证（$G_\Psi=[[1,-0.6],[-0.6,1]]$，$\tilde J_\mu(0)=1.6640 < \text{thresh}=1.6650$）：从 $\theta(0)=0$ 出发仍精确全坍缩至 $z(20000)=(10.8664, 13.0026)$；
> - 强非对称负耦合 $G_\Psi=[[10,-3],[-3,1]]$：满足先验不等式 (3.14)（下界 $2.3196>1.6650$）时从 $\theta(0)=0$ 坍缩至 $(7.2869,8.0388)$；从真最优 $\theta^\star_J$（闭式下界 $z^{\rm lb}_{J}=(2.8245,3.8530)\le z^\star_J=(3.0246,4.0533)$，$\tilde J_{\rm lb}=2.6743>1.6650$）坍缩使 $J$ 从 $1.25361$ 跌至 $1.16313$；违反先验条件时（$\tilde J_\mu(0)=1.6208<1.6650$）从 $\theta(0)=0$ 反向逃逸至 $z(20000)=(-28.7755, +9.5954)$。

---

## 31.4 本文件**不**声称的内容

1. **大不可实现奖励且跨提示任意耦合时的全局正性障碍**：定理 31.1(b)–(d) 严格刻画了线性可实现奖励与先验边向量锥对齐类下的纯先验梯度相关性；当奖励跨提示反号且违反锥–尺度边界（定理 31.1(d) 反方向与定理 31.12）时，$Q^P<0$ 的反学习开集客观存在，不可能对任意原语无条件推出 $Q^P\ge 0$。
2. **无界 $\mathbb R^d$ 上一般异质特征微扰 $\Delta_\phi>0$ 的最终极限形态**：定理 31.9(b) 已以严格解析反例证明当 $\Delta_\phi>0$ 且参数无界时，轨迹可收敛至有限内点反学习平衡点 $\varepsilon^\star=\exp(-\Theta(1/\Delta_\phi))>0$ 而非精确到 $0$；因此 $\Delta_\phi>0$ 的精确 $O(t^{-2})$ 衰减严格限定于到达指数小底板 $\varepsilon_{\rm floor}(\Delta_\phi)$ 之前的捕获壳或投影球 $\Theta_R$ 上。
3. **非乘积 / 随训练演化的动态特征核**：定理 31.11–31.12 针对固定正定再生核 $\mathcal H_k$ 的非参数策略流证明；深度网络在强特征学习（Rich Regime）下切线核随时间剧烈变形的全局解析刻画不在本文声明范围内。
