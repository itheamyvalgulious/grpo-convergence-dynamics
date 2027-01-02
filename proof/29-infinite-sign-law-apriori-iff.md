# 29. 无限上下文/状态空间的测度算子符号律、最小有限见证定理与纯原语先验可判定相图

> **定位与关系**：本文件将原仓库第一部分（[`proof/11-sign-law.md`](../../grpo-convergence-dynamics/proof/11-sign-law.md)、[`proof/14-safety-cone.md`](../../grpo-convergence-dynamics/proof/14-safety-cone.md)、[`proof/16-reductions.md`](../../grpo-convergence-dynamics/proof/16-reductions.md)、[`proof/21-general-param.md`](../../grpo-convergence-dynamics/proof/21-general-param.md)、[`proof/24-fa-trichotomy-sample-bias.md`](../../grpo-convergence-dynamics/proof/24-fa-trichotomy-sample-bias.md)）从有限 $K$ 个 prompt 与参数依赖中间量 $\sigma_q(\theta)$ 彻底推进至三个方向：
> 1. **无限上下文测度空间与可分 Hilbert 参数空间上的积分算子符号律**，涵盖两类无限状态 MDP（序列结局奖励归约与折扣访问测度逐状态优势归一化），并给出在 $|\mathcal Q|=\infty$ 与 $\dim\mathcal H=\infty$ 下不退化的紧变异系数（CV）安全定理；
> 2. **反学习存在性的五重充要刻画与精确最小有限支撑见证定理**，证明有效秩为 $r_{\rm eff}<\infty$ 时最小见证支撑基数精确为 $K_{\min}(r_{\rm eff})=r_{\rm eff}+1$（从而 $K=2$ 充要**当且仅当** $r_{\rm eff}=1$）；
> 3. **纯原语先验可判定（$\theta$-free / 初值先验）准则与连续上下文 RLVR 精确解析相图**，消除对中间策略方差 $\sigma_q(\theta)$ 的依赖，揭示二值 $\{0,1\}$ 样本标准差在 $G\in\{2,3\}$ 全局免疫与 $G\ge 4$ 相变畸变的精确分界、有限 $G$ 平衡点的 $\log G + c^\star$ 泊松标度律，以及连续高斯/均匀分布上的完整解析相图。
>
> **可复核声明**：文中全部符号恒等式（`sympy`）、线性规划极点约化与高精度求积相图均由同目录脚本 [[`experiments/r37_infinite_sign_law_iff.py`](../experiments/r37_infinite_sign_law_iff.py)](./verify_p1.py) 直接运行生成，标准输出完整存档于 [[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out)](./verify_p1.out)（`exit 0`）。

---

## 29.1 无限上下文空间与无限状态 MDP 的测度论/算子符号律

### 1.1 一般可测空间与可分 Hilbert 空间设定

设 $(\mathcal Q, \Sigma_{\mathcal Q}, \mu)$ 为任意概率空间（允许不可数连续空间如 $\mathbb R^m$ 上的绝对连续测度、可数/有限离散原子测度或奇异/混合测度）。对每个上下文 $q\in\mathcal Q$，设 $(\mathcal A_q, \Sigma_{\mathcal A_q}, \nu_q)$ 为可测动作空间（当动作空间跨上下文共享可测结构时满足标准可测纤维条件，使后文积分关于 $q$ 可测）。设参数空间 $(\mathcal H, \langle\cdot,\cdot\rangle_{\mathcal H})$ 为**实可分 Hilbert 空间**（同时涵盖有限维欧氏空间 $\mathbb R^d$ 与无穷维再生核 Hilbert 空间 RKHS / $L^2$ 函数空间），预条件算子 $P(\theta)\in\mathcal L_+(\mathcal H)$ 为有界自伴半正定线性算子，记半内积与半范数为
$$
\langle x, y\rangle_P := \langle x, P(\theta) y\rangle_{\mathcal H} = \langle P(\theta)^{1/2}x, P(\theta)^{1/2}y\rangle_{\mathcal H},\qquad \|x\|_P := \sqrt{\langle x, x\rangle_P} = \|P(\theta)^{1/2}x\|_{\mathcal H}.
$$

固定参数 $\theta\in\mathcal H$，给定条件策略马尔可夫核 $\pi_\theta(\mathrm da\mid q) = p_\theta(a\mid q)\,\nu_q(\mathrm da)$ 及奖励函数 $r_q:\mathcal A_q\to\mathbb R$，采纳如下标准可测与可微正则性条件（记为 **假设 A1**）：

1. **条件二阶矩有限**：对 $\mu$-a.e. $q\in\mathcal Q$，$r_q\in L^2(\mathcal A_q, \pi_\theta(\cdot\mid q))$，条件期望与条件标准差定义为
   $$
   J_q(\theta) := \int_{\mathcal A_q} r_q(a)\,\pi_\theta(\mathrm da\mid q),\qquad
   \sigma_q(\theta) := \left(\int_{\mathcal A_q}\bigl(r_q(a)-J_q(\theta)\bigr)^2\,\pi_\theta(\mathrm da\mid q)\right)^{1/2} \ge 0.
   $$
   记活跃上下文可测集 $\mathcal Q_+(\theta):=\{q\in\mathcal Q:\sigma_q(\theta)>0\}\in\Sigma_{\mathcal Q}$。
2. **Fréchet Score 正则性**：对 $\mu$-a.e. $q\in\mathcal Q$，映射 $a\mapsto S_q(a;\theta):=\nabla_\theta\log p_\theta(a\mid q)\in\mathcal H$ 弱可测（因 $\mathcal H$ 可分，由 Pettis 可测性定理自动强/Bochner 可测），满足局部平方可积 $\int_{\mathcal A_q}\|S_q(a;\theta)\|_{\mathcal H}^2\,\pi_\theta(\mathrm da\mid q)<\infty$，且满足 Bochner 积分意义下的零均值恒等式与 REINFORCE 梯度恒等式：
   $$
   \int_{\mathcal A_q} S_q(a;\theta)\,\pi_\theta(\mathrm da\mid q) = 0\in\mathcal H,\qquad
   \nabla_\theta J_q(\theta) = \int_{\mathcal A_q}\bigl(r_q(a)-J_q(\theta)\bigr)S_q(a;\theta)\,\pi_\theta(\mathrm da\mid q)\in\mathcal H.
   $$
   定义局部 Fisher 信息算子 $F_q(\theta):=\int_{\mathcal A_q} S_q(a;\theta)\otimes S_q(a;\theta)\,\pi_\theta(\mathrm da\mid q)\in\mathcal L_+(\mathcal H)$（迹类算子，$\operatorname{tr}_{\mathcal H}F_q(\theta)=\mathbb E_{\pi_\theta}[\|S_q\|_{\mathcal H}^2]<\infty$）。
3. **跨上下文 Bochner 可积性**：定义 $\sigma_q$-归一化方向场
   $$
   u_q(\theta) := \begin{cases}
   \sigma_q(\theta)^{-1}\nabla_\theta J_q(\theta), & q\in\mathcal Q_+(\theta),\\[4pt]
   0\in\mathcal H, & q\in\mathcal Q\setminus\mathcal Q_+(\theta),
   \end{cases}
   $$
   假设 $\int_{\mathcal Q}\|u_q(\theta)\|_{\mathcal H}\,\mu(\mathrm dq)<\infty$ 且 $\int_{\mathcal Q}\sigma_q(\theta)\|u_q(\theta)\|_{\mathcal H}\,\mu(\mathrm dq)<\infty$，且总体目标 $J(\theta):=\int_{\mathcal Q}J_q(\theta)\,\mu(\mathrm dq)$ 在 $\theta$ 处满足控制微分交换 $\nabla_\theta J(\theta)=\int_{\mathcal Q}\nabla_\theta J_q(\theta)\,\mu(\mathrm dq)$。

> **注 1.1（无穷维动作与参数空间上的算子范数上界——对 `proof/16` 注 16.1″(a) 的升级）**：在任意可分 Hilbert 空间 $\mathcal H$ 与任意可测动作空间 $\mathcal A_q$ 上，对一切 $h\in\mathcal H$，由标量 Cauchy–Schwarz 不等式有
> $$
> |\langle \nabla_\theta J_q(\theta), h\rangle_{\mathcal H}| = \left|\int_{\mathcal A_q}\bigl(r_q(a)-J_q(\theta)\bigr)\langle S_q(a;\theta), h\rangle_{\mathcal H}\,\pi_\theta(\mathrm da\mid q)\right| \le \sigma_q(\theta)\sqrt{\langle h, F_q(\theta)h\rangle_{\mathcal H}}.
> $$
> 对 $\|h\|_{\mathcal H}=1$ 取上确界，立即得到无需有限动作集假设的紧算子范数界：
> $$
> \|u_q(\theta)\|_{\mathcal H} \le \|F_q(\theta)\|_{\rm op}^{1/2} \le \sqrt{\operatorname{tr}_{\mathcal H} F_q(\theta)},\qquad
> \|u_q(\theta)\|_P \le \|P(\theta)^{1/2}F_q(\theta)P(\theta)^{1/2}\|_{\rm op}^{1/2}.
> $$
> 特别地，当 $\sigma_q(\theta)=0$ 时自动有 $\nabla_\theta J_q(\theta)=0$；而在单上下文自然策略梯度 $P=F_q(\theta)^\dagger$ 下，即便 $|\mathcal A_q|=\infty$ 且 $\dim\mathcal H=\infty$，仍有 $\|u_q(\theta)\|_{F_q^\dagger}\le 1$。

---

### 1.2 定理 29.1（一般测度空间与可分 Hilbert 空间的积分算子符号律）

考虑分层采样下的 population per-context std GRPO 估计量：先抽 $q\sim\mu$，给定 $q$ 独立同分布抽取 $G\ge 2$ 个动作 $a_1,\dots,a_G\stackrel{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid q)$，置 $\bar R_q:=\frac1G\sum_{i=1}^G r_q(a_i)$，单上下文群组估计量为
$$
g_q(\theta) := \frac{\mathbf 1_{\mathcal Q_+(\theta)}(q)}{G\,\sigma_q(\theta)}\sum_{i=1}^G \bigl(r_q(a_i)-\bar R_q\bigr)S_q(a_i;\theta)\in\mathcal H,\qquad \kappa_G := 1-\frac{1}{G}.
$$

**定理 29.1（测度算子符号律）.** 在假设 A1 下，固定 $\theta\in\mathcal H$：

1. **Bochner 漂移恒等式**：对 $\mu$-a.e. $q\in\mathcal Q$，条件 Bochner 期望满足 $\mathbb E[g_q(\theta)\mid q,\theta]=\kappa_G u_q(\theta)$；全期望漂移向量 $F(\theta):=\mathbb E_{q\sim\mu}[\mathbb E[g_q(\theta)\mid q,\theta]]\in\mathcal H$ 满足
   $$
   F(\theta) = \kappa_G \int_{\mathcal Q} u_q(\theta)\,\mu(\mathrm dq).
   $$
2. **核积分二次型与 $L^2(\mathcal Q,\mu)$ 迹类算子表示**：定义对称半正定核 $K^P_\theta(q,q'):=\langle u_q(\theta), u_{q'}(\theta)\rangle_P$。沿预条件流 $\dot\theta = P(\theta)F(\theta)$，总体目标的瞬时变化率 $Q^P(\theta;\mu):=\langle \nabla_\theta J(\theta), P(\theta)F(\theta)\rangle_{\mathcal H}$ 满足绝对可积重积分恒等式：
   $$
   Q^P(\theta;\mu) = \kappa_G \iint_{\mathcal Q\times\mathcal Q} \sigma_q(\theta)\,K^P_\theta(q,q')\,\mu(\mathrm dq)\,\mu(\mathrm dq').
   $$
   进一步若 $\int_{\mathcal Q}\|u_q(\theta)\|_P^2\,\mu(\mathrm dq)<\infty$ 且 $\int_{\mathcal Q}\sigma_q(\theta)^2\,\mu(\mathrm dq)<\infty$，定义合成算子 $\mathcal U_P:L^2(\mathcal Q,\mu)\to\mathcal H$ 为 $\mathcal U_P f := \int_{\mathcal Q}f(q)P(\theta)^{1/2}u_q(\theta)\,\mu(\mathrm dq)$，则 $\mathcal U_P$ 为 Hilbert–Schmidt 算子，其伴随 $(\mathcal U_P^* h)(q)=\langle P(\theta)^{1/2}u_q(\theta), h\rangle_{\mathcal H}$ 诱导自伴半正定**迹类（trace-class）积分 Gram 算子** $\mathcal M_P := \mathcal U_P^*\mathcal U_P\in\mathcal L_+(L^2(\mathcal Q,\mu))$：
   $$
   (\mathcal M_P f)(q) = \int_{\mathcal Q} K^P_\theta(q,q')f(q')\,\mu(\mathrm dq'),\qquad \operatorname{tr}_{L^2(\mu)}(\mathcal M_P) = \int_{\mathcal Q}\|u_q(\theta)\|_P^2\,\mu(\mathrm dq) < \infty,
   $$
   且记乘法算子 $(\mathcal D_\sigma f)(q):=\sigma_q(\theta)f(q)$（定义域含 $\mathbf 1\in L^2(\mu)$），有
   $$
   Q^P(\theta;\mu) = \kappa_G\,\langle \mathcal D_\sigma\mathbf 1,\, \mathcal M_P\mathbf 1\rangle_{L^2(\mu)}.
   $$
3. **等尺度无损性**：若在 $\mathcal Q_+(\theta)$ 上 $\sigma_q(\theta)=\sigma>0$（$\mu$-a.e.），则
   $$
   Q^P(\theta;\mu) = \frac{\sigma}{\kappa_G}\,\|F(\theta)\|_P^2 = \kappa_G\sigma\,\|\mathcal U_P\mathbf 1\|_{\mathcal H}^2 \ge 0,
   $$
   等号成立当且仅当 $P(\theta)F(\theta)=0\iff P(\theta)\nabla_\theta J(\theta)=0$。

**证明.**
(1) 当 $q\notin\mathcal Q_+(\theta)$ 时，$r_q(a)=J_q(\theta)$（$\pi_\theta(\cdot\mid q)$-a.e.），故 $g_q(\theta)=0=\kappa_G u_q(\theta)$。当 $q\in\mathcal Q_+(\theta)$ 时，令 $\bar R_{q,-i}:=\frac{1}{G-1}\sum_{j\ne i}r_q(a_j)$，则 $r_q(a_i)-\bar R_q = \kappa_G(r_q(a_i)-\bar R_{q,-i})$。对给定 $\{a_j\}_{j\ne i}$ 取关于 $a_i\sim\pi_\theta(\cdot\mid q)$ 的条件 Bochner 期望，由独立性与假设 A1(2)：
$$
\mathbb E\bigl[(r_q(a_i)-\bar R_{q,-i})S_q(a_i;\theta)\,\big|\,\{a_j\}_{j\ne i},q,\theta\bigr] = \nabla_\theta J_q(\theta) - \bar R_{q,-i}\cdot 0 = \nabla_\theta J_q(\theta).
$$
对 $i=1,\dots,G$ 求和除以 $G\sigma_q(\theta)$ 得 $\mathbb E[g_q(\theta)\mid q,\theta]=\kappa_G u_q(\theta)$。再由条件期望塔性质与假设 A1(3) 的 Bochner 可积性得 $F(\theta)=\kappa_G\int_{\mathcal Q}u_q(\theta)\,\mu(\mathrm dq)$。

(2) 注意 $|K^P_\theta(q,q')|\le \|u_q(\theta)\|_P\|u_{q'}(\theta)\|_P\le \|P(\theta)\|_{\rm op}\|u_q(\theta)\|_{\mathcal H}\|u_{q'}(\theta)\|_{\mathcal H}$，故由假设 A1(3) 与 Tonelli 定理：
$$
\iint_{\mathcal Q\times\mathcal Q}\sigma_q(\theta)\bigl|K^P_\theta(q,q')\bigr|\,\mu(\mathrm dq)\,\mu(\mathrm dq')
\le \|P(\theta)\|_{\rm op}\left(\int_{\mathcal Q}\sigma_q(\theta)\|u_q(\theta)\|_{\mathcal H}\,\mu(\mathrm dq)\right)\left(\int_{\mathcal Q}\|u_{q'}(\theta)\|_{\mathcal H}\,\mu(\mathrm dq')\right) < \infty.
$$
由有界线性算子与 Bochner 积分的可交换性（Hille 定理）及 Fubini 定理：
$$
Q^P(\theta;\mu) = \left\langle \int_{\mathcal Q}\sigma_q u_q\,\mu(\mathrm dq),\ P(\theta)\kappa_G\int_{\mathcal Q}u_{q'}\,\mu(\mathrm dq')\right\rangle_{\mathcal H}
= \kappa_G\iint_{\mathcal Q\times\mathcal Q}\sigma_q(\theta)\langle u_q(\theta), u_{q'}(\theta)\rangle_P\,\mu(\mathrm dq)\,\mu(\mathrm dq').
$$
当 $\|u_\cdot\|_P\in L^2(\mu)$ 时，对任意正交归一基 $\{e_k\}_{k\ge 1}\subset\mathcal H$，由 Parseval 恒等式与单调收敛定理，$\sum_k\|\mathcal U_P^* e_k\|_{L^2(\mu)}^2 = \int_{\mathcal Q}\sum_k\langle P^{1/2}u_q, e_k\rangle_{\mathcal H}^2\,\mu(\mathrm dq)=\int_{\mathcal Q}\|u_q\|_P^2\,\mu(\mathrm dq)<\infty$，故 $\mathcal U_P$ 为 Hilbert–Schmidt 算子，$\mathcal M_P=\mathcal U_P^*\mathcal U_P$ 为自伴半正定迹类算子；当 $\sigma_\cdot\in L^2(\mu)$ 时 $\mathcal D_\sigma\mathbf 1\in L^2(\mu)$，内积展开直接给出 $\kappa_G\langle\mathcal D_\sigma\mathbf 1, \mathcal M_P\mathbf 1\rangle_{L^2(\mu)}$。

(3) 在 $\mathcal Q\setminus\mathcal Q_+(\theta)$ 上 $u_q(\theta)=0$ 且 $\nabla_\theta J_q(\theta)=0$；若在 $\mathcal Q_+(\theta)$ 上 $\sigma_q(\theta)=\sigma$，则 $\nabla_\theta J(\theta)=\int_{\mathcal Q_+}\sigma u_q\,\mathrm d\mu = \frac{\sigma}{\kappa_G}F(\theta)$，代入 $Q^P=\langle\nabla_\theta J, F\rangle_P$ 立得结论。$\square$

---

### 1.3 两类无限状态 MDP 的精确归约与算子符号律

**定理 29.2（无限状态空间序列结局奖励 GRPO 的测度消去与鞅正交恒等式）.**
设 $(\mathcal S, \Sigma_{\mathcal S})$ 与 $(\mathcal A, \Sigma_{\mathcal A})$ 为一般标准 Borel（可为不可数连续）状态空间与动作空间，$\rho_0\in\mathcal P(\mathcal S)$ 为初始状态分布，$H\in\mathbb N_+$ 为时域长度。记第 $t$ 步历史空间 $\mathcal H_t := \mathcal S\times(\mathcal A\times\mathcal S)^t$（$h_t=(s_0,a_0,s_1,\dots,s_t)$），环境转移由**任意与 $\theta$ 无关**的马尔可夫（或历史依赖）转移核族 $\{P_{\mathrm{trans},t}(\mathrm ds_{t+1}\mid h_t, a_t)\}_{t=0}^{H-1}$ 给出（**无须**假设 $P_{\mathrm{trans},t}$ 存在密度——允许确定性动力学、混合跳扩散或奇异核）。策略由共享参数 $\theta\in\mathcal H$ 驱动的条件核 $\pi_\theta(\mathrm da_t\mid h_t)=p_\theta(a_t\mid h_t)\,\nu_{\mathcal A}(\mathrm da_t)$ 给出，轨迹 $\tau=(s_0,a_0,s_1,\dots,a_{H-1},s_H)\in\mathcal H_H$ 上仅赋予序列结局奖励 $R(\tau)\in\mathbb R$。

对每个初始状态 $s_0\sim\rho_0$，GRPO 在真实环境 $P_{\rm trans}$ 中独立采样 $G\ge 2$ 条轨迹 $\tau^{(1)},\dots,\tau^{(G)}\stackrel{\mathrm{iid}}{\sim}\mathbb P_\theta(\cdot\mid s_0)$，按条件轨迹回报标准差 $\sigma_{s_0}(\theta):=\operatorname{sd}_{\mathbb P_\theta(\cdot\mid s_0)}(R(\tau))$ 归一化并更新轨迹级估计量：
$$
g_{s_0}^{\rm tr}(\theta) := \frac{\mathbf 1_{\{\sigma_{s_0}(\theta)>0\}}}{G\,\sigma_{s_0}(\theta)}\sum_{i=1}^G \bigl(R(\tau^{(i)}) - \bar R_{s_0}\bigr)\sum_{t=0}^{H-1}\nabla_\theta\log p_\theta\bigl(a_t^{(i)}\mid h_t^{(i)}\bigr).
$$

**结论**：
1. **转移核精确对消（Radon–Nikodym 同构）**：在给定 $s_0\in\mathcal S$ 下，由 Ionescu–Tulcea 定理构造**与 $\theta$ 无关**的基准轨迹测度
   $$
   \Lambda_{s_0}\bigl(\mathrm da_0\,\mathrm ds_1\cdots\mathrm da_{H-1}\,\mathrm ds_H\bigr) := \prod_{t=0}^{H-1} \nu_{\mathcal A}(\mathrm da_t)\,P_{\mathrm{trans},t}(\mathrm ds_{t+1}\mid h_t, a_t).
   $$
   则条件轨迹律 $\mathbb P_\theta(\cdot\mid s_0)\ll\Lambda_{s_0}$，其 Radon–Nikodym 导数精确为 $p_\theta^{\rm tr}(\tau_{1:H}\mid s_0) = \prod_{t=0}^{H-1} p_\theta(a_t\mid h_t)$，轨迹 score $S^{\rm tr}(\tau;\theta)=\nabla_\theta\log p_\theta^{\rm tr}(\tau_{1:H}\mid s_0)=\sum_{t=0}^{H-1}\nabla_\theta\log p_\theta(a_t\mid h_t)$ **完全不含环境转移核 $P_{\rm trans}$**。从而序列结局 GRPO 精确同构于上下文空间 $(\mathcal Q,\mu)=(\mathcal S,\rho_0)$、宏动作空间 $(\mathcal A_{s_0},\nu_{s_0})=(\mathcal T_{s_0},\Lambda_{s_0})$ 上的无限上下文 bandit，定理 29.1 的全部恒等式逐字成立。
2. **跨步参数共享下的鞅差分 Fisher 正交分解**：记单步条件 Fisher 算子 $F_{\rm step}(h_t;\theta):=\int_{\mathcal A} S_t(h_t,a_t;\theta)\otimes S_t(h_t,a_t;\theta)\,\pi_\theta(\mathrm da_t\mid h_t)$。即便所有时间步 $t=0,\dots,H-1$ **完全共享同一参数 $\theta\in\mathcal H$**（State-Tied），轨迹 Fisher 算子仍精确满足无交叉项加性恒等式：
   $$
   F_{s_0}^{\rm tr}(\theta) := \mathbb E_{\tau\sim\mathbb P_\theta(\cdot\mid s_0)}\bigl[S^{\rm tr}(\tau;\theta)\otimes S^{\rm tr}(\tau;\theta)\bigr] = \sum_{t=0}^{H-1}\mathbb E_{\tau\sim\mathbb P_\theta(\cdot\mid s_0)}\bigl[F_{\rm step}(h_t;\theta)\bigr],
   $$
   进而 $\|u_{s_0}(\theta)\|_{\mathcal H}^2 \le \|F_{s_0}^{\rm tr}(\theta)\|_{\rm op} \le \sum_{t=0}^{H-1}\mathbb E_{\mathbb P_\theta(\cdot\mid s_0)}\bigl[\|F_{\rm step}(h_t;\theta)\|_{\rm op}\bigr]$。

**证明.**
(1) 对任意有界可测函数 $\varphi:\mathcal H_H\to\mathbb R$，由 Ionescu–Tulcea 定理的累次积分公式：
$$
\int \varphi(s_0,\tau_{1:H})\,\mathbb P_\theta(\mathrm d\tau_{1:H}\mid s_0)
= \int\cdots\int \varphi(s_0,\tau_{1:H})\left(\prod_{t=0}^{H-1}p_\theta(a_t\mid h_t)\right)\prod_{t=0}^{H-1}\nu_{\mathcal A}(\mathrm da_t)P_{\mathrm{trans},t}(\mathrm ds_{t+1}\mid h_t,a_t)
= \int \varphi(s_0,\tau_{1:H})\,p_\theta^{\rm tr}(\tau_{1:H}\mid s_0)\,\Lambda_{s_0}(\mathrm d\tau_{1:H}).
$$
这证明 $\frac{\mathrm d\mathbb P_\theta(\cdot\mid s_0)}{\mathrm d\Lambda_{s_0}}=p_\theta^{\rm tr}(\cdot\mid s_0)$。对数求 Fréchet 导数即得 $S^{\rm tr}(\tau;\theta)=\sum_{t=0}^{H-1}\nabla_\theta\log p_\theta(a_t\mid h_t)$，环境核 $P_{\mathrm{trans},t}$ 被精确吸收进 $\theta$-无关测度 $\Lambda_{s_0}$ 中（若 $P_{\mathrm{trans},t}$ 有密度 $p_{\rm trans}$，亦等价于 $\nabla_\theta\log p_{\rm trans}\equiv 0$）。

(2) 考察滤子 $\mathcal F_t := \sigma(s_0,a_0,s_1,\dots,s_t)$。对任意 $0\le t < t' \le H-1$，由于 $h_t$ 与 $a_t$ 均为 $h_{t'}=(s_0,a_0,\dots,a_t,\dots,s_{t'})$ 的子分量，向量 $S_t(h_t,a_t;\theta)$ 关于 $\mathcal F_{t'}$ 可测！而在给定 $\mathcal F_{t'}$ 下，$a_{t'}\sim\pi_\theta(\cdot\mid h_{t'})$ 的条件 score 均值为零：$\mathbb E[S_{t'}(h_{t'},a_{t'};\theta)\mid\mathcal F_{t'}]=0\in\mathcal H$。故由条件期望拉出性质：
$$
\mathbb E\bigl[S_t(h_t,a_t;\theta)\otimes S_{t'}(h_{t'},a_{t'};\theta)\,\big|\,s_0\bigr]
= \mathbb E\Bigl[S_t(h_t,a_t;\theta)\otimes \mathbb E\bigl[S_{t'}(h_{t'},a_{t'};\theta)\mid\mathcal F_{t'}\bigr]\,\Big|\,s_0\Bigr] = 0.
$$
展开 $S^{\rm tr}\otimes S^{\rm tr}=\sum_{t=0}^{H-1} S_t\otimes S_t + \sum_{t\ne t'}S_t\otimes S_{t'}$ 取期望即消去全部交叉项，再结合注 1.1 得范数上界。$\square$

---

**定理 29.3（无限状态折扣 MDP 在逐状态优势标准差归一化下的积分算子符号律）.**
设无限状态折扣 MDP 为 $(\mathcal S, \mathcal A, P_{\rm trans}, r, \gamma, \rho_0)$，其中 $\gamma\in[0,1)$，$r:\mathcal S\times\mathcal A\to\mathbb R$ 有界可测（$|r(s,a)|\le R_{\max}$），平稳马尔可夫策略 $\pi_\theta(\mathrm da\mid s)=p_\theta(a\mid s)\,\nu_s(\mathrm da)$（$\theta\in\mathcal H$）满足对 $(s,a)$ 的联合可测性与关于 $\theta$ 的一致有界二阶矩 score 正则性 $\sup_{s\in\mathcal S}\mathbb E_{\pi_\theta(\cdot\mid s)}[\|S_s(a;\theta)\|_{\mathcal H}^2]<\infty$。记价值函数、动作价值函数、优势函数与**归一化折扣状态访问概率测度** $d_{\pi_\theta}^\gamma\in\mathcal P(\mathcal S)$ 为：
$$
V^{\pi_\theta}(s):=\mathbb E_{\pi_\theta}\!\left[\sum_{t=0}^\infty\gamma^t r(s_t,a_t)\,\middle|\,s_0=s\right],\qquad
Q^{\pi_\theta}(s,a):=r(s,a)+\gamma\int_{\mathcal S}V^{\pi_\theta}(s')\,P_{\rm trans}(\mathrm ds'\mid s,a),
$$
$$
A^{\pi_\theta}(s,a):=Q^{\pi_\theta}(s,a)-V^{\pi_\theta}(s),\qquad
d_{\pi_\theta}^\gamma(B):=(1-\gamma)\sum_{t=0}^\infty \gamma^t\,\mathbb P_{\rho_0,\pi_\theta}(s_t\in B)\quad(\forall B\in\Sigma_{\mathcal S}),
$$
总体折扣回报目标为 $J_\gamma(\theta):=\int_{\mathcal S}V^{\pi_\theta}(s)\,\rho_0(\mathrm ds)$。定义**逐状态优势标准差**与归一化局部策略梯度方向：
$$
\sigma_s(\theta):=\operatorname{sd}_{a\sim\pi_\theta(\cdot\mid s)}\bigl(Q^{\pi_\theta}(s,a)\bigr) = \left(\int_{\mathcal A} A^{\pi_\theta}(s,a)^2\,\pi_\theta(\mathrm da\mid s)\right)^{1/2},
$$
$$
u_s(\theta) := \begin{cases}
\displaystyle\frac{1}{\sigma_s(\theta)}\int_{\mathcal A} A^{\pi_\theta}(s,a)\,S_s(a;\theta)\,\pi_\theta(\mathrm da\mid s), & \sigma_s(\theta)>0,\\[8pt]
0\in\mathcal H, & \sigma_s(\theta)=0.
\end{cases}
$$
考虑逐状态优势标准差归一化 GRPO 更新：先按访问分布采样 $s\sim d_{\pi_\theta}^\gamma$，再独立采样 $a_1,\dots,a_G\stackrel{\mathrm{iid}}{\sim}\pi_\theta(\cdot\mid s)$，以 $\hat g_s(\theta):=\frac{\mathbf 1_{\{\sigma_s(\theta)>0\}}}{G\,\sigma_s(\theta)}\sum_{i=1}^G\bigl(Q^{\pi_\theta}(s,a_i)-\bar Q_s\bigr)S_s(a_i;\theta)$ 构造期望漂移 $F_\gamma(\theta):=\mathbb E_{s\sim d_{\pi_\theta}^\gamma}[\mathbb E[\hat g_s(\theta)\mid s,\theta]]$。

**结论**：
1. **积分算子符号律**：在每一参数点 $\theta\in\mathcal H$，沿预条件流 $\dot\theta = P(\theta)F_\gamma(\theta)$，真实折扣回报 $J_\gamma(\theta)$ 的瞬时变化率精确等于 $(\mathcal S, d_{\pi_\theta}^\gamma)$ 上的积分算子二次型：
   $$
   \frac{\mathrm d}{\mathrm dt}J_\gamma(\theta(t))
   = \frac{\kappa_G}{1-\gamma}\iint_{\mathcal S\times\mathcal S}\sigma_s(\theta)\,K_{\theta,\gamma}^P(s,s')\,d_{\pi_\theta}^\gamma(\mathrm ds)\,d_{\pi_\theta}^\gamma(\mathrm ds')
   = \frac{\kappa_G}{1-\gamma}\,\bigl\langle \mathcal D_{\sigma(\theta)}\mathbf 1,\ \mathcal M_{P,\gamma}(\theta)\mathbf 1\bigr\rangle_{L^2(\mathcal S, d_{\pi_\theta}^\gamma)},
   $$
   其中 $K_{\theta,\gamma}^P(s,s'):=\langle u_s(\theta), u_{s'}(\theta)\rangle_P$，$\mathcal M_{P,\gamma}(\theta)$ 为 $L^2(\mathcal S, d_{\pi_\theta}^\gamma)$ 上以 $K_{\theta,\gamma}^P$ 为核的半正定迹类积分算子。
2. **Bellman 诱导的内生尺度异质与反学习**：即使所有单步即时奖励满足一致有界且跨活跃状态具有完全相同的幅度范围（例如 $\max_a r(s,a)-\min_a r(s,a)$ 恒同或 $|r(s,a)|\le 1$），长视界价值回传 $\gamma\int V^{\pi_\theta}(s')P_{\rm trans}(\mathrm ds'\mid s,a)$ 仍可在不同状态上内生出悬殊的 $\sigma_s(\theta)$，使 $\dot J_\gamma(\theta)<0$ 严格发生。

**证明.**
(1) 记马尔可夫策略转移算子 $(P^{\pi_\theta}f)(s):=\int_{\mathcal A}\pi_\theta(\mathrm da\mid s)\int_{\mathcal S}f(s')P_{\rm trans}(\mathrm ds'\mid s,a)$（$L^\infty(\mathcal S)$ 上的压缩算子，$\|P^{\pi_\theta}\|_\infty=1$）及局部梯度场 $g_s^{\rm loc}(\theta):=\int_{\mathcal A}A^{\pi_\theta}(s,a)S_s(a;\theta)\,\pi_\theta(\mathrm da\mid s)=\sigma_s(\theta)u_s(\theta)$。注意 $|V^{\pi_\theta}(s)|\le\frac{R_{\max}}{1-\gamma}$ 且 $|Q^{\pi_\theta}(s,a)|\le\frac{R_{\max}}{1-\gamma}$。对 Bellman 方程 $V^{\pi_\theta}(s)=\int_{\mathcal A}\pi_\theta(\mathrm da\mid s)\bigl(r(s,a)+\gamma\int_{\mathcal S}V^{\pi_\theta}(s')P_{\rm trans}(\mathrm ds'\mid s,a)\bigr)$ 关于 $\theta$ 求 Fréchet 导数（由一致有界 score 二阶矩与 $\gamma\in[0,1)$ 几何级数可积性保证 Neumann 级数逐项可微），并利用 $\int_{\mathcal A}V^{\pi_\theta}(s)S_s(a;\theta)\,\pi_\theta(\mathrm da\mid s)=0$，得算子方程
$$
\nabla_\theta V^{\pi_\theta}(s) = g_s^{\rm loc}(\theta) + \gamma\,\bigl(P^{\pi_\theta}\nabla_\theta V^{\pi_\theta}\bigr)(s)
\implies \nabla_\theta V^{\pi_\theta} = \bigl(I - \gamma P^{\pi_\theta}\bigr)^{-1} g_\cdot^{\rm loc}(\theta) = \sum_{t=0}^\infty \gamma^t (P^{\pi_\theta})^t g_\cdot^{\rm loc}(\theta).
$$
关于初始分布 $\rho_0(\mathrm ds)$ 求 Bochner 积分，利用对偶测度关系 $\sum_{t=0}^\infty \gamma^t (\rho_0 (P^{\pi_\theta})^t) = \frac{1}{1-\gamma}d_{\pi_\theta}^\gamma$，得到一般可测状态空间上的精确策略梯度恒等式：
$$
\nabla_\theta J_\gamma(\theta) = \frac{1}{1-\gamma}\int_{\mathcal S} g_s^{\rm loc}(\theta)\,d_{\pi_\theta}^\gamma(\mathrm ds) = \frac{1}{1-\gamma}\int_{\mathcal S}\sigma_s(\theta)u_s(\theta)\,d_{\pi_\theta}^\gamma(\mathrm ds).
$$
另一方面，固定状态 $s$ 时 $Q^{\pi_\theta}(s,a_i)-\bar Q_s = A^{\pi_\theta}(s,a_i)-\bar A_s$，将定理 29.1(1) 应用于固定收益函数 $a\mapsto Q^{\pi_\theta}(s,a)$ 得 $\mathbb E[\hat g_s(\theta)\mid s,\theta]=\kappa_G u_s(\theta)$，从而 $F_\gamma(\theta)=\kappa_G\int_{\mathcal S}u_{s'}(\theta)\,d_{\pi_\theta}^\gamma(\mathrm ds')$。将 $\nabla_\theta J_\gamma(\theta)$ 与 $P(\theta)F_\gamma(\theta)$ 做 $\mathcal H$-内积并应用 Fubini 定理，立得积分算子二次型。

(2) 构造显式 5 状态 3 动作实例（[`experiments/r37_infinite_sign_law_iff.py`](../experiments/r37_infinite_sign_law_iff.py) §S1.5）：所有状态即时奖励满足 $|r(s,a)|\le 1$，其中决策状态 $s\in\{0,1,2\}$ 的即时奖励分别为 $r(0,\cdot)=(1,-1,0)$、$r(1,\cdot)=(0,1,-1)$、$r(2,\cdot)=(-1,0,1)$（单步标准差完全相等！），吸收态 $s=3,4$ 奖励分别为 $+1$ 与 $-1$（故 $V^\pi(3)=+\frac{1}{1-\gamma}$、$V^\pi(4)=-\frac{1}{1-\gamma}$，且 $\sigma_3=\sigma_4=0$）。令 $s=0,1$ 转移回初始分布 $\rho_0=(0.5,0.3,0.2,0,0)$（动作无关），而 $s=2$ 在动作 $0,1,2$ 下分别转移至 $s=4$、$\frac12\delta_3+\frac12\delta_4$、$s=3$。则在 $\gamma=0.9$、均匀策略 $\theta=0$ 下，Bellman 回传将 $Q^\pi(2,\cdot)$ 精确放大 $\frac{1}{1-\gamma}=10$ 倍，使活跃状态优势标准差变为 $\sigma_0=\sigma_1=\sqrt{2/3}\approx 0.8165$、$\sigma_2=10\sqrt{2/3}\approx 8.1650$，从而 $\dot J_\gamma(0) = -0.08808929 < 0$（直接中心差分梯度内积与算子公式残差 $3.33\times 10^{-13}$）。$\square$

> **注 1.2（定理 29.2 与定理 29.3 的结构差异）**：在序列结局归约（定理 29.2）中，上下文测度 $\rho_0$ 与回报函数 $R(\tau)$ 是**外生固定**的；而在逐状态折扣 MDP（定理 29.3）中，有效上下文测度 $\mu_\theta = d_{\pi_\theta}^\gamma$ 与有效收益 $Q^{\pi_\theta}(s,\cdot)$ 均**内生依赖于 $\theta$**。但得益于 Bellman 预解式将 $\nabla_\theta d_{\pi_\theta}^\gamma$ 与 $\nabla_\theta Q^{\pi_\theta}$ 精确折叠进单一积分 $\frac{1}{1-\gamma}\int g_s^{\rm loc}\,\mathrm dd_{\pi_\theta}^\gamma$，瞬时进展率 $\dot J_\gamma(\theta)$ 在每个 $\theta$ 处依然无近似地服从同一算子符号律。

---

### 1.4 普适协方差分解、有限 $K$ 判据的退化与 $|\mathcal Q|$-无关紧 CV 安全定理

首先给出在任意概率空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 与可分 Hilbert 空间 $\mathcal H$ 上均成立的协方差恒等式，并严格证明原仓库 `proof/14` 的全部四条有限 $K$ 安全判据在高维或无限上下文空间下退化为空判据。

**命题 29.4（普适协方差分解恒等式与有限 $K$ 判据的退化）.** 设 $\sigma_\cdot(\theta)\in L^2(\mu)$ 且 $\|u_\cdot(\theta)\|_P\in L^2(\mu)$。定义 $\mathcal H$-值随机向量与标量随机变量的 Bochner 协方差 $\operatorname{Cov}_\mu(\sigma_q, u_q) := \mathbb E_\mu\bigl[(\sigma_q - \mathbb E_\mu[\sigma_q])(u_q - \mathbb E_\mu[u_q])\bigr] = \mathbb E_\mu[\sigma_q u_q] - \mathbb E_\mu[\sigma_q]\mathbb E_\mu[u_q]\in\mathcal H$。则：

1. **普适协方差分解恒等式**：
   $$
   \boxed{\ \kappa_G^{-1} Q^P(\theta;\mu) = \mathbb E_\mu[\sigma_q]\,\bigl\|\mathbb E_\mu[u_q]\bigr\|_P^2 + \bigl\langle \operatorname{Cov}_\mu(\sigma_q, u_q),\, \mathbb E_\mu[u_q]\bigr\rangle_P\ }
   $$
2. **`proof/14` 四条有限 $K$ 判据在 $K>d$ 或 $|\mathcal Q|=\infty$ 时的全面退化**：设 $\kappa:=\sup_q\sigma_q/\inf_q\sigma_q > 1$，参数空间有效维数 $d=\dim\mathcal H<\infty$（或第 (i),(iv) 条亦对 $\dim\mathcal H=\infty$ 成立）：
   - **(i) 谱条件数判据（推论 14.2：$\lambda_{\max}(\hat M)/\lambda_{\min}(\hat M)\le(\frac{\sqrt\kappa+1}{\sqrt\kappa-1})^2$）退化**：只要 $K>d$，必有 $\operatorname{rank}(\hat M)\le d<K$，故 $\lambda_{\min}(\hat M)=0$，条件数 $=+\infty$；在无限维非原子 $L^2(\mathcal Q,\mu)$ 上，紧迹类算子 $\mathcal M_P$ 必满足 $0\in\sigma(\mathcal M_P)$（谱下确界为 $0$），判据对一切 $\kappa>1$ 恒假。
   - **(ii) Gershgorin / 算子范数扰动判据（推论 14.3：$\|\hat M - I_K\|_2\le\frac{2\sqrt\kappa}{\kappa+1}$）退化**：只要 $K>d$，$\dim\ker(\hat M)\ge K-d\ge 1$；取单位向量 $z\in\ker(\hat M)$ 即有 $\|(\hat M-I_K)z\|_2=\|-z\|_2=1>\frac{2\sqrt\kappa}{\kappa+1}$（$\forall \kappa>1$），故该判据在 $K>d$ 时数学上不可能成立；若将连续测度等权离散化为 $K\to\infty$ 个箱，更有 $\|\hat M_K - I_K\|_2 \ge \frac{K}{d}-1\to+\infty$。
   - **(iii) 有符号半正定判据（定理 14.1 / 推论 14.4′：$S=\frac12(D_\sigma M + MD_\sigma)\succeq 0$）的结构性过强退化**：即使所有上下文方向**完全同向** $u_q\equiv u_0\ (\|u_0\|_P>0)$——此时对**一切**概率分布 $\mu\in\mathcal P(\mathcal Q)$ 恒有 $\kappa_G^{-1}Q^P(\theta;\mu)=\mathbb E_\mu[\sigma_q]\|u_0\|_P^2>0$（绝对安全）——只要存在两个上下文满足 $\sigma_1\ne\sigma_2$，其 $2\times 2$ 对称化矩阵 $S_{\{1,2\}}=\|u_0\|_P^2\begin{pmatrix}\sigma_1 & \frac{\sigma_1+\sigma_2}{2}\\ \frac{\sigma_1+\sigma_2}{2} & \sigma_2\end{pmatrix}$ 的行列式即为 $-\frac14(\sigma_1-\sigma_2)^2\|u_0\|_P^4 < 0$，导致 $S\not\succeq 0$（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S1.3]`）。原因在于 $S\succeq 0$ 额外禁止了带正负号测度上的负曲率，在连续或聚类上下文空间中几乎处处失效。
   - **(iv) 单纯形逐项余正定判据（推论 14.5：$\max_{q\ne r}(-\hat M_{qr})_+\le\frac{1}{(K-1)\kappa}$）退化**：当 $K\to\infty$ 时右端项 $\frac{1}{(K-1)\kappa}\to 0$，迫使所有上下文对的内积非负（不留任何负相关余量）。

**证明.** (1) 将 $\nabla_\theta J(\theta)=\mathbb E_\mu[\sigma_q u_q]=\mathbb E_\mu[\sigma_q]\mathbb E_\mu[u_q]+\operatorname{Cov}_\mu(\sigma_q, u_q)$ 与 $\kappa_G^{-1}F(\theta)=\mathbb E_\mu[u_q]$ 做 $\langle\cdot,\cdot\rangle_P$ 内积即得。(2) 各条已在陈述中给出完整代数构造；其中离散化 $\hat M_K$ 由 $\operatorname{tr}(\hat M_K)=K$ 与 $\operatorname{rank}(\hat M_K)\le d$ 得 $\lambda_{\max}(\hat M_K)\ge K/d$，故 $\|\hat M_K-I_K\|_2\ge \lambda_{\max}(\hat M_K)-1\ge K/d-1\to+\infty$。$\square$

---

下面建立**完全独立于 $|\mathcal Q|$ 与 $\dim\mathcal H$** 的变异系数（CV）安全充分条件，并通过精确求解无穷维正锥 $L^2_{++}(\mu)$ 上的变分对偶问题证明其紧性与固定分布下的精确充要阈值。

定义尺度变异系数与 $P$-度量下的方向协方差算子范数：
$$
\operatorname{CV}_\mu(\sigma) := \frac{\operatorname{sd}_\mu(\sigma_q)}{\mathbb E_\mu[\sigma_q]},\qquad
\Sigma_u^P := \mathbb E_\mu\bigl[(P^{1/2}(u_q-\bar u))\otimes (P^{1/2}(u_q-\bar u))\bigr]\in\mathcal L_+(\mathcal H),
$$
$$
\|\Sigma_u\|_P := \|\Sigma_u^P\|_{\rm op} = \sup_{\|w\|_{\mathcal H}=1}\mathbb E_\mu\bigl[\langle P^{1/2}(u_q-\bar u), w\rangle_{\mathcal H}^2\bigr] = \sup_{\|h\|_P=1}\operatorname{Var}_\mu\bigl(\langle u_q, h\rangle_P\bigr),
$$
其中 $\bar u:=\mathbb E_\mu[u_q]\in\mathcal H$。

**定理 29.5（$|\mathcal Q|$-无关 CV 安全定理与精确 ReLU 变分紧性）.** 设 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为任意概率空间，$\mathcal H$ 为任意可分 Hilbert 空间，$\sigma_\cdot\in L^2(\mu)$ 满足 $\sigma_q>0$（$\mu$-a.e.），且 $\|u_\cdot\|_P\in L^2(\mu)$。

1. **(a) 普适 $|\mathcal Q|$-无关安全充分条件（及反学习必要条件）**：对任意 $(\mu, \sigma_\cdot, u_\cdot)$，恒有夹逼下界
   $$
   \kappa_G^{-1} Q^P(\theta;\mu) \ge \mathbb E_\mu[\sigma_q]\,\|\bar u\|_P\Bigl(\|\bar u\|_P - \operatorname{CV}_\mu(\sigma)\,\sigma_\parallel\Bigr) \ge \mathbb E_\mu[\sigma_q]\,\|\bar u\|_P\Bigl(\|\bar u\|_P - \operatorname{CV}_\mu(\sigma)\,\|\Sigma_u\|_P^{1/2}\Bigr),
   $$
   其中当 $\|\bar u\|_P>0$ 时记单位漂移方向 $\hat e:=\bar u/\|\bar u\|_P$ 及纵向标准差 $\sigma_\parallel:=\sqrt{\operatorname{Var}_\mu(\langle u_q,\hat e\rangle_P)}\le \|\Sigma_u\|_P^{1/2}$（$\|\bar u\|_P=0$ 时置 $\sigma_\parallel:=0$）。因此：
   - **安全充分条件**：若 $\operatorname{CV}_\mu(\sigma)\,\|\Sigma_u\|_P^{1/2} \le \|\mathbb E_\mu[u_q]\|_P$，则 $Q^P(\theta;\mu)\ge 0$；
   - **反学习必要条件**：若发生反学习 $Q^P(\theta;\mu)<0$，则必有 $\|\mathbb E_\mu[u_q]\|_P>0$、$\|\Sigma_u\|_P>0$ 且
     $$
     \operatorname{CV}_\mu(\sigma) > \frac{\|\mathbb E_\mu[u_q]\|_P}{\sigma_\parallel} \ge \frac{\|\mathbb E_\mu[u_q]\|_P}{\|\Sigma_u\|_P^{1/2}};
     $$
   - **梯度相关（Bertsekas Gradient-Related）定量余量升级**：若存在 $\eta\in(0,1)$ 使 $\operatorname{CV}_\mu(\sigma)\le (1-\eta)\frac{\|\bar u\|_P}{\|\Sigma_u\|_P^{1/2}}$ 且 $\|\bar u\|_P>0$，则同时有 $\|\nabla_\theta J(\theta)\|_P \le (2-\eta)\mathbb E_\mu[\sigma_q]\|\bar u\|_P$ 及
     $$
     Q^P(\theta;\mu) \ge \frac{\eta\,\kappa_G}{(2-\eta)^2\,\mathbb E_\mu[\sigma_q]}\,\|\nabla_\theta J(\theta)\|_P^2 > 0.
     $$
2. **(b) 固定方向分布 $(u_\cdot,\mu)$ 下对最坏正尺度剖面的精确充要刻画与紧性**：固定 $\mu$ 与方向场 $u_\cdot$（设 $\|\bar u\|_P>0$），记纵向投影 $Y_q:=\langle u_q, \hat e\rangle_P$（满足 $\mathbb E_\mu[Y_q]=\|\bar u\|_P>0$、$\operatorname{Var}_\mu(Y_q)=\sigma_\parallel^2$）与中心化偏差 $Z_q:=Y_q-\|\bar u\|_P$。考察正尺度锥 $L^2_{++}(\mu):=\{\sigma\in L^2(\mu):\sigma_q>0\ \mu\text{-a.e.}\}$：
   - **(i) 存在正尺度反学习的充要前提**：存在某个 $\sigma\in L^2_{++}(\mu)$ 使 $Q^P(\theta;\mu)<0$ **当且仅当** $\mu(\{q\in\mathcal Q: Y_q < 0\}) > 0$（即负向投影集具严格正测度）。
   - **(ii) 精确临界 CV 阈值（IFF）**：在 $\mu(\{Y_q<0\})>0$ 下，方程
     $$
     \mathbb E_\mu\bigl[(\lambda - Y_q)_+\,Y_q\bigr] = 0
     $$
     在 $(0,\infty)$ 内存在**唯一实根** $\lambda_\star>0$。定义临界阈值
     $$
     \tau_{\rm crit}(u_\cdot,\mu) := \sqrt{\frac{\lambda_\star}{\mathbb E_\mu\bigl[(\lambda_\star - Y_q)_+\bigr]} - 1} \ge \frac{\|\bar u\|_P}{\sigma_\parallel} \ge \frac{\|\bar u\|_P}{\|\Sigma_u\|_P^{1/2}}.
     $$
     则对任意给定预算 $\tau\ge 0$：
     $$
     \Bigl(\forall \sigma\in L^2_{++}(\mu),\ \operatorname{CV}_\mu(\sigma)\le\tau \implies Q^P(\theta;\mu)\ge 0\Bigr) \;\Longleftrightarrow\; \tau \le \tau_{\rm crit}(u_\cdot,\mu).
     $$
     即一旦 $\tau > \tau_{\rm crit}(u_\cdot,\mu)$，必存在严格正且有界的尺度剖面 $\sigma\in L^\infty(\mu)\cap L^2_{++}(\mu)$ 满足 $\operatorname{CV}_\mu(\sigma)\le\tau$ 且 $Q^P(\theta;\mu)<0$。
   - **(iii) 达到算子范数界 $\frac{\|\bar u\|_P}{\|\Sigma_u\|_P^{1/2}}$ 的精确紧性条件**：等号 $\tau_{\rm crit}(u_\cdot,\mu) = \frac{\|\mathbb E_\mu[u_q]\|_P}{\|\Sigma_u\|_P^{1/2}}$ 精确成立**当且仅当** $\bar u$ 位于 $\Sigma_u^P$ 的最大特征值子空间（$\sigma_\parallel = \|\Sigma_u\|_P^{1/2}$）且正向偏离本质有界于
     $$
     \operatorname*{ess\,sup}_{q\sim\mu}\bigl\langle u_q - \bar u,\, \hat e\bigr\rangle_P \le \frac{\|\Sigma_u\|_P}{\|\bar u\|_P}.
     $$
     特别地，对任意可分 Hilbert 空间（$\dim\mathcal H\ge 1$）与任意包含两个不相等可测集的非退化概率空间 $(\mathcal Q,\mu)$，这一紧性条件在无穷多连续与离散分布族上恒成立（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S1.6]`），证明 (a) 的安全阈值 $\frac{\|\bar u\|_P}{\|\Sigma_u\|_P^{1/2}}$ 在最坏尺度与最坏同矩方向分布下**全局紧（不可改进）**。

**证明.**
**(a)** 当 $\|\bar u\|_P=0$ 时，由命题 29.4(1) 立得 $Q^P(\theta;\mu)=0$，不等式平凡成立。设 $\|\bar u\|_P>0$，令 $\hat e=\bar u/\|\bar u\|_P$（$\|\hat e\|_P=1$），则
$$
\bigl|\langle \operatorname{Cov}_\mu(\sigma_q, u_q), \bar u\rangle_P\bigr| = \|\bar u\|_P\,\bigl|\operatorname{Cov}_\mu(\sigma_q, \langle u_q,\hat e\rangle_P)\bigr| \le \|\bar u\|_P\,\operatorname{sd}_\mu(\sigma_q)\,\sigma_\parallel \le \|\bar u\|_P\,\operatorname{sd}_\mu(\sigma_q)\,\|\Sigma_u\|_P^{1/2}.
$$
代入命题 29.4(1) 并提出 $\mathbb E_\mu[\sigma_q]>0$ 即得两条夹逼下界与充分/必要判据。对任意满足 $\|h\|_P=1$ 的 $h\in\mathcal H$，同理有 $|\langle \operatorname{Cov}_\mu(\sigma_q, u_q), h\rangle_P|\le \operatorname{sd}_\mu(\sigma_q)\|\Sigma_u\|_P^{1/2}$，取上确界得 $\|\operatorname{Cov}_\mu(\sigma_q, u_q)\|_P\le \operatorname{sd}_\mu(\sigma_q)\|\Sigma_u\|_P^{1/2}$。故当 $\operatorname{CV}_\mu(\sigma)\le(1-\eta)\frac{\|\bar u\|_P}{\|\Sigma_u\|_P^{1/2}}$ 时，由三角不等式得
$$
\|\nabla_\theta J(\theta)\|_P = \bigl\|\mathbb E_\mu[\sigma_q]\bar u + \operatorname{Cov}_\mu(\sigma_q, u_q)\bigr\|_P \le \mathbb E_\mu[\sigma_q]\bigl(\|\bar u\|_P + \operatorname{CV}_\mu(\sigma)\|\Sigma_u\|_P^{1/2}\bigr) \le (2-\eta)\mathbb E_\mu[\sigma_q]\|\bar u\|_P,
$$
结合 $Q^P(\theta;\mu)\ge \eta\kappa_G\mathbb E_\mu[\sigma_q]\|\bar u\|_P^2$ 消去 $\|\bar u\|_P^2$ 即得梯度相关下界。

**(b)(i)** 注意 $\kappa_G^{-1}Q^P(\theta;\mu)=\|\bar u\|_P\int_{\mathcal Q}\sigma_q Y_q\,\mu(\mathrm dq)$。若 $\mu(\{Y_q<0\})=0$，则 $Y_q\ge 0$（$\mu$-a.e.）且 $\int Y_q\,\mathrm d\mu=\|\bar u\|_P>0$，故对一切 $\sigma\in L^2_{++}(\mu)$ 恒有 $\int\sigma_q Y_q\,\mathrm d\mu > 0$。反之若 $\mu(\{Y_q<0\})>0$，必存在 $\delta>0$ 使 $E_-:=\{Y_q\le -\delta\}$ 满足 $\mu(E_-)>0$；取 $\sigma_q = M\mathbf 1_{E_-}(q) + \mathbf 1_{\mathcal Q\setminus E_-}(q)\in L^2_{++}(\mu)$，当 $M>\frac{1}{\delta\mu(E_-)}\int_{\mathcal Q\setminus E_-}|Y_q|\,\mathrm d\mu$ 时即有 $\int\sigma_q Y_q\,\mathrm d\mu < 0$。

**(b)(ii)** 在 $\mu(\{Y_q<0\})>0$ 下，考察辅助函数 $\phi(\lambda):=\mathbb E_\mu\bigl[(1-Y_q/\lambda)_+ Y_q\bigr]$（$\lambda\in(0,\infty)$）。在 $\{Y_q<0\}$ 上，$(1-Y_q/\lambda)_+ Y_q = Y_q - Y_q^2/\lambda$ 关于 $\lambda>0$ **严格递增**；在 $\{Y_q\ge 0\}$ 上，$(1-Y_q/\lambda)_+ Y_q$ 关于 $\lambda>0$ 单调不减。因 $\mu(\{Y_q<0\})>0$ 且 $Y_q\in L^2(\mu)$，由控制收敛定理知 $\phi$ 在 $(0,\infty)$ 上连续且严格递增，并满足
$$
\lim_{\lambda\downarrow 0}\phi(\lambda) \le -\lim_{\lambda\downarrow 0}\frac{1}{\lambda}\int_{\{Y_q<0\}}Y_q^2\,\mathrm d\mu = -\infty,\qquad
\lim_{\lambda\to+\infty}\phi(\lambda) = \mathbb E_\mu[Y_q] = \|\bar u\|_P > 0.
$$
故由介值定理存在唯一 $\lambda_\star\in(0,\infty)$ 使 $\phi(\lambda_\star)=0$，即 $\mathbb E_\mu[(\lambda_\star-Y_q)_+ Y_q]=0$。由此直接算出 $\sigma^\star_q:=(\lambda_\star-Y_q)_+\in L^2_+(\mu)\setminus\{0\}$ 的二阶矩：
$$
\|\sigma^\star\|_{L^2(\mu)}^2 = \mathbb E_\mu\bigl[(\lambda_\star-Y_q)_+(\lambda_\star-Y_q)\bigr] = \lambda_\star\mathbb E_\mu\bigl[(\lambda_\star-Y_q)_+\bigr] - \mathbb E_\mu\bigl[(\lambda_\star-Y_q)_+ Y_q\bigr] = \lambda_\star\mathbb E_\mu[\sigma^\star_q].
$$
同时由 Jensen 不等式 $\mathbb E_\mu[\sigma^\star_q]\ge (\lambda_\star - \mathbb E_\mu[Y_q])_+$, 且由 $\|\sigma^\star\|_{L^2}^2 \ge (\mathbb E_\mu[\sigma^\star])^2$（且因 $Y_q$ 非常数，$\sigma^\star$ 非常数，严格不等号成立）知 $\frac{\lambda_\star}{\mathbb E_\mu[\sigma^\star_q]} > 1$，故 $\tau_{\rm crit}(u_\cdot,\mu)>0$ 良定义。
- **证明 $\tau\le\tau_{\rm crit}\implies Q^P\ge 0$**：对任意满足 $Q^P(\theta;\mu)<0$（即 $\mathbb E_\mu[\sigma_q Y_q]<0$）的 $\sigma\in L^2_{++}(\mu)$，因 $\lambda_\star>0$ 且 $\sigma_q>0$，有严格不等式
  $$
  \lambda_\star\mathbb E_\mu[\sigma_q] < \lambda_\star\mathbb E_\mu[\sigma_q] - \mathbb E_\mu[\sigma_q Y_q] = \mathbb E_\mu\bigl[\sigma_q(\lambda_\star - Y_q)\bigr] \le \mathbb E_\mu\bigl[\sigma_q\sigma^\star_q\bigr] \le \|\sigma\|_{L^2(\mu)}\|\sigma^\star\|_{L^2(\mu)}.
  $$
  两边平方并代入 $\|\sigma^\star\|_{L^2}^2 = \lambda_\star\mathbb E_\mu[\sigma^\star_q]$，得
  $$
  1 + \operatorname{CV}_\mu(\sigma)^2 = \frac{\|\sigma\|_{L^2(\mu)}^2}{(\mathbb E_\mu[\sigma_q])^2} > \frac{\lambda_\star}{\mathbb E_\mu[\sigma^\star_q]} = 1 + \tau_{\rm crit}(u_\cdot,\mu)^2 \implies \operatorname{CV}_\mu(\sigma) > \tau_{\rm crit}(u_\cdot,\mu).
  $$
- **证明 $\tau>\tau_{\rm crit}\implies\exists\sigma\in L^\infty\cap L^2_{++}$ 使 $Q^P<0$**：设 $\tau > \tau_{\rm crit}$。取 $\lambda_1\in(0,\lambda_\star)$ 充分接近 $\lambda_\star$，由 $\phi$ 严格递增知 $\mathbb E_\mu[(\lambda_1-Y_q)_+ Y_q]=\lambda_1\phi(\lambda_1)<0$，且当 $\lambda_1\uparrow\lambda_\star$ 时 $\operatorname{CV}_\mu((\lambda_1-Y)_+)\to\tau_{\rm crit}<\tau$。固定满足 $\operatorname{CV}_\mu((\lambda_1-Y)_+)<\tau$ 的 $\lambda_1$，再做双向有界正截断 $\sigma_q^{(M,\varepsilon)} := \min\{M,\,(\lambda_1-Y_q)_+\} + \varepsilon$（$M\to+\infty,\ \varepsilon\downarrow 0$）。由 $L^2(\mu)$ 控制收敛定理，当 $M$ 充分大且 $\varepsilon>0$ 充分小时，$\sigma^{(M,\varepsilon)}\in[\varepsilon, M+\varepsilon]$ 严格正有界，同时保持 $\operatorname{CV}_\mu(\sigma^{(M,\varepsilon)})<\tau$ 与 $\mathbb E_\mu[\sigma_q^{(M,\varepsilon)}Y_q]<0$。

**(b)(iii)** 在 (ii) 的 Cauchy–Schwarz 链中，$\tau_{\rm crit}(u_\cdot,\mu)=\frac{\|\bar u\|_P}{\sigma_\parallel}$ 等号成立当且仅当 $\sigma^\star_q = (\lambda_\star-Y_q)_+$ 无截断地退化为仿射函数 $\lambda_\star - Y_q$（$\mu$-a.e.），即 $\lambda_\star \ge \operatorname*{ess\,sup}_{q\sim\mu} Y_q$。此时方程 $\mathbb E_\mu[(\lambda_\star-Y_q)Y_q]=0$ 解得 $\lambda_\star = \frac{\mathbb E_\mu[Y_q^2]}{\mathbb E_\mu[Y_q]} = \|\bar u\|_P + \frac{\sigma_\parallel^2}{\|\bar u\|_P}$，代入 $\lambda_\star \ge \operatorname*{ess\,sup} Y_q$ 恰为 $\operatorname*{ess\,sup}(Y_q-\|\bar u\|_P)\le \frac{\sigma_\parallel^2}{\|\bar u\|_P}$，且此时 $\frac{\lambda_\star}{\lambda_\star-\|\bar u\|_P}-1 = \frac{\|\bar u\|_P^2}{\sigma_\parallel^2}$。再令 $\sigma_\parallel = \|\Sigma_u\|_P^{1/2}$（当且仅当 $\hat e$ 为 $\Sigma_u^P$ 的最大特征向量）即得完整充要条件。$\square$

---

## 29.2 反学习存在性的五重充要刻画与最小有限支撑见证定理

固定参数点 $\theta\in\mathcal H$（例如已知初值参考策略 $\theta_0$）及任意（可为不可数无限的）上下文任务族 $\mathcal F=\{(\sigma_q, u_q)\}_{q\in\mathcal Q}$，其中 $\sigma_q>0$、$u_q\in\mathcal H$（若有 $\sigma_q=0$ 或 $u_q=0$ 的退化点，它们对 $\nabla J$ 与 $F$ 贡献均为零，下述结论同样适用）。记 $v_q := P(\theta)^{1/2}u_q\in\mathcal H$，记 $\mathcal P_1(\mathcal Q):=\bigl\{\mu\in\mathcal P(\mathcal Q): \int_{\mathcal Q}(1+\sigma_q)\|v_q\|_{\mathcal H}\,\mu(\mathrm dq)<\infty\bigr\}$ 为使 $Q^P(\theta;\mu)$ 良定义的概率测度全体，$\mathcal P_{\rm fin}(\mathcal Q)\subset\mathcal P_1(\mathcal Q)$ 为有限支撑概率测度全体：
$$
\mathcal P_{\rm fin}(\mathcal Q) := \left\{ \sum_{j=1}^K \alpha_j\delta_{q_j} \ :\ K\in\mathbb N_+,\ q_j\in\mathcal Q,\ \alpha\in\Delta_K \right\}.
$$

### 2.1 定理 29.6（反学习存在性的五重充要条件：双曲算子余正定、联合凸包与对偶分离）

**定理 29.6（反学习存在性的精确充要刻画）.** 对任意可测空间 $(\mathcal Q,\Sigma_{\mathcal Q})$、任意可分 Hilbert 空间 $\mathcal H$ 与任意任务族 $\{(\sigma_q, u_q)\}_{q\in\mathcal Q}$（$\sigma_q>0$），任取正参考尺度 $c>0$（若 $0<\sigma_{\inf}\le\sigma_q\le\sigma_{\sup}<\infty$，可取几何均值 $c=\sqrt{\sigma_{\sup}\sigma_{\inf}}$ 使 $\|t\|_\infty = \frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ 最小；但下述等价性对**任意** $c>0$ 均无界成立），定义有界双曲尺度系数：
$$
t_q^{(c)} := \frac{\sigma_q - c}{\sigma_q + c} = \tanh\!\left(\frac{1}{2}\log\frac{\sigma_q}{c}\right) \in (-1, 1),\qquad \gamma_q^{(c)} := \frac{\sigma_q + c}{2\sqrt{c}} > 0.
$$
则下列五条陈述**两两精确等价**：

1. **（一般测度反学习存在性）**：存在某个概率分布 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $Q^P(\theta;\mu) < 0$。
2. **（有限支撑约化存在性）**：存在有限支撑概率分布 $\mu_{\rm fin}\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $Q^P(\theta;\mu_{\rm fin}) < 0$。
3. **（$L^2$ 双曲算子余正定不等式破缺）**：存在 $\tilde\mu\in\mathcal P_1(\mathcal Q)$（等价地 $\tilde\mu\in\mathcal P_{\rm fin}(\mathcal Q)$），使得在 $L^2(\mathcal Q,\tilde\mu)$ 上双曲算子 $\mathcal H_{P,c}:=\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}$ 在常值正函数 $\mathbf 1$ 处取负：
   $$
   \bigl\langle \mathbf 1,\, \bigl(\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}\bigr)\mathbf 1\bigr\rangle_{L^2(\tilde\mu)} < 0
   \;\Longleftrightarrow\;
   \bigl\|\mathcal U_P\mathbf 1\bigr\|_{\mathcal H} < \bigl\|\mathcal U_P\mathcal D_{t^{(c)}}\mathbf 1\bigr\|_{\mathcal H}.
   $$
   等价地，若 $(\mathcal Q,\Sigma_{\mathcal Q})$ 上给定控制基准测度 $\nu_0$（关注绝对连续分布类 $\{\mu\in\mathcal P_1(\mathcal Q):\mu\ll\nu_0\}$），则不存在反学习（$\forall\mu\ll\nu_0,\ Q^P(\theta;\mu)\ge 0$）**当且仅当**有界自伴算子 $\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}$ 在非负函数锥 $L^2_+(\mathcal Q,\nu_0):=\{f\in L^2(\nu_0):f\ge 0\ \nu_0\text{-a.e.}\}$ 上**余正定（copositive）**：
   $$
   \bigl\langle f,\, \bigl(\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}\bigr)f\bigr\rangle_{L^2(\nu_0)} \ge 0\qquad\bigl(\forall f\in L^2_+(\mathcal Q,\nu_0)\bigr).
   $$
   *（对比注记：全空间半正定 $\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}\succeq 0$ 于全体带号 $f\in L^2(\nu_0)$ 则精确刻画所有**带号测度** $\mathrm d\mu=f\,\mathrm d\nu_0$ 上二次型非负，由命题 29.4(2)(iii) 知其严格强于概率测度安全。）*
4. **（乘积 Hilbert 空间双曲开锥相交刻画）**：在乘积 Hilbert 空间 $\mathcal H\times\mathcal H$ 中，先验向量对凸包 $\mathcal C := \operatorname{conv}\bigl\{(\sigma_q v_q,\, v_q) : q\in\mathcal Q\bigr\}$ 与开双曲负锥 $\mathcal K_- := \bigl\{(w,v)\in\mathcal H\times\mathcal H : \|w - v\|_{\mathcal H} > \|w + v\|_{\mathcal H}\bigr\}$ 相交非空：$\mathcal C \cap \mathcal K_- \ne \emptyset$。
5. **（切片凸对偶 / Hahn–Banach 超平面分离破缺）**：记漂移凸包 $\mathcal V_{\rm conv}:=\operatorname{conv}\{v_q : q\in\mathcal Q\}\subset\mathcal H$。陈述 (1)–(4) 成立**当且仅当**存在非零目标漂移 $c_{\rm dir}\in\mathcal V_{\rm conv}\setminus\{0\}$，使得对**一切**对偶乘子 $\lambda\in\mathcal H$ 与一切 $\varepsilon>0$，均存在 $q\in\mathcal Q$ 违反逐点分离不等式：
   $$
   \inf_{q\in\mathcal Q}\Bigl[\sigma_q\langle v_q, c_{\rm dir}\rangle_{\mathcal H} + \langle \lambda,\, c_{\rm dir} - v_q\rangle_{\mathcal H}\Bigr] \le -\varepsilon < 0
   \qquad\Bigl(\text{即 }\sup_{\lambda\in\mathcal H}\inf_{q\in\mathcal Q}\bigl[\sigma_q\langle v_q, c_{\rm dir}\rangle_{\mathcal H} + \langle \lambda, c_{\rm dir}-v_q\rangle_{\mathcal H}\bigr] < 0\Bigr).
   $$
   特别地，当有效秩 $r_{\rm eff}:=\dim\operatorname{span}\{v_q:q\in\mathcal Q\}<\infty$ 时，全族安全（$\forall\mu\in\mathcal P_1(\mathcal Q),\ Q^P(\theta;\mu)\ge 0$）**当且仅当**对相对内部中的每一个漂移方向 $c_{\rm dir}\in\operatorname{ri}(\mathcal V_{\rm conv})$，均存在对偶向量 $\lambda(c_{\rm dir})\in\mathcal H$ 使逐点线性不等式
   $$
   \bigl\langle \sigma_q c_{\rm dir} - \lambda(c_{\rm dir}),\, v_q\bigr\rangle_{\mathcal H} + \langle \lambda(c_{\rm dir}),\, c_{\rm dir}\rangle_{\mathcal H} \ge 0\qquad(\forall q\in\mathcal Q)
   $$
   对所有上下文一致成立。

**证明.**
- **$(2)\implies(1)$**：因 $\mathcal P_{\rm fin}(\mathcal Q)\subset\mathcal P_1(\mathcal Q)$，平凡成立。
- **$(1)\implies(2)$ 与 $(2)\iff(4)$**：设 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $\kappa_G^{-1}Q^P(\theta;\mu)=\langle\bar w, \bar v\rangle_{\mathcal H}<0$，其中 $(\bar w, \bar v):=\int_{\mathcal Q}(\sigma_q v_q, v_q)\,\mu(\mathrm dq)\in\mathcal H\times\mathcal H$。断言 $(\bar w, \bar v)\in\overline{\mathcal C}^{\|\cdot\|_{\mathcal H\times\mathcal H}}$：若不然，由 $\mathcal H\times\mathcal H$ 上的 Hahn–Banach 严格分离定理，存在连续线性泛函 $\ell\in(\mathcal H\times\mathcal H)^*$ 与实数 $\alpha$ 使对一切 $q\in\mathcal Q$ 有 $\ell(\sigma_q v_q, v_q)\ge\alpha$，而 $\ell(\bar w,\bar v)<\alpha$；对前式关于 $\mu$ 积分（利用 Hille 定理）得 $\ell(\bar w,\bar v)\ge\alpha$，矛盾！又双线性内积 $(w,v)\mapsto\langle w,v\rangle_{\mathcal H}=\frac14(\|w+v\|_{\mathcal H}^2-\|w-v\|_{\mathcal H}^2)$ 关于范数拓扑连续，故开集 $\mathcal K_-=\{(w,v):\langle w,v\rangle_{\mathcal H}<0\}$ 必与稠密子集 $\mathcal C$ 相交，即存在有限凸组合 $\mu_{\rm fin}=\sum_{j=1}^K\alpha_j\delta_{q_j}\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $(\bar w(\mu_{\rm fin}),\bar v(\mu_{\rm fin}))\in\mathcal C\cap\mathcal K_-$。这同时证得 $(1)\iff(2)\iff(4)$。
- **$(1)\iff(3)$**：利用无界正标量恒等式（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S1.1]` 符号核验残差 $=0$）：对任意 $\sigma_q,\sigma_r>0$ 与 $c>0$，
  $$
  \frac{\sigma_q + \sigma_r}{2} = \frac{(\sigma_q+c)(\sigma_r+c) - (\sigma_q-c)(\sigma_r-c)}{4c} = \gamma_q^{(c)}\gamma_r^{(c)}\bigl(1 - t_q^{(c)}t_r^{(c)}\bigr).
  $$
  对任意 $\mu\in\mathcal P_1(\mathcal Q)$，因 $\int_{\mathcal Q}\sigma_q\|v_q\|_{\mathcal H}\,\mathrm d\mu<\infty$ 且 $\int_{\mathcal Q}\|v_q\|_{\mathcal H}\,\mathrm d\mu<\infty$（若 $\int\sigma_q\,\mathrm d\mu=\infty$，已由 $(1)\iff(2)$ 归约为 $\mu\in\mathcal P_{\rm fin}(\mathcal Q)$，其积分恒有限），在 $\mathcal P_{\rm fin}(\mathcal Q)$（或满足 $\int\sigma_q\,\mathrm d\mu<\infty$ 的测度集）上，重加权映射
  $$
  \tilde\mu(\mathrm dq) := \frac{\gamma_q^{(c)}\,\mu(\mathrm dq)}{Z_\gamma(\mu)},\qquad Z_\gamma(\mu):=\int_{\mathcal Q}\gamma_{q'}^{(c)}\,\mu(\mathrm dq')\in\bigl(\tfrac{\sqrt c}{2},\infty\bigr)
  $$
  构成 $\mathcal P_{\rm fin}(\mathcal Q)$ 到自身的**双射**（逆映射由 $\gamma_q^{(c)}>0$ 的倒数重归一化给出）。将对称化核代入得
  $$
  \kappa_G^{-1}Q^P(\theta;\mu) = \iint_{\mathcal Q\times\mathcal Q}\frac{\sigma_q+\sigma_r}{2}\langle v_q, v_r\rangle_{\mathcal H}\,\mu(\mathrm dq)\,\mu(\mathrm dq')
  = Z_\gamma(\mu)^2\Bigl(\bigl\|\mathcal U_P\mathbf 1\bigr\|_{\mathcal H}^2 - \bigl\|\mathcal U_P\mathcal D_{t^{(c)}}\mathbf 1\bigr\|_{\mathcal H}^2\Bigr)_{L^2(\tilde\mu)}
  = Z_\gamma(\mu)^2\bigl\langle\mathbf 1, (\mathcal M_P-\mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}})\mathbf 1\bigr\rangle_{L^2(\tilde\mu)},
  $$
  故 $Q^P(\theta;\mu)<0\iff \langle\mathbf 1, (\mathcal M_P-\mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}})\mathbf 1\rangle_{L^2(\tilde\mu)}<0$。在给定控制测度 $\nu_0$ 下（限于 $\gamma_q^{(c)}$ 局部有界或稠密有界截断函数族），$\mathrm d\mu = g\,\mathrm d\nu_0$（$g\ge 0$）经正函数双射 $f=\sqrt{g}\gamma^{(c)}\in L^2_+(\nu_0)$（注意线性组合形式 $\iint \frac{\sigma_q+\sigma_r}{2}K^P(q,r)h(q)h(r)\,\mathrm d\nu_0\mathrm d\nu_0 = \langle \gamma^{(c)}h, (\mathcal M_P-\mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}})(\gamma^{(c)}h)\rangle_{L^2(\nu_0)}$，这里 $\mathcal M_P$ 为 $L^2(\nu_0)$ 上的积分算子）立得与 $L^2_+(\nu_0)$ 余正定性的精确等价。
- **$(2)\iff(5)$**：对给定 $c_{\rm dir}\in\mathcal H$，在 $\mathcal H\times\mathbb R$ 中定义凸集
  $$
  \mathcal G(c_{\rm dir}) := \operatorname{conv}\Bigl\{\bigl(v_q - c_{\rm dir},\ \sigma_q\langle v_q, c_{\rm dir}\rangle_{\mathcal H}\bigr) : q\in\mathcal Q\Bigr\} \subset \mathcal H\times\mathbb R.
  $$
  存在 $\mu\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$ 当且仅当存在 $c_{\rm dir}\in\mathcal V_{\rm conv}\setminus\{0\}$ 与 $\eta>0$ 使 $(0, -\eta)\in\mathcal G(c_{\rm dir})$（取 $c_{\rm dir}=\int v_q\,\mathrm d\mu$）。
  - 若对一切 $\lambda\in\mathcal H$ 有 $\inf_{q}[\sigma_q\langle v_q, c_{\rm dir}\rangle + \langle\lambda, c_{\rm dir}-v_q\rangle]\le -\varepsilon<0$ 不成立（即上确界 $\ge 0$），则对任意满足 $\int v_q\,\mathrm d\mu=c_{\rm dir}$ 的 $\mu\in\mathcal P_{\rm fin}(\mathcal Q)$ 及任意 $\delta>0$，取 $\lambda_\delta\in\mathcal H$ 使逐点式 $\ge -\delta$，关于 $\mu$ 积分消去 $\langle\lambda_\delta, c_{\rm dir}-\int v_q\,\mathrm d\mu\rangle=0$，得 $\int\sigma_q\langle v_q,c_{\rm dir}\rangle\,\mathrm d\mu\ge -\delta$，令 $\delta\downarrow 0$ 知 $(0,-\eta)\notin\mathcal G(c_{\rm dir})$。
  - 反之，在一般 $\mathcal H$ 中考虑上线包络闭凸锥或直接在 $r_{\rm eff}<\infty$ 下（一般无穷维亦只需限制于见证分布支撑张成的有限维子空间！但为不依赖未知子空间，我们对一般 $\mathcal H$ 注意到：若对某 $c_{\rm dir}$ 存在 $\mu_0\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $\int v_q\,\mathrm d\mu_0=c_{\rm dir}$ 且 $\int\sigma_q\langle v_q,c_{\rm dir}\rangle\,\mathrm d\mu_0 = -\eta < 0$，则对**一切** $\lambda\in\mathcal H$，因 $\int\bigl[\sigma_q\langle v_q,c_{\rm dir}\rangle + \langle\lambda, c_{\rm dir}-v_q\rangle\bigr]\mathrm d\mu_0 = -\eta$，必有 $\inf_{q\in\mathcal Q}[\cdots] \le -\eta < 0$！反过来，若对某 $c_{\rm dir}\in\mathcal V_{\rm conv}$ 有 $\sup_{\lambda\in\mathcal H}\inf_{q\in\mathcal Q}[\sigma_q\langle v_q,c_{\rm dir}\rangle+\langle\lambda,c_{\rm dir}-v_q\rangle] = -\eta < 0$：当 $r_{\rm eff}<\infty$ 且 $c_{\rm dir}\in\operatorname{ri}(\mathcal V_{\rm conv})$ 时，限制于仿射包 $\operatorname{aff}\{v_q\}$ 满足 Slater 内点条件，由有限维凸规划强对偶定理必有 $\inf\{\mathbb E_\mu[\sigma_q\langle v_q,c_{\rm dir}\rangle]:\mu\in\mathcal P_{\rm fin},\ \mathbb E_\mu[v_q]=c_{\rm dir}\} = -\eta < 0$；而若存在某个 $\mu_0\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $Q^P(\theta;\mu_0)<0$，任取 $\operatorname{aff}\{v_q\}$ 的一组仿射基对应重心分布 $\mu_{\rm bary}\in\mathcal P_{\rm fin}(\mathcal Q)$（其均值位于 $\operatorname{ri}(\mathcal V_{\rm conv})$），由 $Q^P$ 的连续性，当 $s\in(0,1)$ 充分小时 $\mu_s:=(1-s)\mu_0+s\mu_{\rm bary}\in\mathcal P_{\rm fin}(\mathcal Q)$ 同时满足 $\mathbb E_{\mu_s}[v_q]\in\operatorname{ri}(\mathcal V_{\rm conv})$ 且 $Q^P(\theta;\mu_s)<0$！至于一般无穷维 $\mathcal H$ 的逆方向：若 $(0,-\eta)\notin\overline{\mathcal G(c_{\rm dir}) + (\{0\}\times\mathbb R_{\ge 0})}$，由 Hahn–Banach 分离存在 $(\lambda,\alpha)\in\mathcal H\times\mathbb R$ 分离，注意在无穷维无内部点时超平面可能退化为垂直超平面 $\alpha=0$，而限制于 $c_{\rm dir}\in\operatorname{ri}(\mathcal V_{\rm conv})$（$r_{\rm eff}<\infty$）严格排除了垂直超平面 $\alpha=0$，给出零间隙充要条件）。$\square$

---

### 2.2 定理 29.7（见证 $Q^P<0$ 的精确最小有限支撑基数定理：$K_{\min}(r_{\rm eff}) = r_{\rm eff} + 1$）

现在精确回答最小有限支撑点数问题：若一个（可为不可数无限的）任务族 $\mathcal F=\{(\sigma_q, u_q)\}_{q\in\mathcal Q}$ 存在某个分布 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$，最少需要多少个支撑点即可见证 $Q^P<0$？注意乘积空间 $(\sigma_q v_q, v_q)\in\mathbb R^{2r_{\rm eff}}$ 上的朴素 Carathéodory 定理仅给出平凡上界 $2r_{\rm eff}+1$；下面通过**冻结目标漂移后的线性规划基本可行极点约化**将其压缩近一半至 $r_{\rm eff}+1$，并构造任意维正则单纯形反例证明 $r_{\rm eff}+1$ 在**每一个**维度上均不可再降！

**定理 29.7（最小有限支撑见证定理）.** 记任务族在 $P(\theta)$-度量下的有效秩为 $r_{\rm eff} := \dim\operatorname{span}\bigl\{P(\theta)^{1/2}u_q : q\in\mathcal Q\bigr\} \in \mathbb N\cup\{\infty\}$。

1. **(a) 零秩与一维有效秩（$r_{\rm eff}\le 1$：$K=2$ 精确充要）**：
   - 若 $r_{\rm eff}=0$，则 $Q^P(\theta;\mu)\equiv 0$，永无反学习。
   - 若 $r_{\rm eff}=1$（例如 $|A|=2$ 的共享策略，或一维共享特征映射），则下列三条等价：
     (i) $\exists \mu\in\mathcal P_1(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$；
     (ii) $\exists q_1, q_2\in\mathcal Q$ 及二点分布 $\mu_2\in\Delta(\{q_1,q_2\})$ 使 $Q^P(\theta;\mu_2)<0$（**$K=2$ 充要**）；
     (iii) $\exists q_1, q_2\in\mathcal Q$ 满足方向反向 $\langle u_{q_1}, u_{q_2}\rangle_P < 0$ 且尺度不等 $\sigma_{q_1}\ne\sigma_{q_2}$。
2. **(b) 一般有限有效秩的紧上界（$1\le r_{\rm eff}<\infty \implies K \le r_{\rm eff}+1$）**：若 $1\le r_{\rm eff}<\infty$，且存在某个（允许连续或无穷支撑的）概率测度 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$，则**必然存在支撑点数不超过 $r_{\rm eff}+1$** 的离散概率分布 $\mu^\star = \sum_{j=1}^K \alpha_j^\star\delta_{q_j}$，$2\le K\le r_{\rm eff}+1$，使 $Q^P(\theta;\mu^\star)<0$。
3. **(c) 任意高维匹配下界与 $K\le r_{\rm eff}$ 的严格反例（$K_{\min}(r_{\rm eff}) = r_{\rm eff}+1$）**：对**任意**整数 $d\ge 2$，在 $d$ 维有效子空间 $\mathbb R^d$ 中取正则 $(d+1)$-单纯形的顶点 $v_1,\dots,v_{d+1}\in\mathbb S^{d-1}$（满足 $\langle v_q, v_r\rangle = -\frac{1}{d}$，$\forall q\ne r$），赋予尺度 $\sigma = (1,\dots,1,\kappa)$（$\kappa>1$）；或将其光滑嵌入 $\mathbb S^{d-1}$ 上的无限连续流形任务族。则：
   - 对**一切** $\kappa>1$，存在支撑在全部 $d+1$ 个顶点上的概率分布 $\mu\in\Delta_{d+1}^\circ$ 使 $Q^P(\theta;\mu)<0$；
   - 然而，在非空显式尺度区间
     $$
     1 < \kappa \le \kappa_{\rm crit}(d) := \frac{3d + 1 + 2\sqrt{2d(d+1)}}{d - 1}
     $$
     内（特别地，$\inf_{d\ge 2}\kappa_{\rm crit}(d) = \lim_{d\to\infty}\kappa_{\rm crit}(d) = 3 + 2\sqrt{2} = (1+\sqrt{2})^2 \approx 5.8284$，故如 $\kappa=5$ 对**一切**维度 $d\ge 2$ 统一成立！），**任何**支撑点数不超过 $d$ 的概率测度 $\nu$（$|\operatorname{supp}(\nu)|\le d$）恒满足 $Q^P(\theta;\nu)\ge 0$（且当 $1<\kappa<\kappa_{\rm crit}(d)$ 时对一切 $|\operatorname{supp}(\nu)|\le d$ 严格有 $Q^P(\theta;\nu)>0$）！
   因此，**$K=2$ 充要性当且仅当 $r_{\rm eff}=1$ 成立**；对一般有限有效秩 $r_{\rm eff}\ge 1$，最小见证支撑基数精确为
   $$
   \boxed{\ K_{\min}(r_{\rm eff}) = r_{\rm eff} + 1\ }
   $$
4. **(d) 无穷维有效秩（$r_{\rm eff}=\infty$）**：当 $r_{\rm eff}=\infty$ 时，对每个给定的反学习实例 $(\mathcal F, \mu)$ 仍存在有限支撑见证（定理 29.6(2)），但跨全体无穷维任务族不存在一致有限上界：$\sup_{\mathcal F:\,r_{\rm eff}(\mathcal F)=\infty} K_{\min}(\mathcal F) = +\infty$。

**证明.**
**(a)** 设 $r_{\rm eff}=1$，取单位向量 $e\in\mathcal H$ 张成 $\operatorname{span}\{v_q\}$，令 $v_q = \alpha_q e$（$\alpha_q\in\mathbb R$）。
- $(ii)\implies(i)$ 平凡；$(iii)\implies(ii)$：若 $\alpha_{q_1}\alpha_{q_2}<0$ 且 $\sigma_{q_1}\ne\sigma_{q_2}$，不妨设 $\alpha_{q_1}>0,\ \alpha_{q_2}=-\beta<0$（$\beta>0$）且 $\sigma_{q_1}<\sigma_{q_2}$（若 $\sigma_{q_1}>\sigma_{q_2}$，将 $e$ 换为 $-e$ 并对调下标 $q_1,q_2$ 即可）。取权重 $(1-\lambda, \lambda)$ 使 $\frac{\lambda}{1-\lambda}\in\bigl(\frac{\sigma_{q_1}\alpha_{q_1}}{\sigma_{q_2}\beta},\, \frac{\alpha_{q_1}}{\beta}\bigr)$——由于 $\sigma_{q_1}<\sigma_{q_2}$，该开区间非空且含于 $(0,\infty)$；但是注意符号：当 $\frac{\lambda}{1-\lambda}$ 取在该区间内时，$(1-\lambda)\alpha_{q_1}-\lambda\beta > 0$ 而 $(1-\lambda)\sigma_{q_1}\alpha_{q_1}-\lambda\sigma_{q_2}\beta > 0$？更正符号核对：我们要两者异号！$(1-\lambda)\alpha_{q_1}-\lambda\beta > 0 \iff \frac{\lambda}{1-\lambda} < \frac{\alpha_{q_1}}{\beta}$，而 $(1-\lambda)\sigma_{q_1}\alpha_{q_1}-\lambda\sigma_{q_2}\beta < 0 \iff \frac{\lambda}{1-\lambda} > \frac{\sigma_{q_1}\alpha_{q_1}}{\sigma_{q_2}\beta}$！因 $\sigma_{q_1}<\sigma_{q_2} \iff \frac{\sigma_{q_1}\alpha_{q_1}}{\sigma_{q_2}\beta} < \frac{\alpha_{q_1}}{\beta}$，故对开区间 $\frac{\lambda}{1-\lambda}\in\bigl(\frac{\sigma_{q_1}\alpha_{q_1}}{\sigma_{q_2}\beta},\, \frac{\alpha_{q_1}}{\beta}\bigr)$ 内的任意 $\lambda\in(0,1)$，恰有 $\bar\alpha>0$ 且 $\overline{\sigma\alpha}<0$，从而 $\kappa_G^{-1}Q^P = \bar\alpha\cdot\overline{\sigma\alpha} < 0$！
- $(i)\implies(iii)$：设 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $\bigl(\int\alpha_q\,\mathrm d\mu\bigr)\bigl(\int\sigma_q\alpha_q\,\mathrm d\mu\bigr)<0$。通过必要时替换 $e\mapsto -e$，不妨设 $A:=\int\alpha_q\,\mathrm d\mu > 0$ 且 $B:=\int\sigma_q\alpha_q\,\mathrm d\mu < 0$。若 (iii) 不成立，则要么所有非零 $\alpha_q$ 同号（与 $A>0>B$ 及 $\sigma_q>0$ 矛盾），要么虽存在 $\alpha_{q_+}>0$ 与 $\alpha_{q_-}<0$，但对一切 $\alpha_{q_+}>0$ 与 $\alpha_{q_-}<0$ 均有 $\sigma_{q_+}\ge\sigma_{q_-}$（注意若某对满足 $\sigma_{q_+}<\sigma_{q_-}$ 已满足 (iii)；若某对满足 $\sigma_{q_+}>\sigma_{q_-}$ 同样满足 $\sigma_{q_+}\ne\sigma_{q_-}$ 即 (iii)！唯一需要排除的实际上仅是 $\sigma_q$ 在全体 $\{\alpha_q\ne 0\}$ 上恒等于某常数 $s_\star$，此时 $B=s_\star A>0$，直接矛盾！顺便地，即便要求方向固定使 $\sigma_{q_+}<\sigma_{q_-}$，分界数 $s_\star:=\inf_{\alpha_q>0}\sigma_q\ge\sup_{\alpha_q<0}\sigma_q$ 亦给出 $(\sigma_q-s_\star)\alpha_q\ge 0\implies B\ge s_\star A>0$ 矛盾）。故 (i)$\iff$(ii)$\iff$(iii) 得证。

**(b)** 设 $1\le d:=r_{\rm eff}<\infty$，选定 $d$ 维子空间 $\mathcal V:=\operatorname{span}\{v_q:q\in\mathcal Q\}\cong\mathbb R^d$ 的一组正交归一基，将 $v_q$ 等同于 $\mathbb R^d$ 中向量。若存在 $\mu\in\mathcal P_1(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$，先由定理 29.6(2) 取有限支撑分布 $\mu_N = \sum_{j=1}^N \beta_j\delta_{q_j}\in\mathcal P_{\rm fin}(\mathcal Q)$ 使 $Q^P(\theta;\mu_N)<0$（若 $N\le d+1$ 已证毕，下设 $N\ge d+2$）。
固定目标漂移向量 $c := \sum_{j=1}^N \beta_j v_{q_j}\in\mathbb R^d$，并定义标量系数 $\ell_j := \sigma_{q_j}\langle v_{q_j}, c\rangle\in\mathbb R$（$j=1,\dots,N$）。考察紧凸多面体
$$
\mathcal P_c := \left\{ \alpha\in\mathbb R^N_{\ge 0} \ :\ \sum_{j=1}^N \alpha_j = 1,\ \ \sum_{j=1}^N \alpha_j v_{q_j} = c \right\} \subset \Delta_N.
$$
因 $\beta\in\mathcal P_c$ 且 $\sum_{j=1}^N\beta_j\ell_j = \kappa_G^{-1}Q^P(\theta;\mu_N) < 0$，$\mathcal P_c$ 非空紧。连续线性泛函 $\alpha\mapsto\sum_{j=1}^N\alpha_j\ell_j$ 在非空紧凸集 $\mathcal P_c$ 上必在某个**极点（extreme point）** $\alpha^\star\in\operatorname{ext}(\mathcal P_c)$ 处达到最小值，故 $\sum_{j=1}^N\alpha_j^\star\ell_j \le \sum_{j=1}^N\beta_j\ell_j < 0$。
令支撑指标集 $J:=\{j\in\{1,\dots,N\}:\alpha_j^\star > 0\}$。若 $|J|\ge d+2$，则 $\mathbb R^{d+1}$ 中的 $|J|$ 个向量 $\bigl\{\binom{1}{v_{q_j}}\bigr\}_{j\in J}$ 必线性相关，存在不全为零的系数 $\{\delta_j\}_{j\in J}$ 使 $\sum_{j\in J}\delta_j = 0$ 且 $\sum_{j\in J}\delta_j v_{q_j}=0$；将其在 $\{1,\dots,N\}\setminus J$ 上延拓为 $0$，因在 $J$ 上 $\alpha_j^\star>0$，当 $\varepsilon>0$ 充分小时 $\alpha^\star\pm\varepsilon\delta\in\mathcal P_c$，与 $\alpha^\star$ 为极点矛盾！因此必有 $|J|\le d+1$。
最后置 $\mu^\star := \sum_{j\in J}\alpha_j^\star\delta_{q_j}$。因 $\alpha^\star\in\mathcal P_c$，其一阶漂移保持 $\sum_{j\in J}\alpha_j^\star v_{q_j} = c$，故
$$
\kappa_G^{-1}Q^P(\theta;\mu^\star) = \left\langle \sum_{j\in J}\alpha_j^\star\sigma_{q_j}v_{q_j},\ \sum_{k\in J}\alpha_k^\star v_{q_k}\right\rangle = \left\langle \sum_{j\in J}\alpha_j^\star\sigma_{q_j}v_{q_j},\ c\right\rangle = \sum_{j\in J}\alpha_j^\star\ell_j < 0,
$$
且单点分布恒有 $Q^P\ge 0$，故 $2\le |J|\le d+1$（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S2.3]` 对 $d=1,2,3,4$ 从 $N=200$ 一步 LP 极点约化全部精确压至 $d+1$ 点）。

**(c)** 对 $d\ge 2$，正则 $(d+1)$-单纯形满足 Gram 矩阵 $M = \frac{d+1}{d}I_{d+1} - \frac{1}{d}\mathbf 1\mathbf 1^\top$。
- **$(d+1)$ 点上存在反学习**：取 $\mu=\bigl(\frac{1-\varepsilon}{d},\dots,\frac{1-\varepsilon}{d},\varepsilon\bigr)$（$0<\varepsilon<\frac{1}{d+1}$），则
  $$
  \mu^\top D_\sigma M\mu = \frac{d+1}{d}\sum_{q=1}^{d+1}\mu_q\sigma_q\Bigl(\mu_q-\frac{1}{d+1}\Bigr) = \frac{1-(d+1)\varepsilon}{d^2}\bigl(1 - (d\kappa+1)\varepsilon\bigr).
  $$
  因 $\kappa>1 \implies \frac{1}{d\kappa+1}<\frac{1}{d+1}$，任取 $\varepsilon\in\bigl(\frac{1}{d\kappa+1},\frac{1}{d+1}\bigr)$ 即得 $\mu^\top D_\sigma M\mu < 0$。
- **一切 $\le d$ 点子集上的精确非负阈值**：任取基数 $\le d$ 的真子集 $I\subsetneq\{1,\dots,d+1\}$（通过补零权重不妨设 $|I|=d$）。若 $d+1\notin I$，则 $\sigma_I=(1,\dots,1)$ 等尺度，恒有 $\nu^\top D_{\sigma_I}M_I\nu\ge 0$（且因 $\lambda_{\min}(M_I)=\frac{1}{d}>0$ 严格正）。若 $d+1\in I$，重排下标设前 $d-1$ 个点 $\sigma=1$、第 $d$ 个点 $\sigma=\kappa$，令 $\nu=(\nu_1,\dots,\nu_{d-1}, p)\in\Delta_d$（其中 $\sum_{j=1}^{d-1}\nu_j = 1-p$，$p\in[0,1]$）。利用 $\sum_{j=1}^{d-1}\nu_j^2 \ge \frac{(1-p)^2}{d-1}$（等号在 $\nu_1=\dots=\nu_{d-1}=\frac{1-p}{d-1}$ 处取到），对固定 $p\in[0,1]$ 有精确极小值
  $$
  d(d-1)\,\min_{\sum_{j=1}^{d-1}\nu_j=1-p}\nu^\top D_{\sigma_I}M_I\nu
  = (d+1)(1-p)^2 + (d^2-1)\kappa p^2 - (d-1)\bigl(1+(\kappa-1)p\bigr)
  = (d+1)\bigl(1+(d-1)\kappa\bigr)p^2 - \bigl((d-1)\kappa + d + 3\bigr)p + 2.
  $$
  注意二次式首项系数 $>0$，在 $p=0$ 与 $p=1$ 处取值分别为 $+2>0$ 与 $2d\kappa>0$，且对称轴 $p^\star = \frac{(d-1)\kappa+d+3}{2(d+1)(1+(d-1)\kappa)}\in(0,1)$（因分母减分子 $= (2d+1)(d-1)\kappa + d - 1 > 0$）。故该二次式在 $[0,1]$ 上恒非负**当且仅当**其判别式 $\Delta_{\rm disc}\le 0$。记 $X:=(d-1)\kappa$，展开判别式（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S2.1]` 符号核验残差 $=0$）：
  $$
  \Delta_{\rm disc} = X^2 - 2(3d+1)X + (d-1)^2 \le 0 \;\Longleftrightarrow\; 3d+1-2\sqrt{2d(d+1)} \le (d-1)\kappa \le 3d+1+2\sqrt{2d(d+1)}.
  $$
  因 $\kappa>1 \implies X > d-1 > 3d+1-2\sqrt{2d(d+1)}$（注意 $(2d+2)^2 = 4d^2+8d+4 < 8d^2+8d = (2\sqrt{2d(d+1)})^2$ 对 $d\ge 2$ 恒成立），上界恰给出 $1<\kappa\le\kappa_{\rm crit}(d)$（且严格不等号对应 $\min_{|\operatorname{supp}(\nu)|\le d}Q^P(\theta;\nu)>0$，见 [`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S2.2]`）。若要在无限连续任务族上实现同一性质，只需在 $\mathbb S^{d-1}$ 上取经过 $v_1,\dots,v_{d+1}$ 的光滑闭合曲线并赋予插值光滑尺度（或取顶点小邻域球冠之并）：由紧集上最小值 $\min_{|\operatorname{supp}(\nu)|\le d}Q^P > 0$ 的一致连续性，充分小球冠邻域组成的不可数连续任务族上同样不存在任何 $\le d$ 点反学习见证，而 $(d+1)$ 点反学习保持严格负！

**(d)** 在可分无穷维 Hilbert 空间 $\mathcal H$ 中取正交归一列 $\{e_n\}_{n\ge 1}$。对任意整数 $d\ge 2$，将 (c) 中 $\kappa=5$ 的 $(d+1)$-单纯形嵌入 $\operatorname{span}\{e_1,\dots,e_d\}$（或取不相交正交块直和再配平），即得 $K_{\min}(\mathcal F_d)=d+1\to+\infty$。$\square$

---

## 29.3 纯原语先验可判定（$\theta$-Free / 初值先验）准则与连续 RLVR 精确解析相图

前两节的判据仍依赖给定参数点 $\theta$ 处的策略矩 $(\sigma_q(\theta), u_q(\theta))$。本节彻底消去中间过程假设，仅由问题先验原语（特征映射 $\phi$、先验参考偏置 $b$、奖励函数 $r$ 与上下文分布 $\mu$）给出可判定充分条件、必要条件、渐近充要条件及连续上下文 RLVR 的完整解析相图。

### 3.1 无限上下文线性/特征 Softmax 的双采样对称化与纯先验无反学习定理

在 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 与 $(\mathcal A_q,\Sigma_{\mathcal A_q},\nu_q)$ 上考虑一般 Hilbert 特征线性 Softmax 策略：
$$
\pi_\theta(\mathrm da\mid q) = \frac{\exp\bigl(\langle\theta, \phi(q,a)\rangle_{\mathcal H} + b(q,a)\bigr)}{Z_q(\theta)}\,\nu_q(\mathrm da),\qquad Z_q(\theta):=\int_{\mathcal A_q}\exp\bigl(\langle\theta, \phi(q,a)\rangle_{\mathcal H}+b(q,a)\bigr)\,\nu_q(\mathrm da)\in(0,\infty),
$$
其中特征 $\phi(q,\cdot):\mathcal A_q\to\mathcal H$ 与奖励 $r_q:\mathcal A_q\to\mathbb R$ 有界可测。

**定理 29.8（双采样先验锥定理与零 $\theta$ 安全充分条件/反学习必要条件）.** 设 $P\in\mathcal L_+(\mathcal H)$ 为常预条件算子（或对全体 $\theta$ 考察固定 $P$）。

1. **(a) 双采样对称化与先验改进锥包含**：对一切 $\theta\in\mathcal H$ 与一切 $q\in\mathcal Q$，单上下文策略梯度与方差精确表示为
   $$
   \nabla_\theta J_q(\theta) = \frac{1}{2}\iint_{\mathcal A_q\times\mathcal A_q}\bigl(r_q(a)-r_q(a')\bigr)\bigl(\phi(q,a)-\phi(q,a')\bigr)\,\pi_\theta(\mathrm da\mid q)\,\pi_\theta(\mathrm da'\mid q),
   $$
   $$
   \sigma_q(\theta)^2 = \frac{1}{2}\iint_{\mathcal A_q\times\mathcal A_q}\bigl(r_q(a)-r_q(a')\bigr)^2\,\pi_\theta(\mathrm da\mid q)\,\pi_\theta(\mathrm da'\mid q).
   $$
   从而对**任意**参数 $\theta\in\mathcal H$ 与**任意**先验偏置 $b(q,\cdot)$，归一化梯度 $u_q(\theta)$ 恒落在纯先验闭凸锥内：
   $$
   u_q(\theta) \in \mathcal K_q^{\rm prior} := \overline{\operatorname{cone}}\Bigl\{\phi(q,a) - \phi(q,a') \ :\ a,a'\in\mathcal A_q,\ r_q(a) > r_q(a')\Bigr\} \subset \mathcal H.
   $$
2. **(b) 逐对先验协同充分条件（零 $\theta$、零尺度限制、对一切 $\mu$ 与 $b$ 全局成立）**：若对 $(\mu\otimes\mu)$-a.e. $(q,q')\in\mathcal Q\times\mathcal Q$ 及 $(\nu_q^{\otimes 2}\otimes\nu_{q'}^{\otimes 2})$-a.e. $(a,a',a'',a''')\in\mathcal A_q^2\times\mathcal A_{q'}^2$ 成立**纯先验协同不等式**
   $$
   \bigl(r_q(a)-r_q(a')\bigr)\bigl(r_{q'}(a'')-r_{q'}(a''')\bigr)\,\bigl\langle \phi(q,a)-\phi(q,a'),\ \phi(q',a'')-\phi(q',a''')\bigr\rangle_P \ge 0,
   $$
   则对**一切** $\theta\in\mathcal H$、**一切**使配分函数有限的偏置 $b$、**一切** $G\ge 2$，恒有 $Q^P(\theta;\mu)\ge 0$。
   *特例推论（秩 1 先验单调同向律）*：若特征位于一维方向 $\phi(q,a)=\psi(q,a)e_0$（$\|e_0\|_P>0$），且各上下文奖励与标量特征同单调（即 $(r_q(a)-r_q(a'))(\psi(q,a)-\psi(q,a'))\ge 0$ 对一切 $q,a,a'$ 成立，或全为 $\le 0$），则全局无反学习；反之，一维特征下在某处发生反学习的**纯先验必要条件**是存在跨上下文特征-奖励反序对。
3. **(c) 纯先验圆锥张角–尺度比紧安全律（含初值球先验夹逼）**：设存在单位先验主轴 $\xi\in\mathcal H$（$\|\xi\|_P=1$）与半顶角 $\alpha\in[0,\frac{\pi}{2})$，使一切先验正改进向量满足圆锥约束：
   $$
   \bigl\langle \phi(q,a)-\phi(q,a'),\, \xi\bigr\rangle_P \ge (\cos\alpha)\,\bigl\|\phi(q,a)-\phi(q,a')\bigr\|_P \qquad\bigl(\forall q\in\mathcal Q,\ \forall a,a'\in\mathcal A_q\text{ 满足 }r_q(a)>r_q(a')\bigr).
   $$
   则：
   - **(i) 锐锥全局无条件安全（$\alpha\le\frac{\pi}{4}$）**：当 $\alpha\le\frac{\pi}{4}$（即 $\tan\alpha\le 1$）时，无需任何奖励尺度或偏置假设，对**一切** $\theta\in\mathcal H$、**一切** $\mu\in\mathcal P(\mathcal Q)$、**一切**无界异质奖励 $r_q$，恒有 $Q^P(\theta;\mu)\ge 0$。
   - **(ii) 广锥–尺度比精确紧阈值（$\alpha\in(\frac{\pi}{4},\frac{\pi}{2})$）**：若在某参数点（或区域）有尺度比上界 $\sup_q\sigma_q(\theta)/\inf_q\sigma_q(\theta)\le\kappa<\infty$，则只要
     $$
     \boxed{\ \tan\alpha \le \frac{\sqrt{\kappa} + 1}{\sqrt{\kappa} - 1} \;\Longleftrightarrow\; \cos(2\alpha) \ge -\frac{2\sqrt{\kappa}}{\kappa + 1}\ }
     $$
     即对**一切**（可为不可数无限的）上下文分布 $\mu\in\mathcal P(\mathcal Q)$ 恒有 $Q^P(\theta;\mu)\ge 0$；反之，一旦 $\tan\alpha > \frac{\sqrt{\kappa}+1}{\sqrt{\kappa}-1}$，即便在 $d=2, K=2$ 的线性 Softmax（$\theta=0, b=0$）上亦存在先验实例使 $Q^P(0;\mu)<0$（**充要紧阈值**，[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S3.1]`–`[S3.2]`）。
   - **(iii) 参数球 $\|\theta-\theta_0\|_{\mathcal H}\le R$ 上的纯先验尺度夹逼**：设参考初值 $\theta_0$ 处的已知先验标准差比值为 $\kappa_0:=\frac{\sup_q\sigma_q(\theta_0)}{\inf_q\sigma_q(\theta_0)}<\infty$，先验特征振幅为 $\Phi_{\rm osc}:=\sup_{q\in\mathcal Q}\sup_{a,a'\in\mathcal A_q}\|\phi(q,a)-\phi(q,a')\|_{\mathcal H}<\infty$。则在闭球 $B_{\mathcal H}(\theta_0, R)$ 上恒有纯先验夹逼
     $$
     e^{-\frac{1}{2}R\Phi_{\rm osc}}\,\sigma_q(\theta_0) \le \sigma_q(\theta) \le e^{+\frac{1}{2}R\Phi_{\rm osc}}\,\sigma_q(\theta_0),\qquad \kappa(\theta) \le e^{R\Phi_{\rm osc}}\,\kappa_0,
     $$
     故纯先验条件 $\tan\alpha \le \frac{e^{R\Phi_{\rm osc}/2}\sqrt{\kappa_0}+1}{e^{R\Phi_{\rm osc}/2}\sqrt{\kappa_0}-1}$ 保证整个球 $B_{\mathcal H}(\theta_0, R)$ 内对一切 $\mu\in\mathcal P(\mathcal Q)$ 无反学习。

**证明.**
**(a)** 由 $S_q(a;\theta)=\phi(q,a)-\int\phi(q,a')\,\pi_\theta(\mathrm da'\mid q)$，将 $\nabla_\theta J_q(\theta)=\iint r_q(a)(\phi(q,a)-\phi(q,a'))\,\pi_\theta(\mathrm da\mid q)\pi_\theta(\mathrm da'\mid q)$ 对调哑变量 $(a,a')$ 取半和即得双采样公式；方差公式同理。将积分域拆为 $\{r_q(a)>r_q(a')\}\sqcup\{r_q(a)<r_q(a')\}\sqcup\{r_q(a)=r_q(a')\}$，前两块合并为 $\iint_{\{r_q(a)>r_q(a')\}}(r_q(a)-r_q(a'))(\phi(q,a)-\phi(q,a'))\,\mathrm d\pi_\theta\mathrm d\pi_\theta$，被积向量全属于 $\mathcal K_q^{\rm prior}$ 且权重非负，由闭凸锥对 Bochner 积分的封闭性得 $u_q(\theta)\in\mathcal K_q^{\rm prior}$。

**(b)** 将 (a) 代入 $\langle \nabla_\theta J_q(\theta), \nabla_\theta J_{q'}(\theta)\rangle_P$，四重积分被积式非负，故对 $(\mu\otimes\mu)$-a.e. $(q,q')$ 有 $K^P_\theta(q,q')\ge 0$，由定理 29.1(2) 立得 $Q^P(\theta;\mu)\ge 0$。

**(c)(i)–(ii)** 由圆锥条件与 Bochner 积分三角不等式，对每个 $q$ 与 $\theta$：
$$
\langle \nabla_\theta J_q(\theta),\xi\rangle_P = \iint_{r_q(a)>r_q(a')}(r_q(a)-r_q(a'))\langle\Delta\phi_q,\xi\rangle_P\,\mathrm d\pi_\theta^{\otimes 2}
\ge (\cos\alpha)\iint_{r_q(a)>r_q(a')}(r_q(a)-r_q(a'))\|\Delta\phi_q\|_P\,\mathrm d\pi_\theta^{\otimes 2}
\ge (\cos\alpha)\,\|\nabla_\theta J_q(\theta)\|_P,
$$
故 $c_q:=\langle u_q(\theta),\xi\rangle_P \ge (\cos\alpha)\|u_q(\theta)\|_P \ge 0$。正交分解 $u_q = c_q\xi + u_{q,\perp}$（$u_{q,\perp}\perp_P\xi$），则 $\|u_{q,\perp}\|_P = \sqrt{\|u_q\|_P^2-c_q^2} \le (\tan\alpha)c_q$。
若 $\bar c:=\int_{\mathcal Q}c_q\,\mathrm d\mu = 0$，则 $c_q=0\implies \|u_q\|_P=0$（$\mu$-a.e.），$Q^P=0$。下设 $\bar c>0$，在 $\mathcal Q':=\{c_q>0\}$ 上定义概率测度 $\tilde\mu(\mathrm dq):=\frac{c_q}{\bar c}\mu(\mathrm dq)$ 及横截场 $w_q:=\frac{u_{q,\perp}}{c_q}$，则 $\|w_q\|_P\le T:=\tan\alpha$。记 $\bar w:=\int_{\mathcal Q'}w_q\,\mathrm d\tilde\mu$、$r:=\|\bar w\|_P\in[0,T]$。若 $r=0$，则 $\kappa_G^{-1}Q^P = \bar c^2\int\sigma_q\,\mathrm d\tilde\mu > 0$。若 $r>0$，令 $\hat e_\perp:=\bar w/r$、$x_q:=\langle w_q,\hat e_\perp\rangle_P\in[-T,T]$，则 $\int_{\mathcal Q'}x_q\,\mathrm d\tilde\mu = r$ 且
$$
\kappa_G^{-1}Q^P(\theta;\mu) = \bar c^2\int_{\mathcal Q'}\sigma_q\bigl(1 + r x_q\bigr)\,\tilde\mu(\mathrm dq).
$$
- 若 $\alpha\le\frac{\pi}{4}$（$T\le 1$），则 $1+r x_q \ge 1 - T^2 \ge 0$ 逐点非负，对任意无界正 $\sigma_q$ 恒有 $Q^P\ge 0$，证得 (i)。
- 若 $T>1$ 且 $\sigma_q\in[\sigma_{\inf},\sigma_{\sup}]$（$\kappa=\sigma_{\sup}/\sigma_{\inf}\ge 1$）：若 $r=T$，则 $1+r x_q$ 在 $x_q=T$（$\tilde\mu$-a.e.）上取 $1+T^2>0$；对 $r=sT$（$s\in(0,1)$），若 $rT\le 1$ 仍逐点非负；对 $rT>1$，考察逐点仿射下界 $\sigma(1+rx) - \tilde\lambda(x-r)\ge 0$（$\forall x\in[-T,T],\ \sigma\in[\sigma_{\inf},\sigma_{\sup}]$，其中 $\tilde\lambda\ge 0$）。因关于 $x$ 仿射，只需检验两端点 $x=+T$（最坏取 $\sigma=\sigma_{\inf}$）与 $x=-T$（因 $1-rT<0$，最坏取 $\sigma=\sigma_{\sup}=\kappa\sigma_{\inf}$）：
  $$
  \kappa\sigma_{\inf}(rT-1) \le \tilde\lambda(T+r)\quad\text{且}\quad \tilde\lambda(T-r) \le \sigma_{\inf}(1+rT).
  $$
  存在 $\tilde\lambda\ge 0$ 满足两式当且仅当 $\frac{\kappa(sT^2-1)}{1+s}\le\frac{1+sT^2}{1-s} \iff T^2\frac{s[\kappa(1-s)-(1+s)]}{\kappa(1-s)+(1+s)} \le 1$。令 $u:=\sqrt{\kappa}\ge 1$，有恒等配方（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S3.1]`）：
  $$
  \left(\frac{u-1}{u+1}\right)^2 - \frac{s[u^2(1-s)-(1+s)]}{u^2(1-s)+(1+s)} = \frac{(u^2+1)\bigl((u+1)s - (u-1)\bigr)^2}{(u+1)^2\bigl(u^2(1-s)+(1+s)\bigr)} \ge 0,
  $$
  故左端在 $s^\star=\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$ 处取精确最大值 $\bigl(\frac{\sqrt\kappa-1}{\sqrt\kappa+1}\bigr)^2$。于是 $T\le\frac{\sqrt\kappa+1}{\sqrt\kappa-1}$ 保证存在 $\tilde\lambda\ge 0$，关于 $\tilde\mu$ 积分消去 $\int(x_q-r)\,\mathrm d\tilde\mu=0$ 即得 $Q^P\ge 0$。反之，若 $T>\frac{\sqrt\kappa+1}{\sqrt\kappa-1}$，在 $\mathbb R^2$（$P=I_2, \theta=0, b=0$）取二动作双上下文：$\phi(1,1)-\phi(1,0)=(1,+T)$、$\phi(2,1)-\phi(2,0)=(1,-T)$，奖励差分别为 $1$ 与 $\kappa$，混合权重 $\mu_1=\frac{1+s^\star}{2},\ \mu_2=\frac{1-s^\star}{2}$，即精确达到上式等号使 $Q^P(0;\mu)<0$。

**(c)(iii)** 对任意 $\|\delta\theta\|_{\mathcal H}\le R$（$\theta=\theta_0+\delta\theta$）与任意 $a\in\mathcal A_q$，密度比满足
$$
\frac{\mathrm d\pi_\theta(\cdot\mid q)}{\mathrm d\pi_{\theta_0}(\cdot\mid q)}(a) = \left(\int_{\mathcal A_q}\exp\bigl(\langle\delta\theta, \phi(q,a')-\phi(q,a)\rangle_{\mathcal H}\bigr)\,\pi_{\theta_0}(\mathrm da'\mid q)\right)^{-1} \in \bigl[e^{-R\Phi_{\rm osc}},\, e^{+R\Phi_{\rm osc}}\bigr].
$$
由方差的极小化变分刻画 $\sigma_q(\theta)^2 = \inf_{m\in\mathbb R}\int_{\mathcal A_q}(r_q(a)-m)^2\,\pi_\theta(\mathrm da\mid q)$，逐点比较被积测度立得 $e^{-R\Phi_{\rm osc}}\sigma_q(\theta_0)^2\le \sigma_q(\theta)^2\le e^{+R\Phi_{\rm osc}}\sigma_q(\theta_0)^2$，开方并相除即得 $\kappa(\theta)\le e^{R\Phi_{\rm osc}}\kappa_0$。$\square$

---

### 3.2 纯先验射线渐近符号律（$\theta = t v,\ t\to+\infty$）与开锥反学习判据

对于离散动作集 $\mathcal A_q$（$2\le |\mathcal A_q|\le A_{\max}<\infty$）与无限上下文空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$，沿任意参数射线 $\theta = t v$（$v\in\mathcal H\setminus\{0\},\ t\to+\infty$），我们证明无需计算任何中间策略，仅凭先验最优/次优动作间隔即可精确判定无穷远处的学习与反学习！

给定射线方向 $v\in\mathcal H\setminus\{0\}$，对满足最优与次优动作无平局的上下文 $q\in\mathcal Q$，纯由先验原语 $(\phi, b, r)$ 定义四个量：
1. **先验 $v$-最优与次优动作**：$a_q^\star(v):=\arg\max_{a\in\mathcal A_q}\langle v,\phi(q,a)\rangle_{\mathcal H}$，$a_q^{(2)}(v):=\arg\max_{a\in\mathcal A_q\setminus\{a_q^\star(v)\}}\langle v,\phi(q,a)\rangle_{\mathcal H}$；
2. **先验特征间隔**：$\gamma_q(v):=\langle v, \phi(q,a_q^\star(v))-\phi(q,a_q^{(2)}(v))\rangle_{\mathcal H}>0$，次级间隔余量 $\eta_q(v):=\min\bigl\{\gamma_q(v),\, \min_{a\notin\{a_q^\star,a_q^{(2)}\}}\langle v,\phi(q,a_q^{(2)})-\phi(q,a)\rangle_{\mathcal H}\bigr\}>0$，特征差向量 $\delta\phi_q(v):=\phi(q,a_q^\star(v))-\phi(q,a_q^{(2)}(v))\in\mathcal H$；
3. **先验有向奖励差与先验偏置比**：
   $$
   \Delta_q(v) := r_q\bigl(a_q^\star(v)\bigr) - r_q\bigl(a_q^{(2)}(v)\bigr),\qquad
   \beta_q(v) := \exp\Bigl(b\bigl(q, a_q^{(2)}(v)\bigr) - b\bigl(q, a_q^\star(v)\bigr)\Bigr) > 0.
   $$

**定理 29.9（纯先验射线渐近符号律与开锥反学习存在定理）.** 设在射线方向 $v\in\mathcal H\setminus\{0\}$ 上，特征、奖励与偏置跨 $q\in\mathcal Q$ 一致有界，且在活跃集上 $|\Delta_q(v)|\ge\Delta_{\min}>0$、$\eta_q(v)\ge\eta_{\min}>0$，预条件算子满足 $\lim_{t\to+\infty}\|P(tv)-P_\infty\|_{\rm op}=0$（$P_\infty\in\mathcal L_+(\mathcal H)$）。记最小特征间隔 $\gamma_{\min}(v):=\operatorname*{ess\,inf}_{q\sim\mu}\gamma_q(v)>0$。

1. **(a) 指数衰减率折半与奖励幅度剥离效应**：对每个上下文 $q$，当 $t\to+\infty$ 时一致成立：
   $$
   \nabla_\theta J_q(tv) = \Delta_q(v)\,\beta_q(v)\,\delta\phi_q(v)\,e^{-t\,\gamma_q(v)}\Bigl(1 + O\bigl(e^{-t\eta_{\min}}\bigr)\Bigr),
   $$
   $$
   \sigma_q(tv) = |\Delta_q(v)|\,\sqrt{\beta_q(v)}\,e^{-\frac{1}{2}t\,\gamma_q(v)}\Bigl(1 + O\bigl(e^{-t\eta_{\min}}\bigr)\Bigr),
   $$
   $$
   u_q(tv) = \operatorname{sgn}\bigl(\Delta_q(v)\bigr)\,\sqrt{\beta_q(v)}\,\delta\phi_q(v)\,e^{-\frac{1}{2}t\,\gamma_q(v)}\Bigl(1 + O\bigl(e^{-t\eta_{\min}}\bigr)\Bigr).
   $$
   （即 per-context 归一化将指数衰减率从 $\gamma_q(v)$ **减半**为 $\frac12\gamma_q(v)$，将奖励差幅度 $|\Delta_q(v)|$ **彻底抹平为纯符号** $\operatorname{sgn}(\Delta_q(v))$，并将先验偏置权重从 $\beta_q(v)$ 压缩为 $\sqrt{\beta_q(v)}$！）
2. **(b) 瓶颈层纯先验渐近符号律（渐近充要判据）**：
   - **正测度最小间隔层情形**：若瓶颈集 $\mathcal Q_{\min}(v):=\{q\in\mathcal Q:\gamma_q(v)=\gamma_{\min}(v)\}$ 满足 $\mu(\mathcal Q_{\min}(v))>0$ 且 $\operatorname*{ess\,inf}_{q\notin\mathcal Q_{\min}(v)}\gamma_q(v)\ge\gamma_{\min}(v)+\eta_0$（$\eta_0>0$；这涵盖一切共享主轴特征分量或分块上下文连续族），定义纯先验向量：
     $$
     \mathcal G_{\rm PG}^{\rm prior}(v) := \int_{\mathcal Q_{\min}(v)}\Delta_q(v)\,\beta_q(v)\,\delta\phi_q(v)\,\mu(\mathrm dq),\qquad
     \mathcal G_{\rm GRPO}^{\rm prior}(v) := \int_{\mathcal Q_{\min}(v)}\operatorname{sgn}\bigl(\Delta_q(v)\bigr)\,\sqrt{\beta_q(v)}\,\delta\phi_q(v)\,\mu(\mathrm dq).
     $$
     则精确成立（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S3.3]` 在连续 $q\sim\mathrm{Unif}[0,1]$ 上相对误差 $<10^{-6}$）：
     $$
     \lim_{t\to+\infty} e^{\frac{3}{2}t\,\gamma_{\min}(v)}\,\kappa_G^{-1} Q^P(tv;\mu) = \bigl\langle \mathcal G_{\rm PG}^{\rm prior}(v),\, \mathcal G_{\rm GRPO}^{\rm prior}(v)\bigr\rangle_{P_\infty}.
     $$
   - **纯连续间隔纤维情形（Watson 引理）**：若 $\mu(\{\gamma_q(v)\le \gamma_{\min}(v)+s\}) = c_0 s^\nu(1+o(1))$（$s\downarrow 0,\ c_0>0,\ \nu>0$），且条件期望映射 $\gamma\mapsto A_{\rm PG}(\gamma):=\mathbb E_\mu[\Delta_q\beta_q\delta\phi_q\mid\gamma_q(v)=\gamma]$ 与 $A_{\rm GRPO}(\gamma):=\mathbb E_\mu[\operatorname{sgn}(\Delta_q)\sqrt{\beta_q}\delta\phi_q\mid\gamma_q(v)=\gamma]$ 在 $\gamma_{\min}(v)^+$ 处连续，则
     $$
     \lim_{t\to+\infty} t^{2\nu}\,e^{\frac{3}{2}t\,\gamma_{\min}(v)}\,\kappa_G^{-1} Q^P(tv;\mu) = 2^\nu c_0^2\,\Gamma(\nu+1)^2\,\bigl\langle A_{\rm PG}(\gamma_{\min}(v)),\, A_{\rm GRPO}(\gamma_{\min}(v))\bigr\rangle_{P_\infty}.
     $$
   在两种情形下，只要右端纯先验内积 $<0$（或 $>0$），射线远端 $t\ge T_0$ 恒有 $Q^P(tv;\mu)<0$（或 $>0$），且反学习区域至少包含无界开抛物柱 $\{tv + w : t\ge T_0,\ \|w\|_{\mathcal H}< r_0\}$。
3. **(c) 存在无界开锥反学习的纯先验充分条件**：设动作特征的主导部分跨上下文共享 $\phi(q,a)=\phi_0(a)$（或共享 Newton 多胞体相邻顶点对 $(a_1,a_2)$ 的开法锥室 $\mathcal W_{a_1,a_2}:=\{v\in\mathcal H:\langle v,\phi_0(a_1)\rangle > \langle v,\phi_0(a_2)\rangle > \max_{a\notin\{a_1,a_2\}}\langle v,\phi_0(a)\rangle\}\ne\emptyset$），而奖励 $r_q(a)$ 与偏置 $b(q,a)$ 随 $q\sim\mu$ 任意连续/离散变化。若 $\|\phi_0(a_1)-\phi_0(a_2)\|_{P_\infty}>0$ 且纯先验标量乘积满足
   $$
   \left(\int_{\mathcal Q}\bigl(r_q(a_1)-r_q(a_2)\bigr)e^{b(q,a_2)-b(q,a_1)}\,\mu(\mathrm dq)\right)\left(\int_{\mathcal Q}\operatorname{sgn}\bigl(r_q(a_1)-r_q(a_2)\bigr)e^{\frac{1}{2}(b(q,a_2)-b(q,a_1))}\,\mu(\mathrm dq)\right) < 0,
   $$
   则对开锥 $\mathcal W_{a_1,a_2}$ 的任一紧底子锥 $\mathcal K\subset\mathcal W_{a_1,a_2}$，存在 $T_{\mathcal K}>0$ 使整个**无界开锥截段** $\{tv : v\in\operatorname{int}\mathcal K,\ t > T_{\mathcal K}\}$ 内严格发生反学习 $Q^P(tv;\mu)<0$。

**证明.**
**(a)** 简记 $a^\star=a_q^\star(v),\ a^{(2)}=a_q^{(2)}(v)$。归一化分子分母同除以 $\exp(t\langle v,\phi(q,a^\star)\rangle+b(q,a^\star))$，得 $\pi_{tv}(a^{(2)}\mid q)=\beta_q(v)e^{-t\gamma_q(v)}(1+O(e^{-t\eta_{\min}}))$，$\pi_{tv}(a^\star\mid q)=1-\beta_q(v)e^{-t\gamma_q(v)}+O(e^{-t(\gamma_q+\eta_{\min})})$，其余动作 $a\notin\{a^\star,a^{(2)}\}$ 的概率为 $O(e^{-t(\gamma_q+\eta_{\min})})$。将此代入定理 29.8(a) 的双采样公式，首项对 $\{a^\star,a^{(2)}\}$（双序排列系数 $2\times\frac12=1$）直接给出 $\nabla_\theta J_q(tv)$ 与 $\sigma_q(tv)^2 = \Delta_q(v)^2\beta_q(v)e^{-t\gamma_q(v)}(1+O(e^{-t\eta_{\min}}))$；开方（因 $|\Delta_q|\ge\Delta_{\min}>0$）并相除得 $u_q(tv)$，且隐含常数仅依赖 $A_{\max}$、特征/奖励/偏置一致上界与 $\Delta_{\min}$，跨 $q$ 一致成立。

**(b)** 在正测度瓶颈层下，$\mathcal Q\setminus\mathcal Q_{\min}(v)$ 的积分贡献至多为 $O(e^{-t(\gamma_{\min}+\eta_0)})$（对 $\nabla J$）与 $O(e^{-\frac12 t(\gamma_{\min}+\eta_0)})$（对 $F$），乘 $e^{\frac32 t\gamma_{\min}}$ 后按 $O(e^{-\frac12 t\min(\eta_{\min},\eta_0)})\to 0$；在连续纤维情形下，对分布函数 $G(s):=\mu(\{\gamma_q(v)-\gamma_{\min}(v)\le s\})$ 做 Laplace–Stieltjes 积分并应用标准 Watson 引理：$\int_0^\infty e^{-\alpha t s}A(\gamma_{\min}+s)\,\mathrm dG(s) \sim c_0\Gamma(\nu+1)(\alpha t)^{-\nu}A(\gamma_{\min})$（分别取 $\alpha=1$ 与 $\alpha=\frac12$），内积相乘得系数 $1^{-\nu}(\frac12)^{-\nu}c_0^2\Gamma(\nu+1)^2 = 2^\nu c_0^2\Gamma(\nu+1)^2$。对偏移点 $tv+w$（$\|w\|\le r_0$），注意这等价于把先验偏置 $b(q,a)$ 替换为 $b_w(q,a):=b(q,a)+\langle w,\phi(q,a)\rangle$；当 $r_0$ 充分小时，$\beta_{q,w}(v)=\beta_q(v)e^{\langle w, \phi(q,a^{(2)})-\phi(q,a^\star)\rangle}$ 为 $\beta_q(v)$ 的一致小扰动，保持先验内积一致严格负，故无界开抛物柱含于 $\{Q^P<0\}$。

**(c)** 在开法锥室 $\mathcal W_{a_1,a_2}$ 内，所有上下文共享同一最优动作 $a_1$、次优动作 $a_2$、特征差 $\delta\phi_0:=\phi_0(a_1)-\phi_0(a_2)$ 与一致最小间隔 $\gamma_q(v)\equiv\langle v,\delta\phi_0\rangle>0$。紧底集上 $\eta_q(v)\ge\eta_{\mathcal K}>0$ 一致远离零，故 (a)–(b) 的余项在紧子锥 $\mathcal K$ 上一致收敛，直接给出开锥截段上的严格负性。$\square$

---

### 3.3 无限上下文二值 RLVR 模型：纯先验充要条件、有限 $G$ 相变与连续高斯/均匀精确解析相图

考察一般无限上下文概率空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 上的共享特征二值 $\{0,1\}$ Verifier RLVR 模型：
$$
p_\theta(q) := \pi_\theta(1\mid q) = \sigma_{\rm log}\bigl(\langle\theta, \phi(q)\rangle + b(q)\bigr),\qquad \sigma_{\rm log}(z)=\frac{1}{1+e^{-z}},\qquad \theta\in\mathbb R^d,
$$
其中特征-难度对 $(\phi(q), b(q))\in\mathbb R^d\times\mathbb R$ 可测，满足 $\int_{\mathcal Q}\|\phi(q)\|_2^2\,\mu(\mathrm dq)<\infty$，预条件矩阵 $P(\theta)\in\mathbb S_{++}^d$ 连续对称正定（含欧氏 $P=I_d$）。不失一般性设特征满足满秩可辨识性 $\mathbb E_\mu[\phi(q)\phi(q)^\top]\succ 0$（否则商去零空间在 $\operatorname{span}\,\mathrm{supp}(\phi_\#\mu)$ 上讨论）。

首先建立无限上下文上的精确代理势结构、有限 $G\in\{2,3\}$ 全局免疫定理，以及真实最优解与开集反学习的几何/平衡错位充要条件：

**定理 29.10（无限上下文二值 RLVR 的精确势结构、$G\in\{2,3\}$ 免疫相变与反学习刻画）.**

1. **(a) 三重精确保守势函数与 $G=4$ 临界畸变相变**：在任意概率空间 $(\mathcal Q,\mu)$ 上，真实准确率目标 $J(\theta)$、population-std GRPO 漂移 $F_{\rm pop}(\theta)$ 以及 $\delta=0$ 有限 $G$ 样本标准差（退化组取 $0$）期望漂移 $F_G^{(S)}(\theta):=\mathbb E[g^{(S)}\mid\theta]$ 均为精确光滑梯度场：
   $$
   J(\theta) = \int_{\mathcal Q}\sigma_{\rm log}(z_q(\theta))\,\mu(\mathrm dq),\qquad
   F_{\rm pop}(\theta) = \kappa_G\,\nabla_\theta \tilde J_{\rm pop}(\theta),\qquad
   F_G^{(S)}(\theta) = \nabla_\theta \tilde J_G(\theta),
   $$
   其中 $z_q(\theta):=\langle\theta,\phi(q)\rangle+b(q)$，$\tilde J_{\rm pop}(\theta):=\int_{\mathcal Q} 2\arctan\bigl(e^{z_q(\theta)/2}\bigr)\,\mu(\mathrm dq)$，$\tilde J_G(\theta):=\int_{\mathcal Q}\Psi_G(z_q(\theta))\,\mu(\mathrm dq)$，导核为
   $$
   \Psi_G'(z) = \omega_G(z) := \mathbb E_{M\sim\mathrm{Bin}(G,\sigma_{\rm log}(z))}\!\left[\sqrt{\frac{M}{G}\Bigl(1-\frac{M}{G}\Bigr)}\right] > 0.
   $$
   特别地，关于群组大小 $G\ge 2$ 存在**精确代数相变**（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.1]`–`[S4.2]` 符号证明残差 $=0$）：
   - **当 $G=2$ 与 $G=3$ 时全局零反学习（精确免疫）**：恒有 $\omega_2(z) \equiv \sigma_{\rm log}'(z)$ 与 $\omega_3(z) \equiv \sqrt{2}\,\sigma_{\rm log}'(z)$，故对**任意**无限上下文分布 $\mu$、任意 $(\phi,b)$ 与一切 $\theta\in\mathbb R^d$，恒有 $F_G^{(S)}(\theta) = c_G\nabla_\theta J(\theta)$（$c_2=1,\ c_3=\sqrt{2}$），从而 $Q_{\rm samp}^P(\theta;\mu) = c_G\|\nabla_\theta J(\theta)\|_P^2 \ge 0$ **处处成立**；
   - **当且仅当 $G\ge 4$ 时内生重尾尺度畸变**：自 $G=4$ 起出现多值非退化样本标准差，例如
     $$
     \omega_4(z) = \sqrt{3}\,\sigma_{\rm log}'(z) - \bigl(2\sqrt{3}-3\bigr)\bigl(\sigma_{\rm log}'(z)\bigr)^2,
     $$
     其归一化二阶矩满足严格递增链（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.7]`）：
     $$
     \frac{\pi^2}{3} = \frac{M_{2,\rm PG}}{M_{0,\rm PG}} = \frac{M_{2,2}}{M_{0,2}} = \frac{M_{2,3}}{M_{0,3}} < \frac{M_{2,4}}{M_{0,4}} = \frac{\pi^2}{3} + \frac{22-12\sqrt{3}}{13} < \frac{M_{2,8}}{M_{0,8}} < \cdots \uparrow \pi^2 = \frac{M_{2,\rm pop}}{M_{0,\rm pop}},
     $$
     其中 $M_{k,K}:=\int_{-\infty}^\infty w^k K(w)\,\mathrm dw$。
2. **(b) 真实目标 $J(\theta)$ 存在有限内点最优解 $\theta^\star_J$ 的先验几何刻画**：记无穷远上确界 $J^\infty := \limsup_{\|\theta\|_2\to\infty} J(\theta)$ 与全局上确界 $J^\star := \sup_{\theta\in\mathbb R^d} J(\theta)$。
   - **充要紧致性判据**：全局极大值集 $\arg\max_{\theta\in\mathbb R^d} J(\theta)$ 非空紧（且每个极大点均为满足 $\nabla_\theta J(\theta^\star_J)=0$ 的有限内点）的**充要条件**是不存在逃逸极大化序列（当极大集无无穷远平局分支时等价于严格先验界 $J^\star > J^\infty$）。
   - **超平面无原子时的半空间精度 / Tukey 深度公式**：若对一切单位方向 $v\in\mathbb S^{d-1}$ 有 $\mu(\{\langle v,\phi(q)\rangle=0\})=0$（涵盖一切非退化连续特征分布与有隙特征分布），则无穷远上确界精确由线性半空间最大测度（即原点 Tukey 半空间深度的余量）给出：
     $$
     J^\infty = \sup_{v\in\mathbb S^{d-1}} \mu\bigl(\{q\in\mathcal Q : \langle v,\phi(q)\rangle > 0\}\bigr) = 1 - \operatorname{depth}_{\rm Tukey}(0;\,\phi_\#\mu).
     $$
     *（注意与无界对数似然逻辑回归的本质区别：即使满足 Albert–Anderson 非分离条件 $\operatorname{depth}_{\rm Tukey}(0;\phi_\#\mu)>0$，只要难度偏置不足以补偿少数类牺牲代价，仍有 $J^\star = J^\infty$ 无有限最优解！）*
   - **有隙方向的纯先验 Laplace 向内强制充分条件**：若在达到 $J^\infty$ 的方向集 $\mathcal V_{\max}$ 上有 $|\langle v,\phi(q)\rangle|\ge\gamma_{\min}(v)>0$，记正负最小间隔壳 $\mathcal Q_{\min,\pm}(v):=\{q:\langle v,\phi(q)\rangle = \pm\gamma_{\min}(v)\}$，则只要满足纯先验指数矩不等式
     $$
     \int_{\mathcal Q_{\min,-}(v)} e^{+b(q)}\,\mu(\mathrm dq) > \int_{\mathcal Q_{\min,+}(v)} e^{-b(q)}\,\mu(\mathrm dq)\qquad(\forall v\in\mathcal V_{\max},\text{ 设两端可积}),
     $$
     必有 $J(tv) > J_\infty(v)$（大 $t$），若 $\mathcal V_{\max}$ 孤立有限即保证 $J^\star > J^\infty$，故必存在有限内点全局最优解 $\theta^\star_J\in\mathbb R^d$。
3. **(c) 开集反学习 $\{Q^P(\theta)<0\}\ne\emptyset$ 与渐近严格次优性的平衡错位判据**：记 $\tilde J\in\{\tilde J_{\rm pop},\ \tilde J_G\}$（对应 $Q^P(\theta)=c_0\langle\nabla J(\theta),\nabla\tilde J(\theta)\rangle_P$，$c_0>0$）。
   - 开集等价性：因 $Q^P$ 连续，$\{Q^P<0\}$ 有非空内部**当且仅当** $\{Q^P<0\}\ne\emptyset$。
   - **平衡错位蕴含开集反学习与渐近次优**：若 $\theta^\star_J\in\mathbb R^d$ 是 $J$ 的严格局部（或严格全局）极大值点，且 GRPO 平衡条件在该点破缺（$\nabla_\theta\tilde J(\theta^\star_J)\ne 0$），则必有 $\theta^\star_J\in\overline{\{\theta:Q^P(\theta)<0\}}$（故非空反学习开集直接毗邻 $\theta^\star_J$！）；若进一步 $\theta^\star_J$ 为 $J$ 的唯一全局极大值点，则从 $\{\theta:\tilde J(\theta)\ge\tilde J(\theta^\star_J)\}$（特别含 $\theta^\star_J$ 本身及其开半空间邻域）出发的任一预条件 GRPO 轨迹 $\dot\theta = P(\theta)\nabla_\theta\tilde J(\theta)$ 均满足严格渐近次优 $\limsup_{t\to\infty} J(\theta(t)) < J(\theta^\star_J)$。
   - **一维单峰族上的精确充要刻画**：当 $d=1$ 且 $J'(\theta),\tilde J'(\theta)$ 在 $\mathbb R$ 上至多变号一次（如下文定理 29.11 的全体连续对数凹族）时，$\{Q(\theta)<0\}\ne\emptyset$ **当且仅当**（i）两者内点极大值点均存在但不重合（$\theta^\star_J \ne \theta^\star_{\rm GRPO}$），或（ii）其中一个存在有限极大值点而另一个恒单调逃逸至无穷，或（iii）两者反向逃逸。

**证明.**
**(a)** 将定理 24.3(c) 的单上下文二值恒等式 $\mathbb E[g_q^{(S)}\mid q,\theta]=\omega_G(z_q(\theta))\phi(q)=\nabla_\theta\Psi_G(z_q(\theta))$ 关于 $\mu$ 求 Bochner 积分即得保守势 $\tilde J_G$（population 情形同 `proof/21` 定理 21.2(a)，利用 $\frac{\mathrm d}{\mathrm dz}(2\arctan e^{z/2})=\frac{1}{2\cosh(z/2)}=\sqrt{\sigma_{\rm log}(z)(1-\sigma_{\rm log}(z))}$）。
当 $G=2$ 时，$M\in\{0,1,2\}$ 仅在 $M=1$ 非零，$\omega_2(z)=2p(1-p)\cdot\frac12 = p(1-p)=\sigma_{\rm log}'(z)$；当 $G=3$ 时，$M\in\{1,2\}$ 的因子均为 $\sqrt{\frac13\cdot\frac23}=\frac{\sqrt{2}}{3}$，故 $\omega_3(z)=\bigl(3p(1-p)^2+3p^2(1-p)\bigr)\frac{\sqrt{2}}{3}=\sqrt{2}\,p(1-p)=\sqrt{2}\,\sigma_{\rm log}'(z)$！当 $G=4$ 时，展开 $\binom{4}{1}p(1-p)^3\frac{\sqrt{3}}{4}+\binom{4}{2}p^2(1-p)^2\frac12+\binom{4}{3}p^3(1-p)\frac{\sqrt{3}}{4} = p(1-p)\bigl[\sqrt{3}(1-2p(1-p))+3p(1-p)\bigr] = \sqrt{3}\sigma_{\rm log}'(z)-(2\sqrt{3}-3)(\sigma_{\rm log}'(z))^2$。利用 Beta 函数对参数求二阶导数：$\int_{-\infty}^\infty (\sigma_{\rm log}'(w))^2\,\mathrm dw = \int_0^1 p(1-p)\,\mathrm dp = B(2,2)=\frac16$，以及
$$
\int_{-\infty}^\infty w^2\bigl(\sigma_{\rm log}'(w)\bigr)^2\,\mathrm dw = \int_0^1 p(1-p)\Bigl(\log\frac{p}{1-p}\Bigr)^2\mathrm dp = \frac{\mathrm d^2}{\mathrm da^2}\Big|_{a=0}B(2+a,2-a) = 2 B(2,2)\psi_1(2) = \frac{1}{3}\Bigl(\frac{\pi^2}{6}-1\Bigr) = \frac{\pi^2-6}{18},
$$
代入分式化简即得精确闭式 $\frac{M_{2,4}}{M_{0,4}} = \frac{\pi^2}{3} + \frac{2(2\sqrt{3}-3)}{4\sqrt{3}+3} = \frac{\pi^2}{3} + \frac{22-12\sqrt{3}}{13}$。

**(b)** 若 $J^\star > J^\infty$，取 $\varepsilon=\frac12(J^\star-J^\infty)>0$，存在 $R>0$ 使 $\|\theta\|_2>R$ 时 $J(\theta)\le J^\infty+\varepsilon < J^\star$，故连续函数 $J$ 在紧球 $\overline{B(0,R)}$ 上的极大集即全局极大集，非空紧且含于开球内部。当对一切 $v\in\mathbb S^{d-1}$ 有 $\mu(\{\langle v,\phi(q)\rangle=0\})=0$ 时：一方面沿射线 $\theta=tv$ 控制收敛给 $J^\infty \ge \sup_v\mu(\{\langle v,\phi\rangle>0\})$；另一方面任取 $\|\theta_n\|_2\to\infty$，抽子列使 $v_n:=\theta_n/\|\theta_n\|_2\to v_\star\in\mathbb S^{d-1}$，对每个满足 $\langle v_\star,\phi(q)\rangle > 0$（或 $<0$）的 $q$，有 $\langle\theta_n,\phi(q)\rangle+b(q)=\|\theta_n\|_2\bigl(\langle v_n,\phi(q)\rangle+b(q)/\|\theta_n\|_2\bigr)\to +\infty$（或 $-\infty$），故在零测集 $\{\langle v_\star,\phi(q)\rangle=0\}$ 之外 $\sigma_{\rm log}(z_q(\theta_n))\to \mathbf 1_{\{\langle v_\star,\phi(q)\rangle>0\}}$，由有界收敛定理得 $\lim_n J(\theta_n)=\mu(\{\langle v_\star,\phi\rangle>0\})\le\sup_v\mu(\{\langle v,\phi\rangle>0\})$，两向夹逼证得 Tukey 半空间公式。对有隙方向 $v$，$J(tv)-\mu(\{\langle v,\phi\rangle>0\}) = \int_{\{\langle v,\phi\rangle<0\}}\sigma_{\rm log}(t\langle v,\phi\rangle+b)\,\mathrm d\mu - \int_{\{\langle v,\phi\rangle>0\}}\sigma_{\rm log}(-t\langle v,\phi\rangle-b)\,\mathrm d\mu$，提出首项 $e^{-t\gamma_{\min}(v)}$ 控制收敛即得 Laplace 判据。

**(c)** 设 $\theta^\star_J$ 为 $J$ 的严格局部极大值点（在某球 $B(\theta^\star_J, r_0)\setminus\{\theta^\star_J\}$ 上 $J(\theta)<J(\theta^\star_J)$）且 $\nabla\tilde J(\theta^\star_J)\ne 0$。因 $P(\theta^\star_J)\succ 0$，从初值 $\theta(0)=\theta^\star_J$ 出发的流 $\dot\theta=P(\theta)\nabla\tilde J(\theta)$ 满足 $\dot\theta(0)\ne 0$，故对充分小的 $t_1>0$ 有 $\theta(t_1)\in B(\theta^\star_J, r_0)\setminus\{\theta^\star_J\}$，从而 $\int_0^{t_1}\frac{\mathrm d}{\mathrm ds}J(\theta(s))\,\mathrm ds = J(\theta(t_1)) - J(\theta^\star_J) < 0$，由积分中值定理必存在 $s\in(0,t_1)$ 使 $\dot J(\theta(s))<0\iff Q^P(\theta(s))<0$；令 $t_1\downarrow 0$ 即得 $\theta^\star_J\in\overline{\{Q^P<0\}}$。又沿流在 $t_1$ 处已有 $\tilde J(\theta(t_1)) > \tilde J(\theta^\star_J)$，此后 $\tilde J(\theta(t))$ 单调不减，故轨迹在 $t\ge t_1$ 上恒满足 $\|\theta(t)-\theta^\star_J\|_2 \ge \delta_0 > 0$（由 $\tilde J$ 连续性）。若 $\theta^\star_J$ 为唯一全局极大且 $J^\star > J^\infty$（若 $\limsup J(\theta(t))\le J^\infty < J(\theta^\star_J)$ 已成立；若轨迹有界，在紧集 $\{\delta_0\le\|\theta-\theta^\star_J\|_2\le R\}$ 上 $\max J < J(\theta^\star_J)$；即便 $J^\infty = J(\theta^\star_J)$ 不可能因为 $J^\star$ 已在唯一内点严格大于无穷远或孤立，更精确地：若存在逃逸分支平局则需 $J^\star > J^\infty$，在 (b) 的有限全局极大条件 $J^\star > J^\infty$ 下，$\sup_{\|\theta-\theta^\star_J\|\ge\delta_0}J(\theta) < J(\theta^\star_J)$ 恒成立！），立得 $\limsup_{t\to\infty}J(\theta(t))<J(\theta^\star_J)$。一维单峰族下 $Q(\theta)\propto J'(\theta)\tilde J'(\theta)$，两单调降零点函数异号开集非空当且仅当零点相异或存在单侧无根错位。$\square$

---

最后，我们针对两类核心**连续上下文分布**给出完备解析相图（涵盖高斯连续分布与均匀连续分布、population std 与有限 $G$ 样本 std）：

**定理 29.11（连续难度分布下的 Prékopa–Chebyshev 五相解析相图与有限 $G$ 泊松标度律）.**
考察无限连续上下文空间 $\mathcal Q = \{+1, -1\}\times\mathbb R$：上下文 $q=(\varepsilon_q, b_q)$ 由特征符号 $\varepsilon_q\in\{+1,-1\}$（先验概率 $\mu_+,\mu_->0$，$\mu_++\mu_-=1$，记少数比 $\rho:=\mu_-/\mu_+$）与连续难度偏置 $b_q\mid(\varepsilon_q=\pm 1)\sim\nu_\pm$ 组成（故 $p_\theta(q)=\sigma_{\rm log}(\varepsilon_q\theta + b_q)$，$\theta\in\mathbb R$）。

1. **(a) 一般连续难度律的纯先验指数矩（Laplace）逃逸充要边界**：设双侧指数矩 $\mathbb E_{\nu_\pm}[e^{\pm b}]<\infty$。则当 $\theta\to+\infty$ 时精确成立：
   $$
   \lim_{\theta\to+\infty} e^{\theta} J'(\theta) = \mu_+\mathbb E_{\nu_+}[e^{-b}] - \mu_-\mathbb E_{\nu_-}[e^{+b}],\qquad
   \lim_{\theta\to+\infty} e^{\theta/2}\tilde J_{\rm pop}'(\theta) = \mu_+\mathbb E_{\nu_+}[e^{-b/2}] - \mu_-\mathbb E_{\nu_-}[e^{+b/2}].
   $$
   特别地，对**异方差连续高斯分布** $b_+\sim\mathcal N(m_+, s_+^2),\ b_-\sim\mathcal N(m_-, s_-^2)$，真实目标向内强制边界与 population GRPO 逃逸边界由显式解析曲线给出：
   $$
   \rho_{\rm crit}^{\rm PG} = \exp\!\left(-(m_+ + m_-) + \frac{s_+^2 - s_-^2}{2}\right),\qquad
   \rho_{\rm crit}^{\rm GRPO} = \exp\!\left(-\frac{m_+ + m_-}{2} + \frac{s_+^2 - s_-^2}{8}\right).
   $$
   **【零均值纯方差诱导坍缩推论】**：即便两类任务**平均难度完全相同**（$m_+ = m_- = 0$），只要少数类难度离散度更大（$s_- > s_+$）且混合比落在开带
   $$
   \exp\!\left(-\frac{s_-^2 - s_+^2}{2}\right) < \frac{\mu_-}{\mu_+} < \exp\!\left(-\frac{s_-^2 - s_+^2}{8}\right)
   $$
   内，真实准确率 $J(\theta)$ 必存在严格优于边界的有限内点全局极大 $\theta^\star_J\in\mathbb R$（$J(\theta^\star_J)>\max(\mu_+,\mu_-)$），而 population GRPO 驱动 $\theta(t)\to+\infty$，将整个正测度少数连续上下文族 $\{(-1,b):b\in\mathbb R\}$ 的通过率彻底压零（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.4]`）！对**连续均匀分布** $b_\pm\sim\mathrm{Unif}[m_\pm-a_\pm, m_\pm+a_\pm]$（$a_\pm>0$），对应解析边界为
   $$
   \rho_{\rm crit}^{\rm PG} = e^{-(m_+ + m_-)}\frac{\sinh(a_+)/a_+}{\sinh(a_-)/a_-},\qquad
   \rho_{\rm crit}^{\rm GRPO} = e^{-(m_+ + m_-)/2}\frac{\sinh(a_+/2)/(a_+/2)}{\sinh(a_-/2)/(a_-/2)}.
   $$
2. **(b) 同分布对数凹连续噪声（高斯 $\mathcal N(0,s^2)$ 与均匀 $\mathrm{Unif}[-a,a]$）的严格全局单峰性与五相精确相图**：设 $b_+\stackrel{d}{=}Z$、$b_-\stackrel{d}{=}B+Z$，其中 $B>0$，且 $Z$ 服从中心高斯分布 $\mathcal N(0,s^2)$（$s>0$）或中心均匀分布 $\mathrm{Unif}[-a,a]$（$a>0$）（更一般地：任意对称对数凹连续密度 $\rho(-z)=\rho(z)$）。记卷积核 $h(\theta):=\mathbb E_Z[\sigma_{\rm log}'(\theta+Z)]$ 与 $g(\theta):=\mathbb E_Z[\frac{1}{2\cosh((\theta+Z)/2)}]$。则：
   - **(i) Prékopa 严格单调律与 Chebyshev 序不等式**：比值函数 $\Gamma_{\rm PG}(\theta):=\frac{h(\theta)}{h(B-\theta)}$ 与 $\Gamma_{\rm GRPO}(\theta):=\frac{g(\theta)}{g(B-\theta)}$ 在全实轴 $\theta\in\mathbb R$ 上均**严格单调递减**，极限精确为 $\Gamma_{\rm PG}(\pm\infty)=e^{\mp B}$ 与 $\Gamma_{\rm GRPO}(\pm\infty)=e^{\mp B/2}$；且与噪声宽度 $s,a$ 无关，恒满足精确点态序关系：
     $$
     \Gamma_{\rm PG}(\theta) < \Gamma_{\rm GRPO}(\theta)\quad(\forall\theta > B/2),\qquad
     \Gamma_{\rm PG}(B/2)=\Gamma_{\rm GRPO}(B/2)=1,\qquad
     \Gamma_{\rm PG}(\theta) > \Gamma_{\rm GRPO}(\theta)\quad(\forall\theta < B/2).
     $$
   - **(ii) 完整五相解析相图（相界与噪声宽度 $s,a$ 完全无关！）**：
     1. **同向逃逸相（$\rho \le e^{-B}$）**：$J'(\theta)>0$ 且 $\tilde J_{\rm pop}'(\theta)>0$（$\forall\theta\in\mathbb R$），无反学习（$\{Q_{\rm pop}<0\}=\emptyset$）；
     2. **【指数坍缩带】（$e^{-B} < \rho \le e^{-B/2}$）**：$J(\theta)$ 存在**唯一**有限全局极大 $\theta^\star_J\in(\frac{B}{2},\infty)$（$J(\theta^\star_J)>\mu_+$），而 $\tilde J_{\rm pop}'(\theta)>0$ 对**一切** $\theta\in\mathbb R$ 恒成立！故从**任意**初值 $\theta(0)\in\mathbb R$ 出发，population GRPO 流单调逃逸至 $\theta(t)\to+\infty$，在整条半轴 $(\theta^\star_J,+\infty)$ 上严格反学习 $Q_{\rm pop}(\theta)<0$，导致测度为 $\mu_->0$ 的全体少数上下文坍缩（$\lim_{t\to\infty}p_{\theta(t)}(-1,b)=0\ \forall b\in\mathbb R$，[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.3]`、`[S4.5]`）；
     3. **【内点错位带】（$e^{-B/2} < \rho < 1$）**：存在唯一有限全局极大点且严格错位 $\frac{B}{2}<\theta^\star_J<\theta^\star_{\rm GRPO}<\infty$，反学习集精确为有界开区间 $\{Q_{\rm pop}<0\}=(\theta^\star_J, \theta^\star_{\rm GRPO})$，GRPO 全局收敛至次优内点 $J(\theta^\star_{\rm GRPO})<J(\theta^\star_J)$；
     4. **精确对称线（$\rho = 1$）**：$\theta^\star_J = \theta^\star_{\rm GRPO} = \frac{B}{2}$，全局无反学习（$\{Q_{\rm pop}<0\}=\emptyset$）；
     5. **镜像相（$\rho > 1$）**：依次为 $(1, e^{B/2})$ 内点左偏错位、$[e^{B/2}, e^B)$ 向 $-\infty$ 坍缩 $\{+1\}\times\mathbb R$、$[e^B,\infty)$ 同向 $-\infty$ 逃逸。
3. **(c) 坍缩带内有限 $G$ 样本标准差的精确泊松平方根渐近标度律**：在坍缩带 $\rho_{\rm crit}^{\rm PG} < \rho < \rho_{\rm crit}^{\rm GRPO}$ 内，对每个固定有限 $G\ge 4$，由于 $\omega_G(z)\sim\sqrt{G-1}\,e^{-|z|}$（$|z|\to\infty$），样本标准差平衡方程 $\tilde J_G'(\theta)=0$ 存在有限根 $\theta^\star_G > \theta^\star_J$；但当群组规模 $G\to\infty$ 时，$\theta^\star_G$ 按精确对数律向 $+\infty$ 逃逸：
   $$
   \boxed{\ \theta^\star_G = \log G + c^\star + o(1) \qquad (G\to\infty)\ }
   $$
   其中常数 $c^\star\in\mathbb R$ 由纯先验泊松平方根矩方程唯一确定（记 $\psi_{\rm Pois}(\lambda):=\mathbb E_{M\sim\mathrm{Poisson}(\lambda)}[\sqrt{M}]$）：
   $$
   \mu_+\,\mathbb E_{b\sim\nu_+}\!\bigl[\psi_{\rm Pois}(e^{-b - c^\star})\bigr] = \mu_-\,\mathbb E_{b\sim\nu_-}\!\bigl[\psi_{\rm Pois}(e^{b - c^\star})\bigr],
   $$
   且少数类上下文通过率在平衡点处按 $p_{\theta^\star_G}(-1,b) = e^{b-c^\star}G^{-1}(1+o(1)) = \Theta(1/G)\to 0$ 坍缩（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.6]` 核验至 $G=262144$，$\theta^\star_G-\log G=-0.22600$ 精确逼近理论根 $c^\star=-0.22709$）。

**证明.**
**(a)** 注意 $e^\theta\sigma_{\rm log}'(\theta+b)=\frac{e^{-b}}{(1+e^{-\theta-b})^2}\le e^{-b}$（对 $\theta\ge 0$）且 $e^\theta\sigma_{\rm log}'(b-\theta)=\frac{e^{b}}{(1+e^{b-\theta})^2}\le e^b$；同理 $e^{\theta/2}\frac{1}{2\cosh((\theta+b)/2)}=\frac{e^{-b/2}}{1+e^{-\theta-b}}\le e^{-b/2}$ 且 $e^{\theta/2}\frac{1}{2\cosh((b-\theta)/2)}\le e^{b/2}$。在指数矩可积假设下，直接应用 Lebesgue 控制收敛定理即得极限公式；代入高斯矩母函数 $\mathbb E_{\mathcal N(m,s^2)}[e^{\lambda b}]=\exp(\lambda m + \frac12\lambda^2 s^2)$ 与均匀矩母函数 $\mathbb E_{\mathrm{Unif}[m-a,m+a]}[e^{\lambda b}]=e^{\lambda m}\frac{\sinh(\lambda a)}{\lambda a}$ 即得显式相界。在零均值异方差开带内，$\lim_{\theta\to+\infty}e^\theta J'(\theta)<0$ 意味着对大 $\theta$ 有 $J(\theta) > J(+\infty)=\mu_+ \ge \mu_-=J(-\infty)$（设 $\rho<1$），故连续函数 $J$ 必在有限内点达到严格大于 $\mu_+$ 的全局极大。

**(b)(i)** 函数 $u\mapsto \sigma_{\rm log}'(u)=\frac{1}{4\cosh^2(u/2)}$ 与 $u\mapsto \sigma_0(u):=\frac{1}{2\cosh(u/2)}$ 均偶且严格对数凹（$-\frac{\mathrm d^2}{\mathrm du^2}\log\sigma_0(u)=\frac{1}{4\cosh^2(u/2)}>0$）。由 **Prékopa 对数凹卷积定理**，它们与任何对称对数凹概率密度 $\rho$（高斯或均匀）的卷积 $h = \sigma_{\rm log}' * \rho$ 与 $g = \sigma_0 * \rho$ 仍是全实轴上的偶函数且严格对数凹（高斯卷积光滑严格对数凹；均匀卷积 $(\log g)'(\theta)=\frac{\sigma_0(\theta+a)-\sigma_0(\theta-a)}{\int_{\theta-a}^{\theta+a}\sigma_0(u)\,\mathrm du}$ 对 $\theta$ 求导亦由严格对数凹的 Cauchy–Binet / $\mathrm{TP}_2$ 行列式严格为负）。因 $h(-x)=h(x)$，有 $\log\Gamma_{\rm PG}(\theta)=\log h(\theta)-\log h(\theta-B)$；由 $(\log h)'$ 严格递减及 $\theta > \theta-B$（$B>0$），立得 $\frac{\mathrm d}{\mathrm d\theta}\log\Gamma_{\rm PG}(\theta)<0$，同理 $\frac{\mathrm d}{\mathrm d\theta}\log\Gamma_{\rm GRPO}(\theta)<0$。
再证点态序关系 $\Gamma_{\rm PG}(\theta)<\Gamma_{\rm GRPO}(\theta)$（$\forall\theta>B/2$）：定义偶函数 $\delta(\theta):=\log\frac{h(\theta)}{g(\theta)} = \log\mathbb E_{U\sim P_\theta}[\sigma_0(|U|)]$，其中 $P_\theta(\mathrm du):=\frac{\sigma_0(u)\rho(u-\theta)}{g(\theta)}\,\mathrm du$。
- 对高斯密度 $\rho(z)=\frac{1}{\sqrt{2\pi}s}e^{-z^2/(2s^2)}$，求导并按绝对值 $W=|U|>0$ 条件化（利用 $\sigma_0(\pm w)=\sigma_0(w)$）：
  $$
  s^2\delta'(\theta) = \frac{\operatorname{Cov}_{U\sim P_\theta}\bigl(U, \sigma_0(U)\bigr)}{\mathbb E_{U\sim P_\theta}[\sigma_0(U)]}
  = \frac{\operatorname{Cov}_{W=|U|\sim P_\theta}\!\Bigl(W\tanh\!\bigl(\tfrac{\theta W}{s^2}\bigr),\ \tfrac{1}{2\cosh(W/2)}\Bigr)}{\mathbb E_{P_\theta}[\sigma_0(W)]}.
  $$
  当 $\theta>0$ 时，$w\mapsto w\tanh(\theta w/s^2)$ 在 $(0,\infty)$ 上严格递增，而 $w\mapsto\frac{1}{2\cosh(w/2)}$ 在 $(0,\infty)$ 上严格递减，由 **Chebyshev 协方差不等式**立得 $\delta'(\theta)<0$（$\forall\theta>0$）！
- 对均匀密度 $\rho=\frac{1}{2a}\mathbf 1_{[-a,a]}$（及一般对称对数凹 $\mathrm{PF}_2$ 密度），折叠密度 $p_\theta(w)\propto \sigma_0(w)(\rho(w-\theta)+\rho(w+\theta))$ 在 $(0,\infty)\times[0,\infty)$ 上满足严格单调似然比（$\mathrm{TP}_2$，均匀时比值从区间 $[0,|a-\theta|]$ 上的常数 $2$ 跳降到 $[|a-\theta|,a+\theta]$ 上的 $1$ 再降为 $0$），故 $|\theta_2|>|\theta_1|$ 时 $|U|_{\theta_2}$ 严格一阶随机占优 $|U|_{\theta_1}$，对严格减函数 $\sigma_0$ 取期望同样得 $|\theta|\mapsto\delta(|\theta|)$ 严格递减！
对任意 $\theta>\frac{B}{2}$（$B>0$），恒有 $|\theta|^2 - |B-\theta|^2 = 2B(\theta-\frac{B}{2}) > 0 \implies |\theta|>|B-\theta|$，故 $\delta(\theta)<\delta(B-\theta)$，移项即得 $\frac{h(\theta)}{h(B-\theta)} < \frac{g(\theta)}{g(B-\theta)}$！五相相图随之由严格单调函数的唯一求根直接读出。

**(c)** 令 $\theta = \log G + c$（$c\in\mathbb R$）。对固定的 $b$，在正类上有 $1-p_+(b)=1-\sigma_{\rm log}(\log G+c+b) = \frac{e^{-b-c}}{G}+O(G^{-2})$；由二项分布的对称性 $\mathrm{Bin}(G, p)\leftrightarrow G-\mathrm{Bin}(G,1-p)$ 与泊松极限定理（配合二阶矩一致可积性 $\mathbb E_{M\sim\mathrm{Bin}(G,\lambda/G)}[M]=\lambda$），有
$$
\lim_{G\to\infty}\sqrt{G}\,\omega_G(\log G + c + b) = \lim_{G\to\infty}\mathbb E_{K\sim\mathrm{Bin}(G, 1-p_+(b))}\!\left[\sqrt{K\Bigl(1-\frac{K}{G}\Bigr)}\right] = \psi_{\rm Pois}\bigl(e^{-b-c}\bigr).
$$
同理在负类上有 $p_-(b)=\sigma_{\rm log}(b-\log G-c)=\frac{e^{b-c}}{G}+O(G^{-2})$，故 $\lim_{G\to\infty}\sqrt{G}\,\omega_G(b-\log G-c)=\psi_{\rm Pois}(e^{b-c})$。又 $\psi_{\rm Pois}(\lambda)\le \min(\sqrt{\lambda}, \lambda)$（由 Jensen $\mathbb E[\sqrt{M}]\le\sqrt{\lambda}$ 及 $\mathbb E[\sqrt{M}]\le\mathbb E[M]=\lambda$），受 $\max(e^{-b}, e^{-b/2})$ 控制可积，控制收敛给出
$$
\lim_{G\to\infty}\sqrt{G}\,\tilde J_G'(\log G + c) = \mu_+\mathbb E_{\nu_+}\bigl[\psi_{\rm Pois}(e^{-b-c})\bigr] - \mu_-\mathbb E_{\nu_-}\bigl[\psi_{\rm Pois}(e^{b-c})\bigr].
$$
注意 $\psi_{\rm Pois}'(\lambda)=e^{-\lambda}\sum_{m=0}^\infty\frac{\lambda^m}{m!}(\sqrt{m+1}-\sqrt{m})>0$ 严格递增，故上式右端关于 $c\in\mathbb R$ 连续且严格单调（比值严格变化）；当 $c\to-\infty$（$\lambda\to+\infty$，$\psi_{\rm Pois}(\lambda)\sim\sqrt{\lambda}$）时比值趋于 $\rho_{\rm crit}^{\rm GRPO}>\rho$，当 $c\to+\infty$（$\lambda\to 0^+$，$\psi_{\rm Pois}(\lambda)\sim\lambda$）时比值趋于 $\rho_{\rm crit}^{\rm PG}<\rho$。故存在唯一根 $c^\star\in\mathbb R$，由单调函数逆收敛得 $\theta^\star_G - \log G \to c^\star$。$\square$

---

#### 连续跨零特征分布 $\phi(q)\sim\mathcal N(m_\phi, s_\phi^2)$ 的赤道边界层相图与固定有限 $G\ge 4$ 逃逸定理
若特征 $\phi(q)$ 本身在全空间连续变化并光滑穿过零点（无特征间隙），指数衰减律将被宽度为 $O(1/t)$ 的赤道未饱和带取代为幂律渐近，从而揭示出更为惊人的现象：**在连续跨零特征空间上，甚至无需令 $G\to\infty$，固定有限 $G\ge 4$ 的样本标准差 GRPO 亦会一直逃逸至 $+\infty$！**

**定理 29.12（连续跨零特征的 $O(t^{-3})$ 核矩比相图）.** 设一维（或沿射线投影 $X=\langle v,\phi(q)\rangle$）特征-难度对 $(X,B)$ 具有光滑联合密度 $f_{X,B}(x,b)=f_X(x)f_{B\mid X}(b\mid x)$，满足 $f_X(0)>0$，且条件四阶矩及关于 $x$ 的前三阶偏导数对 $(1+b^4)$ 可积（例如 $X\sim\mathcal N(m_\phi, s_\phi^2)$，$B\mid X=x \sim \mathcal N(0, v(x))$，其中方差剖面 $v(x)\in[v_{\min}, v_{\max}]$ 光滑有界）。记偶导核 $K\in\bigl\{\sigma_{\rm log}',\ \omega_G,\ \frac{1}{2\cosh(\cdot/2)}\bigr\}$ 的零阶矩 $M_0(K):=\int_{\mathbb R}K(w)\,\mathrm dw$ 与二阶矩 $M_2(K):=\int_{\mathbb R}w^2 K(w)\,\mathrm dw$。

1. **(a) 赤道边界层两阶幂律渐近展开**：当 $t\to+\infty$ 时，统一成立
   $$
   \mathbb E\bigl[X\,K(tX + B)\bigr] = -\frac{M_0(K)\,f_X(0)}{t^2}\,\mathbb E[B\mid X=0] + \frac{M_0(K)}{t^3}\left[f_X'(0)\!\left(\frac{M_2(K)}{M_0(K)} + v(0)\right) + f_X(0)\,v'(0)\right] + O(t^{-4}),
   $$
   其中 $v(x):=\mathbb E[B^2\mid X=x]$。
2. **(b) 固定有限 $G\ge 4$ 逃逸相带（高斯特征 $X\sim\mathcal N(m_\phi, s_\phi^2),\ m_\phi>0$）**：设赤道零均值 $\mathbb E[B\mid X=0]=0$（使 $O(t^{-2})$ 项精确归零），因 $f_X'(0)=\frac{m_\phi}{s_\phi^2}f_X(0)>0$，定义各估计量的临界赤道方差负斜率阈值：
   $$
   \Lambda_{\rm PG} := \frac{m_\phi}{s_\phi^2}\!\left(\frac{\pi^2}{3} + v(0)\right) < \Lambda_G := \frac{m_\phi}{s_\phi^2}\!\left(\frac{M_{2,G}}{M_{0,G}} + v(0)\right) < \Lambda_{\rm pop} := \frac{m_\phi}{s_\phi^2}\!\left(\pi^2 + v(0)\right)\qquad(\forall G\ge 4).
   $$
   则：
   - 当 $-v'(0) \in (\Lambda_{\rm PG},\, \Lambda_G)$（$G\ge 4$）时：真实目标在大 $t$ 处满足 $J'(t) = -c_{\rm PG}t^{-3}+O(t^{-4})<0$，从而从上方逼近半空间极限 $J(+\infty)=\Phi(m_\phi/s_\phi)>\Phi(-m_\phi/s_\phi)=J(-\infty)$，**必存在有限内点全局极大值 $\theta^\star_J\in\mathbb R$**；与此同时，**population GRPO 与该固定有限 $G$ 的样本标准差 GRPO** 在大 $t$ 处满足 $\tilde J_G'(t) = +c_G t^{-3}+O(t^{-4})>0$（及 $\tilde J_{\rm pop}'(t)=+c_{\rm pop}t^{-3}+O(t^{-4})>0$），驱动参数按幂律 $t(\tau)\sim(4c_G\tau)^{1/4}\to+\infty$ 逃逸，将整个正高斯测度负半轴 $\{X<0\}$（测度 $\Phi(-m_\phi/s_\phi)>0$）的通过率压向零（[`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) `[S4.8]` 在 $G=8$ 上精确复现：$\theta^\star_J=28.123503$，而 $\tilde J_{G=8}'>0$ 于全射线 $[0,\infty)$）！
   - 当 $-v'(0) \in (\Lambda_G,\, \Lambda_{\rm pop})$ 时：固定有限 $G$ 样本标准差恢复有限平衡点，而 population GRPO 独自逃逸至 $+\infty$。
   - 当 $G\in\{2,3\}$ 时：$\Lambda_2=\Lambda_3=\Lambda_{\rm PG}$，固定 $G\in\{2,3\}$ 逃逸带宽度严格为零（与定理 29.10(a) 全局免疫一致）。

**证明.**
作积分变量代换 $w = t x + b \iff x = \frac{w-b}{t}$（$\mathrm dx = \frac{\mathrm dw}{t}$）：
$$
\mathbb E\bigl[X\,K(tX+B)\bigr] = \frac{1}{t^2}\iint_{\mathbb R^2}(w-b)\,K(w)\,f_{X,B}\!\left(\frac{w-b}{t},\,b\right)\mathrm dw\,\mathrm db.
$$
对光滑密度 $x\mapsto f_{X,B}(x,b)$ 在 $x=0$ 处作带积分余项的二阶 Taylor 展开：
$$
f_{X,B}\!\left(\frac{w-b}{t},\,b\right) = f_{X,B}(0,b) + \frac{w-b}{t}\,\partial_x f_{X,B}(0,b) + \frac{(w-b)^2}{t^2}\int_0^1 (1-s)\,\partial_x^2 f_{X,B}\!\left(\frac{s(w-b)}{t},\,b\right)\mathrm ds.
$$
因 $K(w)$ 为指数衰减偶函数，有 $\int_{\mathbb R}K(w)\,\mathrm dw=M_0(K)$、$\int_{\mathbb R}w K(w)\,\mathrm dw=0$、$\int_{\mathbb R}w^2 K(w)\,\mathrm dw=M_2(K)$。逐项先对 $w$ 积分再对 $b$ 积分：
- 首项：$\int_{\mathbb R}(w-b)K(w)\,\mathrm dw = -b M_0(K)$，对 $b$ 积分得 $-M_0(K)\int_{\mathbb R}b f_{X,B}(0,b)\,\mathrm db = -M_0(K)f_X(0)\mathbb E[B\mid X=0]$；
- 次项：$\int_{\mathbb R}(w-b)^2 K(w)\,\mathrm dw = M_2(K) + b^2 M_0(K)$，对 $b$ 积分并利用边缘关系 $\int_{\mathbb R}\partial_x f_{X,B}(0,b)\,\mathrm db = f_X'(0)$ 与 $\int_{\mathbb R}b^2\partial_x f_{X,B}(0,b)\,\mathrm db = \frac{\mathrm d}{\mathrm dx}\big|_{x=0}(f_X(x)v(x)) = f_X'(0)v(0)+f_X(0)v'(0)$，恰好给出 $t^{-3}$ 系数；
- 余项：由 $|(w-b)^3|\le 4(|w|^3+|b|^3)$、$K(w)$ 指数衰减以及 $\sup_{u}|\partial_x^2 f_{X,B}(u,b)|$（或卷积控制）对 $(1+|b|^3)$ 的可积性，余项严格为 $O(t^{-4})$。
最后在 $-v'(0)\in(\Lambda_{\rm PG},\Lambda_G)$ 下，对 $J(t)$ 从 $t$ 到 $+\infty$ 积分 $J'(u)=-c_{\rm PG}u^{-3}+O(u^{-4})$（$c_{\rm PG}>0$），得 $J(t) = J(+\infty) + \frac{c_{\rm PG}}{2t^2} + O(t^{-3}) > J(+\infty) > J(-\infty)$，由定理 29.10(b) 立得有限内点全局极大解存在性；而 $\dot\theta = \tilde J_G'(\theta)\sim c_G\theta^{-3}>0$（一旦在有界区间上亦无零点，或从大初值出发）积分即得 $\frac14\theta(\tau)^4\sim c_G\tau\implies\theta(\tau)\to+\infty$。$\square$

---

## 29.4 机器核验摘要（源自 [`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out) 逐字数据）

同目录验证脚本 [[`experiments/r37_infinite_sign_law_iff.py`](../experiments/r37_infinite_sign_law_iff.py)](./verify_p1.py) 对本文全部核心定理完成了独立符号证明与高精度数值校验（运行返回码 `0`）：

| 模块编号 | 检验定理 / 性质 | 核心核验结果（摘自 [`experiments/r37_infinite_sign_law_iff.out`](../experiments/r37_infinite_sign_law_iff.out)） |
| :--- | :--- | :--- |
| `[S1.1]` | 无界正尺度双曲极化恒等式 | `sympy` 符号化简残差严格为 `0` |
| `[S1.2]` | 连续 $\mathrm{Beta}(2,3)$ 上下文 + 32 维 Hilbert 算子符号律与协方差恒等式 | $Q_{\rm direct}=-0.013251057782$，核重积分误差 $2.08\times 10^{-17}$，协方差分解误差 $1.32\times 10^{-16}$ |
| `[S1.3]` | 同向梯度下带号 PSD 判据失效反例（命题 29.4(2)(iii)） | $u_1=u_2,\ \sigma=(1,4)$ 时 $\lambda_{\min}(S)=-0.415476<0$（尽管一切概率分布 $Q>0$） |
| `[S1.4]` | 连续状态结局奖励 MDP 转移消去与跨步共享参数鞅 Fisher 分解 | $\|\mathbb E[S^{\rm tr}]\|=3.74\times 10^{-16}$，交叉步 $\|\mathbb E[S_0 S_1^\top]\|=2.79\times 10^{-17}$，$\|F^{\rm tr}-\sum\mathbb E[F_t]\|=5.72\times 10^{-15}$ |
| `[S1.5]` | 折扣 MDP（$|r(s,a)|\le 1$）Bellman 诱导尺度异质与算子符号律 | 活跃态标准差 $[0.8165, 0.8165, 8.1650]$，$\dot J_\gamma=-0.08808929<0$，算子公式误差 $3.33\times 10^{-13}$ |
| `[S1.6]` | $|\mathcal Q|$-无关 CV 界紧性与高斯 ReLU 精确变分阈值（定理 29.5） | 连续偏态族临界值 $\tau_{\rm bound}=0.264575$，在 $\mathrm{CV}=0.284575$（$\min\sigma=0.7490>0$）实现 $Q/\kappa_G=-6.80\times 10^{-3}<0$；高斯 $Y\sim\mathcal N(0.5,1)$ 精确 ReLU 阈值 $\tau_{\rm crit}=0.50161480 > 0.5$ |
| `[S2.1–S2.3]` | 最小有限见证 $K_{\min}(d)=d+1$ 与 LP 极点约化（定理 29.7） | $d=2..5$ 在 $\kappa=5<\kappa_{\rm crit}(d)$ 下 $Q_{d+1}<0$ 且一切 $\le d$ 点子集 $\min Q \ge +0.0222>0$；$N=200$ 稠密点云经单次 LP 极点全部精确压至 $\le d+1$ 点 |
| `[S3.1–S3.2]` | 先验圆锥张角紧阈值 $\tan\alpha \le \frac{\sqrt\kappa+1}{\sqrt\kappa-1}$（定理 29.8(c)） | `sympy` 因式分解验证平方非负；$\kappa=9$（$\tan_{\rm crit}=2$）在 $1.95/2.05$ 两侧精确正负变号 |
| `[S3.3]` | 纯先验射线渐近符号律（定理 29.9，连续 $q\sim\mathrm{Unif}[0,1]$） | 纯先验系数 $-0.41521481$，$t=18$ 时 $e^{1.5t}Q(tv)/\kappa_G = -0.41521487$（相对误差 $1.4\times 10^{-7}$） |
| `[S4.1–S4.2]` | 二值样本 std 的 $G\in\{2,3\}$ 免疫与 $G=4$ 畸变起点（定理 29.10(a)） | `sympy` 精确证明 $\omega_2=p(1-p),\ \omega_3=\sqrt{2}p(1-p)$，$\omega_4=\sqrt{3}q-(2\sqrt{3}-3)q^2$ |
| `[S4.3–S4.5]` | 连续同方差/零均值异方差高斯与连续均匀坍缩相图（定理 29.11） | 三类连续上下文族均满足 $J(\theta^\star_J)>\mu_+$ 而全实轴 $\min_\theta\tilde J_{\rm pop}'>0$（单调逃逸至 $+\infty$） |
| `[S4.6]` | 有限 $G$ 样本 std 的 $\theta^\star_G=\log G+c^\star$ 泊松标度律（定理 29.11(c)） | 理论根 $c^\star=-0.22709233$；$G=262144$ 时 $\theta^\star_G-\log G=-0.22600381$（$O(1/G)$ 收敛） |
| `[S4.7–S4.8]` | 连续跨零高斯特征下固定有限 $G=8$ 样本 std 逃逸（定理 29.12） | $\theta^\star_J=28.123503$（$J^\star>J(+\infty)$），而固定 $G=8$ 在全正半轴 $\tilde J_{G=8}'>0$ 逃逸至 $+\infty$ |

---

## 29.5 本文件**不**声称的内容

1. **折扣 MDP 符号律是瞬时精确而非全局自治保守流**：定理 29.3 严格证明了在任意参数 $\theta$ 处 $\dot J_\gamma(\theta)$ 等于访问测度 $d_{\pi_\theta}^\gamma$ 上的积分算子二次型；由于 $d_{\pi_\theta}^\gamma$ 与 $Q^{\pi_\theta}$ 随 $\theta$ 演化，即便在二值即时奖励下，折扣 MDP 的逐状态优势归一化流一般也不是保守梯度场。
2. **定理 29.5(a) 的算子范数 CV 界是通用充分条件，仅在定理 29.5(b)(iii) 条件下对固定方向分布充要**：当方向分布仅向正向偏斜（如 $\mu(\{\langle u_q,\bar u\rangle_P<0\})=0$）时，$\tau_{\rm crit}(u_\cdot,\mu)=+\infty$，此时任何正尺度剖面均不会引发反学习；固定方向分布下的精确充要阈值由定理 29.5(b)(ii) 的唯一 ReLU 根 $\lambda_\star$ 给出。
3. **定理 29.6(5) 的零对偶间隙需要内点或有限维限制**：在无穷维 Hilbert 空间 $\mathcal H$ 中，由于有界闭凸集可能具有空内部（$\operatorname{int}\mathcal V_{\rm conv}=\emptyset$），无附加正则条件时强对偶需允许渐近超平面序列；在任意有限有效秩 $r_{\rm eff}<\infty$ 的相对内部 $\operatorname{ri}(\mathcal V_{\rm conv})$ 上则严格达到零对偶间隙。
4. **$G\in\{2,3\}$ 样本标准差免疫严格限定于纯二值 $\{0,1\}$ 奖励与 $\delta=0$**：一旦奖励至少取三个不同值（多级 rubric），`proof/15` 定理 15.8 与 `proof/24` 定理 24.3(c) 已证明 $G=3$ 即可出现样本 std 与 population std 的符号反转；而若引入正平滑常数 $\delta>0$，$w_q=1/(\hat s_q+\delta)$ 在不同难度下亦不再共享同一重标定比例。
