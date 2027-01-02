# 30. 有限 $G$ 样本 Std 随机动力学正向主定理：无限上下文普适证伪、零噪声地板非渐近双侧 $\Theta(n^{-1})$ 包络与连续间隔速率谱

> **定位与关系说明**：本文档针对 [`grpo-convergence-dynamics`](../../grpo-convergence-dynamics) 第三部分（`goal/report.md`、`goal/proof/w2.md`、`goal/proof/w3.md`、`goal/proof/w4-c2-extensions.md`、`proof/25`、`proof/27`、`proof/28`）完成从**反面证伪 $t^{-2}$** 到**纯先验假设下的正向非渐近收敛理论与无限上下文空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 推广**的全面升级（日期：2026-12-04，未对原仓库任何文件做修改）。
>
> **纯理论与机器可复核声明**：所有引理、定理与推论均给出无循环假设的完整严格解析证明；文中出现的每一个数值验证结果均由 [[`experiments/r38_positive_stochastic_rates.py`](../experiments/r38_positive_stochastic_rates.py)](verify_p2.py) 确定性生成并逐字存档于 [[`experiments/r38_positive_stochastic_rates.out`](../experiments/r38_positive_stochastic_rates.out)](verify_p2.out)（`EXIT 0`）。

---

## 30.0 无限上下文空间小批量随机 GRPO 统一模型与原第三部分的理论缺口

### 0.1 无限上下文空间小批量（Minibatch $B$）GRPO 模型

设 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为任意可测上下文（prompt）概率空间（允许基数 $|\mathcal Q|=\infty$，含连续流形、非紧支集或原子–连续混合测度）。对每个上下文 $q\in\mathcal Q$：

1. **动作空间与有界奖励**：可测动作空间 $\mathcal A_q$（至少含两个动作，允许 $|\mathcal A_q|$ 任意大或可数无穷），有界奖励函数 $r_q:\mathcal A_q\to[-R_{\max},R_{\max}]$。固定目标动作 $a_q^\star\in\mathcal A_q$，记非目标动作集 $B_q:=\mathcal A_q\setminus\{a_q^\star\}$，奖励间隔 $\Delta_{q,b}:=r_q(a_q^\star)-r_q(b)$（当 $a_q^\star$ 为唯一最优动作时，记先验正间隔界 $0<\Delta_{\min}\le\Delta_{q,b}\le\Delta_{\max}\le 2R_{\max}$）。
2. **参数化条件策略与总体残差**：参数 $\theta\in\mathbb R^d$ 驱动平滑条件策略 $\pi_\theta(\cdot\mid q)$，核心结构类为**上下文线性 Softmax**
   $$
   \pi_\theta(a\mid q)=\frac{\exp\bigl(\langle\theta,\phi(q,a)\rangle+b_{q,a}\bigr)}{\sum_{a'\in\mathcal A_q}\exp\bigl(\langle\theta,\phi(q,a')\rangle+b_{q,a'}\bigr)},\qquad \sup_{q\in\mathcal Q,a\in\mathcal A_q}\|\phi(q,a)\|_2\le B_\phi<\infty,
   $$
   其 score 向量为 $S_q(a;\theta):=\nabla_\theta\log\pi_\theta(a\mid q)=\phi(q,a)-\mathbb E_{a'\sim\pi_\theta(\cdot\mid q)}[\phi(q,a')]$，特征差向量为 $\psi_{q,b}:=\phi(q,a_q^\star)-\phi(q,b)$（满足 $\|\psi_{q,b}\|_2\le 2B_\phi$）。定义单上下文残差、横截分布、**总体平均残差**与混合期望回报：
   $$
   \varepsilon_q(\theta):=1-\pi_\theta(a_q^\star\mid q)\in(0,1),\qquad
   y_{q,b}(\theta):=\frac{\pi_\theta(b\mid q)}{\varepsilon_q(\theta)}\ (b\in B_q),\qquad
   \bar\psi_q(\theta):=\sum_{b\in B_q}y_{q,b}(\theta)\psi_{q,b},
   $$
   $$
   \bar\varepsilon(\theta):=\int_{\mathcal Q}\varepsilon_q(\theta)\,\mathrm d\mu(q)=\int_{\mathcal Q}\bigl(1-\pi_\theta(a_q^\star\mid q)\bigr)\,\mathrm d\mu(q),\qquad
   J(\theta):=\int_{\mathcal Q}\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[r_q(a)]\,\mathrm d\mu(q).
   $$
   记 $J^\star:=\int_{\mathcal Q}r_q(a_q^\star)\,\mathrm d\mu(q)$。当 $0<\Delta_{\min}\le\Delta_{q,b}\le\Delta_{\max}$ 时，逐点精确成立双侧次优性夹逼：
   $$
   \Delta_{\min}\,\bar\varepsilon(\theta)\;\le\;J^\star-J(\theta)=\int_{\mathcal Q}\sum_{b\in B_q}\pi_\theta(b\mid q)\Delta_{q,b}\,\mathrm d\mu(q)\;\le\;\Delta_{\max}\,\bar\varepsilon(\theta).
   $$
3. **小批量 $(B,G)$ 随机梯度估计与无记忆预条件递推**：设自然滤流 $\mathcal F_n:=\sigma(\theta_0,\xi_0,\dots,\xi_{n-1})$。在第 $n\ge 0$ 步，条件于 $\mathcal F_n$：
   - 独立同分布抽取 $B\ge 1$ 个上下文 $q_{n,1},\dots,q_{n,B}\stackrel{\mathrm{i.i.d.}}{\sim}\mu$；
   - 对每个 $m\in\{1,\dots,B\}$，条件独立抽取群组动作 $a_{n,m,1},\dots,a_{n,m,G}\stackrel{\mathrm{i.i.d.}}{\sim}\pi_{\theta_n}(\cdot\mid q_{n,m})$（$G\ge 2$）；
   - 记 $R_{n,m,i}:=r_{q_{n,m}}(a_{n,m,i})$，群组均值 $\bar R_{n,m}:=\frac1G\sum_{i=1}^G R_{n,m,i}$，群组经验标准差 $s_{n,m}:=\bigl(\frac1G\sum_{i=1}^G(R_{n,m,i}-\bar R_{n,m})^2\bigr)^{1/2}$；
   - 构造小批量归一化策略梯度估计量与无记忆对称半正定（PSD）预条件参数更新：
     $$
     \hat g_n:=\frac{1}{B}\sum_{m=1}^B\hat g_{n,m},\qquad
     \hat g_{n,m}:=\frac{w_{n,m}}{G}\sum_{i=1}^G\bigl(R_{n,m,i}-\bar R_{n,m}\bigr)\,S_{q_{n,m}}\bigl(a_{n,m,i};\theta_n\bigr),\qquad
     \theta_{n+1}=\theta_n+\eta_n P_n\hat g_n,
     $$
     其中 $P_n=P(\theta_n)\in\mathbb S_+^d$ 为 $\mathcal F_n$-可测预条件矩阵（正定情形满足 $p_- I_d\preceq P_n\preceq p_+ I_d$，$0<p_-\le p_+<\infty$；简记 $\bar\varepsilon_n:=\bar\varepsilon(\theta_n)$）。两类标准差权重分别为：
     - **总体 std `(P)`**：$w_{n,m}=1/\sigma_{q_{n,m}}(\theta_n)$（或带步长稳定化 $1/(\sigma_{q_{n,m}}(\theta_n)+\delta_n)$），其中 $\sigma_q(\theta):=\operatorname{sd}_{\pi_\theta(\cdot\mid q)}(r_q)$；
     - **样本 std `(S)`**（含实用平滑常数 $\delta\ge 0$）：$w_{n,m}=1/(s_{n,m}+\delta)$（或 $1/\sqrt{s_{n,m}^2+\delta^2}$），约定 $s_{n,m}=0\implies\hat g_{n,m}=0$（注意当群组内奖励全相等时分子 $R_{n,m,i}-\bar R_{n,m}\equiv 0$，即便 $\delta>0$ 亦有 $\hat g_{n,m}\equiv 0$）。

### 0.2 原仓库第三部分的三个核心缺口

审视原仓库 `goal/proof/w2.md`、`w3.md`、`w4-c2-extensions.md` 与 `proof/27`：
1. **有限提示基数依赖**：定理 W4.1 与推论 W4.1a 的冻结界为 $\mathbb P(\tau_n<2n\mid\mathcal F_n)\le nKG\varepsilon_{\max,n}$，一旦上下文空间 $|\mathcal Q|=\infty$（即 $K=\infty$）或重尾边缘导致 $\sup_{q\in\mathcal Q}\varepsilon_q(\theta_n)=\Theta(1)$，该上界退化为 $+\infty$ 而完全失效。
2. **缺乏离散随机链的正向非渐近收敛上界**：定理 W3.2′ 仅对 $Y_n=1/\varepsilon_n$ 证明上界 $\mathbb E[Y_n]\le Y_0+C\eta n$（从而只给出 $\varepsilon_n$ 的**下界**以证伪 $t^{-2}$）；引理 W2.5′ 与定理 27.3 仅在中间轨迹假设 `(H1)-(H3')` 下给出首次到达饱和阈值 $\rho\ge C_{\rm sat}\eta^2$ 的停时上界，从未建立固定步长 $\eta>0$ 下实际误差 $\mathbb E[\bar\varepsilon_n]$ 或值次优性 $\mathbb E[J^\star-J(\theta_n)]$ 收敛到零的正向非渐近上界。
3. **无穷维连续上下文的新物理机制尚未触及**：有限池 $K<\infty$ 只能产生最慢离散间隔 $\gamma_{\min}>0$；真实无限上下文空间 $(\mathcal Q,\mu)$ 中连续消失的边界密度与无正间隔下界（$\gamma_{\min}=0$ Tsybakov 尾）会彻底改写 `(P)` 与 `(S)` 的渐近与随机收敛阶。

下文分三节逐一严格解决上述全部问题。

---

## 30.1 无限上下文空间小批量 GRPO 下 $\alpha>1$ 律的普适不可能性（升级定理 W4.1）

我们先利用幂函数 $u\mapsto u^G$ 在 $[0,1]$ 上的凸性建立一个**既不依赖上下文基数 $|\mathcal Q|$、也不要求一致小上确界 $\sup_q\varepsilon_q(\theta)$** 的单步全同冻结下界。

**引理 30.1（独立于 $|\mathcal Q|$ 的 Jensen–Bernoulli 全同群组冻结下界）.**
设 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为任意概率空间，$B\ge 1, G\ge 2$。对任意给定参数 $\theta$，记单步小批量全部 $B\times G$ 个采样动作均命中各自上下文目标动作的事件为
$$
\mathcal F_{\rm frz}(\theta):=\bigcap_{m=1}^B\bigcap_{i=1}^G\bigl\{a_{m,i}=a_{q_m}^\star\bigr\}.
$$
则无条件精确成立：
$$
\mathbb P\bigl(\mathcal F_{\rm frz}(\theta)\bigr)=\left(\int_{\mathcal Q}\bigl(1-\varepsilon_q(\theta)\bigr)^G\,\mathrm d\mu(q)\right)^B \;\ge\; \bigl(1-\bar\varepsilon(\theta)\bigr)^{BG} \;\ge\; 1 - BG\,\bar\varepsilon(\theta).
$$

**证明**：对单个抽取上下文 $q\sim\mu$，条件于 $q$ 时 $G$ 个独立动作全取 $a_q^\star$ 的条件概率为 $(1-\varepsilon_q(\theta))^G$。对 $q\sim\mu$ 求全期望得单组命中率
$$
p_\star(\theta):=\mathbb P_{q\sim\mu,\,a_{1:G}\sim\pi_\theta(\cdot\mid q)^{\otimes G}}\bigl(a_1=\dots=a_G=a_q^\star\bigr)=\mathbb E_{q\sim\mu}\bigl[(1-\varepsilon_q(\theta))^G\bigr].
$$
由于对一切 $G\ge 2$，函数 $\varphi(u):=u^G$ 在 $[0,1]$ 上二阶导数 $\varphi''(u)=G(G-1)u^{G-2}\ge 0$ 恒成立，故 $\varphi$ 为凸函数。将概率测度 $\mu$ 上的 Jensen 不等式作用于随机变量 $U(q):=1-\varepsilon_q(\theta)\in[0,1]$（其期望为 $\mathbb E_\mu[U]=1-\bar\varepsilon(\theta)$），得
$$
p_\star(\theta)\;\ge\;\varphi\bigl(\mathbb E_\mu[1-\varepsilon_q(\theta)]\bigr)=\bigl(1-\bar\varepsilon(\theta)\bigr)^G.
$$
再由小批量内 $B$ 个上下文及其动作群组的条件独立性，并结合 $x=\bar\varepsilon(\theta)\in[0,1]$、整数 $m=BG\ge 2$ 上的 Bernoulli 不等式 $(1-x)^m\ge 1-mx$，立即得到
$$
\mathbb P\bigl(\mathcal F_{\rm frz}(\theta)\bigr)=\bigl(p_\star(\theta)\bigr)^B\;\ge\;\bigl((1-\bar\varepsilon(\theta))^G\bigr)^B=\bigl(1-\bar\varepsilon(\theta)\bigr)^{BG}\;\ge\;1-BG\,\bar\varepsilon(\theta).\qquad\square
$$

**定理 30.2（无限上下文空间小批量 GRPO 下 $\alpha>1$ 律的普适不可能性）.**
设 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为**任意**（有限、可数无穷或不可数无穷）上下文概率空间，$\Theta$ 为任意参数空间，固定任意步长 $\eta>0$、有限小批量大小 $B\ge 1$、有限群组大小 $G\ge 2$。设离散时间随机过程 $(\theta_n)_{n\ge 0}$ 由任意满足**无记忆全同冻结性质**的更新规则生成——即在事件 $\mathcal F_{{\rm frz},n}:=\bigcap_{m=1}^B\bigcap_{i=1}^G\{a_{n,m,i}=a_{q_{n,m}}^\star\}$ 上群组内部优势恒为零从而参数更新满足 $\theta_{n+1}=\theta_n$（涵盖总体 std `(P)`、样本 std `(S)`、任意平滑 $\delta\ge 0$、组内对称 PPO 裁剪、以及 SGD / NPG / 无动量对角 RMSProp 或 AdaGrad 等一切无记忆预条件更新 $\theta_{n+1}=\theta_n+\eta P_n\hat g_n$）。

则对**一切指数 $\alpha>1$**（特别地包含理想连续流吹起律 $\alpha=2$，即 $t^{-2}$ 律），**不存在**任何取值为正有限数的随机变量 $Z$（满足 $\mathbb P(0<Z<\infty)=1$，特别地不存在任何正有限常数 $c\in(0,\infty)$），使得总体平均残差满足
$$
\bar\varepsilon(\theta_n)\,n^\alpha \xrightarrow[n\to\infty]{d} Z.
$$
进一步地，若奖励满足 $r_q(a_q^\star)-r_q(b)\ge\Delta_{\min}>0$（$\forall q\in\mathcal Q, b\in B_q$），则对一切 $\alpha>1$，缩放次优性差距 $\bigl(J^\star-J(\theta_n)\bigr)n^\alpha$ 同样不可能依分布收敛到任何 $(0,\infty)$-取值随机变量。

**证明**：用反证法。假设存在某个 $\alpha>1$ 及满足 $\mathbb P(0<Z<\infty)=1$ 的随机变量 $Z$，使得 $X_n:=\bar\varepsilon_n n^\alpha\xrightarrow{d}Z$（简记 $\bar\varepsilon_n:=\bar\varepsilon(\theta_n)$）。

1. **停时构造与双倍时间窗口冻结界**：任取 $Z$ 的分布函数连续点 $M>0$，定义 $\mathcal F_n$-可测截断事件 $E_{n,M}:=\{X_n\le M\}=\{\bar\varepsilon_n\le M n^{-\alpha}\}$，以及自时刻 $n$ 起的首次非全目标采样停时
   $$
   \tau_n:=\inf\bigl\{i\ge n:\ \mathcal F_{{\rm frz},i}^c\text{ 发生}\bigr\}.
   $$
   根据无记忆全同冻结性质，对每个 $i\ge n$，在 $\mathcal F_{{\rm frz},i}$ 上有 $\theta_{i+1}=\theta_n$（归纳地由 $\{\tau_n>i\}$ 推出 $\theta_{i+1}=\theta_i=\dots=\theta_n$）。特别地，在事件 $\{\tau_n\ge 2n\}$ 上必有 $\theta_{2n}=\theta_n$，从而 $\bar\varepsilon_{2n}=\bar\varepsilon_n$。

2. **与 $|\mathcal Q|$ 无关的条件逃逸概率求和**：对每个 $i\in\{n,n+1,\dots,2n-1\}$，事件 $\{\tau_n\ge i\}=\bigcap_{j=n}^{i-1}\mathcal F_{{\rm frz},j}\in\mathcal F_i$，且在该事件上 $\theta_i=\theta_n$（故 $\bar\varepsilon_i=\bar\varepsilon_n$）。由 Markov 性与引理 30.1：
   $$
   \mathbb P(\tau_n=i\mid\mathcal F_i)=\mathbf 1_{\{\tau_n\ge i\}}\,\mathbb P\bigl(\mathcal F_{{\rm frz},i}^c\mid\mathcal F_i\bigr)\le\mathbf 1_{\{\tau_n\ge i\}}\,BG\,\bar\varepsilon_i=\mathbf 1_{\{\tau_n\ge i\}}\,BG\,\bar\varepsilon_n\le BG\,\bar\varepsilon_n.
   $$
   两端取关于 $\mathcal F_n$ 的条件期望并对 $i=n,\dots,2n-1$ 求和，得
   $$
   \mathbb P(\tau_n<2n\mid\mathcal F_n)=\sum_{i=n}^{2n-1}\mathbb P(\tau_n=i\mid\mathcal F_n)\le n\,BG\,\bar\varepsilon_n.
   $$
   利用 $\{\bar\varepsilon_{2n}\ne\bar\varepsilon_n\}\subseteq\{\tau_n<2n\}$ 在 $E_{n,M}$ 与 $E_{n,M}^c$ 上分解全概率：
   $$
   \mathbb P(\bar\varepsilon_{2n}\ne\bar\varepsilon_n)\le\mathbb P(E_{n,M}^c)+\mathbb E\bigl[\mathbf 1_{E_{n,M}}\mathbb P(\tau_n<2n\mid\mathcal F_n)\bigr]\le\mathbb P(X_n>M)+BGM\,n^{1-\alpha}.
   $$

3. **尺度自相似矛盾**：因为 $\alpha>1$，当 $n\to\infty$ 时 $BGM\,n^{1-\alpha}\to 0$；又 $M$ 是 $Z$ 的连续点，由 Portmanteau 定理得 $\limsup_{n\to\infty}\mathbb P(\bar\varepsilon_{2n}\ne\bar\varepsilon_n)\le\mathbb P(Z>M)$。令 $M\to+\infty$（沿分布连续点列，利用 $\mathbb P(Z<\infty)=1$）即得
   $$
   \lim_{n\to\infty}\mathbb P(\bar\varepsilon_{2n}=\bar\varepsilon_n)=1.
   $$
   在事件 $\{\bar\varepsilon_{2n}=\bar\varepsilon_n\}$ 上恒有 $X_{2n}=\bar\varepsilon_{2n}(2n)^\alpha=2^\alpha\bar\varepsilon_n n^\alpha=2^\alpha X_n$，故 $X_{2n}-2^\alpha X_n\xrightarrow{P}0$。由 Slutsky 定理 $X_{2n}\xrightarrow{d}2^\alpha Z$；但 $(X_{2n})$ 同时是收敛序列 $(X_n)$ 的子列，故 $X_{2n}\xrightarrow{d}Z$。弱极限唯一性迫使 $Z\stackrel{d}{=}2^\alpha Z$。因 $\alpha>1\implies 2^\alpha>1$，对任意 $z>0$ 迭代 $k$ 次得
   $$
   \mathbb P(Z>z)=\mathbb P\bigl(Z>2^{-k\alpha}z\bigr)\xrightarrow[k\to\infty]{}\mathbb P(Z>0)=1,
   $$
   即 $\mathbb P(Z=\infty)=1$，与 $\mathbb P(0<Z<\infty)=1$ 矛盾！

4. **次优性差距推论**：若 $\Delta_{q,b}\ge\Delta_{\min}>0$，假设 $\tilde X_n:=(J^\star-J(\theta_n))n^\alpha\xrightarrow{d}\tilde Z\in(0,\infty)$。由 $\bar\varepsilon_n\le\Delta_{\min}^{-1}(J^\star-J(\theta_n))$，在 $\{\tilde X_n\le M\}$ 上有 $\bar\varepsilon_n\le (M/\Delta_{\min})n^{-\alpha}$，完全相同的停时估计给出 $\mathbb P(\theta_{2n}=\theta_n)\to 1$，从而 $\mathbb P(J(\theta_{2n})=J(\theta_n))=1+o(1)$，推出 $\tilde X_{2n}-2^\alpha\tilde X_n\xrightarrow{P}0$ 及 $\tilde Z\stackrel{d}{=}2^\alpha\tilde Z$，矛盾。$\square$

> **注 1.3（对定理 W4.1 / W4.1a 的双重本质提升与数值核验）**：
> 1. 原定理 W4.1a 需要 $\max_{q=1,\dots,K}\varepsilon_q(\theta_n)\to 0$ 且乘因子 $K$；引理 30.1 与定理 30.2 仅依赖积分均值 $\bar\varepsilon_n$ 与小批量积 $BG$，即使在 $\mathcal Q=[0,1]$ 上令 $\gamma(q)=q^2$（在 $q=0$ 处恒有 $\varepsilon_0(\theta_n)=0.5$，从而 $|\mathcal Q|=\infty$ 且 $\sup_q\varepsilon_q\equiv 0.5$ 不趋于零），定理 30.2 依然严格生效！
> 2. **机器核验（[`experiments/r38_positive_stochastic_rates.out`](../experiments/r38_positive_stochastic_rates.out) §S1）**：在 2,000 组含连续 Tsybakov 尾与双峰重尾（1,334 组满足 $\sup_q\varepsilon_q=\Theta(1)$）的无限上下文分布上，$\min\bigl(p_{\rm frz}-(1-\bar\varepsilon)^{BG}\bigr)=5.432\times 10^{-6}\ge 0$、$\min\bigl((1-\bar\varepsilon)^{BG}-(1-BG\bar\varepsilon)\bigr)=2.239\times 10^{-8}\ge 0$（0 例违背）；在 $\gamma(q)=q^2, R=50, B=2, G=4$ 见证上，原 W4.1 界为 $+\infty$，而引理 30.1 给出精确冻结率 $0.678662\ge 1-BG\bar\varepsilon=0.393498$；在 $[n,2n]$ 窗口（$n=100,400,1600$，$\bar\varepsilon_n=2/n^2$）上实测 $\mathbb P(\bar\varepsilon_{2n}=\bar\varepsilon_n)=0.8580, 0.9530, 0.9890\to 1$。

---

## 30.2 核心正向主定理一：有限 $G$ 样本 Std 固定步长下的非渐近双侧 $\Theta\bigl(1/(\eta\sqrt{G-1}\,n)\bigr)$ 包络与零噪声地板定理

本节揭示样本 std `(S)` 与总体 std `(P)` 在离散时间随机边界动力学上的**本质反转**：在连续时间理想流（$\eta\to 0$）中，`(P)` 以 $t^{-2}$ 快于 `(S)` 的 $t^{-1}$；但在**任何固定正步长 $\eta>0$ 的真实随机算法**中，`(P)` 被非消失的 $\Theta(1/(BG))$ 采样噪声卡在非零噪声地板上无法收敛到零，而 `(S)` 凭借全同组精确归零使二阶 Itô/Taylor 扩散项与一阶负漂移**同阶配平为 $\bar\varepsilon^2$**，从而在固定步长下彻底消除噪声地板，实现全局直至 $\bar\varepsilon\to 0$ 的精确 $\Theta(1/n)$ 收敛！

### 2.1 边界二阶几何、`(S)` 与 `(P)` 的随机反转引理

记正定预条件 $P\in\mathbb S_{++}^d$ 诱导的内积 $\langle u,v\rangle_P:=u^\top Pv$ 与范数 $\|u\|_P:=\sqrt{\langle u,u\rangle_P}$（若 $P_n=P(\theta_n)$ 随状态变化且 $p_- I_d\preceq P_n\preceq p_+ I_d$，只需将下文 $D_\psi$ 取为 $2B_\phi\sqrt{p_+}$，全部推导逐字成立）。记先验特征差上界
$$
D_\psi:=\sup_{q\in\mathcal Q,\,b\in B_q}\|\psi_{q,b}\|_P\;\le\;2B_\phi\sqrt{p_+}<\infty.
$$

**引理 30.3（残差函数的精确全局 Hessian 恒等式与二阶积分余项界）.**
对上下文线性 Softmax 策略，在**整个参数空间 $\theta\in\mathbb R^d$** 上（无需任何 $\varepsilon_q\to 0$ 渐近假设）逐点精确成立：

1. **一阶与对数梯度恒等式**：
   $$
   \nabla_\theta\varepsilon_q(\theta)=-(1-\varepsilon_q(\theta))\varepsilon_q(\theta)\,\bar\psi_q(\theta),\qquad
   \nabla_\theta\log\varepsilon_q(\theta)=-(1-\varepsilon_q(\theta))\,\bar\psi_q(\theta),
   $$
   且条件 Fisher 矩阵 $F_q(\theta):=\mathbb E_{a\sim\pi_\theta(\cdot\mid q)}[S_q(a;\theta)S_q(a;\theta)^\top]$ 精确等于
   $$
   F_q(\theta)=\varepsilon_q(\theta)\sum_{b\in B_q}y_{q,b}(\theta)\,\psi_{q,b}\psi_{q,b}^\top - \varepsilon_q(\theta)^2\,\bar\psi_q(\theta)\bar\psi_q(\theta)^\top.
   $$
2. **精确 Hessian 恒等式与全局 $O(\bar\varepsilon)$ 算子界**：
   $$
   \nabla_\theta^2\varepsilon_q(\theta)=\bigl(1-\varepsilon_q(\theta)\bigr)\varepsilon_q(\theta)\left(\sum_{b\in B_q}y_{q,b}(\theta)\,\psi_{q,b}\psi_{q,b}^\top - 2\varepsilon_q(\theta)\,\bar\psi_q(\theta)\bar\psi_q(\theta)^\top\right).
   $$
   对任意向量 $v\in\mathbb R^d$，有 $\bigl|(Pv)^\top\nabla_\theta^2\varepsilon_q(\theta)(Pv)\bigr|\le D_\psi^2(1-\varepsilon_q(\theta))\varepsilon_q(\theta)\|v\|_P^2\le D_\psi^2\varepsilon_q(\theta)\|v\|_P^2$，且对总体残差有 $\bigl|(Pv)^\top\nabla_\theta^2\bar\varepsilon(\theta)(Pv)\bigr|\le D_\psi^2\bar\varepsilon(\theta)\|v\|_P^2$（欧氏范数下 $\|\nabla_\theta^2\bar\varepsilon(\theta)\|_{\mathrm{op}}\le 4B_\phi^2\bar\varepsilon(\theta)$）。
3. **无截断非渐近单步二阶展开**：对任意步更新 $\theta'=\theta+\eta P\hat g$，记对数膨胀因子 $\kappa(\eta,\hat g):=\exp(\eta D_\psi\|\hat g\|_P)$，则逐路径严格成立：
   $$
   \kappa(\eta,\hat g)^{-1}\bar\varepsilon(\theta)\;\le\;\bar\varepsilon(\theta')\;\le\;\kappa(\eta,\hat g)\,\bar\varepsilon(\theta),
   $$
   $$
   \Bigl|\bar\varepsilon(\theta') - \bar\varepsilon(\theta) - \eta\bigl\langle\nabla_\theta\bar\varepsilon(\theta),\,P\hat g\bigr\rangle\Bigr|
   \;\le\;\frac{1}{2}\,D_\psi^2\,\kappa(\eta,\hat g)\,\eta^2\,\bar\varepsilon(\theta)\,\|\hat g\|_P^2.
   $$

**证明**：
(1) 由 $S_q(a_q^\star)=\sum_{b\in B_q}\pi_q(b)\psi_{q,b}=\varepsilon_q\bar\psi_q$ 与 $\nabla_\theta\varepsilon_q=-\pi_q(a_q^\star)S_q(a_q^\star)=-(1-\varepsilon_q)\varepsilon_q\bar\psi_q$ 得一阶与对数梯度式。再由 $b\in B_q$ 时 $S_q(b)=-\psi_{q,b}+\varepsilon_q\bar\psi_q$，按动作求期望：
$$
F_q(\theta)=(1-\varepsilon_q)\varepsilon_q^2\bar\psi_q\bar\psi_q^\top+\sum_{b\in B_q}\varepsilon_q y_{q,b}(-\psi_{q,b}+\varepsilon_q\bar\psi_q)(-\psi_{q,b}+\varepsilon_q\bar\psi_q)^\top=\varepsilon_q\sum_{b\in B_q}y_{q,b}\psi_{q,b}\psi_{q,b}^\top-\varepsilon_q^2\bar\psi_q\bar\psi_q^\top,
$$
其中系数 $(1-\varepsilon_q)\varepsilon_q^2-2\varepsilon_q^2+\varepsilon_q^3=-\varepsilon_q^2$ 精确化简。

(2) 对 $\nabla_\theta\pi_q(a_q^\star)=\pi_q(a_q^\star)S_q(a_q^\star)$ 求导并利用线性 Softmax 的 $\nabla_\theta S_q(a_q^\star)=-F_q(\theta)$，得
$$
\nabla_\theta^2\varepsilon_q(\theta)=-\nabla_\theta^2\pi_q(a_q^\star)=\pi_q(a_q^\star)\bigl(F_q(\theta)-S_q(a_q^\star)S_q(a_q^\star)^\top\bigr)=(1-\varepsilon_q)\varepsilon_q\Bigl(\sum_{b\in B_q}y_{q,b}\psi_{q,b}\psi_{q,b}^\top-2\varepsilon_q\bar\psi_q\bar\psi_q^\top\Bigr).
$$
令 $A:=\sum_{b\in B_q}y_{q,b}\langle\psi_{q,b},v\rangle_P^2\ge 0$，$B:=\langle\bar\psi_q,v\rangle_P^2\ge 0$。由 Cauchy–Schwarz 不等式有 $0\le B\le A\le D_\psi^2\|v\|_P^2$；而对一切 $\varepsilon_q\in[0,1]$，有 $-A\le (1-2\varepsilon_q)A\le A-2\varepsilon_q B\le A$，故 $|A-2\varepsilon_q B|\le A\le D_\psi^2\|v\|_P^2$，乘 $(1-\varepsilon_q)\varepsilon_q$ 并对 $\mu$ 积分即证算子界。

(3) 沿线段 $\theta(s):=\theta+s\eta P\hat g$（$s\in[0,1]$），由 (1) 有 $\bigl|\frac{\mathrm d}{\mathrm ds}\log\varepsilon_q(\theta(s))\bigr|=\eta(1-\varepsilon_q(\theta(s)))\bigl|\langle\bar\psi_q(\theta(s)),\hat g\rangle_P\bigr|\le\eta D_\psi\|\hat g\|_P$，从 $0$ 到 $s$ 积分得 $\kappa(\eta,\hat g)^{-1}\varepsilon_q(\theta)\le\varepsilon_q(\theta(s))\le\kappa(\eta,\hat g)\varepsilon_q(\theta)$。再应用带积分余项的二阶 Taylor 定理：
$$
\varepsilon_q(\theta')-\varepsilon_q(\theta)-\eta\langle\nabla_\theta\varepsilon_q(\theta),P\hat g\rangle=\eta^2\int_0^1(1-s)(P\hat g)^\top\nabla_\theta^2\varepsilon_q(\theta(s))(P\hat g)\,\mathrm ds.
$$
代入 (2) 的逐点界 $|(\dots)|\le D_\psi^2\varepsilon_q(\theta(s))\|\hat g\|_P^2\le D_\psi^2\kappa(\eta,\hat g)\varepsilon_q(\theta)\|\hat g\|_P^2$ 及 $\int_0^1(1-s)\,\mathrm ds=\frac12$，对 $\mu$ 积分即得 (3)。$\square$

**定理 30.4（样本 Std `(S)` 与总体 Std `(P)` 的单步二阶矩对比与边界噪声地板反转定理）.**
1. **样本 Std `(S)` 的逐路径有界性与全局 $O(\bar\varepsilon/B)$ 二阶矩消失**：对任意 $(\mathcal Q,\mu)$、任意 $G\ge 2, B\ge 1$ 及任意平滑常数 $\delta\ge 0$（$w_{n,m}\in\{1/(s_{n,m}+\delta),\,1/\sqrt{s_{n,m}^2+\delta^2}\}$），逐路径成立 $\|\hat g_n^{(S)}\|_P\le 2B_\phi\sqrt{p_+}$（二值/两级 RLVR 奖励下更紧地有 $\|\hat g_n^{(S)}\|_P\le\frac12 D_\psi$），故对数膨胀因子受控于确定性常数 $\kappa_\eta:=\exp(4B_\phi^2 p_+\eta)$（两级 RLVR 下为 $\exp(\frac12 D_\psi^2\eta)$）。且条件二阶矩**对一切 $\theta_n\in\mathbb R^d$ 精确满足**：
   $$
   \mathbb E\Bigl[\bigl\|\hat g_n^{(S)}\bigr\|_P^2\,\Big|\,\mathcal F_n\Bigr]\;\le\;\frac{D_\psi^2}{B}\,\bar\varepsilon_n + G\,D_\psi^2\,\bar\varepsilon_n^2.
   $$
   结合引理 30.3(3)，样本 std 在 $\mathbb E[\bar\varepsilon_{n+1}-\bar\varepsilon_n\mid\mathcal F_n]$ 中的二阶 Itô/Taylor 项上界为
   $$
   \frac{1}{2}\,D_\psi^4\,\kappa_\eta\,\eta^2\left(\frac{1}{B}+G\,\bar\varepsilon_n\right)\bar\varepsilon_n^2 = \Theta\left(\frac{\eta^2}{B}\,\bar\varepsilon_n^2\right),
   $$
   与一阶负漂移 $-\Theta(\eta\sqrt{G-1}\,\bar\varepsilon_n^2)$ **严格同为 $\bar\varepsilon_n^2$ 阶**！因此只要固定步长 $\eta$ 小于纯先验常数，二阶正移位在 $(0,\varepsilon_{\rm basin}]$ 全区间直至 $\bar\varepsilon_n\to 0$ 恒被一阶负漂移严格压制，**噪声地板恒等于 $0$**。

2. **总体 Std `(P)` 的非消失 $\Theta(1/(BG))$ 二阶矩与固定步长非零噪声地板**：对 `(P)` 类（$w_{n,m}=1/\sigma_{q_{n,m}}(\theta_n)$）：
   - **(i) 二阶矩不消失**：当 $\varepsilon_q(\theta_n)\to 0$ 且非退化 $s_q(y_q)\ge s_{\min}>0$ 时，单步条件二阶矩为
     $$
     \mathbb E\Bigl[\bigl\|\hat g_n^{(P)}\bigr\|_P^2\,\Big|\,\mathcal F_n\Bigr]=\frac{(1-1/G)^2}{BG}\int_{\mathcal Q}\sum_{b\in B_q}y_{q,b}\frac{\Delta_{q,b}^2}{s_q(y_q)^2}\|\psi_{q,b}\|_P^2\,\mathrm d\mu(q) + O(\bar\varepsilon_n) = \Theta\left(\frac{1}{BG}\right)>0.
     $$
     乘以引理 30.3(2) 的正曲率 Hessian $\frac12\eta^2\nabla_\theta^2\bar\varepsilon(\theta_n)=+\Theta(\eta^2\bar\varepsilon_n)$ 后，二阶正移位为 $+\Theta\bigl(\frac{\eta^2}{BG}\bar\varepsilon_n\bigr)$（$\bar\varepsilon_n^1$ 阶），在 $\bar\varepsilon_n\to 0$ 时必然压倒一阶负漂移 $-\Theta(\eta\bar\varepsilon_n^{3/2})$（$\bar\varepsilon_n^{3/2}$ 阶），在交叉尺度 $\bar\varepsilon_{\rm rev}^{(P)}=\Theta\bigl(\frac{\eta^2}{B^2G^2}\bigr)\le O\bigl(\frac{\eta^2}{BG}\bigr)$ 以下使条件漂移反转变正。
   - **(ii) 固定步长严格卡死见证（与 `(S)` 同池对比）**：考察非对称镜像池（$A=2, K=2$，$r_1=(1,0), r_2=(0,1)$，混合权重 $\mu_1>\mu_2>0$，全局唯一最优值 $J^\star=\mu_1$ 在 $\varepsilon=\pi(1)\to 0$ 处达到，小批量 $B\ge 1$，固定步长 $\eta>0$）：
     - 在总体 std `(P)` 下，对一切 $\varepsilon\in\bigl(0,\,\varepsilon_{\rm rev}^{(P)}\bigr)$（其中 $B=1$ 时 $\varepsilon_{\rm rev}^{(P)}=\frac{4\kappa_G^2}{(\log(\mu_1/\mu_2))^2}\frac{\eta^2}{G^2}(1+O(\eta^2/G^2))$），精确单步条件漂移严格为正 $\mathbb E[\varepsilon_{n+1}-\varepsilon_n\mid\varepsilon_n=\varepsilon]>0$；且对任意初值 $\varepsilon_0\in(0,1)$，**几乎必然成立路径级噪声地板下界**
       $$
       \limsup_{n\to\infty}\varepsilon_n \;\ge\; \frac{e^2\kappa_G^2\eta^2/(B^2G^2)}{1 + e^2\kappa_G^2\eta^2/(B^2G^2)} = \Theta\left(\frac{\eta^2}{B^2G^2}\right) > 0\qquad\text{a.s.},
       $$
       特别地 $\mathbb P(\lim_{n\to\infty}\varepsilon_n=0)=0$；
     - 而在**完全相同的奖励池、相同初值与固定步长 $\eta$** 下，样本 std `(S)` 以高概率永不逃逸且满足 $\mathbb E[\varepsilon_n\mathbf 1_{\{\tau=\infty\}}]=\Theta\bigl(\frac{1}{\eta(\mu_1-\mu_2)\sqrt{G-1}\,n}\bigr)\to 0$。

**证明**：
**(1)** 对单个上下文 $q$，由 `proof/28` 定理 28.1(a) 的 Cauchy–Schwarz 逐路径不等式（在度量 $P$ 下对 $w_q\le 1/s_q$ 逐字成立）：
$$
\bigl\|\hat g^{(S)}(q)\bigr\|_P\le\left(\frac{1}{G}\sum_{i=1}^G\|S_q(a_i;\theta)\|_P^2\right)^{1/2}.
$$
因为 $\|S_q(a;\theta)\|_2\le 2B_\phi$，故 $\|\hat g^{(S)}(q)\|_P\le 2B_\phi\sqrt{p_+}$ 逐路径成立（两级 RLVR 下见下文引理 30.5：$\hat g^{(S)}(q)$ 为 $\psi_{q,b}$ 的凸组合乘 $\frac{\sqrt{k(G-k)}}{G}\le\frac12$，故 $\|\hat g^{(S)}(q)\|_P\le\frac12 D_\psi$）。对上式两边平方并取条件期望，结合引理 30.3(1) 的精确 Fisher 迹分解：
$$
\mathbb E\bigl[\|\hat g^{(S)}(q)\|_P^2\mid q,\theta\bigr]\le\mathbb E_{a\sim\pi_q}\bigl[\|S_q(a;\theta)\|_P^2\bigr]=\operatorname{tr}\bigl(PF_q(\theta)\bigr)=\varepsilon_q\sum_{b\in B_q}y_{q,b}\|\psi_{q,b}\|_P^2-\varepsilon_q^2\|\bar\psi_q\|_P^2\le D_\psi^2\,\varepsilon_q(\theta).
$$
对 $q\sim\mu$ 取期望得单样本二阶矩 $\mathbb E[\|\hat g_{n,1}^{(S)}\|_P^2\mid\mathcal F_n]\le D_\psi^2\bar\varepsilon_n$。再估计一阶矩范数：注意到全同目标事件 $\mathcal E_{\rm all}^\star(q)=\{a_1=\dots=a_G=a_q^\star\}$ 上 $R_i-\bar R\equiv 0\implies\hat g^{(S)}(q)=0$，而 $\mathbb P((\mathcal E_{\rm all}^\star(q))^c\mid q,\theta)=1-(1-\varepsilon_q)^G\le G\varepsilon_q$，故由 Cauchy–Schwarz：
$$
\bigl\|\mathbb E[\hat g^{(S)}(q)\mid q,\theta]\bigr\|_P\le\mathbb E\bigl[\|\hat g^{(S)}(q)\|_P\mathbf 1_{(\mathcal E_{\rm all}^\star(q))^c}\mid q,\theta\bigr]\le\bigl(\mathbb E[\|\hat g^{(S)}(q)\|_P^2\mid q,\theta]\bigr)^{1/2}\bigl(G\varepsilon_q\bigr)^{1/2}\le\sqrt{G}\,D_\psi\,\varepsilon_q(\theta).
$$
对 $q\sim\mu$ 积分得 $\|\mathbb E[\hat g_{n,1}^{(S)}\mid\mathcal F_n]\|_P\le\sqrt{G}\,D_\psi\bar\varepsilon_n$。利用小批量 $B$ 个独立同分布样本的方差–均值分解：
$$
\mathbb E\bigl[\|\hat g_n^{(S)}\|_P^2\mid\mathcal F_n\bigr]=\frac{1}{B}\mathbb E\bigl[\|\hat g_{n,1}^{(S)}-\mathbb E[\hat g_{n,1}^{(S)}\mid\mathcal F_n]\|_P^2\mid\mathcal F_n\bigr]+\bigl\|\mathbb E[\hat g_{n,1}^{(S)}\mid\mathcal F_n]\bigr\|_P^2\le\frac{D_\psi^2}{B}\bar\varepsilon_n + GD_\psi^2\bar\varepsilon_n^2.
$$

**(2)** (i) 对单个上下文 $q$，由 `proof/27` 定理 27.1(c) 对 $P$ 求迹得 $\mathbb E[\|\hat g^{(P)}(q)\|_P^2\mid q,\theta]=\frac{(1-1/G)^2}{G}\sum_{b\in B_q}y_{q,b}\frac{\Delta_{q,b}^2}{s_q(y_q)^2}\|\psi_{q,b}\|_P^2+O(\varepsilon_q)$；而 $\|\mathbb E[\hat g_{n,1}^{(P)}\mid\mathcal F_n]\|_P^2=O(\bar\varepsilon_n)$，代入小批量方差公式即除以 $B$ 得 $\Theta(1/(BG))$。

(ii) 在 $A=2,K=2$ 镜像池中，令 $z_n:=\theta_{n,0}-\theta_{n,1}$，则 $\varepsilon_n=(1+e^{z_n})^{-1}$。单步出现至少一个 $a=1$ 动作的信息事件 $\mathcal I_n$ 必然无穷多次几乎必然发生（否则若某步 $n_0$ 后永不发生，则 $\varepsilon_n\equiv\varepsilon_{n_0}>0$ 恒定，此时每步发生 $\mathcal I_n$ 的概率恒为正数 $1-(1-\varepsilon_{n_0})^{BG}>0$，由 Borel–Cantelli 引理必无穷多次发生，矛盾）。记 $\tau_k$ 为第 $k$ 次信息步；在条件于 $\mathcal F_{\tau_k-1}$ 与“第 1 个小批量槽出现 $1\le M_{1}\le G-1$ 且其余 $B-1$ 个槽全取 $a=0$”的正条件概率事件（当 $\varepsilon_{\tau_k-1}\le\frac12$ 时其占 $\mathcal I_{\tau_k}$ 的条件概率有正下界 $\ge \frac{\mu_2 2^{-(BG)}}{B}>0$，且第一槽抽中 $q=2$ 与动作计数独立、概率为 $\mu_2>0$）下，由 Lévy 条件 Borel–Cantelli 引理，事件 $E_k:=\{\text{槽 }1\text{ 抽中 }q=2\text{ 且 }1\le M_1\le G-1,\ \text{其余 }B-1\text{ 槽 }M_m=0\}$ 对无穷多个 $k$ 几乎必然发生！在任一此类步 $n$ 上，因 $M_1(G-M_1)\ge G-1$ 且 $\sqrt{\varepsilon_n(1-\varepsilon_n)}<\sqrt{\varepsilon_n}$，参数增量为 $\Delta z_n = -\frac{2\eta M_1(G-M_1)}{BG^2\sqrt{\varepsilon_n(1-\varepsilon_n)}} \le -\frac{2\alpha}{\sqrt{\varepsilon_n}}$，其中 $\alpha:=\frac{\eta\kappa_G}{BG}>0$。于是
$$
\varepsilon_{n+1}=\frac{\varepsilon_n e^{-\Delta z_n}}{1-\varepsilon_n+\varepsilon_n e^{-\Delta z_n}} \;\ge\; \frac{\varepsilon_n e^{2\alpha/\sqrt{\varepsilon_n}}}{1+\varepsilon_n e^{2\alpha/\sqrt{\varepsilon_n}}}.
$$
考察单变量函数 $g(\varepsilon):=\varepsilon e^{2\alpha/\sqrt{\varepsilon}}$ 在 $\varepsilon\in(0,1)$ 上的全局下确界：求导 $\frac{\mathrm d}{\mathrm d\varepsilon}\log g(\varepsilon)=\frac{1}{\varepsilon}-\frac{\alpha}{\varepsilon^{3/2}}=0$，唯一极小点在 $\varepsilon_\star=\alpha^2$ 处取到，全局最小值为 $\inf_{\varepsilon\in(0,1)}g(\varepsilon)=g(\alpha^2)=e^2\alpha^2$！由 $u\mapsto\frac{u}{1+u}$ 的单调递增性，每次事件 $E_k$ 发生时无论此前 $\varepsilon_n$ 多小，下一步必被瞬时弹升至 $\varepsilon_{n+1}\ge\frac{e^2\alpha^2}{1+e^2\alpha^2}$，证毕。$\square$

---

### 2.2 纯先验假设下的零噪声地板超鞅性与非渐近双侧 $\Theta\bigl(1/(\eta\sqrt{G-1}\,n)\bigr)$ 主定理

我们现在在**两类纯先验假设**（完全不依赖未来轨迹状态，亦覆盖实用稳定项 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$）下建立正向主定理：
- **先验体制 A（无限上下文全局正间隔对齐 / 两级 RLVR 族）**：任意 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$，两级可验证奖励 $r_q(a_q^\star)-r_q(b)=\Delta_q\in[\Delta_{\min},\Delta_{\max}]$（$\forall b\in B_q,\ \Delta_{\min}>0$），常正定预条件 $P\in\mathbb S_{++}^d$，特征差满足**先验跨上下文正对齐条件**
  $$
  \inf_{p,q\in\mathcal Q,\,c\in B_p,\,b\in B_q}\langle\psi_{p,c},\,P\psi_{q,b}\rangle \;\ge\; \gamma_\times > 0,
  $$
  且初值满足 $\varepsilon_{\max,0}:=\sup_{q\in\mathcal Q}\varepsilon_q(\theta_0)<1$（例如有限动作基数 $|B_q|\le A_{\max}-1$ 且有界偏置 $|b_{q,a}|\le B_b$ 时从 $\theta_0=0$ 出发即自动满足 $\varepsilon_{\max,0}\le 1-(1+(A_{\max}-1)e^{2B_b})^{-1}<1$）。
- **先验体制 B（无限上下文多任务冲突分簇族 $\mu_0>\mu_{\max}$——严格超越总体 Std 的 `(H)` 锥）**：$(\mathcal Q,\Sigma_{\mathcal Q},\mu)=\bigsqcup_{c=0}^{K_{\rm cl}-1}\mathcal Q_c$（$K_{\rm cl}\ge 3$，$\mu_c:=\mu(\mathcal Q_c)$），主簇 $q\in\mathcal Q_0$ 奖励偏好目标动作 $0$（$r_q=\sigma_q e_0+b_q\mathbf 1$），竞争簇 $q\in\mathcal Q_c$（$c\ge 1$）偏好动作 $c$（$r_q=\sigma_q e_c+b_q\mathbf 1$），其中连续变化的任意奖励尺度满足 $\sigma_q\ge\Delta_{\min}>0$（允许无上界！），特征预条件策略 $\pi_\theta(\cdot\mid q)=\operatorname{softmax}(\Phi\theta)$ 满足 $G_\Phi:=\Phi P\Phi^\top=\alpha_{\Phi}I+\rho\mathbf 1\mathbf 1^\top+E\succeq 0$（$D_\psi=\max_{c\ge 1}\|(e_0-e_c)^\top\Phi\|_P$）。记实用平滑折减因子
  $$
  \rho_{\min}(\delta):=\frac{\sqrt{G-1}\,\Delta_{\min}}{\sqrt{G-1}\,\Delta_{\min}+G\delta}\in\Bigl(\frac12,\,1\Bigr]\qquad\left(0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}\right),
  $$
  并设**分簇先验优势与特征畸变界**成立：
  $$
  \rho_{\min}(\delta)\,\mu_0 > \mu_{\max}:=\max_{c\ge 1}\mu_c,\qquad \|E\|_2 < \frac{\alpha_\Phi\bigl(\rho_{\min}(\delta)\mu_0-\mu_{\max}\bigr)}{\rho_{\min}(\delta)\mu_0}.
  $$
  （特别地当 $\delta=0, E=0$ 时，条件简化为 $\mu_0>\mu_{\max}$，对一切 $K_{\rm cl}\ge 3$ 严格宽于总体 std 所需的 `(H)` 条件 $\mu_0>\|\mu_{-0}\|_2$！）

先给出支撑两类体制的精确非渐近一阶漂移引理与离散 Riccati 引理。

**引理 30.5（带稳定项 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$ 的精确非渐近一阶漂移双侧界）.**
对任意平滑常数 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$ 及权重 $w_q=1/(s_q+\delta)$（对二次平滑 $1/\sqrt{s_q^2+\delta^2}$ 因 $\sqrt{s_q^2+\delta^2}\le s_q+\delta$ 下界更紧）：

1. **在先验体制 A 下**：每一步随机更新满足 $\langle\psi_{p,c},P\hat g_n^{(S)}\rangle\ge 0$ 逐路径成立，故对一切 $q\in\mathcal Q$ 与一切 $n\ge 0$ 有 $\varepsilon_q(\theta_{n+1})\le\varepsilon_q(\theta_n)\le\varepsilon_{\max,0}$（即对任意阈值 $\varepsilon_{\rm basin}\ge\bar\varepsilon_0$ 均有逃逸停时 $\tau=\infty$ a.s.），且对一切 $n\ge 0$：
   $$
   c_A\sqrt{G-1}\,\bar\varepsilon_n^2 \;\le\; -\bigl\langle\nabla_\theta\bar\varepsilon(\theta_n),\,P\mathbb E[\hat g_n^{(S)}\mid\mathcal F_n]\bigr\rangle \;\le\; C_A\sqrt{G-1}\,\bar\varepsilon_n^2,
   $$
   其中纯先验常数为 $c_A:=(1-\varepsilon_{\max,0})^2\rho_{\min}(\delta)\max\bigl\{\frac{2}{G}(G-1)^{1/2},\,(1-\varepsilon_{\max,0})^{G-2}\bigr\}\gamma_\times > 0$（注意 $G=2$ 时因子 $\max\{\dots\}=1$），$C_A:=D_\psi^2$。

2. **在先验体制 B 下**：定义先验参数
   $$
   A_\delta:=\sqrt{G-1}\bigl[\alpha_\Phi(\rho_{\min}(\delta)\mu_0-\mu_{\max})-\|E\|_2\mu_0\bigr]>0,\qquad
   B_\delta:=\frac{G(G-1)}{2}\Bigl[\alpha_\Phi\mu_{\max}+\sqrt 2\|E\|_2\Bigl(\frac{\mu_0}{2}+\mu_{\max}\Bigr)\Bigr],
   $$
   并令 $\varepsilon_1^{\rm samp}(\delta)\in(0,1)$ 为方程 $\frac{\varepsilon}{(1-\varepsilon)^{G-1}}=\frac{A_\delta}{B_\delta}$ 的唯一正根。任取先验盆地半径 $\varepsilon_{\rm basin}\in(0,\varepsilon_1^{\rm samp}(\delta))$，则在 $\{\bar\varepsilon_n\le\varepsilon_{\rm basin}\}$ 上严格成立：
   $$
   c_B\sqrt{G-1}\,\bar\varepsilon_n^2 \;\le\; -\bigl\langle\nabla_\theta\bar\varepsilon(\theta_n),\,P\mathbb E[\hat g_n^{(S)}\mid\mathcal F_n]\bigr\rangle \;\le\; C_B\sqrt{G-1}\,\bar\varepsilon_n^2,
   $$
   其中 $c_B:=\frac{1}{\sqrt{G-1}}(1-\varepsilon_{\rm basin})\bigl(1+\frac{1}{K_{\rm cl}-1}\bigr)\bigl[A_\delta(1-\varepsilon_{\rm basin})^{G-1}-B_\delta\varepsilon_{\rm basin}\bigr]>0$，$C_B:=2(\alpha_\Phi+\|E\|_2)\mu_0 + G\sqrt{G-1}(\alpha_\Phi+\|E\|_2)\varepsilon_{\rm basin}$。

**证明**：
**(1)** 在两级 RLVR 下，设群组中有 $k\in\{0,\dots,G\}$ 个非目标动作 $b_{j_1},\dots,b_{j_k}\in B_q$。当 $k\in\{0,G\}$ 时群组内奖励全相等，分子 $R_i-\bar R\equiv 0$，故即便 $\delta>0$ 亦有 $\hat g^{(S)}(q)\equiv 0$。当 $1\le k\le G-1$ 时，$\bar R=r_q(a_q^\star)-\frac{k}{G}\Delta_q$，$s_q=\frac{\sqrt{k(G-k)}}{G}\Delta_q\ge\frac{\sqrt{G-1}}{G}\Delta_{\min}$，且利用 $S_q(a_q^\star)-S_q(b)=\psi_{q,b}$ 得精确逐路径表达式：
$$
\hat g^{(S)}(q)=\frac{\frac{k(G-k)}{G^2}\Delta_q}{\frac{\sqrt{k(G-k)}}{G}\Delta_q+\delta}\left(\frac{1}{k}\sum_{r=1}^k\psi_{q,b_{j_r}}\right)=\frac{\sqrt{k(G-k)}}{G}\cdot\frac{1}{1+\frac{G\delta}{\sqrt{k(G-k)}\Delta_q}}\left(\frac{1}{k}\sum_{r=1}^k\psi_{q,b_{j_r}}\right).
$$
因 $\langle\psi_{p,c},P\psi_{q,b}\rangle\ge\gamma_\times>0$，对每条路径有 $\langle\psi_{p,c},P\hat g_n^{(S)}\rangle\ge 0$，故所有上下文的错误动作对数几率差 $f_{\theta_n}(p,a_p^\star)-f_{\theta_n}(p,c)$ 逐路径单调不减，从而 $\varepsilon_p(\theta_{n+1})\le\varepsilon_p(\theta_n)\le\varepsilon_{\max,0}$ 恒成立。进一步，条件于 $k$ 时非目标动作在 $B_q$ 上按 $y_q(\theta)$ 独立同分布，故 $\mathbb E\bigl[\frac1k\sum_{r=1}^k\psi_{q,b_{j_r}}\mid k,q\bigr]=\bar\psi_q(\theta)$；再由组合恒等式
$$
\binom{G}{k}\frac{\sqrt{k(G-k)}}{G}=\binom{G-2}{k-1}\frac{G-1}{\sqrt{k(G-k)}}\qquad(1\le k\le G-1)
$$
及 $\sqrt{G-1}\le\sqrt{k(G-k)}\le G/2$，对 $k=1,\dots,G-1$ 求和（二项式和 $\sum_{k=1}^{G-1}\binom{G-2}{k-1}\varepsilon_q^{k-1}(1-\varepsilon_q)^{G-1-k}=1$）并保留 $k=1$ 项比较，得标量系数 $\tilde\alpha_{G,\delta}(q,\theta)$ 精确夹逼：
$$
\rho_{\min}(\delta)\max\Bigl\{\frac{2(G-1)}{G},\,\sqrt{G-1}(1-\varepsilon_q)^{G-2}\Bigr\}\varepsilon_q(1-\varepsilon_q)\;\le\;\tilde\alpha_{G,\delta}(q,\theta)\;\le\;\sqrt{G-1}\,\varepsilon_q(1-\varepsilon_q).
$$
将其代入双积分 $-\langle\nabla\bar\varepsilon,P\mathbb E[\hat g^{(S)}]\rangle=\iint_{\mathcal Q\times\mathcal Q}(1-\varepsilon_p)\varepsilon_p\,\tilde\alpha_{G,\delta}(q,\theta)\langle\bar\psi_p,P\bar\psi_q\rangle\,\mathrm d\mu(p)\mathrm d\mu(q)$ 并用 $\varepsilon_p,\varepsilon_q\le\varepsilon_{\max,0}$ 与 $\gamma_\times\le\langle\bar\psi_p,P\bar\psi_q\rangle\le D_\psi^2$ 即得 (1)。

**(2)** 在分簇体制 B 下，对 $q\in\mathcal Q_0$ 且 $k=1$ 时 $s_q=\frac{\sqrt{G-1}}{G}\sigma_q\ge\frac{\sqrt{G-1}}{G}\Delta_{\min}$，故 $w_q s_q\ge\rho_{\min}(\delta)$，而对竞争簇 $q\in\mathcal Q_c$（$c\ge 1$）有上界 $w_q s_q\le 1$！同时主簇 $q\in\mathcal Q_0$ 的 $k\ge 2$ 项在 $\alpha_\Phi I$ 部分满足 $L(v_0(n))\le 0$ 免费非正（同定理 W4.2(2)），竞争簇 $k\ge 2$ 项仍受 $w_q s_q\le 1$ 控制，将 `proof/27` 定理 27.2 证明中的 $\mu_0$ 项在 $F_1$ 正向贡献处替换为 $\rho_{\min}(\delta)\mu_0$，并利用 $\sum_{c=1}^{K_{\rm cl}-1}y_c^2\ge\frac{1}{K_{\rm cl}-1}$ 即得下界 $c_B\sqrt{G-1}\,\bar\varepsilon_n^2$；上界由 $|L(F_1)|\le 2(\alpha_\Phi+\|E\|_2)\sqrt{G-1}\mu_0\bar\varepsilon_n$ 与 $|L(F_2)|\le G(G-1)(\alpha_\Phi+\|E\|_2)\bar\varepsilon_n^2$ 立即得出。$\square$

**引理 30.6（离散 Riccati 倒数递增引理）.**
设非负实数列 $(z_n)_{n\ge 0}$ 满足 $z_{n+1}\le z_n - \alpha z_n^2$（$\forall n\ge 0$），其中常数 $\alpha>0$ 且 $z_0>0$。则对一切 $n\ge 0$ 严格成立：
$$
z_n \;\le\; \frac{1}{z_0^{-1} + \alpha\,n}.
$$

**证明**：若存在某步 $m$ 使 $z_m=0$，由 $0\le z_{k+1}\le z_k(1-\alpha z_k)$ 及非负性归纳知对一切 $n\ge m$ 有 $z_n=0$，上界平凡成立。若对所有 $0\le k<n$ 均有 $z_k>0$，则由 $0\le z_{k+1}\le z_k(1-\alpha z_k)$ 必有 $1-\alpha z_k\ge z_{k+1}/z_k\ge 0$；若 $z_{k+1}=0$ 已归入前例，若 $z_{k+1}>0$ 则 $1-\alpha z_k>0$，两边取倒数得
$$
\frac{1}{z_{k+1}}\;\ge\;\frac{1}{z_k(1-\alpha z_k)}=\frac{1}{z_k}+\frac{\alpha}{1-\alpha z_k}\;\ge\;\frac{1}{z_k}+\alpha.
$$
对 $k=0,1,\dots,n-1$ 累加得 $z_n^{-1}\ge z_0^{-1}+\alpha n$，取倒数即证。$\square$

---

**定理 30.7（核心正向主定理一：有限 $G$ 样本 Std 固定步长下的零噪声地板超鞅性与非渐近双侧 $\Theta\bigl(1/(\eta\sqrt{G-1}\,n)\bigr)$ 定理）.**
设模型满足先验体制 A（取 $\varepsilon_{\rm basin}:=\varepsilon_{\max,0}, c_1:=c_A, C_1:=C_A$）或先验体制 B（固定 $\varepsilon_{\rm basin}\in(0,\varepsilon_1^{\rm samp}(\delta))$，初值 $\bar\varepsilon_0\le\varepsilon_{\rm basin}$，$c_1:=c_B, C_1:=C_B$），样本 std 平滑参数满足 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$。定义盆地逃逸停时
$$
\tau:=\inf\bigl\{n\ge 0:\ \bar\varepsilon_n>\varepsilon_{\rm basin}\bigr\},
$$
对数步幅常数 $\bar u_0:=\frac12 D_\psi^2$（体制 A）或 $4B_\phi^2 p_+$（体制 B；体制 B 共享 tabular 下可取更紧的 $D_\psi^2$），以及**纯先验显式步长上限**
$$
\eta_{\max}:=\min\left\{\frac{1}{2\bar u_0},\ \frac{c_1\sqrt{G-1}}{2\,e^{1/2}\,D_\psi^4\bigl(B^{-1}+G\,\varepsilon_{\rm basin}\bigr)}\right\} > 0.
$$
对**任意固定步长 $\eta\in(0,\eta_{\max})$**，记 $\kappa_\eta:=e^{\bar u_0\eta}\le e^{1/2}$ 及显式速率常数
$$
\alpha_{\eta,G,B}:=\eta\left[c_1\sqrt{G-1}-\frac{1}{2}D_\psi^4\kappa_\eta\Bigl(\frac{1}{B}+G\,\varepsilon_{\rm basin}\Bigr)\eta\right]\;\ge\;\frac{1}{2}c_1\,\eta\sqrt{G-1} > 0,
$$
$$
\beta_{\eta,G}:=\eta\,C_1\sqrt{G-1} + \frac{1}{2}D_\psi^4\kappa_\eta\bigl(1+2\kappa_\eta^2\bigr)\Bigl(\frac{1}{B}+G\,\varepsilon_{\rm basin}\Bigr)\eta^2 = \Theta\bigl(\eta\sqrt{G-1}\bigr).
$$
则以下四条结论同时严格成立：

1. **(i) 零噪声地板超鞅性与无限时间不逃逸高概率保证**：
   - 在 $\{\tau>n\}$ 上，对一切 $\bar\varepsilon_n\in(0,\varepsilon_{\rm basin}]$（直至 $\bar\varepsilon_n\to 0$，无任何 $O(\eta^2)$ 饱和失效区）恒有
     $$
     \mathbb E\bigl[\bar\varepsilon_{n+1}\mid\mathcal F_n\bigr]\;\le\;\bar\varepsilon_n - \alpha_{\eta,G,B}\,\bar\varepsilon_n^2\;\le\;\bar\varepsilon_n,
     $$
     即停止过程 $(\bar\varepsilon_{n\wedge\tau})_{n\ge 0}$ 是 $[0,\infty)$ 上的非负超鞅；
   - 在先验体制 A 下，**$\tau=\infty$ 逐路径必然成立**（$\mathbb P(\tau=\infty)=1$）；
   - 在先验体制 B 下，令指数超鞅幂次
     $$
     p_\star:=\min\left\{\frac{1}{\bar u_0\,\eta},\ \frac{\alpha_{\eta,G,B}}{D_\psi^2\bar u_0\bigl(B^{-1}+G\varepsilon_{\rm basin}\bigr)\eta^2}\right\} = \Theta\left(\frac{1}{\eta}\min\bigl\{1,\,B\sqrt{G-1}\bigr\}\right) > 0,
     $$
     则 $(\bar\varepsilon_{n\wedge\tau}^{p_\star})_{n\ge 0}$ 亦为非负超鞅，且**无限时间跨度永不逃出盆地的概率满足**
     $$
     \mathbb P(\tau=\infty)\;\ge\;1 - \left(\frac{\bar\varepsilon_0}{\varepsilon_{\rm basin}}\right)^{p_\star}.
     $$

2. **(ii) 匹配的非渐近双侧期望夹逼界（$\forall n\ge 1$）**：
   $$
   \frac{\mathbb P(\tau=\infty)^2}{\bar\varepsilon_0^{-1} + \beta_{\eta,G}\,n} \;\le\; \mathbb E\bigl[\bar\varepsilon_n\,\mathbf 1_{\{\tau=\infty\}}\bigr] \;\le\; \mathbb E\bigl[\bar\varepsilon_n\,\mathbf 1_{\{\tau>n\}}\bigr] \;\le\; \frac{1}{\bar\varepsilon_0^{-1} + \alpha_{\eta,G,B}\,n}.
   $$
   特别地，在体制 A（$\mathbb P(\tau=\infty)=1$）下，无条件对一切 $n\ge 1$ 成立 $\frac{1}{\bar\varepsilon_0^{-1}+\beta_{\eta,G}n}\le\mathbb E[\bar\varepsilon_n]\le\frac{1}{\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}n}$，从而 $\mathbb E[\bar\varepsilon_n]=\Theta\bigl(\frac{1}{\eta\sqrt{G-1}\,n}\bigr)$ 且 $\bar\varepsilon_n\to 0$ a.s.！

3. **(iii) 任意时刻一致尾上确界（Anytime Supremum）高概率收敛界**：对任意置信参数 $\zeta\in(0,1)$ 与任意 $n\ge 1$，以至少 $1-\bigl(\frac{\bar\varepsilon_0}{\varepsilon_{\rm basin}}\bigr)^{p_\star}-\zeta$（体制 A 下为 $1-\zeta$）的概率，**对一切后续时刻 $k\ge n$ 同时成立**：
   $$
   \sup_{k\ge n}\bar\varepsilon_k \;\le\; \frac{1}{\zeta\bigl(\bar\varepsilon_0^{-1} + \alpha_{\eta,G,B}\,n\bigr)}\qquad\text{且}\qquad \tau=\infty.
   $$

4. **(iv) 期望值函数次优性差距 $J^\star-J(\theta_n)$ 的非渐近双侧收敛界**：
   - 在体制 A 下，对一切 $n\ge 1$ 无条件成立：
     $$
     \frac{\Delta_{\min}}{\bar\varepsilon_0^{-1}+\beta_{\eta,G}\,n}\;\le\;\mathbb E\bigl[J^\star-J(\theta_n)\bigr]\;\le\;\frac{\Delta_{\max}}{\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}\,n};
     $$
   - 在体制 B 下，设各簇平均奖励尺度为 $\bar\sigma_c:=\frac{1}{\mu_c}\int_{\mathcal Q_c}\sigma_q\,\mathrm d\mu(q)<\infty$ 且满足全局最优条件 $\mu_0\bar\sigma_0>\max_{c\ge 1}\mu_c\bar\sigma_c$（使 $J^\star=\mu_0\bar\sigma_0$），记 $\Delta_{\rm cl}:=\mu_0\bar\sigma_0-\max_{c\ge 1}\mu_c\bar\sigma_c>0$，则对一切 $n\ge 1$：
     $$
     \frac{\Delta_{\rm cl}\,\mathbb P(\tau=\infty)^2}{\bar\varepsilon_0^{-1}+\beta_{\eta,G}\,n}\;\le\;\mathbb E\bigl[(J^\star-J(\theta_n))\mathbf 1_{\{\tau=\infty\}}\bigr]\;\le\;\frac{\mu_0\bar\sigma_0}{\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}\,n},
     $$
     且无条件期望满足 $\mathbb E[J^\star-J(\theta_n)]\le\frac{\mu_0\bar\sigma_0}{\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}n} + 2R_{\max}\bigl(\frac{\bar\varepsilon_0}{\varepsilon_{\rm basin}}\bigr)^{p_\star}$。

### 证明

**第 1 步（零噪声地板超鞅性与指数超鞅逃逸概率界）**：
在事件 $\{\tau>n\}$ 上，$\bar\varepsilon_n\le\varepsilon_{\rm basin}$。将引理 30.3(3) 的单步上界取 $\mathcal F_n$-条件期望，并代入定理 30.4(1) 的二阶矩上界与引理 30.5 的一阶漂移下界：
$$
\mathbb E[\bar\varepsilon_{n+1}\mid\mathcal F_n]\le\bar\varepsilon_n + \eta\bigl\langle\nabla_\theta\bar\varepsilon(\theta_n),P\mathbb E[\hat g_n^{(S)}\mid\mathcal F_n]\bigr\rangle + \frac{1}{2}D_\psi^2\kappa_\eta\eta^2\bar\varepsilon_n\,\mathbb E\bigl[\|\hat g_n^{(S)}\|_P^2\mid\mathcal F_n\bigr]
$$
$$
\le\bar\varepsilon_n - \eta c_1\sqrt{G-1}\,\bar\varepsilon_n^2 + \frac{1}{2}D_\psi^4\kappa_\eta\eta^2\Bigl(\frac{1}{B}+G\varepsilon_{\rm basin}\Bigr)\bar\varepsilon_n^2 = \bar\varepsilon_n - \alpha_{\eta,G,B}\,\bar\varepsilon_n^2.
$$
由 $\eta<\eta_{\max}$ 知 $\bar u_0\eta<\frac12\implies\kappa_\eta<e^{1/2}$，从而方括号内第二项不超过 $\frac12 c_1\sqrt{G-1}$，即 $\alpha_{\eta,G,B}\ge\frac12 c_1\eta\sqrt{G-1}>0$。故 $(\bar\varepsilon_{n\wedge\tau})$ 为非负超鞅。

在体制 B 下进一步证明 $(\bar\varepsilon_{n\wedge\tau}^{p_\star})$ 为非负超鞅：令对数增量 $U_n:=\log(\bar\varepsilon_{n+1}/\bar\varepsilon_n)$。一方面，由凹函数不等式 $\log(1+x)\le x$（$\forall x>-1$），在 $\{\tau>n\}$ 上有
$$
\mathbb E[U_n\mid\mathcal F_n]=\mathbb E\left[\log\Bigl(1+\frac{\bar\varepsilon_{n+1}-\bar\varepsilon_n}{\bar\varepsilon_n}\Bigr)\,\middle|\,\mathcal F_n\right]\le\frac{\mathbb E[\bar\varepsilon_{n+1}-\bar\varepsilon_n\mid\mathcal F_n]}{\bar\varepsilon_n}\le -\alpha_{\eta,G,B}\,\bar\varepsilon_n.
$$
另一方面，由引理 30.3(1) 逐路径有 $|U_n|\le D_\psi\eta\|\hat g_n^{(S)}\|_P$ 且 $|U_n|\le\bar u_0\eta$。平方后取条件期望并代入定理 30.4(1) 得（注意到一般情形 $\bar u_0\ge D_\psi^2$，统一简记系数 $D_\psi^2\bar u_0\ge D_\psi^4$）：
$$
\mathbb E[U_n^2\mid\mathcal F_n]\le D_\psi^2\eta^2\mathbb E\bigl[\|\hat g_n^{(S)}\|_P^2\mid\mathcal F_n\bigr]\le D_\psi^4\eta^2\Bigl(\frac{1}{B}+G\varepsilon_{\rm basin}\Bigr)\bar\varepsilon_n\le D_\psi^2\bar u_0\Bigl(\frac{1}{B}+G\varepsilon_{\rm basin}\Bigr)\eta^2\,\bar\varepsilon_n =: \sigma_U^2\,\bar\varepsilon_n.
$$
利用初等实不等式 $e^z\le 1+z+z^2$（对**一切** $z\in(-\infty,1]$ 成立：当 $z\in[0,1]$ 时 $e^z-1-z=\sum_{k=2}^\infty\frac{z^k}{k!}\le(e-2)z^2<z^2$；当 $z<0$ 时由 Lagrange 余项 $e^z=1+z+\frac12 e^\xi z^2<1+z+\frac12 z^2\le 1+z+z^2$），由 $p_\star$ 的定义知 $p_\star U_n\le p_\star\bar u_0\eta\le 1$ 逐路径成立且 $p_\star\sigma_U^2\le\alpha_{\eta,G,B}$，故在 $\{\tau>n\}$ 上：
$$
\mathbb E\bigl[\bar\varepsilon_{n+1}^{p_\star}\mid\mathcal F_n\bigr]=\bar\varepsilon_n^{p_\star}\,\mathbb E\bigl[e^{p_\star U_n}\mid\mathcal F_n\bigr]\le\bar\varepsilon_n^{p_\star}\bigl(1+p_\star\mathbb E[U_n\mid\mathcal F_n]+p_\star^2\mathbb E[U_n^2\mid\mathcal F_n]\bigr)\le\bar\varepsilon_n^{p_\star}\bigl(1-p_\star(\alpha_{\eta,G,B}-p_\star\sigma_U^2)\bar\varepsilon_n\bigr)\le\bar\varepsilon_n^{p_\star}.
$$
故 $(\bar\varepsilon_{n\wedge\tau}^{p_\star})_{n\ge 0}$ 是非负超鞅！由任一有限时刻 $N$ 上的可选停时定理与穿越时 $\bar\varepsilon_\tau>\varepsilon_{\rm basin}$：
$$
\varepsilon_{\rm basin}^{p_\star}\,\mathbb P(\tau\le N)\le\mathbb E\bigl[\bar\varepsilon_\tau^{p_\star}\mathbf 1_{\{\tau\le N\}}\bigr]\le\mathbb E\bigl[\bar\varepsilon_{N\wedge\tau}^{p_\star}\bigr]\le\bar\varepsilon_0^{p_\star}.
$$
令 $N\to\infty$ 由单调收敛得 $\mathbb P(\tau<\infty)\le(\bar\varepsilon_0/\varepsilon_{\rm basin})^{p_\star}$，即证 (i)。

**第 2 步（截断指标 $Z_n$ 的离散 Riccati 上界）**：
定义截断非负随机变量 $Z_n:=\bar\varepsilon_n\,\mathbf 1_{\{\tau>n\}}$（注意 $\bar\varepsilon_0\le\varepsilon_{\rm basin}\implies\tau>0$，故 $Z_0=\bar\varepsilon_0$）。由停时定义，$\{\tau>n+1\}=\{\tau>n\}\cap\{\bar\varepsilon_{n+1}\le\varepsilon_{\rm basin}\}\subseteq\{\tau>n\}$，故 $\mathbf 1_{\{\tau>n+1\}}\le\mathbf 1_{\{\tau>n\}}$。因 $\bar\varepsilon_{n+1}>0$ 且 $\mathbf 1_{\{\tau>n\}}\in\mathcal F_n$：
$$
\mathbb E[Z_{n+1}\mid\mathcal F_n]=\mathbb E\bigl[\bar\varepsilon_{n+1}\mathbf 1_{\{\tau>n+1\}}\mid\mathcal F_n\bigr]\le\mathbf 1_{\{\tau>n\}}\,\mathbb E[\bar\varepsilon_{n+1}\mid\mathcal F_n]\le\mathbf 1_{\{\tau>n\}}\bigl(\bar\varepsilon_n-\alpha_{\eta,G,B}\bar\varepsilon_n^2\bigr)=Z_n-\alpha_{\eta,G,B}\,Z_n^2,
$$
最后一等号用了幂等性 $(\mathbf 1_{\{\tau>n\}})^2=\mathbf 1_{\{\tau>n\}}$。两端取全期望并应用凸函数 $x\mapsto x^2$ 的 Jensen 不等式 $\mathbb E[Z_n^2]\ge(\mathbb E[Z_n])^2$：
$$
\mathbb E[Z_{n+1}]\;\le\;\mathbb E[Z_n] - \alpha_{\eta,G,B}\,\bigl(\mathbb E[Z_n]\bigr)^2\qquad(\forall n\ge 0).
$$
直接对 $z_n:=\mathbb E[Z_n]$ 调用引理 30.6，并注意到 $\{\tau=\infty\}\subseteq\{\tau>n\}$，立得
$$
\mathbb E\bigl[\bar\varepsilon_n\mathbf 1_{\{\tau=\infty\}}\bigr]\le\mathbb E\bigl[\bar\varepsilon_n\mathbf 1_{\{\tau>n\}}\bigr]=z_n\le\frac{1}{\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}\,n}.
$$

**第 3 步（倒数过程 $Y_n=1/\bar\varepsilon_n$ 的漂移上界与 Cauchy–Schwarz 匹配下界）**：
记 $Y_n:=1/\bar\varepsilon_n>1$，$\Delta_n:=\bar\varepsilon_{n+1}-\bar\varepsilon_n$。利用无近似的**精确代数恒等式**
$$
Y_{n+1}-Y_n=\frac{1}{\bar\varepsilon_{n+1}}-\frac{1}{\bar\varepsilon_n}=-\frac{\Delta_n}{\bar\varepsilon_n^2} + \frac{\Delta_n^2}{\bar\varepsilon_n^2\,\bar\varepsilon_{n+1}}.
$$
在 $\{\tau>n\}$ 上逐项估计条件期望：
1. 对第一项：由引理 30.3(3) 的下界 $\Delta_n\ge\eta\langle\nabla_\theta\bar\varepsilon(\theta_n),P\hat g_n^{(S)}\rangle-\frac12 D_\psi^2\kappa_\eta\eta^2\bar\varepsilon_n\|\hat g_n^{(S)}\|_P^2$，结合引理 30.5 的上界与定理 30.4(1) 的二阶矩界，有
   $$
   -\frac{\mathbb E[\Delta_n\mid\mathcal F_n]}{\bar\varepsilon_n^2}\;\le\;\eta\,C_1\sqrt{G-1} + \frac{1}{2}D_\psi^4\kappa_\eta\Bigl(\frac{1}{B}+G\varepsilon_{\rm basin}\Bigr)\eta^2.
   $$
2. 对第二项：由引理 30.3(1),(3)，沿线段 $\theta(s)=\theta_n+s\eta P\hat g_n^{(S)}$ 有 $\|\nabla_\theta\bar\varepsilon(\theta(s))\|_{P^{-1}}\le D_\psi\bar\varepsilon(\theta(s))\le D_\psi\kappa_\eta\bar\varepsilon_n$，积分中值定理给出逐路径界 $|\Delta_n|\le D_\psi\kappa_\eta\eta\bar\varepsilon_n\|\hat g_n^{(S)}\|_P$；同时引理 30.3(3) 给出逐路径下界 $\bar\varepsilon_{n+1}\ge\kappa_\eta^{-1}\bar\varepsilon_n$。故逐路径有
   $$
   \frac{\Delta_n^2}{\bar\varepsilon_n^2\,\bar\varepsilon_{n+1}}\;\le\;\frac{D_\psi^2\kappa_\eta^2\eta^2\bar\varepsilon_n^2\|\hat g_n^{(S)}\|_P^2}{\bar\varepsilon_n^2(\kappa_\eta^{-1}\bar\varepsilon_n)}=D_\psi^2\kappa_\eta^3\eta^2\,\frac{\|\hat g_n^{(S)}\|_P^2}{\bar\varepsilon_n},
   $$
   取条件期望得 $\mathbb E\bigl[\frac{\Delta_n^2}{\bar\varepsilon_n^2\bar\varepsilon_{n+1}}\mid\mathcal F_n\bigr]\le D_\psi^4\kappa_\eta^3\bigl(\frac1B+G\varepsilon_{\rm basin}\bigr)\eta^2$！

两项相加，证得对停止过程 $Y_{n\wedge\tau}$ 在一切 $k\ge 0$ 上成立 $\mathbb E[Y_{(k+1)\wedge\tau}-Y_{k\wedge\tau}\mid\mathcal F_k]=\mathbf 1_{\{\tau>k\}}\mathbb E[Y_{k+1}-Y_k\mid\mathcal F_k]\le\beta_{\eta,G}$。对 $k=0,\dots,n-1$ 累加得 $\mathbb E[Y_{n\wedge\tau}]\le\bar\varepsilon_0^{-1}+\beta_{\eta,G}n$。又在事件 $\{\tau=\infty\}$ 上恒有 $Y_{n\wedge\tau}=Y_n=1/\bar\varepsilon_n$ 且 $Y_{n\wedge\tau}>0$，故 $\mathbb E[\bar\varepsilon_n^{-1}\mathbf 1_{\{\tau=\infty\}}]\le\mathbb E[Y_{n\wedge\tau}]\le\bar\varepsilon_0^{-1}+\beta_{\eta,G}n$。最后对 $\mathbf 1_{\{\tau=\infty\}}=\bigl(\bar\varepsilon_n^{1/2}\mathbf 1_{\{\tau=\infty\}}\bigr)\bigl(\bar\varepsilon_n^{-1/2}\mathbf 1_{\{\tau=\infty\}}\bigr)$ 使用 Cauchy–Schwarz 不等式：
$$
\mathbb P(\tau=\infty)^2=\bigl(\mathbb E[\mathbf 1_{\{\tau=\infty\}}]\bigr)^2\le\mathbb E\bigl[\bar\varepsilon_n\mathbf 1_{\{\tau=\infty\}}\bigr]\cdot\mathbb E\bigl[\bar\varepsilon_n^{-1}\mathbf 1_{\{\tau=\infty\}}\bigr]\le\mathbb E\bigl[\bar\varepsilon_n\mathbf 1_{\{\tau=\infty\}}\bigr]\bigl(\bar\varepsilon_0^{-1}+\beta_{\eta,G}\,n\bigr),
$$
移项即得 (ii) 的双侧夹逼界。在体制 A 下因 $(\bar\varepsilon_n)$ 是非负有界超鞅且 $\mathbb E[\bar\varepsilon_n]\to 0$，由 Doob 超鞅收敛定理知极限几乎必然存在且必等于 $0$。

**第 4 步（一致尾高概率界与次优性转换）**：
(iii) 对 $k\ge n$ 考察条件于 $\mathcal F_n$ 的非负超鞅 $W_k:=\bar\varepsilon_{k\wedge\tau}\mathbf 1_{\{\tau>n\}}$（注意 $k\ge n$ 时若 $\tau>n$，则 $W_{k+1}=\bar\varepsilon_{(k+1)\wedge\tau}\mathbf 1_{\{\tau>n\}}$ 满足 $\mathbb E[W_{k+1}\mid\mathcal F_k]=\mathbf 1_{\{\tau>n\}}\mathbb E[\bar\varepsilon_{(k+1)\wedge\tau}\mid\mathcal F_k]\le W_k$，且 $W_n=Z_n$）。由非负超鞅的 Ville 极大值不等式，对任意 $\lambda>0$：
$$
\mathbb P\Bigl(\sup_{k\ge n}\bar\varepsilon_k>\lambda,\ \tau=\infty\Bigr)\le\mathbb P\Bigl(\sup_{k\ge n}W_k>\lambda\Bigr)\le\frac{\mathbb E[W_n]}{\lambda}=\frac{\mathbb E[Z_n]}{\lambda}\le\frac{1}{\lambda(\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}n)}.
$$
取 $\lambda=\frac{1}{\zeta(\bar\varepsilon_0^{-1}+\alpha_{\eta,G,B}n)}$ 并对 $\{\tau<\infty\}$ 作并集界即证 (iii)。(iv) 直接将 §0.1 的逐点次优性夹逼（体制 B 下 $J^\star-J(\theta)=\mu_0\bar\sigma_0\varepsilon(\theta)-\sum_{c\ge 1}\mu_c\bar\sigma_c\pi_\theta(c)\in[\Delta_{\rm cl}\varepsilon(\theta),\,\mu_0\bar\sigma_0\varepsilon(\theta)]$，逃逸事件上 $|J^\star-J(\theta_n)|\le 2R_{\max}$）代入 (ii) 与 (i) 即得。$\square$

> **机器核验（[`experiments/r38_positive_stochastic_rates.out`](../experiments/r38_positive_stochastic_rates.out) §S2–§S3）**：
> - **§S2a–S2c（Hessian 界与噪声地板反转）**：500 组随机多动作 $d=4$ 策略检验引理 30.3(2)，精确 Hessian 与四阶差分最大误差 $=7.857\times 10^{-8}$，算子范数比值最大值 $=0.999999\le 1$（0 违背）；镜像池 $\mu=(0.7,0.3),\eta=0.08$ 上，`(P)` 类每次 $q=2$ 跳跃后残差下界实测 $2.949\times 10^{-3}\ge 2.947\times 10^{-3}$（$G=2$）、$1.661\times 10^{-3}\ge 1.660\times 10^{-3}$（$G=4$）、$5.655\times 10^{-4}\ge 5.654\times 10^{-4}$（$G=8$）（0 违背，末端均值卡在 $3.38\times 10^{-3}$），而同步长 `(S)` 类平滑收敛至 $6.143\times 10^{-4}, 3.576\times 10^{-4}, 2.422\times 10^{-4}$（与 $1/n$ 预测吻合至 $3\%$ 内）。
> - **§S3a（体制 A：无限上下文 $\mathcal Q=[0,1]$ 两级 RLVR，含 $\delta>0$ 稳定项）**：在 $G\in\{2,4,8\},\ B=2,\ \delta\in\{0,\,0.5\delta_{\rm crit}\}$ 共 6 组配置、$n=4000$ 步（300 条轨迹）上，逐路径单调性 $100\%$ 成立，全部实测均值严格落入理论非渐近双侧夹逼区间（如 $G=4,\delta=0$：$4.1760\times 10^{-4}\le 5.3096\times 10^{-4}\le 1.4158\times 10^{-3}$；$G=4,\delta=0.217>0$：$7.1780\times 10^{-4}\le 9.7709\times 10^{-4}\le 3.1420\times 10^{-3}$），Ville 一致尾概率实测均为 $1.000\ge 0.900$。
> - **§S3b（体制 B：超越 `(H)` 条件的无限上下文四簇冲突模型）**：取 $\mu=(0.36,0.22,0.21,0.21)$（$\mu_0^2=0.1296<\|\mu_{-0}\|_2^2=0.1366$，总体 std 的 `(H)` 条件严格失效！），$G=4,B=4$，先验算出 $\varepsilon_1^{\rm samp}=0.12364, \varepsilon_{\rm basin}=0.06182, p_\star=4.62$，理论不逃逸下界 $0.998349$（实测 500 条路径 $8000$ 步不逃逸率 $=1.0000$），且 $4.0508\times 10^{-3}\le\mathbb E[\bar\varepsilon_N\mathbf 1_{\{\tau>N\}}]=9.7307\times 10^{-3}\le 1.2466\times 10^{-2}$ 严格满足双侧夹逼！

---

## 30.3 核心正向主定理二：衰减步长 `(P)` vs 固定步长 `(S)` 最优率统一、无限连续上下文间隔速率谱与全局非渐近驻点收敛界

### 3.1 衰减步长下总体 Std `(P)` 的非渐近速率谱与 $\Theta(n^{-1})$ 普适最优性统一

既然总体 std `(P)` 在固定步长下卡在 $\Theta(\eta^2)$ 噪声地板，自然问题是：若对 `(P)` 采用多项式衰减步长 $\eta_n=\eta_0(n+n_0)^{-\beta}$（$\beta\in(0,1)$），能否恢复理想连续流的 $O(n^{-2})$ 速率？下面的定理严格证明：**不能**——其最优衰减指标恰在 $\beta^\star=\frac12$ 处取到，最优速率恰好也是 **$\Theta(n^{-1})$**！

**定理 30.8（衰减步长下总体 Std `(P)` 的非渐近 $O\bigl(n^{-\min(2\beta,2(1-\beta))}\bigr)$ 界与 $\beta^\star=1/2$ 最优性）.**
考虑具有齐次边界尺度比 $\frac{\varepsilon_q(\theta)}{\bar\varepsilon(\theta)}\in[c_{\rm hom},C_{\rm hom}]\subset(0,\infty)$ 与正间隔对齐的无限上下文模型，总体 std 采用自适应饱和保护权重 $w_{n,m}=\frac{1}{\sigma_{q_{n,m}}(\theta_n)+\delta_0\eta_n}$（$\delta_0\ge 8R_{\max}B_\phi^2 p_+$，该项仅在 $\sigma_q\lesssim\eta_n\iff\varepsilon_q\lesssim\eta_n^2$ 的饱和地板区激活，在扩散区与纯 `1/\sigma_q` 等价；对步幅裁剪 $\|\eta_n P_n\hat g_n^{(P)}\|_2\le\frac{1}{4B_\phi}$ 结论完全相同），步长取 $\eta_n=\eta_0(n+n_0)^{-\beta}$（$\beta\in(0,1), n_0\ge 4$）。则：

1. **(a) 非渐近上界（对一切 $\beta\in(0,1)$ 与一切 $n\ge 1$）**：记 $\gamma(\beta):=\min\bigl(2\beta,\,2(1-\beta)\bigr)\in(0,1]$。存在仅依赖先验参数与 $(\eta_0,n_0,\beta,G,B)$ 的显式有限常数 $K_\star>0$，使得对一切 $n\ge 1$ 严格成立：
   $$
   \mathbb E[\bar\varepsilon_n]\;\le\;K_\star\,(n+n_0)^{-\min(2\beta,\,2(1-\beta))}.
   $$
   当且仅当 $\beta=\beta^\star:=\frac12$ 时，指数 $\min(2\beta,2(1-\beta))$ 达到唯一极大值 $1$，给出最优上界 $\mathbb E[\bar\varepsilon_n]\le K_\star(n+n_0)^{-1}=O(n^{-1})$。

2. **(b) 双向匹配速度极限下界（证明 $\beta^\star=1/2\implies\Theta(n^{-1})$ 不可超越）**：
   - **累积步长速度下限（一切 $\beta\in(0,1)$）**：存在显式常数 $C_{\rm up}>0$ 使对一切 $n\ge 1$ 有 $\mathbb E[\bar\varepsilon_n^{-1/2}]\le\bar\varepsilon_0^{-1/2}+C_{\rm up}\sum_{k=0}^{n-1}\eta_k$，从而对一切 $\beta\in(0,1)$ 与一切 $n\ge 1$ 无条件成立
     $$
     \mathbb E[\bar\varepsilon_n]\;\ge\;\left(\bar\varepsilon_0^{-1/2}+\frac{C_{\rm up}\eta_0}{1-\beta}\bigl((n+n_0)^{1-\beta}-n_0^{1-\beta}+1\bigr)\right)^{-2}=\Omega\bigl(n^{-2(1-\beta)}\bigr);
     $$
   - **噪声地板下限（$\beta\in(0,1/2]$）**：在多上下文冲突见证（定理 30.4(2)(ii) 的非对称镜像池 $\mu_1>\mu_2$）上，无正则总体 std `(P)` 满足路径级几乎必然下界
     $$
     \limsup_{n\to\infty}\,(n+n_0)^{2\beta}\,\bar\varepsilon_n \;\ge\; \frac{e^2\kappa_G^2\eta_0^2}{2 B^2 G^2} > 0\qquad\text{a.s.}
     $$

> **统一核心洞见（`(P)` 与 `(S)` 的随机边界等价性与免调优优势）**：在有限样本 $(B,G)<\infty$ 的真实随机梯度动力学中，连续时间理想流的 $t^{-2}$ 律是忽略离散二阶方差后的假象——**无论对总体 std `(P)` 最优调优衰减步长 $\eta_n\asymp n^{-1/2}$，还是对样本 std `(S)` 直接取常数步长 $\eta_n\equiv\eta$，离散随机过程所能达到的最优边界收敛阶本质上都是 $\Theta(n^{-1})$**；而且样本 std `(S)` 无需获知总体标准差 $\sigma_q$、亦无需任何步长衰减调度即可内生地自动消除噪声地板！

**证明**：
**(a)** 先建立 `(P)` 的全局无奇异二阶矩界：对任意上下文 $q$，记 $X_i:=r_q(a_i)-J_q(\theta)$（$\mathbb E[X_i]=0,\ \mathbb E[X_i^2]=\sigma_q^2$），$S_i:=S_q(a_i;\theta)$（$\mathbb E[S_i]=0,\ \|S_i\|_P\le 2B_\phi\sqrt{p_+}=:\tilde D$）。将 $N_q:=\frac1G\sum_{i=1}^G(X_i-\bar X)S_i=\frac{G-1}{G^2}\sum_{i=1}^G X_i S_i-\frac{1}{G^2}\sum_{i\ne j}X_i S_j$ 展开平方期望：交叉和 $\sum_{i\ne j}X_i S_j$ 中仅指标对重合项 $\{i,j\}=\{i',j'\}$ 非零，故 $\mathbb E\bigl[\|\sum_{i\ne j}X_i S_j\|_P^2\bigr]=G(G-1)(\sigma_q^2\operatorname{tr}(PF_q)+\|\nabla J_q\|_P^2)\le 2G(G-1)\tilde D^2\sigma_q^2$；结合 $\|\nabla J_q\|_P^2\le\sigma_q^2\operatorname{tr}(PF_q)\le D_\psi^2\sigma_q^2\varepsilon_q$，用 $(u+v)^2\le 2u^2+2v^2$ 得全局界
$$
\mathbb E\bigl[\|N_q\|_P^2\mid q,\theta\bigr]\le\frac{4\tilde D^2}{G}\sigma_q^2 + 2\kappa_G^2 D_\psi^2\sigma_q^2\varepsilon_q \implies \mathbb E\bigl[\|\hat g_n^{(P)}\|_P^2\mid\mathcal F_n\bigr]\le\frac{4\tilde D^2}{BG} + 3 D_\psi^2\bar\varepsilon_n.
$$
同时因 $w_{n,m}\le(\delta_0\eta_n)^{-1}$ 且 $\|N_q\|_2\le 2R_{\max}\cdot 2B_\phi$，由 $\delta_0\ge 8R_{\max}B_\phi^2 p_+$ 知 $\eta_n\|P_n\hat g_n^{(P)}\|_2\le\frac{1}{2B_\phi}$，故对数膨胀因子 $\kappa(\eta_n,\hat g_n^{(P)})\le e^2$ 全局有界！再看一阶负漂移：由 $\sigma_q(\theta)\le\Delta_{\max}\sqrt{C_{\rm hom}\bar\varepsilon(\theta)}$ 与齐次正对齐性，存在 $c_P>0,\ \tilde\delta_0>0$ 使
$$
-\eta_n\bigl\langle\nabla_\theta\bar\varepsilon(\theta_n),\,P_n\mathbb E[\hat g_n^{(P)}\mid\mathcal F_n]\bigr\rangle \;\le\; -c_P\,\eta_n\,\frac{\bar\varepsilon_n^2}{\sqrt{\bar\varepsilon_n}+\tilde\delta_0\eta_n}.
$$
考察辅助函数 $g(x):=\frac{x^2}{\sqrt{x}+b}$（$x>0, b=\tilde\delta_0\eta_n\ge 0$）：直接求二阶导数得
$$
g''(x)=\frac{\frac34 x + \frac94 b\sqrt{x} + 2b^2}{(\sqrt{x}+b)^3} > 0\qquad(\forall x>0,\ \forall b\ge 0),
$$
故 $g$ 在 $[0,\infty)$ 上严格凸！对引理 30.3(3) 两端取无条件期望并对 $g(\bar\varepsilon_n)$ 应用 Jensen 不等式，记 $e_n:=\mathbb E[\bar\varepsilon_n]$（取 $\eta_0$ 小或 $n_0$ 大使高阶项 $\frac32 e^2 D_\psi^4\eta_n^2 e_n^2\le\frac14 c_P\eta_n g(e_n)$ 且 $C_P\frac{\eta_n^2}{BG}\le\frac{1}{10}$，其中 $C_P:=2e^2 D_\psi^2\tilde D^2$），得确定性递推：
$$
e_{n+1}\;\le\;e_n - \frac{3}{4}c_P\,\eta_n\,\frac{e_n^2}{\sqrt{e_n}+\tilde\delta_0\eta_n} + C_P\,\frac{\eta_n^2}{BG}\,e_n.
$$
令 $M_{\rm fl}:=\max\bigl\{\tilde\delta_0^2,\,\bigl(\frac{8C_P}{c_P BG}\bigr)^2\bigr\}$，$f_n:=M_{\rm fl}\eta_n^2$，$\gamma:=\min(2\beta,2(1-\beta))\in(0,1]$，并取显式常数
$$
K_\star:=\max\left\{e_0\,n_0^\gamma,\ 4M_{\rm fl}\eta_0^2,\ \left(\frac{8\gamma}{c_P\eta_0}\right)^2\right\},\qquad B_n:=K_\star(n+n_0)^{-\gamma}.
$$
对 $n\ge 0$ 用数学归纳法证 $e_n\le B_n$：$n=0$ 由 $K_\star\ge e_0 n_0^\gamma$ 成立。设 $e_n\le B_n$：
- **情形 1（$e_n\le \frac{7}{10}B_n$）**：因 $n_0\ge 4,\ \gamma\le 1$，有 $\frac{B_{n+1}}{B_n}=\bigl(\frac{n+n_0}{n+n_0+1}\bigr)^\gamma\ge\frac45=0.80$；而 $e_{n+1}\le e_n(1+\frac{1}{10})\le\frac{77}{100}B_n<0.80 B_n\le B_{n+1}$。
- **情形 2（$\frac{7}{10}B_n<e_n\le B_n$）**：因 $\gamma\le 2\beta$ 且 $K_\star\ge 4M_{\rm fl}\eta_0^2$，有 $e_n>\frac12 K_\star(n+n_0)^{-\gamma}\ge 2M_{\rm fl}\eta_0^2(n+n_0)^{-2\beta}=2f_n>f_n$。在 $e_n>f_n$ 上，$\sqrt{e_n}>\tilde\delta_0\eta_n$（故 $\frac{e_n^2}{\sqrt{e_n}+\tilde\delta_0\eta_n}>\frac12 e_n^{3/2}$）且 $\frac18 c_P\eta_n e_n^{3/2}>C_P\frac{\eta_n^2}{BG}e_n$，从而 $e_{n+1}\le e_n-\frac14 c_P\eta_n e_n^{3/2}$。若 $e_n\le B_{n+1}$ 则 $e_{n+1}\le e_n\le B_{n+1}$ 直接成立；若 $B_{n+1}<e_n\le B_n$，则 $e_n^{3/2}>B_{n+1}^{3/2}\ge(0.8)^{3/2}B_n^{3/2}>\frac12 B_n^{3/2}$，且由 $\gamma\le 2(1-\beta)$ 知 $\beta+\frac32\gamma\le\gamma+1$，故
  $$
  e_{n+1}\le B_n - \frac{1}{8}c_P\eta_0 K_\star^{3/2}(n+n_0)^{-(\beta+\frac32\gamma)} \le B_n - \frac{1}{8}c_P\eta_0 K_\star^{3/2}(n+n_0)^{-(\gamma+1)} \le B_n - \gamma K_\star(n+n_0)^{-(\gamma+1)} \le B_{n+1},
  $$
  最后两步分别用了 $K_\star^{1/2}\ge\frac{8\gamma}{c_P\eta_0}$ 与凸函数 $(n+n_0)^{-\gamma}$ 的切线界 $B_n-B_{n+1}\le\gamma K_\star(n+n_0)^{-(\gamma+1)}$。归纳完成！

**(b)** 先证 $\Omega(n^{-2(1-\beta)})$：记 $V_k:=\log(\bar\varepsilon_{k+1}/\bar\varepsilon_k)$（$|V_k|\le 2$）。由 $\bar\varepsilon_{k+1}^{-1/2}-\bar\varepsilon_k^{-1/2}=\bar\varepsilon_k^{-1/2}(e^{-V_k/2}-1)\le\bar\varepsilon_k^{-1/2}(-\frac12 V_k+\frac{e}{8}V_k^2)$：一阶项 $\mathbb E[-V_k\mid\mathcal F_k]\le C_1'\eta_k\sqrt{\bar\varepsilon_k}$，乘 $\bar\varepsilon_k^{-1/2}$ 得 $O(\eta_k)$；二阶项利用 $\mathbb E[\|N_q\|_P^2\mid q,\theta]\le C_2'\sigma_q^2\le C_2''\bar\varepsilon_k$ 与分母 $(\sigma_q+\delta_0\eta_k)^2\ge c_0'(\bar\varepsilon_k+\delta_0^2\eta_k^2)$，结合均值不等式 $\bar\varepsilon_k+\delta_0^2\eta_k^2\ge 2\delta_0\eta_k\sqrt{\bar\varepsilon_k}$ 得
$$
\bar\varepsilon_k^{-1/2}\,\mathbb E[V_k^2\mid\mathcal F_k]\;\le\;C_3'\frac{\eta_k^2\,\bar\varepsilon_k}{\bar\varepsilon_k^{1/2}(\bar\varepsilon_k+\delta_0^2\eta_k^2)} = C_3'\frac{\eta_k^2\sqrt{\bar\varepsilon_k}}{\bar\varepsilon_k+\delta_0^2\eta_k^2}\;\le\;\frac{C_3'}{2\delta_0}\,\eta_k\qquad(\forall \bar\varepsilon_k\in(0,1)).
$$
求和得 $\mathbb E[\bar\varepsilon_n^{-1/2}]\le\bar\varepsilon_0^{-1/2}+C_{\rm up}\sum_{k=0}^{n-1}\eta_k$，由凸函数 $x\mapsto x^{-1/2}$ 的 Jensen 不等式 $(\mathbb E[\bar\varepsilon_n])^{-1/2}\le\mathbb E[\bar\varepsilon_n^{-1/2}]$ 即得 $\Omega(n^{-2(1-\beta)})$。再证 $\beta\in(0,1/2]$ 的路径级地板：在镜像池无正则 `(P)` 中，因 $\beta\le\frac12\implies\sum_k\eta_k=\infty$（若 $\varepsilon_k$ 有正下界则信息步无穷多次，若趋零则已不可能恒定），定理 30.4(2)(ii) 中的事件 $E_k$ 仍无穷多次 a.s. 发生；在第 $\tau_j$ 步发生时，$\alpha_{\tau_j-1}=\frac{\eta_{\tau_j-1}\kappa_G}{BG}$，同法极小化 $g(\varepsilon)=\varepsilon e^{2\alpha_{\tau_j-1}/\sqrt{\varepsilon}}\ge e^2\alpha_{\tau_j-1}^2$，即得 $\varepsilon_{\tau_j}\ge\frac{e^2\kappa_G^2\eta_0^2}{2B^2G^2}(\tau_j+n_0)^{-2\beta}$ 无穷多次成立。$\square$

---

### 3.2 只有无限上下文空间 $(\mathcal Q,\mu)$ 才涌现的连续间隔尾分布速率谱

考察沿单位分离方向 $v^\star\in\mathbb S^{d-1}$ 的无限上下文正间隔族：对每个 $q\in\mathcal Q$，二值动作特征差满足 $P\psi_q=\gamma(q)v^\star$（即 $\pi_\theta(a_q^\star\mid q)=(1+e^{-\gamma(q)R})^{-1}$，$R=\langle v^\star,\theta\rangle$，先验有界 $0<\gamma(q)\le\Gamma_{\max}<\infty$，奖励差 $\Delta_q\ge\Delta_{\min}>0$，$\delta=0$）。在有限池 $|\mathcal Q|<\infty$ 中，$\gamma(q)$ 只能在有限集上取值，故必有正原子质量落在 $\gamma_{\min}>0$ 上；而在**无限连续上下文空间 $|\mathcal Q|=\infty$** 中，$\gamma(q)$ 在 $\mu$ 下的先验边缘分布 $F_\gamma(s):=\mu(\{q\in\mathcal Q:\gamma(q)\le s\})$ 催生出三档截然不同的收敛相！

记连续时间精确期望流 $\dot R^{(S)}=\int_{\mathcal Q}\gamma(q)\alpha_G(\varepsilon_q(R))\,\mathrm d\mu(q)$ 与 $\dot R^{(P)}=\kappa_G\int_{\mathcal Q}\gamma(q)\sqrt{\varepsilon_q(R)(1-\varepsilon_q(R))}\,\mathrm d\mu(q)$，以及最坏上下文残差 $\varepsilon_{\sup}(\theta):=\operatorname*{ess\,sup}_{q\in\mathcal Q}\varepsilon_q(\theta)$。

**定理 30.9（无限上下文空间 $(\mathcal Q,\mu)$ 三档先验 Margin 尾分布收敛速率谱）.**
设初值 $\theta_0=R_0 v^\star$（$R_0>0$），样本 std 离散随机链取固定步长 $\eta\in(0,\eta_{\max})$（记物理时间 $t_n:=\eta n$）。

1. **相区 (a)：正间隔下界含原子质量（$\gamma_{\min}>0$ 且 $\mu_0:=\mu(\{\gamma(q)=\gamma_{\min}\})>0$）**：
   - 样本 std `(S)` 的期望流与固定步长随机链均满足双侧非渐近包络：
     $$
     \bar\varepsilon^{(S)}(t)\sim\frac{1}{\gamma_{\min}^2\sqrt{G-1}\,t}=\Theta(t^{-1}),\qquad
     \mathbb E\bigl[\bar\varepsilon_n^{(S)}\bigr]=\Theta\left(\frac{1}{\eta\gamma_{\min}^2\sqrt{G-1}\,n}\right);
     $$
   - 总体 std `(P)` 期望流为 $\bar\varepsilon^{(P),\mathrm{ODE}}(t)\sim\frac{4}{\mu_0\kappa_G^2\gamma_{\min}^2 t^2}=\Theta(t^{-2})$，而衰减步长 $\beta^\star=1/2$ 随机链为 $\Theta(n^{-1})$。

2. **相区 (b)：正间隔下界无原子但具幂次消失边界密度（$\gamma_{\min}>0$，且当 $u\downarrow 0$ 时 $F_\gamma(\gamma_{\min}+u)=c_0 u^\nu(1+o(1))$，$\nu>0, c_0>0$）**：
   由 Laplace 渐近积分的 **Watson 引理**：
   - **样本 std `(S)` 的对数修正与边界抵消二分现象**：沿 `(S)` 流有 $e^{\gamma_{\min}R(t)}R(t)^\nu\sim c_0\Gamma(\nu+1)\gamma_{\min}^2\sqrt{G-1}\,t$，故 $R(t)=\frac{1}{\gamma_{\min}}\log t-\frac{\nu}{\gamma_{\min}}\log\log t+O(1)$；由此**最坏活跃上下文残差 $\varepsilon_{\sup}^{(S)}$ 涌现精确对数减速 $\Theta\bigl((\log t)^\nu/t\bigr)$**，而总体平均残差 $\bar\varepsilon^{(S)}$ 中边界薄层测度因子 $R(t)^{-\nu}\asymp(\log t)^{-\nu}$ 与 $(\log t)^\nu$ 精确相消：
     $$
     \varepsilon_{\sup}^{(S)}(t)\sim\frac{(\log t)^\nu}{c_0\Gamma(\nu+1)\gamma_{\min}^{\nu+2}\sqrt{G-1}\,t}=\Theta\left(\frac{(\log t)^\nu}{t}\right),\qquad
     \bar\varepsilon^{(S)}(t)\sim\frac{1}{\gamma_{\min}^2\sqrt{G-1}\,t}=\Theta(t^{-1});
     $$
   - **总体 std `(P)` 的总体平均对数减速**：沿 `(P)` 期望流有 $e^{\frac12\gamma_{\min}R(t)}R(t)^\nu\sim 2^{\nu-1}\kappa_G c_0\Gamma(\nu+1)\gamma_{\min}^2 t$，平方后仅消去一重 $(\log t)^\nu$，导致**总体平均残差本身涌现对数修正**：
     $$
     \bar\varepsilon^{(P),\mathrm{ODE}}(t)\sim\frac{4\,\bigl(\log t\bigr)^\nu}{\kappa_G^2 c_0\Gamma(\nu+1)\gamma_{\min}^{\nu+2}\,t^2}=\Theta\left(\frac{(\log t)^\nu}{t^2}\right),
     $$
     进而在最优衰减步长 $\eta_n=\eta_0(n+n_0)^{-1/2}$（累积有效时间 $\tau_n=\sum_{k<n}\eta_k\asymp\sqrt{n}$）下，随机 `(P)` 链的总体平均残差恰为 **$\Theta\bigl((\log n)^\nu / n\bigr)$**！

3. **相区 (c)：无间隔下界的先验 Tsybakov 尾分布（$\gamma_{\min}=0$，且存在 $u_0>0, 0<c_\nu\le C_\nu<\infty, \nu>0$ 使对一切 $u\in(0,u_0]$ 有 $c_\nu u^\nu\le F_\gamma(u)\le C_\nu u^\nu$）**：
   **总体 std `(P)` 与样本 std `(S)` 的指数差距彻底消失，二者期望流与离散随机链统一相变为次线性幂律 $\Theta\bigl(t^{-\frac{\nu}{\nu+2}}\bigr)$**！
   - **(i) 精确期望流闭式常数**：若当 $u\downarrow 0$ 时 $F_\gamma(u)=c_0 u^\nu(1+o(1))$，记 $I_1(\nu):=\int_0^\infty\frac{x^{\nu-1}}{1+e^x}\,\mathrm dx$（当 $\nu=1$ 时 $I_1(1)=\log 2$；$\nu\ne 1$ 时 $I_1(\nu)=(1-2^{1-\nu})\Gamma(\nu)\zeta(\nu)$）、$I_{S,G}(\nu+1):=\int_0^\infty x^\nu\alpha_G((1+e^x)^{-1})\,\mathrm dx$（$G=2$ 时分部积分得 $I_{S,2}(\nu+1)=\nu I_1(\nu)$）及 $I_P(\nu+1):=\int_0^\infty\frac{x^\nu e^{x/2}}{1+e^x}\,\mathrm dx$，则当 $t\to\infty$ 时：
     $$
     \bar\varepsilon^{(S),\mathrm{ODE}}(t)\sim\frac{c_0\nu I_1(\nu)}{\bigl((\nu+2)c_0\nu I_{S,G}(\nu+1)\,t\bigr)^{\frac{\nu}{\nu+2}}}=\Theta\bigl(t^{-\frac{\nu}{\nu+2}}\bigr),\qquad
     \bar\varepsilon^{(P),\mathrm{ODE}}(t)\sim\frac{c_0\nu I_1(\nu)}{\bigl((\nu+2)\kappa_G c_0\nu I_P(\nu+1)\,t\bigr)^{\frac{\nu}{\nu+2}}}=\Theta\bigl(t^{-\frac{\nu}{\nu+2}}\bigr).
     $$
   - **(ii) 样本 std 随机链的非渐近双侧期望夹逼界**：对任意固定步长 $\eta\in(0,\eta_{\max,\nu})$、任意 $B\ge 1, G\ge 2$，存在仅依赖先验参数的常数 $0<K_-(\nu)\le K_+(\nu)<\infty$，使对**一切 $n\ge 1$** 无条件成立：
     $$
     K_-(\nu)\,\bigl(R_0^{\nu+2} + \eta\sqrt{G-1}\,n\bigr)^{-\frac{\nu}{\nu+2}} \;\le\; \mathbb E\bigl[\bar\varepsilon_n^{(S)}\bigr] \;\le\; K_+(\nu)\,\bigl(\bar\varepsilon_0^{-\frac{\nu+2}{\nu}} + \eta\sqrt{G-1}\,n\bigr)^{-\frac{\nu}{\nu+2}} = \Theta\Bigl(n^{-\frac{\nu}{\nu+2}}\Bigr).
     $$
     （对于带步幅裁剪 $\|\Delta\theta_n\|_2\le D_{\max}$ 的总体 std `(P)` 随机链，同样对一切 $\nu>0$ 满足双侧期望界 $\mathbb E[\bar\varepsilon_n^{(P)}]=\Theta\bigl(n^{-\frac{\nu}{\nu+2}}\bigr)$。）

**证明**：
**(1) 相区 (a)**：当 $\mu(\{\gamma=\gamma_{\min}\})=\mu_0>0$ 时，因 $\gamma(q)\ge\gamma_{\min}>0$，定理 30.7（体制 A，$\gamma_\times=\gamma_{\min}^2$）直接给出 `(S)` 随机链的非渐近双侧 $\Theta\bigl(1/(\eta\gamma_{\min}^2\sqrt{G-1}n)\bigr)$ 界；连续流下 $\gamma(q)>\gamma_{\min}$ 的部分呈更高阶衰减，或即便全部贴近 $\gamma_{\min}$，都有 $\frac{\mathrm d}{\mathrm dt}\bar\varepsilon(R(t))=-\gamma_{\min}^2\sqrt{G-1}\bar\varepsilon^2(1+o(1))$，积分即得 $\bar\varepsilon^{(S)}(t)\sim(\gamma_{\min}^2\sqrt{G-1}\,t)^{-1}$。

**(2) 相区 (b)**：令 $u=\gamma(q)-\gamma_{\min}\ge 0$。当 $R\to\infty$ 时，$\varepsilon_q(R)=(1+e^{(\gamma_{\min}+u)R})^{-1}=e^{-\gamma_{\min}R}e^{-uR}\bigl(1+O(e^{-\gamma_{\min}R})\bigr)$。对 Stieltjes 积分分部积分并作变量代换 $x=uR$（控制收敛 / Watson 引理）：
$$
\bar\varepsilon(R)=\int_0^\infty\frac{\mathrm dF_\gamma(\gamma_{\min}+u)}{1+e^{(\gamma_{\min}+u)R}} = e^{-\gamma_{\min}R}\,R\int_0^\infty e^{-uR}F_\gamma(\gamma_{\min}+u)\,\mathrm du\bigl(1+o(1)\bigr) \sim c_0\Gamma(\nu+1)\,e^{-\gamma_{\min}R}\,R^{-\nu}.
$$
- 对 `(S)` 流：同理 $\dot R^{(S)}=\sqrt{G-1}\int_0^\infty(\gamma_{\min}+u)e^{-(\gamma_{\min}+u)R}\,\mathrm dF_\gamma(\gamma_{\min}+u)(1+o(1))\sim\sqrt{G-1}\,\gamma_{\min}c_0\Gamma(\nu+1)e^{-\gamma_{\min}R}R^{-\nu}$。移项积分：因 $\frac{\mathrm d}{\mathrm dR}\bigl(\frac{1}{\gamma_{\min}}e^{\gamma_{\min}R}R^\nu\bigr)=e^{\gamma_{\min}R}R^\nu(1+\frac{\nu}{\gamma_{\min}R})\sim e^{\gamma_{\min}R}R^\nu$，得 $e^{\gamma_{\min}R(t)}R(t)^\nu\sim c_0\Gamma(\nu+1)\gamma_{\min}^2\sqrt{G-1}\,t$。两边取对数得 $\gamma_{\min}R(t)=\log t-\nu\log\bigl(\frac{\log t}{\gamma_{\min}}\bigr)+O(1)$，故 $\varepsilon_{\sup}^{(S)}(t)=(1+e^{\gamma_{\min}R(t)})^{-1}\sim e^{-\gamma_{\min}R(t)}\sim\frac{(\log t)^\nu}{c_0\Gamma(\nu+1)\gamma_{\min}^{\nu+2}\sqrt{G-1}\,t}$；而将 $e^{\gamma_{\min}R(t)}R(t)^\nu$ 直接整体代入 $\bar\varepsilon(R)\sim c_0\Gamma(\nu+1)(e^{\gamma_{\min}R}R^\nu)^{-1}$，因子 $R(t)^\nu$ 精确约去，给出 $\bar\varepsilon^{(S)}(t)\sim(\gamma_{\min}^2\sqrt{G-1}\,t)^{-1}$！
- 对 `(P)` 流：因 $\sqrt{\varepsilon_q(R)}\sim e^{-\frac12\gamma_{\min}R}e^{-\frac12 uR}$，代换 $x=uR/2$ 得 $\dot R^{(P)}\sim\kappa_G\gamma_{\min}c_0\Gamma(\nu+1)2^\nu e^{-\frac12\gamma_{\min}R}R^{-\nu}$。积分 $\frac{2}{\gamma_{\min}}e^{\frac12\gamma_{\min}R}R^\nu\sim\kappa_G\gamma_{\min}c_0\Gamma(\nu+1)2^\nu t$，解出 $R(t)\sim\frac{2}{\gamma_{\min}}\log t$ 及 $e^{-\frac12\gamma_{\min}R(t)}\sim\frac{R(t)^\nu}{2^{\nu-1}\kappa_G c_0\Gamma(\nu+1)\gamma_{\min}^2 t}\sim\frac{2(\log t)^\nu}{\kappa_G c_0\Gamma(\nu+1)\gamma_{\min}^{\nu+2}t}$。平方后代入 $\bar\varepsilon(R)\sim c_0\Gamma(\nu+1)e^{-\gamma_{\min}R}R^{-\nu}$（注意 $R(t)^{-\nu}\sim 2^{-\nu}\gamma_{\min}^\nu(\log t)^{-\nu}$），一重 $(\log t)^\nu$ 约去而另一重保留，精确化简得 $\bar\varepsilon^{(P),\mathrm{ODE}}(t)\sim\frac{4(\log t)^\nu}{\kappa_G^2 c_0\Gamma(\nu+1)\gamma_{\min}^{\nu+2}t^2}$！

**(3) 相区 (c)**：(i) 当 $F_\gamma(u)=c_0 u^\nu(1+o(1))$ 时，分部积分与代换 $x=uR$ 直接给出 $\bar\varepsilon(R)=\int_0^{\Gamma_{\max}}\frac{R e^{uR}}{(1+e^{uR})^2}F_\gamma(u)\,\mathrm du + O(e^{-\Gamma_{\max}R})\sim c_0\int_0^\infty\frac{x^\nu e^x}{(1+e^x)^2}\,\mathrm dx\cdot R^{-\nu}=c_0\nu I_1(\nu)R^{-\nu}$；同理 $\dot R^{(S)}\sim c_0\nu I_{S,G}(\nu+1)R^{-(\nu+1)}$ 与 $\dot R^{(P)}\sim\kappa_G c_0\nu I_P(\nu+1)R^{-(\nu+1)}$，分离变量积分 $\frac{1}{\nu+2}R^{\nu+2}\sim C_{\rm flow}t$ 回代即得两式。

(ii) 现严格证明随机链 `(S)` 的非渐近双侧夹逼界（无需 $F_\gamma$ 可微！）：由 $\Delta R_n=\eta\langle v^\star,P\hat g_n^{(S)}\rangle\ge 0$ 知 $R_n\ge R_0>0$ 逐路径单调不减。
- **关于 $R$ 的三组非渐近积分夹逼**：
  1. 对任意 $R\ge R_0$，在 $u\le\min(u_0,1/R)$ 上 $(1+e^{uR})^{-1}\ge(1+e)^{-1}$，故 $\bar\varepsilon(R)\ge\frac{1}{1+e}F_\gamma(\min(u_0,1/R))\ge a_- R^{-\nu}$；反之分部积分结合 $F_\gamma(u)\le C_\nu u^\nu\mathbf 1_{u\le u_0}+\mathbf 1_{u>u_0}$ 给出 $\bar\varepsilon(R)\le a_+ R^{-\nu}$（$0<a_-\le a_+<\infty$）。
  2. 取比例倍数 $M:=(2C_\nu/c_\nu)^{1/\nu}>1$。当 $R\ge M/u_0$ 时，区间 $I_R:=[1/R,\,M/R]\subseteq(0,u_0]$ 满足测度下界 $\mu(\{\gamma(q)\in I_R\})=F_\gamma(M/R)-F_\gamma(1/R^-)\ge c_\nu M^\nu R^{-\nu}-C_\nu R^{-\nu}=C_\nu R^{-\nu}>0$！在 $I_R$ 上 $\gamma(q)\ge 1/R$ 且 $\varepsilon_q(1-\varepsilon_q)\ge\frac{e^M}{(1+e^M)^2}>0$，结合 $R\in[R_0,M/u_0]$ 上的紧正下界与分部积分上界，对一切 $R\ge R_0$ 成立：
     $$
     b_- R^{-(\nu+1)}\;\le\;-\frac{\mathrm d\bar\varepsilon}{\mathrm dR}(R)=\int_{\mathcal Q}\gamma(q)\varepsilon_q(1-\varepsilon_q)\,\mathrm d\mu(q)\;\le\;b_+ R^{-(\nu+1)},
     $$
     且 $\mathbb E[\Delta R_n\mid\mathcal F_n]\in\bigl[\eta\tilde b_-\sqrt{G-1}R_n^{-(\nu+1)},\,\eta\tilde b_+\sqrt{G-1}R_n^{-(\nu+1)}\bigr]$。
  3. 对二阶导数与梯度二阶矩：因 $0\le\frac{\mathrm d^2}{\mathrm dR^2}(1+e^{uR})^{-1}\le u^2 e^{-uR}$，分部积分给出 $0\le\frac{\mathrm d^2\bar\varepsilon}{\mathrm dR^2}(R)\le d_+ R^{-(\nu+2)}$；同理单样本二阶矩 $\mathbb E[(\langle v^\star,P\hat g_{n,1}^{(S)}\rangle)^2\mid R_n]\le\int_{\mathcal Q}\gamma(q)^2\varepsilon_q(R_n)\,\mathrm d\mu(q)\le d_+ R_n^{-(\nu+2)}$，故
     $$
     \mathbb E\bigl[(\Delta R_n)^2\mid\mathcal F_n\bigr]\;\le\;\eta^2\Bigl(\frac{d_+}{B}R_n^{-(\nu+2)} + \tilde b_+^2(G-1)R_n^{-2(\nu+1)}\Bigr).
     $$
- **非渐近上界**：因 $\Delta R_n\ge 0$，在线段 $[R_n,R_n+\Delta R_n]$ 上 $R\ge R_n$，故 $\frac{\mathrm d^2\bar\varepsilon}{\mathrm dR^2}(R)\le d_+ R^{-(\nu+2)}\le d_+ R_n^{-(\nu+2)}$！二阶 Taylor 展开给出
  $$
  \mathbb E[\bar\varepsilon_{n+1}-\bar\varepsilon_n\mid\mathcal F_n]\;\le\;-\eta\,b_-\tilde b_-\sqrt{G-1}\,R_n^{-2(\nu+1)} + \frac{1}{2}d_+ R_n^{-(\nu+2)}\,\mathbb E\bigl[(\Delta R_n)^2\mid\mathcal F_n\bigr].
  $$
  注意二阶项阶数为 $O\bigl(\eta^2 B^{-1}R_n^{-(2\nu+4)}\bigr)=O(R_n^{-2})\cdot R_n^{-2(\nu+1)}$，因 $R_n\ge R_0>0$，取纯先验步长上限 $\eta<\eta_{\max,\nu}$ 使二阶项不超过一阶项的一半，并代入 $R_n\le(\bar\varepsilon_n/a_-)^{-1/\nu}\implies R_n^{-2(\nu+1)}\ge a_-^{-\frac{2(\nu+1)}{\nu}}\bar\varepsilon_n^{\,2+\frac{2}{\nu}}$，取全期望并对严格凸函数 $x\mapsto x^{2+2/\nu}$ 应用 Jensen 不等式：
  $$
  \mathbb E[\bar\varepsilon_{n+1}]\;\le\;\mathbb E[\bar\varepsilon_n] - c_\star\eta\sqrt{G-1}\,\bigl(\mathbb E[\bar\varepsilon_n]\bigr)^{1+r},\qquad r:=\frac{\nu+2}{\nu}>1.
  $$
  令 $e_n:=\mathbb E[\bar\varepsilon_n]>0$。因为 $\psi(x):=x^{-r}$ 在 $(0,\infty)$ 上严格凸（$\psi''(x)=r(r+1)x^{-(r+2)}>0$），切线不等式给出**无近似一步递推**：
  $$
  e_{n+1}^{-r}\;\ge\;e_n^{-r} - r\,e_n^{-(r+1)}(e_{n+1}-e_n)\;\ge\;e_n^{-r} + r c_\star\eta\sqrt{G-1}.
  $$
  累加 $0$ 到 $n-1$ 并取 $-1/r=-\frac{\nu}{\nu+2}$ 次幂即得非渐近上界！
- **非渐近下界**：考察 $W_n:=R_n^{\nu+2}$。因逐路径 $0\le\Delta R_n\le\frac12\eta\Gamma_{\max}\sqrt{G-1}=:\delta_{\max}$，在 $[R_n,R_n+\Delta R_n]$ 上二阶导数 $(\nu+2)(\nu+1)R^\nu\le C_\nu''(R_n^\nu+\delta_{\max}^\nu)$，故
  $$
  \mathbb E[R_{n+1}^{\nu+2}-R_n^{\nu+2}\mid\mathcal F_n]\le (\nu+2)R_n^{\nu+1}\mathbb E[\Delta R_n\mid\mathcal F_n] + \frac12 C_\nu''(R_n^\nu+\delta_{\max}^\nu)\mathbb E[(\Delta R_n)^2\mid\mathcal F_n]\le C_+''\eta\sqrt{G-1},
  $$
  这里用了 $R_n^{\nu+1}\cdot R_n^{-(\nu+1)}=1$ 与 $R_n^\nu\cdot R_n^{-(\nu+2)}=R_n^{-2}\le R_0^{-2}$！累加得 $\mathbb E[R_n^{\nu+2}]\le R_0^{\nu+2}+C_+''\eta\sqrt{G-1}\,n$。最后结合 $\bar\varepsilon_n\ge a_- R_n^{-\nu}=a_-(R_n^{\nu+2})^{-\frac{\nu}{\nu+2}}$ 并对 $(0,\infty)$ 上的凸函数 $y\mapsto y^{-\frac{\nu}{\nu+2}}$ 应用 Jensen 不等式：
  $$
  \mathbb E[\bar\varepsilon_n]\;\ge\;a_-\,\mathbb E\Bigl[\bigl(R_n^{\nu+2}\bigr)^{-\frac{\nu}{\nu+2}}\Bigr]\;\ge\;a_-\,\bigl(\mathbb E[R_n^{\nu+2}]\bigr)^{-\frac{\nu}{\nu+2}}\;\ge\;a_-\bigl(R_0^{\nu+2}+C_+''\eta\sqrt{G-1}\,n\bigr)^{-\frac{\nu}{\nu+2}}.\qquad\square
  $$

---

### 3.3 全局（非边界区）无限上下文小批量样本 Std SGD 的非渐近驻点收敛定理

最后，我们将分析从渐近边界区扩展到**全局任意非边界参数域 $\theta\in\mathbb R^d$**，建立无限上下文小批量样本 std SGD 在实用平滑 $\delta>0$ 下的非渐近一阶驻点收敛界。核心技术突破是：**先证明一个完全不依赖轨迹下界 $\sigma_{\min}$ 的全局一致 $O(1/G)$ 样本偏置引理**！

**引理 30.10（无 $\sigma_{\min}$ 假设的全局一致 $O(1/G)$ 样本 Std 偏置引理）.**
设 $|r_q(a)|\le R_{\max}$，$\|S_q(a;\theta)\|_2\le B_S$（线性 Softmax 下 $B_S=2B_\phi$），固定先验平滑常数 $\delta>0$。对每个 $q\in\mathcal Q$，记平滑总体核梯度 $u_{\delta,G}^{\rm pop}(q,\theta):=\frac{\kappa_G\,\nabla_\theta J_q(\theta)}{\sigma_q(\theta)+\delta}$（对应加法平滑 $w_q=1/(s_q+\delta)$）或 $\frac{\kappa_G\,\nabla_\theta J_q(\theta)}{\sqrt{\sigma_q(\theta)^2+\delta^2}}$（对应二次平滑 $w_q=1/\sqrt{s_q^2+\delta^2}$），以及总体平均 $F_{\delta,G}^{\rm pop}(\theta):=\int_{\mathcal Q}u_{\delta,G}^{\rm pop}(q,\theta)\,\mathrm d\mu(q)$。则对**一切 $\theta\in\mathbb R^d$**（含 $\sigma_q(\theta)\to 0$ 的任意近边界点）、**一切 $G\ge 2$** 与**任意 $(\mathcal Q,\mu)$**，有限 $G$ 样本偏置 $b_G(\theta):=\mathbb E[\hat g_n^{(S)}\mid\theta]-F_{\delta,G}^{\rm pop}(\theta)$ 满足全局一致界：
$$
\bigl\|b_G(\theta)\bigr\|_2 \;\le\; \frac{C_{\rm bias}(R_{\max},B_S,\delta)}{G},
$$
其中 $C_{\rm bias}(R_{\max},B_S,\delta):=C_0\,B_S\bigl(\frac{R_{\max}}{\delta}+\frac{R_{\max}^2}{\delta^2}\bigr)$（$C_0>0$ 为绝对数值常数）。

**证明**：只需对每个固定 $(q,\theta)$ 证明 $\|\mathbb E[N_q w_q]-u_{\delta,G}^{\rm pop}(q,\theta)\|_2\le C_{\rm bias}/G$，其中 $N_q=\frac1G\sum_{i=1}^G(X_i-\bar X)S_i$，$\mathbb E[N_q]=\kappa_G\nabla_\theta J_q(\theta)$，$\sigma:=\sigma_q(\theta)\ge 0, s:=s_q\ge 0$。以加法平滑 $w_q=(s+\delta)^{-1}$ 为例（二次平滑由光滑映射 $u\mapsto(u+\delta^2)^{-1/2}$ 的全局导数界 $|\psi_\delta'|\le\frac12\delta^{-3},|\psi_\delta''|\le\frac34\delta^{-5}$ 更直接得出）：
- **情形 1（$\sigma\le R_{\max}/\sqrt{G}$）**：由逐路径 Cauchy–Schwarz $\|N_q\|_2\le s_q B_S$ 直接给出二阶矩界 $\mathbb E[\|N_q\|_2^2]\le B_S^2\mathbb E[s_q^2]\le 6 B_S^2\sigma^2\le\frac{6 B_S^2 R_{\max}^2}{G}$ 以及 $\mathbb E[(s-\sigma)^2]\le\mathbb E[s^2]+\sigma^2\le 2\sigma^2\le\frac{2R_{\max}^2}{G}$，由 Cauchy–Schwarz 不等式一步得：
  $$
  \Bigl\|\mathbb E\Bigl[N_q\Bigl(\frac{1}{s+\delta}-\frac{1}{\sigma+\delta}\Bigr)\Bigr]\Bigr\|_2 \le \frac{1}{\delta^2}\,\mathbb E\bigl[\|N_q\|_2|s-\sigma|\bigr]\le\frac{1}{\delta^2}\Bigl(\frac{6 B_S^2 R_{\max}^2}{G}\Bigr)^{1/2}\Bigl(\frac{2R_{\max}^2}{G}\Bigr)^{1/2}=\frac{2\sqrt{3}\,R_{\max}^2 B_S}{\delta^2\,G}.
  $$
- **情形 2（$\sigma>R_{\max}/\sqrt{G}$）**：使用无截断精确有理分式分解恒等式：
  $$
  \frac{1}{s+\delta}-\frac{1}{\sigma+\delta}=-\frac{s^2-\sigma^2}{2\sigma(\sigma+\delta)^2} + \frac{(s-\sigma)^2(s+2\sigma+\delta)}{2\sigma(\sigma+\delta)^2(s+\delta)}.
  $$
  1. 对第一项：由 `proof/24` 定理 24.3(a) 的精确有限 $G$ 协方差公式，因 $|X_i|\le 2R_{\max}\implies\|J_q^{(3)}\|_2=|\mathbb E[X^3 S]|\le 2R_{\max}B_S\sigma^2$ 且 $\|\nabla J_q\|_2\le B_S\sigma$，有 $\|\mathbb E[N_q(s^2-\sigma^2)]\|_2\le\frac{10 R_{\max}B_S\sigma^2}{G}$（注意分子自带因子 $\sigma^2$！）；除以 $2\sigma(\sigma+\delta)^2$ 并用均值不等式 $\frac{\sigma}{(\sigma+\delta)^2}\le\frac{1}{4\delta}$，得第一项范数 $\le\frac{5 R_{\max}B_S}{4\delta\,G}$！
  2. 对第二项：注意 $\frac{s+2\sigma+\delta}{(\sigma+\delta)(s+\delta)}=\frac{1}{\sigma+\delta}+\frac{\sigma}{(\sigma+\delta)(s+\delta)}\le\frac{2}{\delta}$，故系数不超过 $\frac{1}{\sigma\delta^2}$。又 $|s-\sigma|=\frac{|s^2-\sigma^2|}{s+\sigma}\le\frac{|s^2-\sigma^2|}{\sigma}$，由中心化样本方差的四阶矩界 $\mathbb E[(s^2-\sigma^2)^4]\le C_4'\bigl(\frac{R_{\max}^6\sigma^2}{G^3}+\frac{R_{\max}^4\sigma^4}{G^2}\bigr)$ 及当前条件 $\sigma^2>R_{\max}^2/G$（使 $\frac{R_{\max}^6\sigma^2}{G^3\sigma^4}=\frac{R_{\max}^6}{G^3\sigma^2}<\frac{R_{\max}^4}{G^2}$），得 $\mathbb E[(s-\sigma)^4]\le\frac{2C_4' R_{\max}^4}{G^2}$。由 Cauchy–Schwarz 配上 $(\mathbb E[\|N_q\|_2^2])^{1/2}\le\sqrt{6}B_S\sigma$，因子 $\sigma$ 精确约消：
     $$
     \frac{1}{\sigma\delta^2}\,\mathbb E\bigl[\|N_q\|_2(s-\sigma)^2\bigr]\le\frac{1}{\sigma\delta^2}\bigl(\sqrt{6}B_S\sigma\bigr)\Bigl(\frac{\sqrt{2C_4'}R_{\max}^2}{G}\Bigr)=\frac{\sqrt{12 C_4'}\,R_{\max}^2 B_S}{\delta^2\,G}.
     $$
  合并两种情形并对 $\mu$ 积分即证引理。$\square$

**定理 30.11（全局无限上下文小批量样本 Std SGD 的非渐近驻点收敛界）.**
设无限上下文目标 $J(\theta)$ 在欧氏范数下为 $L_J$-光滑（对线性 Softmax 先验成立 $L_J\le 16 R_{\max}B_\phi^2$），$|r_q(a)|\le R_{\max}$，$\|S_q(a;\theta)\|_2\le B_S$，预条件矩阵满足 $p_- I_d\preceq P(\theta)\preceq p_+ I_d$，平滑常数 $\delta>0$。设满足以下两条先验结构条件：
1. **先验安全裕度与方向增长界**：存在 $c_{\rm safe}>0$ 与 $C_\delta>0$，使平滑总体核流 $F_{\delta,G}^{\rm pop}(\theta)$ 满足
   $$
   \bigl\langle\nabla_\theta J(\theta),\,F_{\delta,G}^{\rm pop}(\theta)\bigr\rangle_{P(\theta)}\;\ge\;\kappa_G\,c_{\rm safe}\,\|\nabla_\theta J(\theta)\|_{P(\theta)}^2,\qquad
   \bigl\|P(\theta)F_{\delta,G}^{\rm pop}(\theta)\bigr\|_2\;\le\;C_\delta\,\|\nabla_\theta J(\theta)\|_{P(\theta)}
   $$
   （例如当跨上下文梯度内积非负 $\langle\nabla J_p,P\nabla J_q\rangle\ge 0$ 时，由 Popoviciu 界 $\sigma_q(\theta)\le R_{\max}$ 自动给出 $c_{\rm safe}=(R_{\max}+\delta)^{-1}>0$ 与 $C_\delta=\sqrt{p_+}/\delta$）；
2. **临界群组大小条件 $G\ge G_{\rm crit}$**：设有限 $G$ 样本偏置可分解为相对分量与加性偏度旋转分量 $\|b_G(\theta)\|_{P(\theta)}\le\frac{C_{\rm rel}}{G}\|\nabla_\theta J(\theta)\|_{P(\theta)}+\frac{\sqrt{p_+}C_{\rm bias}}{G}$（$C_{\rm rel}\ge 0$），且群组大小满足
   $$
   G\;\ge\;G_{\rm crit}:=\max\left\{2,\ \left\lceil\frac{8\,C_{\rm rel}}{c_{\rm safe}}\right\rceil\right\}.
   $$

记初始次优性 $\Delta_0:=J^\star-J(\theta_0)\ge 0$。取显式固定步长
$$
\eta:=\min\left\{\frac{\kappa_G c_{\rm safe}}{4 L_J C_\delta^2},\ \sqrt{\frac{\Delta_0\,B}{L_J p_+^2 B_S^2\,N}}\right\},
$$
则对任意迭代步数 $N\ge 1$ 与小批量大小 $B\ge 1$，小批量样本 std SGD 严格满足非渐近一阶驻点收敛界：
$$
\frac{1}{N}\sum_{n=0}^{N-1}\mathbb E\Bigl[\bigl\|\nabla_\theta J(\theta_n)\bigr\|_{P(\theta_n)}^2\Bigr]
\;\le\; \frac{16\,L_J C_\delta^2\,\Delta_0}{\kappa_G^2 c_{\rm safe}^2\,N}
\;+\; \frac{8\,p_+ B_S\sqrt{L_J\,\Delta_0}}{\kappa_G c_{\rm safe}\,\sqrt{N B}}
\;+\; \frac{C_{\rm global}(\delta)}{G^2},
$$
其中有限 $G$ 偏置系数为 $C_{\rm global}(\delta):=\frac{p_+ C_{\rm bias}^2}{\kappa_G^2 c_{\rm safe}^2}\bigl(8 + \frac{\kappa_G}{C_\delta^2}\bigr)$（全式完全独立于上下文空间基数 $|\mathcal Q|$ 与动作空间基数 $|\mathcal A_q|$）。

**证明**：记 $\bar g_n:=\mathbb E[\hat g_n^{(S)}\mid\mathcal F_n]=F_{\delta,G}^{\rm pop}(\theta_n)+b_G(\theta_n)$，零均值小批量噪声 $\zeta_n:=\hat g_n^{(S)}-\bar g_n$。
1. **有效漂移下界**：因 $G\ge G_{\rm crit}\ge 2$，有 $\kappa_G\ge\frac12$ 且 $\frac{C_{\rm rel}}{G}\le\frac18 c_{\rm safe}\le\frac14\kappa_G c_{\rm safe}$。由 Cauchy–Schwarz 与 Young 不等式：
   $$
   \langle\nabla J(\theta_n),\bar g_n\rangle_{P_n}\ge\kappa_G c_{\rm safe}\|\nabla J(\theta_n)\|_{P_n}^2 - \frac{C_{\rm rel}}{G}\|\nabla J(\theta_n)\|_{P_n}^2 - \frac{\kappa_G c_{\rm safe}}{4}\|\nabla J(\theta_n)\|_{P_n}^2 - \frac{p_+ C_{\rm bias}^2}{\kappa_G c_{\rm safe}\,G^2}
   \ge\frac{1}{2}\kappa_G c_{\rm safe}\|\nabla J(\theta_n)\|_{P_n}^2 - \frac{p_+ C_{\rm bias}^2}{\kappa_G c_{\rm safe}\,G^2}.
   $$
2. **方差–均值分解与 $|A|,|\mathcal Q|$-无关小批量缩放**：由 `proof/28` 定理 28.1(a)，每个小批量槽满足 $\|\hat g_{n,m}^{(S)}\|_2\le B_S$ 逐路径成立，结合条件独立性得 $\mathbb E[\|P_n\zeta_n\|_2^2\mid\mathcal F_n]\le\frac{p_+^2 B_S^2}{B}$。对均值项（不失一般性在分解中把 $C_{\rm rel}$ 并入 $C_\delta$，即 $\|P_n F_{\delta,G}^{\rm pop}+P_n b_{G,{\rm rel}}\|_2\le C_\delta\|\nabla J\|_{P_n}$），有 $\|P_n\bar g_n\|_2^2\le 2C_\delta^2\|\nabla J(\theta_n)\|_{P_n}^2+\frac{2p_+^2 C_{\rm bias}^2}{G^2}$。
3. **$L_J$-光滑上升望远镜求和**：对 $J(\theta_{n+1})\ge J(\theta_n)+\eta\langle\nabla J(\theta_n),P_n\hat g_n^{(S)}\rangle-\frac{L_J\eta^2}{2}\|P_n\hat g_n^{(S)}\|_2^2$ 取期望并利用 $\mathbb E[\zeta_n\mid\mathcal F_n]=0$：
   $$
   \mathbb E[J(\theta_{n+1})-J(\theta_n)]\ge\eta\Bigl(\frac12\kappa_G c_{\rm safe}-L_J C_\delta^2\eta\Bigr)\mathbb E\|\nabla J(\theta_n)\|_{P_n}^2 - \frac{L_J p_+^2 B_S^2}{2B}\eta^2 - \eta\Bigl(\frac{p_+ C_{\rm bias}^2}{\kappa_G c_{\rm safe}}+L_J p_+^2 C_{\rm bias}^2\eta\Bigr)\frac{1}{G^2}.
   $$
   由步长上界 $\eta\le\frac{\kappa_G c_{\rm safe}}{4L_J C_\delta^2}$，梯度平方项系数 $\ge\frac14\kappa_G c_{\rm safe}\eta$，且 $L_J\eta\le\frac{\kappa_G c_{\rm safe}}{4 C_\delta^2}$。对 $n=0,\dots,N-1$ 求和，利用 $\sum_{n=0}^{N-1}\mathbb E[J(\theta_{n+1})-J(\theta_n)]\le J^\star-J(\theta_0)=\Delta_0$，两边同除以 $\frac14\kappa_G c_{\rm safe}\eta N$ 并代入 $\frac{1}{\eta}\le\frac{4L_J C_\delta^2}{\kappa_G c_{\rm safe}}+\sqrt{\frac{L_J p_+^2 B_S^2 N}{\Delta_0 B}}$ 即得定理不等式。$\square$

> **机器核验（[`experiments/r38_positive_stochastic_rates.out`](../experiments/r38_positive_stochastic_rates.out) §S4–§S6）**：
> - **§S4（衰减步长 `(P)` vs 固定步长 `(S)`）**：在横向振荡可分模型 $\psi_1=(1,2),\psi_2=(1,-2)$（$G=4, B=1, N=40{,}000$）上，总体 std `(P)` 在 $\beta\in\{0.20,0.25,0.50,0.75,0.80\}$ 下末端平均残差依次为 $1.6056\times 10^{-2},\ 8.0206\times 10^{-3},\ \mathbf{1.8563\times 10^{-4}},\ 7.6490\times 10^{-3},\ 1.3676\times 10^{-2}$，呈标准 V 型谷底并在 $\beta^\star=0.50$ 处严格达到最优 $\Theta(N^{-1})$；而**零衰减固定步长**（$\beta=0, \eta=0.15$）样本 std `(S)` 直接达到 $\mathbf{9.7696\times 10^{-5}}$（$N\mathbb E[\bar\varepsilon_N]=3.908$），免调优超越最优衰减 `(P)`！
> - **§S5（无限上下文三档间隔谱）**：
>   - 相区 (a)（含原子 $\mu_0=0.4,\ \gamma_{\min}=1$）：$t\bar\varepsilon^{(S)}(5\times 10^4)=0.96884\to 1$；
>   - 相区 (b)（连续边界 $\nu=1$）：`(S)` 在 $t=10^6$ 处 $t\bar\varepsilon^{(S)}=0.8345\to 1$ 而最坏上下文 $t\varepsilon_{\sup}^{(S)}/\log t=0.6977\to 1$；随机 `(P)` 在 $\beta^\star=0.5$ 下 $(n/\log n)\mathbb E[\bar\varepsilon_n]=0.3248, 0.3315, 0.3402$（$n=5000,15000,30000$）稳定为常数 $\Theta((\log n)/n)$；
>   - 相区 (c)（无间隔下界 Tsybakov 尾 $\nu\in\{0.5,1.0,2.0\}$，理论指数 $\frac{\nu}{\nu+2}\in\{0.200,0.333,0.500\}$）：精确 ODE 积分与解析闭式常数相对误差全低于 $3.4\times 10^{-4}$（如 $\nu=1$ 时 `(S)` 实测 $0.54308$ vs $\frac{(\log 2)^{2/3}}{3^{1/3}}=0.54305$；`(P)` 实测 $0.39282$ vs Catalan 常数闭式 $\frac{\log 2}{(6 C_{\rm Catalan})^{1/3}}=0.39278$），随机链 `(S)` 与 `(P)` 缩放值分别为 $0.5440$ 与 $0.3926$，精确吻合！
> - **§S6（全局驻点收敛界与 $O(1/G^2)$ 偏置）**：精确多项式枚举验证引理 30.10 在内点与近边界 $p_{\rm sub}=1/G$ 上 $G\|b_G\|_2$ 均一致有界（内点稳定于 $0.2362$，近边界平方偏置 $G^2\|b_G\|_2^2\le 0.88026$）；无限上下文 $\mathcal Q=[0,1]$ 随机 SGD 验证小批量 $B=1\to 4\to 16$ 单调降低平均梯度范数平方并符合 $(NB)^{-1/2}$ 标度；多级偏度反例上验证 $G=3,6$ 时 $Q_{\rm samp}<0$ 而跨过临界阈值 $G\ge G_{\rm crit}=8$ 后恢复 $Q_{\rm samp}=+0.00574>0$。

---

## 30.4 本文件**不**声称的内容

1. **带历史动量优化器（$\beta_1>0$）排除在无记忆冻结论证之外**：定理 30.2 明确要求无记忆全同冻结性质（$\hat g_n=0\implies\theta_{n+1}=\theta_n$）；含指数滑动动量（如重球法或 $\beta_1>0$ 的 AdamW）在全同采样步仍沿历史动量缓冲移动，不属于定理 30.2 的覆盖范围。
2. **多任务强冲突盆地的局部性**：定理 30.7 在先验体制 A（全局正间隔对齐）下给出全局必然收敛（$\tau=\infty$ a.s.）；而在先验体制 B（$\mu_0>\mu_{\max}$ 多任务竞争冲突）下，由于竞争簇各自拥有局部吸引顶点，收敛性自然是盆地局部的（$\bar\varepsilon_0<\varepsilon_{\rm basin}<\varepsilon_1^{\rm samp}$），定理给出的是显式指数超鞅高概率不逃逸保证 $1-(\bar\varepsilon_0/\varepsilon_{\rm basin})^{p_\star}$。
3. **全局驻点定理 30.11 中 $O(1/G^2)$ 偏置项的不可消除性（一般多级偏度奖励）**：当奖励具有非零三阶偏度且不满足 Score-相容或群等变对称性（`proof/24` 定理 24.3(c)、定理 24.4）时，有限 $G$ 样本标准差归一化必然引入 $\Theta(1/G)$ 的几何方向旋转偏置，因此在固定有限 $G$ 下全局一阶驻点界中的 $O(1/G^2)$ 项是信息与代数结构上紧的。
