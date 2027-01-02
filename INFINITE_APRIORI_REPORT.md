# GRPO 无限状态/上下文空间推广、纯原语先验充要判据与随机过程正向收敛主定理总报告

> **范围与定位**：本报告在原项目 Tabular 理论（`report.md`、`proof/11`–`23`、`goal/`）与有限提示函数逼近理论（`FA_REPORT.md`、`proof/21`、`proof/24`–`28`）之上，系统完成三项结构性跃升：
> 1. **去掉有限状态/有限提示限制，全面推向无限可测空间与无穷维函数空间**：上下文/状态空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 允许不可数连续空间、原子或混合测度（含连续转移核无限状态序列结局 MDP 与折扣访问测度 $d_\pi^\gamma$ 下的无限状态 MDP），动作空间 $(\mathcal A_q,\Sigma_{\mathcal A_q},\nu_q)$ 允许一般可测空间，参数空间 $\mathcal H$ 允许一般可分 Hilbert 空间（涵盖 $\mathbb R^d$ 与无穷维再生核空间 RKHS $\mathcal H_k$）；
> 2. **彻底消除“中间过程假设”，建立纯原语先验可判定的反学习充要/充分/必要判据字典**：将原报告依赖中间状态/轨迹的假设（如 $Q^P(\theta)\ge c\|\nabla J\|_P^2$、吹起极值 $(H_\Lambda)$、坍缩上水平集 $\theta(0)\in\mathcal U_{\rm col}$、一步条件矩 `(H1)–(H3')`、Lindeberg 条件 `(L)`）全部替换为仅由训练前原语 $(\mathcal Q,\mu,\phi,b,r,\theta_0,G,B,\eta,\delta)$ 直接计算的先验条件，并给出反学习存在性的**五重充要刻画**、最小有限见证定理 $K_{\min}(r_{\rm eff})=r_{\rm eff}+1$、二值 RLVR 的 $G\in\{2,3\}$ 精确免疫 vs $G\ge 4$ 相变及连续高斯/均匀解析相图；
> 3. **将第三部分从“单纯反驳 $t^{-2}$”升级为真实随机算法的正向收敛主理论**：证明有限 $G$ 样本标准差 `(S)` 因 $k=0$ 全同组自动静默而在固定步长 $\eta>0$ 下具备**零噪声地板超鞅性**，建立非渐近双侧 $\Theta\bigl(1/(\eta\sqrt{G-1}\,n)\bigr)$ 期望夹逼界与高概率上界，证明其与总体标准差 `(P)` 在最优衰减步长 $\eta_n\propto n^{-1/2}$ 下的最优随机边界率**统一于 $\Theta(n^{-1})$**，并揭示**仅在无限连续上下文空间才涌现**的三档先验间隔尾（含 Tsybakov 尾 $\Theta(t^{-\nu/(\nu+2)})$）正向收敛速率谱。
>
> **纯理论与零回归保证**：全部 36 个新增定理/引理/命题在 [`proof/29`](proof/29-infinite-sign-law-apriori-iff.md)–[`proof/31`](proof/31-apriori-assumptions-infinite-basins-rkhs.md) 中逐行解析封闭，无循环逻辑依赖（Kahn 拓扑排序 0 环）；原冻结交付与 [`experiments/r36_fa_verify_all.py`](experiments/r36_fa_verify_all.py) 保持**零修改通过**，总校验脚本 [`experiments/r40_infinite_apriori_verify_all.py`](experiments/r40_infinite_apriori_verify_all.py) 一键复核全部新旧模块（`exit 0`）。

---

## §0 核心瓶颈突破与全模块覆盖映射总表

| 推广维度 | 原项目（含 `FA_REPORT.md`）的遗留瓶颈 | 新增核心定理与证明模块 | 关键数学突破与先验/正向主结论 | 验证脚本 / 状态 |
| :--- | :--- | :--- | :--- | :--- |
| **无限状态/上下文符号律与 MDP** | 仍假设有限 $K$ 个 prompt（$\mu\in\Delta_K$）；`proof/14` 的谱/Gershgorin/余正定判据在 $K>d$ 或 $|\mathcal Q|=\infty$ 时全部退化为空 | [`proof/29`](proof/29-infinite-sign-law-apriori-iff.md) **定理 29.1–29.5** | 可分 Hilbert 空间 $\mathcal H$ 与一般测度空间 $(\mathcal Q,\mu)$ 迹类积分算子符号律；Ionescu–Tulcea 无密度序列结局 MDP 归约与 Bellman 预解无限状态折扣 MDP 符号律（单步奖励同尺度仍可由长视界价值回传内生 10 倍尺度差触发反学习）；$|\mathcal Q|$-无关紧 CV 判据 $\mathrm{CV}_\mu(\sigma)\le\|\bar u\|_P/\|\Sigma_u\|_P^{1/2}$ 与精确 ReLU 变分充要阈值 | [`r37`](experiments/r37_infinite_sign_law_iff.py) §S1 / **完全解析封闭** |
| **反学习存在性的充要条件与最小见证** | 仅给出 $K=2$ 充要条件或特定 $K=3$ 反例，缺乏一般任务族上存在反学习分布 $\mu$ 的充要刻画与最小支撑规模 | [`proof/29`](proof/29-infinite-sign-law-apriori-iff.md) **定理 29.6–29.7** | 无界正标量双曲极化给出反学习存在性的**五重充要等价**（严格区分刻画概率测度的 $L^2_+(\mu)$ **余正定性**与刻画带号测度的半正定性）；LP 极点压缩与正则单纯形构造证明最小有限见证基数**精确等于 $K_{\min}(r_{\rm eff})=r_{\rm eff}+1$**（$K=2$ 充要 $\iff r_{\rm eff}=1$） | [`r37`](experiments/r37_infinite_sign_law_iff.py) §S2 / **完全解析封闭** |
| **第一部分原语级先验反学习判据与相图** | 符号律依赖轨迹中间量 $\sigma_q(\theta), u_q(\theta)$；二值坍缩仅限离散成对提示，未揭示小 $G$ 免疫相变与连续分布效应 | [`proof/29`](proof/29-infinite-sign-law-apriori-iff.md) **定理 29.8–29.12** | 双采样对称化零 $\theta$ 先验锥安全律（半顶角 $\alpha\le\pi/4$ 全空间免尺度安全，$\tan\alpha\le\frac{\sqrt\kappa+1}{\sqrt\kappa-1}$ 充要）；无穷远射线 $\theta=tv$ 纯先验间隔/奖励差渐近符号律；**纯二值 RLVR 在 $G\in\{2,3\}$ 下对任意网络架构精确全局零反学习，反学习相变自 $G=4$ 精确开启**；连续高斯/均匀难度五相解析相图（零均值差下纯方差异质 $s_->s_+$ 即可打开坍缩带）与 $\theta^\star_G=\log G+c^\star$ 泊松律 | [`r37`](experiments/r37_infinite_sign_law_iff.py) §S3–S4 / **完全解析封闭** |
| **第三部分正向主结论一：样本 Std 零地板双侧 $\Theta(n^{-1})$ 界** | 原 `goal/w3` 仅证 $1/\varepsilon_n$ 上界以反驳 $t^{-2}$，`w2` 依赖中间矩假设且仅覆盖到饱和区，缺实际随机链误差的正向上界；`W4.1` 含因子 $K$ 在 $|\mathcal Q|=\infty$ 失效 | [`proof/30`](proof/30-positive-stochastic-rates-infinite-context.md) **引理 30.1–30.6，定理 30.2, 30.4, 30.7** | 小批量 $B$ 的 $\mu$-Jensen 冻结界 $1-BG\bar\varepsilon_n$ 使 $\alpha>1$ 不可能性在任意 $|\mathcal Q|=\infty$ 成立；精确全局 Hessian $O(\bar\varepsilon)$ 证明 `(P)` 因二阶矩 $\Theta(\frac{1}{BG})$ 几乎必然卡死于 $\Theta(\frac{\eta^2}{B^2G^2})$ 噪声地板，而 `(S)` 因 $k=0$ 归零使二阶移位为 $\Theta(\frac{\eta^2}{B}\bar\varepsilon^2)$，在固定 $\eta$（含实用正则 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$）下达成**零噪声地板真超鞅**与**非渐近双侧 $\Theta\bigl(\frac{1}{\eta\sqrt{G-1}\,n}\bigr)$ 期望夹逼界** | [`r38`](experiments/r38_positive_stochastic_rates.py) §S1–S3 / **完全解析封闭** |
| **第三部分正向主结论二：最优随机率统一与无限空间速率谱** | 未回答总体 std 调优步长能否超越 $n^{-1}$，也未探索无限连续上下文空间独有的非 $t^{-1}$ 收敛相区与全局非边界样本 std SGD 率 | [`proof/30`](proof/30-positive-stochastic-rates-infinite-context.md) **定理 30.8–30.9, 引理 30.10, 定理 30.11** | 严格证明 `(P)` 在任意衰减步长 $\eta_n\propto n^{-\beta}$ 下为 $O(n^{-\min(2\beta,2(1-\beta))})$，唯一最优点 $\beta^\star=\frac12$ 恰为 $\Theta(n^{-1})$——**确立 `(P)` 最优衰减与 `(S)` 常数步长的随机边界速率统一于 $\Theta(n^{-1})$**；发现仅在 $|\mathcal Q|=\infty$ 涌现的三档先验间隔尾速率谱（原子 $\Theta(t^{-1})$ / 连续边界最坏上下文 $\Theta(\frac{(\log t)^\nu}{t})$ / 无下界 Tsybakov 尾统一相变为 $\Theta(t^{-\frac{\nu}{\nu+2}})$）；无 $\sigma_{\min}$ 假设全局 $O(1/G)$ 偏置引理与 $O(\frac{1}{\sqrt{NB}}+\frac{1}{G^2})$ 全局驻点界 | [`r38`](experiments/r38_positive_stochastic_rates.py) §S4–S6 / **完全解析封闭** |
| **中间假设全量先验化、$\sqrt{1.05}$ 根治、无限分簇盆地与无穷维 RKHS** | 九类中间轨迹假设未归约到原语；`proof/17` 遗留对称池猜想且 $\sqrt{1.05}$ 非紧；吸引盆地限 $K=|\mathcal A|$；参数维数限 $d<\infty$；坍缩锥依赖中间势 $\theta(0)\in\mathcal U_{\rm col}$ | [`proof/31`](proof/31-apriori-assumptions-infinite-basins-rkhs.md) **定理 31.1–31.13** | 九类中间假设逐一映射为原语判据（含 NPG 全空间免球界 $c_{\rm prior}=\frac{\kappa_G}{R_{\rm span}+\delta}$、KL 紧球半径与 Lindeberg `(L)` 充要三分）；平方和 SOS 恒等式证死全维对称池零间隙并求得精确代数上确界 $\gamma_\infty=\sqrt{\frac{15+7\sqrt{7}}{32}}\approx 1.023478<\sqrt{1.05}$；不可数异质上下文簇擦除任意无界尺度 $R(q)$ 的全图盆地与 $\theta(0)=0$ 先验判据；无穷维 RKHS $\mathcal H_k$ 核积分符号律与高斯/Mercer 反学习相变；免 $\mathcal U_{\rm col}$ 全局坍缩定理 | [`r39`](experiments/r39_apriori_basins_rkhs.py) §S1–S3 / **完全解析封闭** |

---

## §1 第一部分推广：无限上下文/状态空间算子符号律与先验反学习充要体系（`proof/29`）

### 1.1 一般可测空间与无限状态 MDP 的积分算子符号律（定理 29.1–29.5）

设上下文空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 为任意概率空间（不可数连续、离散或混合），每个 $q\in\mathcal Q$ 配一般可测动作空间 $(\mathcal A_q,\Sigma_{\mathcal A_q},\nu_q)$，策略参数 $\theta$ 取值于实可分 Hilbert 空间 $\mathcal H$，预条件算子 $P(\theta)\in\mathcal L_+(\mathcal H)$。记归一化梯度方向 $u_q(\theta)=\nabla_\theta J_q(\theta)/\sigma_q(\theta)\in\mathcal H$：

1. **迹类算子符号律与普适协方差分解（定理 29.1、命题 29.4）**：合成算子 $\mathcal U_P:L^2(\mu)\to\mathcal H,\ f\mapsto\int_{\mathcal Q}f(q)P(\theta)^{1/2}u_q(\theta)\,\mu(\mathrm dq)$ 是 Hilbert–Schmidt 算子，核积分算子 $\mathcal M_P=\mathcal U_P^*\mathcal U_P\in\mathcal L_+(L^2(\mu))$ 为半正定迹类算子，且瞬时进展精确满足**无维数、无基数限制的 Bochner 协方差恒等式**：
   $$
   \frac{1}{\kappa_G}Q^P(\theta;\mu) = \langle \mathcal D_\sigma\mathbf 1,\,\mathcal M_P\mathbf 1\rangle_{L^2(\mu)} = \mathbb E_\mu[\sigma_q]\,\|\mathbb E_\mu[u_q]\|_P^2 + \bigl\langle\operatorname{Cov}_\mu(\sigma_q,u_q),\,\mathbb E_\mu[u_q]\bigr\rangle_P.
   $$
   原项目 `proof/14` 的谱条件数判据（需 $\mathcal M_P\succ 0$，在 $K>d$ 或 $|\mathcal Q|=\infty$ 时必有非平凡核而恒失效）、Gershgorin 判据与单纯形余正定界 $\nu\le\frac{1}{(K-1)\kappa}\to 0$ 在无限上下文下全部退化为空判据；甚至当 $u_1=u_2\ne 0,\ \sigma=(1,4)$（完全同向无冲突）时对称化矩阵 $S$ 已出现负特征值 `-0.415476`（[`r37`](experiments/r37_infinite_sign_law_iff.out) `[S1.3]`），证明概率测度正锥上的余正定性绝不能用全空间半正定替代。

2. **两类无限状态空间 MDP 的精确归约与内生反学习（定理 29.2–29.3）**：
   - **连续状态序列结局奖励 MDP（定理 29.2）**：在任意可测状态空间 $\mathcal S$ 上由 Ionescu–Tulcea 定理构造与 $\theta$ 无关的基准轨迹测度，**无需假设转移核 $P_{\rm trans}(\cdot\mid s,a)$ 存在密度**即可证明未知环境转移概率在轨迹 Radon–Nikodym 导数与 score 中精确对消，等价于 $(\mathcal S,\rho_0)$ 上的无限上下文 bandit，且跨时间步全参数共享下 Fisher 算子仍满足鞅差分正交可加分解 $F_{s_0}^{\rm tr}(\theta)=\sum_{t=0}^{H-1}\mathbb E[F_{\rm step}(h_t;\theta)\mid s_0]$（`[S1.4]` 误差 `5.72e-15`）。
   - **无限状态折扣 MDP（定理 29.3）**：在折扣访问概率测度 $d_{\pi_\theta}^\gamma=(1-\gamma)\sum_{t=0}^\infty\gamma^t\mathbb P_{\rho_0,\pi_\theta}(s_t\in\cdot)$ 下按逐状态优势标准差 $\sigma_s(\theta)=\mathrm{sd}_{\pi_\theta(\cdot\mid s)}(Q^{\pi_\theta}(s,\cdot))$ 归一化时，由 Bellman 预解算子导出 $\dot J_\gamma(\theta)=\frac{\kappa_G}{1-\gamma}\langle\mathcal D_{\sigma(\theta)}\mathbf 1,\mathcal M_{P,\gamma}(\theta)\mathbf 1\rangle_{L^2(\mathcal S,d_{\pi_\theta}^\gamma)}$。特别地，即便单步即时奖励满足 $|r(s,a)|\le 1$ 处处有界且活跃态单步标准差恒同，长视界折扣累积（$\gamma=0.9$）仍可内生放大出 10 倍优势标准差异质（`0.8165` vs `8.1650`），直接触发 $\dot J_\gamma = -0.08808929 < 0$ 的全局折扣回报严格下降（`[S1.5]`）。

3. **$|\mathcal Q|$-无关紧 CV 安全判据与 ReLU 变分充要阈值（定理 29.5）**：记尺度变异系数 $\mathrm{CV}_\mu(\sigma):=\mathrm{sd}_\mu(\sigma)/\mathbb E_\mu[\sigma]$ 与方向协方差算子 $\Sigma_u^P:=\operatorname{Cov}_\mu(P^{1/2}u_q)$，则**完全独立于 $|\mathcal Q|$ 与 $\dim\mathcal H$** 成立：
   $$
   \mathrm{CV}_\mu(\sigma) \le \frac{\|\mathbb E_\mu[u_q]\|_P}{\|\Sigma_u^P\|_{\rm op}^{1/2}} \implies Q^P(\theta;\mu)\ge 0
   $$
   （换言之，$\mathrm{CV}_\mu(\sigma) > \|\mathbb E_\mu[u_q]\|_P/\|\Sigma_u^P\|_{\rm op}^{1/2}$ 是发生反学习的**普适必要条件**）。进一步固定任意方向律 $(u_\cdot,\mu)$，在正锥 $L^2_{++}(\mu)$ 上精确求解最坏尺度变分问题：令 $Y_q:=\langle u_q,\bar u\rangle_P/\|\bar u\|_P^2$，若 $\operatorname*{ess\,inf}_\mu Y_q\ge 0$ 则对一切正尺度恒安全；若 $\operatorname*{ess\,inf}_\mu Y_q<0$，由方程 $\mathbb E_\mu[(\lambda_\star-Y_q)_+ Y_q]=0$ 的唯一正根 $\lambda_\star>0$ 给出**精确充要（IFF）临界变异系数** $\tau_{\rm crit}(u_\cdot,\mu)=\sqrt{\frac{\lambda_\star}{\mathbb E_\mu[(\lambda_\star-Y_q)_+]}-1}$（`[S1.6]` 高斯验证 $\lambda_\star=2.43725715,\ \tau_{\rm crit}=0.50161480$）。

### 1.2 反学习存在性的五重充要条件与精确最小有限见证基数 $K_{\min}=r_{\rm eff}+1$（定理 29.6–29.7）

1. **五重充要等价（定理 29.6）**：对任意无限任务族 $\{(\sigma_q,u_q)\}_{q\in\mathcal Q}$ 与任意参考常数 $c>0$（令 $t_q^{(c)}=\frac{\sigma_q-c}{\sigma_q+c}\in(-1,1)$，无需尺度有界），以下五条严格等价：
   - **(i)** 存在概率测度 $\mu\in\mathcal P(\mathcal Q)$ 使 $Q^P(\theta;\mu)<0$；
   - **(ii)** 存在有限支撑离散概率测度使 $Q^P(\theta;\mu)<0$；
   - **(iii)** 存在支配概率测度 $\nu_0$ 使双曲算子 $\mathcal M_P - \mathcal D_{t^{(c)}}\mathcal M_P\mathcal D_{t^{(c)}}$ 在正锥 $L^2_+(\nu_0)$ 上**违反余正定性**（即 $\|\mathcal U_P\mathbf 1\|_{\mathcal H} < \|\mathcal U_P\mathcal D_{t^{(c)}}\mathbf 1\|_{\mathcal H}$）；
   - **(iv)** 联合向量凸包 $\operatorname{conv}\{(\sigma_q u_q, u_q):q\in\mathcal Q\}\subset\mathcal H\times\mathcal H$ 与开双曲负锥 $\{(w,v):\langle w,v\rangle_P<0\}$ 相交；
   - **(v)** 存在非零合成漂移方向 $c_{\rm dir}\in\operatorname{conv}\{u_q\}$ 使对偶超平面分离不等式破缺：$\inf_{q\in\mathcal Q,\ \lambda\in\mathcal H}\bigl[\sigma_q\langle u_q,c_{\rm dir}\rangle_P + \langle\lambda, u_q-c_{\rm dir}\rangle_P\bigr] < 0$（有限维或相对内点处零对偶间隙精确成立）。

2. **最小有限支撑见证定理（定理 29.7）**：记有效秩 $r_{\rm eff}=\dim\operatorname{span}\{P^{1/2}u_q:q\in\mathcal Q\}$。通过冻结一阶漂移 $c=\sum\beta_j v_{q_j}$ 并在仅有 $r_{\rm eff}+1$ 条等式约束的多面体上极小化线性目标，基本可行极点将朴素 Carathéodory 上界 $2r_{\rm eff}+1$ 精确压缩一半至 $\le r_{\rm eff}+1$；反之在 $\mathbb R^d$（$d\ge 2$）正则 $(d+1)$-单纯形与尺度 $(1,\dots,1,\kappa)$ 上证明：当且仅当
   $$
   1 < \kappa \le \kappa_{\rm crit}(d) := \frac{3d + 1 + 2\sqrt{2d(d+1)}}{d - 1}
   $$
   时，$(d+1)$ 点混合严格反学习（$Q^P<0$），而**一切支撑点数 $\le d$ 的子分布恒满足 $Q^P\ge 0$**（`[S2.2]` 验证 $d=2..5$：如 $d=3,\ \kappa_{\rm crit}=9.898979$，在 $\kappa=5$ 时 4 点 $Q=-0.062500<0$ 而任意 $\le 3$ 点最小值为 `+0.090909 > 0`）。故**两点判据（$K=2$）充要当且仅当 $r_{\rm eff}=1$，一般有限维最小见证基数精确为 $K_{\min}(r_{\rm eff}) = r_{\rm eff} + 1$**。

### 1.3 原语级先验（$\theta$-Free）判据与无限上下文二值 RLVR 相变及连续相图（定理 29.8–29.12）

1. **双采样先验锥安全律（定理 29.8）与无穷远射线先验符号律（定理 29.9）**：
   - 线性/特征 Softmax 梯度恒满足双采样对称化 $\nabla_\theta J_q(\theta)=\frac12\iint(r_q(a)-r_q(a'))(\phi(q,a)-\phi(q,a'))\,\mathrm d\pi_q(a)\mathrm d\pi_q(a')$，故对**一切** $\theta$ 与偏置 $b$，正改进边向量 $\Delta_{q}(a,a')(\phi(q,a)-\phi(q,a'))$ 若落在半顶角 $\alpha\in[0,\frac{\pi}{2})$ 的 $P$-圆锥内：当 $\alpha\le\frac{\pi}{4}$ 时**无需任何尺度假设，全参数空间无条件零反学习**；当 $\alpha\in(\frac{\pi}{4},\frac{\pi}{2})$ 时，紧充要安全条件为 $\tan\alpha\le\frac{\sqrt\kappa+1}{\sqrt\kappa-1}$（`[S3.2]` 在 $\kappa=9,\ \tan_{\rm crit}=2$ 两侧 `+1.851563e-02` vs `-1.898437e-02` 精准变号）。
   - 沿参数射线 $\theta=tv\ (t\to+\infty)$，直接由原语读出各 $q$ 的最优/次优特征间隔 $\gamma_q(v)>0$ 与奖励差 $\Delta_q(v)$：标准差归一化将衰减率由 $e^{-t\gamma_q(v)}$ **折半**为 $e^{-\frac12 t\gamma_q(v)}$ 并**抹除奖励差幅度** $|\Delta_q(v)|\mapsto\operatorname{sgn}(\Delta_q(v))$，给出纯先验瓶颈渐近积 $\lim_{t\to+\infty}e^{\frac32 t\gamma_{\min}(v)}\kappa_G^{-1}Q^P(tv;\mu)=\langle\mathcal G_{\rm PG}^{\rm prior}(v),\mathcal G_{\rm GRPO}^{\rm prior}(v)\rangle_{P_\infty}<0$ 判定无界开锥反学习的充分（射线渐近充要）条件（`[S3.3]` 连续 $q\sim\mathrm{Unif}[0,1]$ 先验系数 `-0.41521481`，有限 $t=18$ 缩放值收敛至 `-0.41521487`）。

2. **纯二值 $\{0,1\}$ RLVR 的 $G\in\{2,3\}$ 精确免疫相变与连续高斯/均匀五相图（定理 29.10–29.12）**：
   - **$G\in\{2,3\}$ 精确免疫与 $G=4$ 畸变开启（定理 29.10(a)）**：对**任意平滑策略架构** $\pi_\theta(1\mid q)=\sigma_{\rm log}(f_\theta(q))$、任意 $(\mathcal Q,\mu)$ 及无平滑样本 std（$\delta=0$），组大小 $G=2$ 与 $G=3$ 精确满足代数恒等式 $\omega_2(p)\equiv p(1-p)$ 与 $\omega_3(p)\equiv\sqrt{2}\,p(1-p)$，故 $\mathbb E[g^{(S)}(\theta)]$ 在全空间严格正比于真实梯度 $\nabla_\theta J(\theta)$，**全局零反学习**！反学习重尾畸变自 **$G=4$** 精确开启：$\omega_4(p)=\sqrt{3}\,p(1-p)-(2\sqrt{3}-3)p^2(1-p)^2$，二阶矩比由 PG 的 $\frac{\pi^2}{3}\approx 3.289868$ 跃升至 $\frac{M_{2,4}}{M_{0,4}}=\frac{\pi^2}{3}+\frac{22-12\sqrt{3}}{13}\approx 3.383360$ 并单调趋向总体 std 极限 $\pi^2\approx 9.869604$（`[S4.1, S4.2, S4.7]`）。
   - **连续难度五相相图、零均值异方差坍缩与 $\log G+c^\star$ 泊松律（定理 29.11–29.12）**：在连续高斯或均匀难度分布下，由 Prékopa 对数凹定理与条件 Chebyshev 不等式严格导出五相分界；特别揭示**即便正负任务平均难度完全相等（$m_+=m_-=0$），只要少数类难度方差更大（$s_->s_+$），纯方差异质性即打开逃逸坍缩带 $\rho\in\bigl(\exp(-\frac{s_-^2-s_+^2}{2}),\,\exp(-\frac{s_-^2-s_+^2}{8})\bigr)$**（`[S4.4]` $s_+=0.5,s_-=3.0,\rho=0.1$ 下 $\theta^\star_J=6.155916$，GRPO 全轴正漂移逃逸至 $+\infty$）；在坍缩带内有限 $G\ge 4$ 样本 std 平衡点满足 $\theta^\star_G=\log G+c^\star+o(1)$（`[S4.6]` 实测收敛至 $c^\star=-0.22709233$）；而在跨零连续特征 $\phi(q)\sim\mathcal N(m_\phi,s_\phi^2)$ 上，固定有限 $G\ge 4$ 样本 std 在赤道相带内亦以幂律 $\theta(\tau)\sim(4c_G\tau)^{1/4}\to+\infty$ 逃逸（`[S4.8]`）。

---

## §2 第三部分重构为主结论：真实随机链的正向收敛界与无限上下文速率谱（`proof/30`）

### 2.1 无限上下文小批量（Minibatch $B$）下 $\alpha>1$ 律的普适不可能性（引理 30.1、定理 30.2）

在任意无限上下文空间 $(\mathcal Q,\Sigma_{\mathcal Q},\mu)$ 上，真实训练每步抽取有限小批量 $B\ge 1$ 个上下文 $q_{n,1},\dots,q_{n,B}\stackrel{\mathrm{iid}}{\sim}\mu$，每题采 $G\ge 2$ 个动作。定义总体平均残差 $\bar\varepsilon(\theta)=\int_{\mathcal Q}(1-\pi_\theta(a_q^\star\mid q))\,\mathrm d\mu(q)$。由幂函数 $u\mapsto u^G$ 的凸性（$\mu$-Jensen 不等式），单步全同冻结概率满足**完全与 $|\mathcal Q|=\infty$ 无关**的下界：
$$
\mathbb P(\mathcal F_{{\rm frz},n}\mid\mathcal F_n) = \left(\int_{\mathcal Q}\bigl(1-\varepsilon_q(\theta_n)\bigr)^G\,\mathrm d\mu(q)\right)^B \ge (1-\bar\varepsilon_n)^{BG} \ge 1 - BG\,\bar\varepsilon_n,
$$
即便重尾上下文使 $\sup_{q\in\mathcal Q}\varepsilon_q(\theta_n)=\Theta(1)$（此时原 `W4.1a` 界退化为 $+\infty$）依然严格有效（[`r38`](experiments/r38_positive_stochastic_rates.out) `[S1a, S1b]`）。由此对一切固定 $\eta>0$、有限 $B\ge 1,G\ge 2$、一切无记忆全同静默更新与一切 $\alpha>1$（尤其 $t^{-2}$），$\bar\varepsilon_n n^\alpha$ 绝不可能依分布收敛到 $(0,\infty)$ 上的任何随机变量。

### 2.2 核心正向主定理一：固定步长样本 Std 的零噪声地板超鞅性与非渐近双侧 $\Theta\bigl(1/(\eta\sqrt{G-1}\,n)\bigr)$ 包络（引理 30.3–30.6、定理 30.4, 30.7）

摒弃单纯的否定式结论，定理 30.4 与定理 30.7 给出了实际离散随机算法的正向收敛主理论：

1. **`(S)` 与 `(P)` 的随机边界机制反转（引理 30.3、定理 30.4）**：上下文线性 Softmax 平均残差满足全局无近似二阶算子界 $|(Pv)^\top\nabla_\theta^2\bar\varepsilon(\theta)(Pv)|\le D_\psi^2\bar\varepsilon(\theta)\|v\|_P^2$（`[S2a]`）。
   - **总体 std `(P)` 卡死于噪声地板**：单步条件二阶矩 $\mathbb E[\|\hat g_n^{(P)}\|_P^2\mid\mathcal F_n]=\Theta(\frac{1}{BG})$ 不消失，乘以正曲率 Hessian $O(\bar\varepsilon_n)$ 产生 $+\Theta(\frac{\eta^2}{BG}\bar\varepsilon_n)$ 正移位，在边界必压倒 $-\Theta(\eta\bar\varepsilon_n^{3/2})$ 负漂移，在非对称镜像池上几乎必然卡死于 $\limsup_{n\to\infty}\varepsilon_n\ge\frac{e^2\kappa_G^2\eta^2/(B^2G^2)}{1+e^2\kappa_G^2\eta^2/(B^2G^2)}>0$（`[S2c]`）。
   - **样本 std `(S)` 自动消除噪声地板**：因 $k=0$ 全同组梯度精确为零，单步二阶矩满足全局上界 $\mathbb E[\|\hat g_n^{(S)}\|_P^2\mid\mathcal F_n]\le\frac{D_\psi^2}{B}\bar\varepsilon_n+GD_\psi^2\bar\varepsilon_n^2$，乘以 Hessian $O(\bar\varepsilon_n)$ 后二阶 Itô/Taylor 项为 $+\Theta(\frac{\eta^2}{B}\bar\varepsilon_n^2)$，与一阶负漂移 $-\eta c_1\sqrt{G-1}\,\bar\varepsilon_n^2$ **同为 $\bar\varepsilon_n^2$ 阶**！

2. **纯先验假设下的非渐近双侧夹逼主定理（定理 30.7）**：在纯先验对齐体制 A（$\langle\psi_{p,c},P\psi_{q,b}\rangle\ge\gamma_\times>0$，$\mathbb P(\tau=\infty)=1$）或无限上下文分簇体制 B（$\rho_{\min}(\delta)\mu_0>\mu_{\max}$，$\mathbb P(\tau=\infty)\ge 1-(\bar\varepsilon_0/\varepsilon_{\rm basin})^{p_\star}$）、实用稳定项 $0\le\delta<\frac{\sqrt{G-1}}{G}\Delta_{\min}$ 与显式先验步长上限 $0<\eta<\eta_{\max}$ 下，$\bar\varepsilon_{n\wedge\tau}$ 直至 $0$ 为**零地板真超鞅**，且对**一切 $n\ge 1$** 成立非渐近双侧期望夹逼：
   $$
   \frac{\mathbb P(\tau=\infty)^2}{\bar\varepsilon_0^{-1} + \beta_{\eta,G}\,n} \;\le\; \mathbb E\bigl[\bar\varepsilon_n\,\mathbf 1_{\{\tau=\infty\}}\bigr] \;\le\; \mathbb E\bigl[\bar\varepsilon_n\,\mathbf 1_{\{\tau>n\}}\bigr] \;\le\; \frac{1}{\bar\varepsilon_0^{-1} + \alpha_{\eta,G,B}\,n},
   $$
   其中 $\alpha_{\eta,G,B},\beta_{\eta,G}=\Theta(\eta\sqrt{G-1})$ 均由原语显式闭式给出，同时给出任意后续时刻一致上确界 $\sup_{k\ge n}\bar\varepsilon_k$ 的 Ville 高概率上界及真实价值次优性 $\mathbb E[J^\star-J(\theta_n)]=\Theta\bigl(\frac{1}{\eta\sqrt{G-1}\,n}\bigr)$ 双侧界（`[S3a, S3b]` 在含 $\delta>0$ 与超越 `(H)` 四簇模型上全面核验）。

### 2.3 核心正向主定理二：最优随机率 $\Theta(n^{-1})$ 统一、无限连续上下文三档速率谱与全局驻点界（定理 30.8–30.11）

1. **衰减步长 `(P)` 与固定步长 `(S)` 的最优随机边界率统一（定理 30.8）**：利用 $x\mapsto\frac{x^2}{\sqrt{x}+b}$ 的严格凸性证明总体 std `(P)` 在多项式衰减步长 $\eta_n=\eta_0(n+n_0)^{-\beta}$（$\beta\in(0,1)$）下满足 $\mathbb E[\bar\varepsilon_n]\le K_\star(n+n_0)^{-\min(2\beta,2(1-\beta))}$，并配齐双侧匹配下界，证明其唯一最优指数在 $\beta^\star=\frac12$ 处恰为 **$\Theta(n^{-1})$**！由此确立第三部分最核心的统一洞见：**在有限样本随机梯度噪声下，理想 ODE 的 $t^{-2}$ 速率对任何步长调度均不可达，真实随机过程的最优边界收敛率本质上就是 $\Theta(n^{-1})$；而样本 std `(S)` 无需衰减步长即可自动退火达成该最优阶**（`[S4a, S4b]` 实测固定步长 `(S)` 终态误差 `9.7696e-05` 优于最优 $\beta=0.50$ 衰减 `(P)` 的 `1.8563e-04`）。

2. **仅在无限连续上下文空间 $(\mathcal Q,\mu)$ 涌现的三档先验间隔尾速率谱（定理 30.9）**：设先验特征间隔分布为 $F_\gamma(u)=\mu(\{\gamma(q)\le u\})$：
   - **(a) 含原子正下界**（$\gamma_{\min}>0,\ \mu(\{\gamma=\gamma_{\min}\})>0$）：`(S)` 随机链与期望流均为 $\Theta(n^{-1})$；`(P)` 期望流为 $\Theta(t^{-2})$，最优随机链为 $\Theta(n^{-1})$。
   - **(b) 连续消失正边界**（$\gamma_{\min}>0,\ F_\gamma(\gamma_{\min}+u)\asymp u^\nu,\ \nu>0$）：Watson 引理给出 `(S)` 最坏上下文对数减速 $\varepsilon_{\sup}=\Theta\bigl(\frac{(\log t)^\nu}{t}\bigr)$，而总体平均 $\bar\varepsilon$ 因薄层测度收缩精确抵消维持 $\Theta(t^{-1})$；`(P)` 期望流变为 $\Theta\bigl(\frac{(\log t)^\nu}{t^2}\bigr)$，最优随机链变为 $\Theta\bigl(\frac{(\log n)^\nu}{n}\bigr)$（`[S5b]`）。
   - **(c) 无下界 Tsybakov 低间隔尾**（$\gamma_{\min}=0,\ F_\gamma(u)\asymp u^\nu,\ \nu>0$，有限 $K$ 绝不可能出现）：**`(P)` 与 `(S)` 的指数差异彻底消失**，期望流与离散随机链双侧期望界统一相变为次线性幂律 $\Theta\bigl(n^{-\frac{\nu}{\nu+2}}\bigr)$（`[S5c]` 对 $\nu=0.5, 1.0, 2.0$ 核验精确常数如 `0.54305` 与含 Catalan 常数闭式 `0.39278`，相对误差 $<3.4\times 10^{-4}$）。

3. **无 $\sigma_{\min}$ 假设全局 $O(1/G)$ 偏置引理与全局非渐近驻点界（引理 30.10、定理 30.11）**：对任意 $\delta>0$，无需任何轨迹方差下界假设即证全局一致偏置 $\|b_G(\theta)\|_2\le C_{\rm bias}/G$（`[S6a]` 含近边界 $p_{\rm sub}=1/G$ 验证），进而在先验安全裕度 $c_{\rm safe}>0$ 与 $G\ge G_{\rm crit}$ 下建立无限上下文小批量样本 std SGD 全局驻点收敛界 $O\bigl(\frac{1}{N}+\frac{1}{\sqrt{NB}}+\frac{1}{G^2}\bigr)$（`[S6b, S6c]`）。

---

## §3 中间过程假设全面先验化、$\sqrt{1.05}$ 代数根治、无限分簇盆地与无穷维 RKHS（`proof/31`）

### 3.1 九类中间过程假设的纯原语先验化（定理 31.1–31.6）

[`proof/31`](proof/31-apriori-assumptions-infinite-basins-rkhs.md) §31.1 将原项目全部中间过程假设逐条化归为训练前原语判据：
- **NPG 全空间免参数球先验梯度相关性（定理 31.1(b)）**：在任意无限上下文空间 $(\mathcal Q,\mu)$ 与线性可实现奖励下，自然策略梯度预条件 $P(\theta)=F(\theta)^\dagger$ 对**一切 $\theta\in\mathbb R^d$、一切 $G\ge 2$、一切 $\delta\ge 0$（含无平滑 $\delta=0$）** 同时对人口 std 与样本 std 严格满足先验下界：
  $$
  Q_{\rm pop}^{F(\theta)^\dagger}(\theta) \ge \frac{\kappa_G}{R_{\rm span}+\delta}\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2,\qquad
  Q_{\rm samp}^{F(\theta)^\dagger}(\theta) \ge \frac{\kappa_G}{R_{\rm span}+\delta}\bigl\|\nabla_\theta J(\theta)\bigr\|_{F(\theta)^\dagger}^2,
  $$
  其中 $R_{\rm span}=\operatorname*{ess\,sup}_q(\max_a r(q,a)-\min_a r(q,a))$ 为纯先验最大奖励跨度（[`r39`](experiments/r39_apriori_basins_rkhs.out) `[S1a]` 恒等式误差 `1.563e-13`，比值 $\ge 1.339819$）。
- **KL 正则化紧球锁定与先验相容转移 PL（引理 31.2、定理 31.3）**：KL 正则化 $J_{\rm reg}(\theta)\ge J_{\rm reg}(\theta_0)$ 自动将轨迹锁定在纯先验半径 $R_{\rm KL}(\beta,\theta_0)$ 球内，并在该球上直接给出 $\alpha=1$ 与（带正次优间隙 $\Delta_{\rm gap}^{\rm prior}>0$ 时）$\alpha=\frac12$ 指数收敛先验 PL 常数（`[S1c]`）。
- **随机吹起一步矩与对数鞅 Lindeberg 条件 `(L)` 的先验充要分类（定理 31.4–31.5）**：从采样原语直接导出 W2.5′ 的一步矩常数，并严格证明固定步长对数鞅的 Lindeberg 条件 `(L)` 对样本 std `(S)`（$\delta\ge 0$）与平滑总体 std（$\delta>0$）**无条件成立**，而对无平滑总体 std（$\delta=0$）因超双曲坍缩导致二次变差和有限而**严格失效**（`[S1d]` 实测最大增量比保持 `0.4405 > 0.30`）。

### 3.2 对 $\sqrt{1.05}$ 的精确代数根治与不可数无限上下文分簇盆地（引理 31.7、定理 31.8–31.10）

1. **对称池 SOS 恒等式与精确代数常数 $\gamma_\infty = \sqrt{\frac{15+7\sqrt{7}}{32}}$（定理 31.8）**：
   - 对一切动作维数 $M=m+1\ge 3$，给出显式平方和（SOS）恒等式 $\sqrt{m}(1+\sum_{c=1}^m y_c^2)-\sum_{c=1}^m\sqrt{y_c}(1+y_c)=\frac{1}{2m^{3/2}}\sum_{c=1}^m(\sqrt{my_c}-1)^2(2my_c+2\sqrt{my_c}+m+1)\ge 0$，**彻底证明所有竞争簇等权池上 $(H_\Lambda)$ 与 $(H)$ 零间隙等价**（解决 `proof/17` 遗留问题）；
   - 求得精确维数最坏常数 $\gamma_\star(2)=\frac{7}{4\sqrt{3}}\approx 1.0103629711$ 与全维数精确代数上确界 $\gamma_\infty=\sqrt{\frac{15+7\sqrt{7}}{32}}\approx 1.0234784313 < \sqrt{1.05}\approx 1.0246950766$，并构造融合竞争权重不对称角的零优化闭式界 $\Gamma(\theta_\mu;\bar\gamma)$（在 `K4_sym` 上直接给出盆地半径 `0.236292`，优于旧闭式 `0.202389`，见 `[S2a, S2b]`）。

2. **不可数无限上下文分簇盆地、尺度擦除与零初值 $\theta(0)=0$ 先验判据（引理 31.7、定理 31.9–31.10）**：在不可数划分 $\mathcal Q=\bigsqcup_{c=0}^{M-1}\mathcal Q_c$ 上，逐上下文归一化（$\delta=0$）在人口与任意有限 $G$ 样本 std 下**完全擦除任意可测无界正尺度函数 $R(q)>0$**；给出异质特征扰动 $\Delta_\phi$ 与偏置扰动 $\Delta_b$ 下的全图吸引盆地、无界空间 $\Delta_\phi>0$ 内点停滞分岔反例（`[S2c]` `||F(th*)||_2=1.228e-13`），以及**标准零初值 $\theta(0)=0$ 直接落入坏盆地**的纯先验判据（如无偏置人口 std 下 $\mu_0>\frac{M+1}{M+1+2\sqrt{M-1}}$）。

### 3.3 无穷维 RKHS 核积分符号律与免 $\mathcal U_{\rm col}$ 连续二元坍缩（定理 31.11–31.13）

1. **无穷维 RKHS $\mathcal H_k$（$d=\infty,\ |\mathcal Q|=\infty,\ |\mathcal A|=\infty$）Fréchet 流与先验核积分反学习判据（定理 31.11–31.12）**：导出核耦合双线性进展泛函 $\iint_{\mathcal Q\times\mathcal Q}k_{\mathcal Q}(q,q')w_q(f)\langle\nabla_{\mathcal H_{\mathcal A}}J_q,\nabla_{\mathcal H_{\mathcal A}}J_{q'}\rangle_{\mathcal H_{\mathcal A}}\,\mathrm d\mu(q)\mathrm d\mu(q')$；核解耦、同尺度或带宽 $\ell\to 0^+$ 时严格无反学习，而在正带宽跨区耦合下由纯先验核块积分 $I_{++},I_{--},I_{+-}$ 给出零函数邻域开球反学习判据，并在 $\mathcal Q=[-1,1]$ 高斯 RBF 核（临界权重比 `1.845696`，初始斜率 `-0.03410734`，PDE 积分误差 `4.16e-17`）与余弦 Sobolev Mercer 核（`Q(0)=-0.112904`）上给出精确闭式解（`[S3a, S3b]`）。
2. **连续无穷上下文二元坍缩的免 $\mathcal U_{\rm col}$ 先验判据（定理 31.13）**：利用逆耦合坐标 $w=(\kappa_G G_\Psi)^{-1}z$ 严格证明：当特征耦合矩阵满足 $(G_\Psi)_{jk}\ge 0$ 或 $r=2$ 严格对角占优 $|(G_\Psi)_{12}|<\min((G_\Psi)_{11},(G_\Psi)_{22})$ 时，**完全无需中间势条件 $\theta(0)\in\mathcal U_{\rm col}$，全空间 $\mathbb R^d$ 任意初值（含 $\theta(0)=0$ 与真最优 $\theta^\star_J$）无条件发生少数类全坍缩**；对一般正定 $G_\Psi\succ 0$ 亦给出 $\theta(0)=0$ 与 $\theta^\star_J$ 必然坍缩的闭式先验原语不等式及反向逃逸尖锐反例（`[S3c]`）。

---

## §4 诚实理论边界声明与一键复现总表

### 4.1 仍保持诚实边界的开放范围

1. **带动量优化器（$\beta_1>0$，如 AdamW / Heavy-Ball）**：定理 30.2 的全同群组精确静默论证要求无记忆更新（$\hat g_n=0\implies\theta_{n+1}=\theta_n$），非零历史动量缓冲不在该定理覆盖内。
2. **折扣 MDP 全局自治势函数与深度非线性表征剧烈演化**：定理 29.3 给出任意时刻 $\theta$ 处精确的访问测度积分算子符号律，但因 $d_{\pi_\theta}^\gamma$ 随 $\theta$ 变化而不声称全局标量势函数；定理 31.9–31.10 对特征演化网络适用范围为有界特征微扰 $\Delta_\phi$ 或 NTK/RKHS 区。
3. **非对齐多级偏度奖励在 $\delta>0$ 下的 $O(1/G^2)$ 渐近偏置地板**：定理 30.11 在一般三阶偏度非对称多级奖励下的全局驻点界含不可消除的 $O(1/G^2)$ 有限样本偏置项（纯二值 $G\in\{2,3\}$ 或群等变对称奖励下该偏置精确为零）。

### 4.2 全量校验脚本索引

| 脚本与输出存档 | 对应证明模块 | 运行命令（仓库根目录） | 核心核验内容与退出标志 |
| :--- | :--- | :--- | :--- |
| [`r37_infinite_sign_law_iff.py`](experiments/r37_infinite_sign_law_iff.py) / [`.out`](experiments/r37_infinite_sign_law_iff.out) | [`proof/29`](proof/29-infinite-sign-law-apriori-iff.md) 定理 29.1–29.12 | `python3 experiments/r37_infinite_sign_law_iff.py` | 连续 Hilbert 符号律、两类无限状态 MDP、紧 CV ReLU 阈值、$K_{\min}=d+1$ LP 约化、先验锥/射线律、$G\in\{2,3\}$ 免疫与连续高斯/均匀相图（`EXIT 0`） |
| [`r38_positive_stochastic_rates.py`](experiments/r38_positive_stochastic_rates.py) / [`.out`](experiments/r38_positive_stochastic_rates.out) | [`proof/30`](proof/30-positive-stochastic-rates-infinite-context.md) 引理/定理 30.1–30.11 | `python3 experiments/r38_positive_stochastic_rates.py` | $|\mathcal Q|=\infty$ 冻结界、全局 Hessian 与 `(P)` 地板 vs `(S)` 零地板双侧 $\Theta(n^{-1})$ 夹逼、`beta*=0.5` 最优衰减统一、三档连续间隔谱与全局驻点界（`EXIT 0`） |
| [`r39_apriori_basins_rkhs.py`](experiments/r39_apriori_basins_rkhs.py) / [`.out`](experiments/r39_apriori_basins_rkhs.out) | [`proof/31`](proof/31-apriori-assumptions-infinite-basins-rkhs.md) 引理/定理 31.1–31.13 | `python3 experiments/r39_apriori_basins_rkhs.py` | NPG 免球界、先验 PL、Lindeberg 三分、SOS 与 50 位 $\gamma_\infty$ 区间证书、不可数分簇盆地、无穷维高斯/Mercer RKHS PDE 与免 $\mathcal U_{\rm col}$ 坍缩（`EXIT 0`） |
| [`r40_infinite_apriori_verify_all.py`](experiments/r40_infinite_apriori_verify_all.py) / [`.out`](experiments/r40_infinite_apriori_verify_all.out) | 全仓库回归 + 新增 36 节点 DAG + 小数审计 | `python3 experiments/r40_infinite_apriori_verify_all.py` | 调用 `r36_fa_verify_all.py`（含 9 个冻结 `goal/` MD5）与 `r37..r39`，校验 `29.1..31.13` 拓扑无环与报告全部小数逐字匹配（`EXIT 0`） |
