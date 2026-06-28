# 内参感知基础先验光束法平差

---

## 本文术语速查

本文默认读者熟悉针孔相机、投影矩阵、$SE(3)$ 和非线性最小二乘；这里不重复这些标准背景。真正容易打断阅读的是本文特有的 BA 线性化术语，以及第五章里引入的工程管线术语。先集中说明如下。

### A. BA 线性化里的术语

**正规方程。** 把非线性最小二乘在当前估计附近一阶展开，会得到线性最小二乘

$$\min_{\Delta}\|J\Delta+r\|^2.$$

令导数为零，得到

$$J^TJ\Delta=-J^Tr.$$

这就是正规方程。本文的 $U,V,W,S,\Gamma_K$ 都是这个线性系统里的块矩阵，而不是新的相机模型。

**相机变量与点变量。** BA 同时优化相机位姿和三维点。本文把相机位姿增量记作 $\Delta\Xi$，把点增量记作 $\Delta\mathcal X$。线性化后，系统可写成

$$
\begin{pmatrix}
U & W\\
W^T & V
\end{pmatrix}
\begin{pmatrix}
\Delta\Xi\\
\Delta\mathcal X
\end{pmatrix}
=
-\begin{pmatrix}
g_\Xi\\
g_\mathcal X
\end{pmatrix}.
$$

这里 $U$ 是相机-相机块，$V$ 是点-点块，$W$ 是相机和点的耦合块。

**Schur 补。** 对块矩阵

$$\begin{pmatrix}U & W \\ W^T & V\end{pmatrix},$$

如果 $V$ 可逆，则消去第二组变量后，第一组变量看到的等效矩阵是

$$S = U - WV^{-1}W^T.$$

这个 $S$ 就是 $V$ 对应的 Schur 补。本文的 BA 系统里，第一组变量是相机位姿，第二组变量是三维点，所以 Schur 补就是"消去点以后剩下的相机系统"。若需要标准线性代数定义，可看 StatLect 的 [Schur complement](https://www.statlect.com/matrix-algebra/Schur-complement)；若关心工程实现，可看 Ceres 文档中 BA 的 [Schur solver ordering](https://ceres-solver.readthedocs.io/latest/nnls_solving.html#bundle-adjustment)。

**消点。** "消点"不是删除观测点，而是在正规方程里先把点变量 $\Delta\mathcal{X}$ 解出来，再代回相机方程。这样做之后，点仍然通过 $S$ 影响相机，只是不再显式作为未知量出现。

**内参强迫项。** 本文把内参误差 $\Delta\theta_K$ 当作一个外部扰动。消点前，它通过 $G_\Xi^TG_K$ 和 $G_\mathcal{X}^TG_K$ 同时作用在相机与点上；消点后，它变成约化相机系统右端的

$$\Gamma_K\Delta\theta_K.$$

这就是文中说的"内参强迫项"：不是新的物理力，只是一阶线性系统里的右端项。

**驻点映射 / Schur response。** 公式

$$\Delta\Xi = -S^{-1}\Gamma_K\Delta\theta_K$$

描述的是：当内参被固定在错误值附近时，BA 的一阶最优位姿会偏到哪里。矩阵

$$R_K=-S^{-1}\Gamma_K$$

就是本文说的 Schur response。它是"内参误差 $\rightarrow$ 位姿偏差"的正向灵敏度矩阵，不是内参的观测值，也不是优化算法的一步迭代。

**左扰动。** 本文统一使用

$$\hat{T}=\exp(\Delta\xi^\wedge)T$$

也就是扰动从左边乘到当前位姿上。这个约定只影响 Jacobian 的符号和排列；换成右扰动时公式会改写，但几何结论不变。

**Gauge 自由度。** 若一组变量变化不改变任何重投影残差，这个方向就是 gauge。典型例子是整体平移、整体旋转或全局尺度；在本文的两视图近轴推导里，共同横向平移 $\tau_1=\tau_2=c$ 也是一个局部 gauge。实际求解时通常要固定一帧、固定尺度或加先验来去掉它。

**Gauge 对齐。** 两组位姿只有在同一个坐标系、同一个尺度、同一个锚定方式下才可以相减。把它们先通过相似变换或固定参考帧对齐，再比较差值，这一步叫 gauge 对齐。第五章说"不能直接用 BA 的 yaw/pitch 反估内参"，核心原因之一就是没有独立且已 gauge 对齐的位姿偏差观测。

**近轴极限。** 近轴指 $|X/Z|, |Y/Z| \ll 1$。在这个极限下，投影 Jacobian 里的高阶交叉项可以忽略，$x$ 通道主要只看 $(\Delta t_x,\delta\phi_y)$，$y$ 通道主要只看 $(\Delta t_y,\delta\phi_x)$。第三章的闭合解依赖这个近似；宽视角或边缘点很多时应使用数值 Jacobian 版本。

**Probe / 探针。** Probe 是"只用来测量局部响应或稳定性的小计算"，不是最终估计器。文中的 $H_x$ 是为了分析旋转和平移竞争而抽出来的 $2\times2$ probe；代码里的 shared-K BA 也目前只作为 probe 使用。真正的主路径仍以 separable shared-$K$ 估计为最终内参初值。

**单应退化。** 若一组匹配点都能由同一个单应矩阵解释，例如纯旋转或平面场景，那么多视图约束不再提供独立的三角化深度。本文称这类情形为单应退化，因为内参、位姿和平面参数会在同一个 $3\times3$ 单应里互相吸收。

**条件数、标准差和灵敏度。** 条件数衡量线性系统是否接近奇异；越大，输出越容易被噪声放大。标准差来自正规方程或协方差近似，用来表示某个估计量（如 $c_x,c_y$）的不确定度。灵敏度是"输入小扰动会造成多大输出变化"。第五章里这些量的作用都是判断是否该信任某个 correction，而不是单独给出最终答案。

### B. 第五章实践管线里的术语

**Shared $K$。** 多帧图像共享同一个相机内参矩阵 $K$。这适用于同一相机、同一分辨率、同一裁剪规则的一段序列。本文的 shared-$K$ 估计指估计一个全序列共用的 $(f_x,f_y,c_x,c_y)$。

**Separable shared-$K$ 估计。** 若已有 COLMAP 给出的相机位姿和三维点，可以暂时固定它们，只解内参：

$$u=f_xX/Z+c_x,\qquad v=f_yY/Z+c_y.$$

这个子问题比完整 BA 小，也更直接。当前项目把它作为可靠 $K$ 的主来源，而不是把自由 shared-K BA 的输出当最终标定。

**Foundation prior。** Foundation model 输出的点图、深度、法向或位姿，在后续优化里不是 ground truth，而是 soft prior：它们可以帮忙，但必须允许有偏差并被降权。本文说的 prior correction，就是先按内参失配模型修正这些输出，再作为弱约束使用。

**Pose prior 与 BA pose update。** Pose prior 是来自 BA 之外的位姿信息，例如另一个模型、IMU、标定板或已知运动。BA pose update 是 BA 为了降低重投影误差自己调出来的位姿变化。第五章的反向内参估计需要的是独立 pose prior 的偏差，而不能直接拿 BA 自己的 pose update 当观测。

**位姿偏差观测。** 若有两套已 gauge 对齐的位姿，一套来自可靠几何，另一套来自外部 pose prior，它们的差值才可以记作 $\Delta\Xi_{\text{obs}}$。只有这种独立差值才适合放进

$$\min_{\Delta\theta_K}\|W(R_K\Delta\theta_K-\Delta\Xi_{\text{obs}})\|^2$$

去反推内参误差。当前项目还没有真实的 foundation-model pose prior，所以这条反向链路没有闭环。

**权重矩阵 $W$。** 反向最小二乘里的 $W$ 表示各个观测的可信度。可信的方向权重大，不可信或退化方向权重小。没有合理的 $W$，反解很容易把噪声或 gauge 方向误当作内参误差。

**Direct correction / corrected path。** 不重跑 foundation model，而是对已有输出做外部解析校正：点图用 $H^{-1}$，法向用 $H^T$，深度做网格重采样或仿射校正，位姿用近轴公式或 Schur response 去偏。它的价值是节省推理成本，并检验 $H$-based 几何模型能解释多少真实 FM 偏差；它的边界是只能去除几何线性部分，不能消除模型本身的非线性响应。

**Recenter-and-rerun / rerun path。** 先把图像重映射到目标相机约定，再让 foundation model 在正确内参下重新推理。对 MoGe 这类模型，还需要在推理接口中显式注入完整 normalized intrinsics。它和 corrected path 是两条不同的数据产物，不是同一个状态的两个名字；当前 checkpoint 中 `rerun` 是最接近"模型在正确相机约定下能达到什么水平"的近似上界。

**状态名 `corrected` 与数据桶 `corrected`。** 这两个名字容易混淆。`prior_state.state = "corrected"` 是状态机判断：内参估计足够稳定，先验有资格被激活；它还会配合 `rerun_recommended` 决定最终推荐路径。数据桶 `corrected_point_rmse/depth_mae/normal_deg` 则是消融实验里的具体产物：先得到 `shifted` 输出，再额外应用 `correct_*` 外部校正映射。当前 checkpoint 中常见组合是 `prior_state.state = "corrected"` 且 `rerun_recommended = true`，最终 `recommended_prior_mode = "rerun"`；这并不矛盾。

**Shifted / corrected / rerun 三个消融桶。** 当前 `stage_ab` 的三桶定义是：`shifted` 表示偏移图像直接以 estimated $K$ 注入 MoGe 推理；`corrected` 表示在 `shifted` 输出上再叠加 `correct_*` 外部校正；`rerun` 表示先把偏移图像重心化到目标相机约定，再以 `base_shared` 重跑 MoGe。它们是为了回答"每多加一层动作有没有净增益"而并列记录的消融桶，不是三个天然同级的产品路线。

**Debiased / filtered。** `debiased` 表示可以尝试 direct correction，但需要更强的门控或额外一致性处理；`filtered` 表示内参不确定，或在不能走 rerun 的情况下内参误差、Schur 条件数已经超过过滤阈值。几何残差目前不进入 `classify_prior_state()` 的硬状态机，而是在后续 `gate()` / `gate_channels()` 中把 pointmap、depth、normal 等通道软降权。白皮书里的 debiased 路径包含"从 corrected 点图重算法向"这类局部一致性增强；当前代码已有部分接口和诊断，但还没有完整进入 Stage B 联合优化。

**Gate / 分通道 gate。** Gate 是 $[0,1]$ 之间的软权重，用来决定 prior 在优化中有多可信。分通道 gate 指 pointmap、depth、normal、pose 可以各自有不同权重，因为一个模型的深度可能可信而法向不可信，或者反过来。

**Depth affine。** Foundation model 的深度常有全局尺度和偏置差异，所以代码保留

$$d_{\text{corr}}=a_td_{\text{raw}}+b_t$$

这样的每帧仿射深度修正。当前项目有拟合和应用接口，但还没有把 $(a_t,b_t)$ 放进完整联合优化循环。

**Joint optimizer。** 本文后面说"还缺完整 joint optimizer"，指的是一个同时优化 correspondence、重投影、shared intrinsics、位姿、点、depth affine 和 activated priors（可能来自 corrected/debiased/rerun 路径）的统一目标。当前项目已经有许多组件和 checkpoint pipeline，但还不是这个完整联合优化器。

---

## 第一章　失配矩阵

### 1.1　问题的来源

将 foundation model 的输出接入多视图 BA 时，如果模型在推理时假设的相机内参与真实内参不一致，预测的点图和深度就会带有系统性偏差。这种偏差在对称裁剪、主点接近中心的序列上几乎不可见，但在视频稳像处理或非对称裁剪的素材上会使重建显著退化：法向量偏斜、深度尺度漂移、位姿估计出现系统性偏转。

"加了更多先验反而变差"说明被加入的信息是有偏的，而不是无偏含噪的。要处理这种偏差，首先要能描述它。本章引入的失配矩阵 $H$ 是这个描述的核心对象：它精确编码了"模型假设的内参"和"真实内参"之间的差距，以及这个差距如何作用于相机坐标系中的三维点。

### 1.2　定义

设真实相机内参矩阵为 $K^*$，foundation model 在推理时使用的假设内参为 $\hat{K}$：

$$K^* = \begin{pmatrix} f_x^* & 0 & c_x^* \\ 0 & f_y^* & c_y^* \\ 0 & 0 & 1 \end{pmatrix}, \qquad \hat{K} = \begin{pmatrix} \hat{f}_x & 0 & \hat{c}_x \\ 0 & \hat{f}_y & \hat{c}_y \\ 0 & 0 & 1 \end{pmatrix}.$$

**失配矩阵**定义为

$$H := \hat{K}^{-1} K^*.$$

直接计算给出

$$H = \begin{pmatrix} \alpha_x & 0 & \beta_x \\ 0 & \alpha_y & \beta_y \\ 0 & 0 & 1 \end{pmatrix},$$

其中四个参数的含义为：

$$\alpha_x = \frac{f_x^*}{\hat{f}_x}, \quad \alpha_y = \frac{f_y^*}{\hat{f}_y}, \quad \beta_x = \frac{c_x^* - \hat{c}_x}{\hat{f}_x}, \quad \beta_y = \frac{c_y^* - \hat{c}_y}{\hat{f}_y}.$$

$\alpha_x, \alpha_y$ 是两个方向上的焦距比值；$\beta_x, \beta_y$ 是归一化主点偏移，以模型假设焦距为单位。当 $H = I$ 时内参完全吻合；当 $\alpha_x = \alpha_y = 1$ 时焦距无误差，仅有主点偏移。

### 1.3　$H$ 对相机坐标点的几何作用

设 $p = (X, Y, Z)^T$ 是相机坐标系下的三维点。直接计算：

$$H p = \begin{pmatrix} \alpha_x X + \beta_x Z \\ \alpha_y Y + \beta_y Z \\ Z \end{pmatrix}.$$

有两件事值得注意。第一，深度分量 $Z$ 不变——$H$ 不改变点的深度，只改变横向坐标。第二，主点误差引入的横向变化量是 $\beta_x Z$ 和 $\beta_y Z$，与深度成比例，这是一个**深度相关剪切**，而不是刚性平移。

在归一化图像坐标 $\hat{q} = (X/Z, Y/Z)^T$ 的层面上，$H$ 的作用更简洁：

$$\pi(Hp) = (\alpha_x \cdot X/Z + \beta_x,\; \alpha_y \cdot Y/Z + \beta_y).$$

焦距误差表现为比例缩放，主点误差表现为**与图像位置无关的常数偏移** $(\beta_x, \beta_y)$。这个常数偏移性质是后续所有推导的根源：它对画面每个位置请求相同方向的偏差，使得某些吸收机制格外高效（第三章详述）。

**纯主点误差情形**（$\alpha_x = \alpha_y = 1$）下，$H - I$ 是一个秩一矩阵：

$$H - I = \begin{pmatrix} 0 & 0 & \beta_x \\ 0 & 0 & \beta_y \\ 0 & 0 & 0 \end{pmatrix}.$$

其列空间是 $\operatorname{span}(\beta_x, \beta_y, 0)^T$，零空间是与 $e_3$ 垂直的平面。对于光轴方向深处的点，偏差放大；对于在图像平面内运动的点，偏差为零。

### 1.4　为什么用 $\hat{K}^{-1} K^*$ 而不是 $K^* - \hat{K}$

加法差分 $\Delta K = K^* - \hat{K}$ 看起来更简单，但有两个根本问题。

其一，无量纲化不自然。$\Delta c_x = 20\,\text{px}$ 和 $\Delta f_x = 20\,\text{px}$ 的物理含义完全不同；加法差分把它们放在同一尺度上，使得"误差大小"的比较失去意义。$H$ 用 $\hat{K}^{-1}$ 归一化，把焦距误差和主点误差都折算为归一化图像平面上的无量纲量：$\alpha - 1$ 是相对焦距误差，$\beta$ 是以焦距为单位的主点偏移。

其二，相机几何本身是乘法的。像素坐标等于 $K$ 作用于归一化坐标；从 $K^*$ 重映射到 $\hat{K}$ 的变换是 $\hat{K}(K^*)^{-1}$；而"错误的 $\hat{K}$ 如何变形三维点"对应的算子恰好是 $\hat{K}^{-1}K^*$，也就是 $H$。加法差分不对应任何自然的几何操作。

代码中 `PinholeIntrinsics.mismatch_matrix()` 计算 $H$，`normalized_principal_point_shift()` 返回 $(\beta_x, \beta_y)$。

### 1.5　有效性范围

本文后续的一阶分析在以下条件下成立：相机满足针孔模型（畸变需单独处理）；$\|H - I\|$ 足够小使一阶近似有效；模型的假设内参 $\hat{K}$ 已知或可从源码读出（MoGe 使用中心主点加自估焦距，其 $\hat{K}$ 可直接从 `moge/model/v2.py` 读出）。$H$ 本身的定义不依赖一阶近似，是精确的；一阶近似只影响后续推导给出的闭合公式的精度。

---

## 第二章　单视图的盲区

### 2.1　命题：单视图残差检测不到内参偏差

**命题。** 设真实内参 $K^*$，模型假设内参 $\hat{K} \neq K^*$，真实位姿 $T^*$，真实三维点 $\{X_i^*\}$，相应图像观测 $\{x_i\}$。则对**任意**位姿 $\hat{T} \in SE(3)$ 和任意正深度序列 $\{\rho_i > 0\}$，存在三维点 $\{\hat{X}_i\}$，使得在内参 $\hat{K}$、位姿 $\hat{T}$ 下 $\hat{X}_i$ 对所有观测的重投影误差精确为零。

**证明。** 设 $p_i^* = T^* X_i^*$ 是真实相机坐标，观测满足 $x_i^{(\text{px})} = K^* p_i^*/Z_i^*$。

对任意给定的 $\hat{T}$，定义

$$\hat{X}_i := \hat{T}^{-1}\!\left(\rho_i \cdot \frac{H p_i^*}{Z_i^*}\right).$$

在 $\hat{T}$ 下，$\hat{X}_i$ 的相机坐标是 $\hat{T}\hat{X}_i = \rho_i H p_i^*/Z_i^*$。计算 $\hat{K}$ 下的重投影：

$$\pi_{\hat{K}}(\hat{T}\hat{X}_i) = \hat{K} \cdot \frac{H p_i^*}{e_3^T H p_i^*} = \hat{K} \cdot \frac{H p_i^*}{Z_i^*} = \hat{K}\hat{K}^{-1}K^*\frac{p_i^*}{Z_i^*} = x_i^{(\text{px})}.$$

（利用了 $H$ 第三行为 $(0,0,1)$，故 $e_3^T H p_i^* = Z_i^*$。）重投影误差精确为零，与 $\rho_i$ 和 $\hat{T}$ 的选取无关。$\square$

### 2.2　物理含义与推论

命题的意思是：单视图里，每个点都有一个自由的深度参数 $\rho_i$，可以用来吸收任何内参误差带来的方向偏差，同时位姿也可以自由调整。这两层自由度合起来足以让重投影误差始终为零，无论内参误差有多大。

这个事实有一个重要推论：**任何只在单帧上计算的几何一致性度量——单帧重投影误差、单帧点图自洽性、单帧深度一致性——都不能诊断内参偏差。** MoGe 在一张图上输出"自洽"的点图，不说明这张图的内参假设是正确的。

### 2.3　两类"主点偏移"问题

文献中关于主点偏移的讨论容易混淆两个根本不同的问题，需要在这里明确分开。

**第一类：单张照片，恒定深度。** 若所有点在同一深度平面 $Z = Z_0$，纯主点误差 $H - I$ 的作用是

$$H p_i = p_i + Z_0 (\beta_x, \beta_y, 0)^T,$$

这是一个精确的横向刚体平移。在这个情形里，说"主点偏移等效于平移"完全正确，单视图命题也正好对应：任意平移可以把这个偏差吸收干净。

**第二类：运动视频，多视图共享结构。** 本文关心的是这类问题。$H$ 作用在相机坐标点上，而不是世界坐标点上。第 $t$ 帧的相机坐标点是 $p_{tj} = R_t X_j + t_t$；若用错误内参解释，该帧请求的"错误世界结构"为

$$\hat{X}_j^{(t)} = R_t^T \bigl(H(R_t X_j + t_t) - t_t\bigr) = R_t^T H R_t X_j + R_t^T(H-I)t_t.$$

多视图时，同一个世界点需要同时满足所有帧的要求 $\hat{X}_j^{(1)} = \hat{X}_j^{(2)} = \cdots$。展开式中的 $R_t^T H R_t$ 和 $R_t^T(H-I)t_t$ 都依赖当前帧位姿；对一般运动，不同帧的要求相互矛盾，矛盾的大小由内参误差和运动结构共同决定。这才是多视图 BA 能够"看见" $H$ 的根本原因。

### 2.4　多视图可辨识的条件

多视图约束的一般性陈述是：若所有相机共享同一个错误内参 $\hat{K}$，在一般非退化运动下，不存在一组三维结构使得所有视图的重投影误差同时为零（除非 $\hat{K} = K^*$）。这里的"非退化"至少要求三件事：相机之间有平移基线；共享点不能全部由一个单应解释；共享点在不同视图中的逆深度分布有足够变化。缺少其中任意一项，多视图约束就会降秩。

**纯旋转运动。** 若相机中心不动，视图间关系为

$$x_t \sim K^* R_{ts} (K^*)^{-1} x_s.$$

这个关系不含任何点深度：所有点只通过同一个旋转单应联系起来。换句话说，纯旋转序列没有由基线产生的视差，无法三角化出共享点的尺度和逆深度差异；在消点后的 BA 机制里，负责区分"主点偏移"和"位姿 yaw/pitch 偏转"的逆深度项不存在。因此，纯旋转是本文所分析的共享结构/Schur 补机制的退化情形。需要注意的是，若把 $x_t \sim K R_{ts}K^{-1}x_s$ 当作旋转单应自标定问题来单独求解，某些序列仍可能约束内参；那是另一条信息来源，不是本文讨论的三角化型 BA 机制。

**平面场景。** 若所有点位于同一平面 $n^T X + d = 0$ 上，两视图之间满足

$$x_t \sim K^* \left(R_{ts} - \frac{t_{ts}n^T}{d}\right)(K^*)^{-1}x_s.$$

括号内的量是平面诱导单应。此时所有点的多视图约束都压缩到一个 $3\times 3$ 单应矩阵中；点的深度不再作为独立的三角化变量出现。一个单应可以由内参、旋转、平移、平面法向和距离共同解释，分解并不唯一，所以内参偏差可以被平面参数和位姿参数共同吸收。只有当场景提供多个非共面深度层，或额外引入已知平面/已知内参约束时，这个退化才会被打破。

**恒定深度或逆深度无变化。** 在纯主点误差下，若同一局部窗口内所有点有相同深度 $Z_0$，则由 2.3 节可得

$$H p_i = p_i + Z_0(\beta_x,\beta_y,0)^T.$$

这就是一个共同横向平移。用第三章的近轴符号看得更直接：令 $a_j = 1/Z_j \equiv a_0$，$x$ 通道残差可写成

$$r_j = \beta_x + a_0\tau - \omega + a_0\eta_j.$$

对任意给定的相机扰动 $(\tau,\omega)$，选取

$$\eta_j = \frac{\omega-\beta_x}{a_0}-\tau$$

即可使所有 $r_j$ 同时为零。也就是说，点的深度扰动可以完全吃掉主点误差，约化后的相机系统没有唯一的 yaw/平移分解。第四章会把这件事写成 $\det H_x = N^2f_x^4\operatorname{Var}(1/Z)=0$：真正导致退化的是逆深度方差为零，而不是字面上的深度范围小。

因此，本文后续的结论默认运动序列同时具有足够基线、非单应场景结构和可观的逆深度变化。满足这些条件时，多视图约束才能暴露 $\hat{K} \neq K^*$，并驱动 BA 做出特定的位姿响应。理解这个响应的性质是第三章的目标。

---

## 第三章　多视图 BA 将主点误差吸收为旋转偏差

第二章告诉我们，单视图看不见 $H$，但多视图能感受到它。那么当 BA 以错误内参 $\hat{K}$ 优化时，它会把主点误差投影到哪个方向的位姿偏差上——旋转还是平移？

本章分两层回答这个问题。**3.0 节**先在最简单的几何框架内（三维欧氏距离、固定点云、无消点）证明一个引理：$H$ 剪切的最优刚性近似是旋转。这个引理独立于 BA 机制成立，作用是说明旋转吸收是 $H$ 几何结构本身的倾向，而不是某种参数化的人工制品。**3.1 节起**在 BA 的真实框架内重新推导同一命题：换成重投影误差目标函数，引入消点（Schur 补），得到关于退化条件的精确代数结论。两层推导收敛到相同答案，但 3.1 节之后的结论更精确、退化条件更具操作性。

---

### 3.0　引理：刚性投影框架下 $H$ 的剪切被旋转吸收

**问题设置。** 给定相机坐标系下的点云 $\{p_i^*\}$，$H$ 把它变形为 $\{H p_i^*\}$。在所有刚性运动 $(R, t) \in SO(3) \times \mathbb{R}^3$ 中，哪一个最好地逼近这个变形？即求

$$\min_{R \in SO(3),\, t \in \mathbb{R}^3} \sum_{i=1}^N \| H p_i^* - (R p_i^* + t) \|^2.$$

本节只用这个目标函数。它不是 BA 的重投影误差，点云是固定输入而不是联合优化变量，退化条件的表达也不同于第四章。这些限制在本节末尾会明确指出。

**最优平移。** 对 $t$ 求导令其为零，得最优平移

$$t^* = (H - I)\bar{p} - \delta\omega \times \bar{p},$$

其中 $\bar{p} = \frac{1}{N}\sum_i p_i^*$ 是点云重心，$\delta\omega$ 是旋转的无穷小参数。物理含义：最优平移只是让旋转后的重心归位，它本身不是主动吸收内参误差的机制。

**最优旋转（去中心化后）。** 令 $q_i = p_i^* - \bar{p}$，代入最优 $t^*$ 后，目标函数约化为

$$\min_{\delta\omega} \sum_i \| E q_i - \delta\omega \times q_i \|^2, \quad E = H - I.$$

对 $\delta\omega$ 求导，法方程为

$$(\operatorname{tr}\Sigma \cdot I - \Sigma)\,\delta\omega = \frac{1}{N}\sum_i q_i \times (E q_i),$$

其中 $\Sigma = \frac{1}{N}\sum_i q_i q_i^T$ 是去中心化点云的协方差矩阵。

**纯主点误差的闭合解。** 取 $\alpha_x = \alpha_y = 1$，则 $E q_i = q_{zi}(\beta_x, \beta_y, 0)^T$，其中 $q_{zi}$ 是 $q_i$ 的深度分量。计算叉积并对所有点求平均，右侧为

$$\frac{1}{N}\sum_i q_i \times E q_i = \begin{pmatrix} -\beta_y \Sigma_{zz} \\ \beta_x \Sigma_{zz} \\ \beta_y \Sigma_{xz} - \beta_x \Sigma_{yz} \end{pmatrix},$$

其中 $\Sigma_{zz} = \frac{1}{N}\sum_i q_{zi}^2$，$\Sigma_{xz}, \Sigma_{yz}$ 是对应的协方差项。在对角协方差 $\Sigma = \operatorname{diag}(\sigma_x^2, \sigma_y^2, \sigma_z^2)$ 下（无 $xz$、$yz$ 交叉项），法方程解耦：

$$\delta\omega_x = -\beta_y \frac{\sigma_z^2}{\sigma_y^2 + \sigma_z^2}, \qquad \delta\omega_y = \beta_x \frac{\sigma_z^2}{\sigma_x^2 + \sigma_z^2}, \qquad \delta\omega_z = 0.$$

**解读。** $\delta\omega_z = 0$：主点误差不激励滚转。$\delta\omega_x$（俯仰）由 $\beta_y$ 驱动，$\delta\omega_y$（偏航）由 $\beta_x$ 驱动。权重因子 $\sigma_z^2/(\sigma_{xy}^2 + \sigma_z^2)$ 反映深度变化的贡献：当深度变化主导（$\sigma_z^2 \gg \sigma_x^2, \sigma_y^2$），权重趋近于 1，给出极限解

$$\delta\omega \approx (-\beta_y, \beta_x, 0)^T, \qquad t^* \approx 0.$$

**为什么是旋转而不是平移。** 横向平移 $\Delta t_x$ 对归一化坐标的影响是 $\Delta x \sim \Delta t_x / Z$，与深度成反比；旋转 $\delta\omega_y$ 的影响是 $\Delta x \sim \delta\omega_y$，与深度无关。而主点误差 $\beta_x$ 恰好是深度无关的常数偏移（见 1.3 节）。因此旋转在结构上更匹配，是更高效的吸收机制。

**引理的边界。** 本节的目标函数是三维欧氏距离，不是重投影误差。点云是固定输入，不是联合优化变量。退化条件是深度方差 $\sigma_z^2 \to 0$，而不是后面更精确的逆深度方差。这三个限制使得引理的结论不能直接用于 BA 的精确分析，但它独立证明了旋转吸收是 $H$ 本身的几何倾向。3.1 节起在 BA 框架内重新推导，得到更精确的版本。

---

### 3.1　BA 框架的设置

设有 $M$ 帧相机和 $N$ 个三维点。第 $t$ 帧位姿用左乘扰动参数化：

$$\hat{T}_t = \exp(\Delta\xi_t^\wedge)\, T_t^*, \qquad \Delta\xi_t = (\Delta\rho_t, \Delta\phi_t) \in \mathbb{R}^6,$$

其中 $\Delta\rho_t$ 是平移增量，$\Delta\phi_t$ 是旋转增量（李代数）。三维点扰动为 $\hat{X}_j = X_j^* + \Delta X_j$，内参扰动为 $\Delta\theta_K = (\Delta f_x, \Delta f_y, \Delta c_x, \Delta c_y)^T$。

第 $t$ 帧对第 $j$ 个点的预测像素坐标为

$$\hat{z}_{tj}(\theta_K, \xi_t, X_j) = \begin{pmatrix} f_x X_{tj}/Z_{tj} + c_x \\ f_y Y_{tj}/Z_{tj} + c_y \end{pmatrix},$$

其中 $(X_{tj}, Y_{tj}, Z_{tj})^T = T_t^* X_j^*$ 是真实相机坐标，观测为 $z_{tj}$，残差为 $r_{tj} = \hat{z}_{tj} - z_{tj}$。

### 3.2　三类 Jacobian 及其物理意义

在真实状态 $(T_t^*, X_j^*, K^*)$ 处展开，得三类偏导数。

**点的 Jacobian**（点在相机坐标中移动对像素的影响）：

$$G_{p,tj} = \frac{\partial \hat{z}_{tj}}{\partial p_{tj}} = \begin{pmatrix} f_x/Z & 0 & -f_x X/Z^2 \\ 0 & f_y/Z & -f_y Y/Z^2 \end{pmatrix}.$$

**位姿的 Jacobian**（利用左扰动链式法则 $\partial p_{tj}/\partial \Delta\xi_t = [I \mid -[p_{tj}]_\times]$）：

$$G_{\xi,tj} = G_{p,tj}\begin{pmatrix}I & -[p_{tj}]_\times\end{pmatrix} \in \mathbb{R}^{2\times 6}.$$

展开后记 $X = X_{tj}$，$Y = Y_{tj}$，$Z = Z_{tj}$：

$$G_{\xi,tj} = \begin{pmatrix} \frac{f_x}{Z} & 0 & -\frac{f_x X}{Z^2} & -\frac{f_x XY}{Z^2} & f_x\!\left(1+\frac{X^2}{Z^2}\right) & -\frac{f_x Y}{Z} \\ 0 & \frac{f_y}{Z} & -\frac{f_y Y}{Z^2} & -f_y\!\left(1+\frac{Y^2}{Z^2}\right) & \frac{f_y XY}{Z^2} & \frac{f_y X}{Z} \end{pmatrix}.$$

**内参的 Jacobian**（内参改变对像素的影响）：

$$G_{K,tj} = \frac{\partial \hat{z}_{tj}}{\partial (f_x, f_y, c_x, c_y)} = \begin{pmatrix} x_{tj} & 0 & 1 & 0 \\ 0 & y_{tj} & 0 & 1 \end{pmatrix},$$

其中 $x_{tj} = X_{tj}/Z_{tj}$，$y_{tj} = Y_{tj}/Z_{tj}$ 是归一化坐标。主点列是常数 $(1, 0)^T$ 和 $(0, 1)^T$，与图像位置无关——再次体现了 1.3 节的常数偏移性质。

### 3.3　正规方程的块结构与 Schur 补消元

令 $\Xi = (\Delta\xi_1, \ldots, \Delta\xi_M)^T \in \mathbb{R}^{6M}$ 和 $\mathcal{X} = (\Delta X_1, \ldots, \Delta X_N)^T \in \mathbb{R}^{3N}$。BA 的 Hessian 具有块结构

$$\mathcal{H} = \begin{pmatrix} U & W \\ W^T & V \end{pmatrix},$$

其中 $U = G_\Xi^T G_\Xi$（相机-相机块），$V = G_\mathcal{X}^T G_\mathcal{X}$（点-点块，块对角），$W = G_\Xi^T G_\mathcal{X}$（相机-点耦合）。正规方程为

$$\begin{pmatrix}U & W \\ W^T & V\end{pmatrix}\begin{pmatrix}\Delta\Xi \\ \Delta\mathcal{X}\end{pmatrix} = -\begin{pmatrix}G_\Xi^T G_K \\ G_\mathcal{X}^T G_K\end{pmatrix}\Delta\theta_K.$$

因为 $V$ 是块对角矩阵，可以从第二个方程解出 $\Delta\mathcal{X}$ 并代入第一个方程，得到约化相机系统

$$S\,\Delta\Xi = -\Gamma_K\,\Delta\theta_K,$$

其中 **Schur 补**（约化相机矩阵）和**内参强迫项**分别为

$$S = U - WV^{-1}W^T, \qquad \Gamma_K = G_\Xi^T G_K - WV^{-1}G_\mathcal{X}^T G_K.$$

一阶**驻点映射**为

$$\Delta\Xi = -S^{-1}\Gamma_K\,\Delta\theta_K.$$

对第 $t$ 帧提取 6 维块：$\Delta\xi_t = -[e_t^T S^{-1}\Gamma_K]\Delta\theta_K$。这是本章的核心公式：给定内参误差 $\Delta\theta_K$，BA 优化器将第 $t$ 帧位姿偏移 $[e_t^T S^{-1}\Gamma_K]\Delta\theta_K$。

$\Gamma_K$ 的含义：$G_\Xi^T G_K$ 是内参误差通过残差直接驱动位姿的力；$WV^{-1}G_\mathcal{X}^T G_K$ 是消点之后通过点变量间接传递给相机的那部分。$S^{-1}$ 描述约化相机系统内部的信息传播；由于消点后 $S$ 通常是稠密的，一帧相机的内参响应会影响所有其他帧。

代码中 `compute_shared_k_schur_response()` 计算 $S^{-1}\Gamma_K$，`pose_delta_from_jacobian()` 将其乘以实际的 $\Delta\theta_K$ 得到位姿偏移量。

### 3.4　近轴极限：解析闭合形式与引理的对接

**近轴条件**是指所有点都接近光轴：$|X_{tj}|/Z_{tj} \ll 1$，$|Y_{tj}|/Z_{tj} \ll 1$。在这个极限下令 $a_{tj} = 1/Z_{tj}$，$G_{\xi,tj}$ 的交叉项趋于零，简化为

$$G_{\xi,tj}^{(\text{parax})} \approx \begin{pmatrix} f_x a_{tj} & 0 & 0 & 0 & f_x & 0 \\ 0 & f_y a_{tj} & 0 & -f_y & 0 & 0 \end{pmatrix}.$$

关键观察：**$x$ 通道只依赖 $(\Delta t_x, \delta\phi_y)$，$y$ 通道只依赖 $(\Delta t_y, \delta\phi_x)$，两个通道完全解耦**，其余 4 个自由度对主点方向的影响为零。

提取 $x$ 通道，令 $a_j = 1/Z_j$，$\tau = \Delta t_x$，$\omega = \delta\phi_y$，$\beta = \beta_x$。在 $N$ 个点的情形，pose-only 的 $2\times 2$ 约化 Hessian 为

$$H_x = N f_x^2 \begin{pmatrix}\overline{a^2} & \bar{a} \\ \bar{a} & 1\end{pmatrix}, \qquad \bar{a} = \frac{1}{N}\sum_j a_j,\quad \overline{a^2} = \frac{1}{N}\sum_j a_j^2.$$

强迫向量为 $b = N f_x^2 \beta_x (0, 1)^T$，行列式为

$$\det H_x = N^2 f_x^4 \left(\overline{a^2} - \bar{a}^2\right) = N^2 f_x^4 \operatorname{Var}(a).$$

当 $\operatorname{Var}(a) > 0$ 时，法方程有唯一解：

$$\tau = \Delta t_x = 0, \qquad \omega = \delta\phi_y = \beta_x.$$

$y$ 通道完全对称，给出 $\Delta t_y = 0$，$\delta\phi_x = -\beta_y$，$\delta\phi_z = 0$。完整位姿响应：

$$\boxed{\Delta\xi = (0,\, 0,\, 0,\, -\beta_y,\, \beta_x,\, 0)^T.}$$

**与引理的对接。** 这与 3.0 节引理在深度主导极限下的 $\delta\omega \approx (-\beta_y, \beta_x, 0)^T$，$t^* \approx 0$ 完全一致，验证了两套推导的相容性。差异在于：BA 推导中平移响应**精确**为零，而引理中只是近似为零；BA 推导中退化条件是 $\operatorname{Var}(1/Z) = 0$（逆深度方差），而引理中是深度方差。

代码中 `pose_delta_near_axis(beta_x, beta_y)` 直接返回 $(0,0,0,-\beta_y,\beta_x,0)$，是这个解析公式的直接实现，无需数值 Jacobian 计算。

### 3.5　三种 $H_x$ 系统的区分

3.4 节引入的 $2\times 2$ 矩阵 $H_x$ 以及接下来两节要用到的 Schur 补，虽然都来自同一个近轴 Jacobian，但代表三个不同的数学系统：

| 系统 | 是否消点 | 是否多视图 | 用途 |
|---|:---:|:---:|---|
| Pose-only probe（本节的 $H_x$） | 否 | 可单帧 | 分析主点偏移在 $(\tau, \omega)$ 空间中的旋转-平移竞争 |
| 单视图消点后 Schur 补 | 是 | 否 | 证明消点后相机约束为零（第二章的 Jacobian 版本） |
| 多视图约化相机 Schur 补 | 是 | 是 | 真实 BA 位姿响应 |

$H_x$ 是第一种系统：它分析"逆深度方差如何决定旋转-平移竞争"，但不能直接替代第三种系统给出完整 BA 的位姿响应。不要把 $H_x$ 直接理解为"BA 里的哪个矩阵"——它是一个 probe 工具，而不是 Schur 补本身。

### 3.6　单视图消点后 Schur 补为零

只看 $x$ 通道。设 $\tau = \Delta t_x$，$\omega = \delta\phi_y$，$p = \omega - \beta_x$，$\eta_j$ 是第 $j$ 个点的标量结构扰动。单视图残差：

$$r_j = \beta_x + a_j \tau - \omega + a_j \eta_j = -p + a_j(\tau + \eta_j).$$

对任意给定的 $(\tau, \omega)$，选 $\eta_j = p/a_j - \tau$ 可使 $r_j = 0$——对每个点独立调整深度，任何 $(\tau, \omega)$ 组合都能达到零残差。消点之后，相机变量 $(\tau, \omega)$ 上没有任何约束残留：

$$E_{\text{red}}^{(1\text{-view})}(\tau, \omega) \equiv 0.$$

这是第二章单视图不可辨识性命题在 Jacobian 层面的精确重新陈述：单帧 BA 消点后，内参误差在相机约束中完全消失，多视图约束的作用从这里才开始显现。

### 3.7　两视图近轴 Schur rank 条件

设两帧 $t \in \{1, 2\}$ 共同观测 $N$ 个点，$x$ 通道残差：

$$r_{tj} = \beta_x + a_{tj}\tau_t - \omega_t + a_{tj}\eta_j.$$

对每个共享点消去 $\eta_j$（投影到点方向 $(a_{1j}, a_{2j})$ 的正交补），得约化残差

$$e_j = \frac{-a_{2j}p_1 + a_{1j}p_2 + a_{1j}a_{2j}d}{\sqrt{a_{1j}^2 + a_{2j}^2}},$$

其中 $p_t = \omega_t - \beta_x$，$d = \tau_1 - \tau_2$，$q = (p_1, p_2, d)^T$。约化相机目标为 $E_{\text{red}} = \|W^{1/2} B q\|^2$，$B_j = (-a_{2j}, a_{1j}, a_{1j}a_{2j})$，权重 $W_{jj} = (a_{1j}^2 + a_{2j}^2)^{-1}$。

写 $B_j = -a_{1j}a_{2j}(Z_{1j}, -Z_{2j}, -1)$，令 $M_j = (Z_{1j}, -Z_{2j}, -1)$。因为 $a_{1j}a_{2j} > 0$，$\ker B = \ker M$，$\operatorname{rank} B = \operatorname{rank} M$。

**非退化条件：** $\operatorname{rank} M = 3$，等价于深度对集合 $\{(Z_{1j}, Z_{2j})\}$ 在 $(Z_1, Z_2)$ 平面中仿射秩达到 2（不全共线，至少三个点能给出三个独立约束）。

在 full-rank 条件下，$E_{\text{red}} = 0 \Leftrightarrow q = 0$，即

$$\omega_1 = \omega_2 = \beta_x, \qquad \tau_1 = \tau_2.$$

完整零残差集为 $\tau_1 = \tau_2 = c$（$c \in \mathbb{R}$ 为共同横向平移 gauge），$\eta_j = -c$。固定 gauge 后（如令 $(\tau_1+\tau_2)/2 = 0$），横向平移消失，非 gauge 响应是两帧共享的 yaw 偏差 $\delta\phi_{y1} = \delta\phi_{y2} = \beta_x$。

$y$ 通道完全对称，给出 $\delta\phi_{x1} = \delta\phi_{x2} = -\beta_y$，roll 不被激励（$\delta\phi_z = 0$）。这精确验证了 3.4 节结论（$\Delta t = 0$，$\delta\phi_y = \beta_x$）在两视图 Schur rank 框架内的成立。

### 3.8　代码实现对应

上述两条路径在代码中各有实现：

- `pose_delta_near_axis(beta_x, beta_y)` 返回 $(0,0,0,-\beta_y,\beta_x,0)$，直接实现 3.4 节的解析公式。快速，不需要深度估计，适合主点已知、场景接近近轴的情形。
- `pose_delta_from_jacobian()` 对每帧数值计算 $\Delta\xi_t = -[e_t^T S^{-1}\Gamma_K]\Delta\theta_K$。精确，在宽视角、点偏离光轴时更可靠，但依赖可靠的点云先验。
- `principal_point_stability_metrics()` 从 Schur response 中计算主点响应灵敏度和 Schur 矩阵条件数，是第四章可信度判断的数值入口。

---

## 第四章　可辨识性

### 4.0　本章的意义

第三章的核心结论是有前提的：当 $\operatorname{Var}(1/Z) > 0$ 时，BA 将主点误差映射为 yaw/pitch 响应。这个前提在命题陈述时是数学清晰的，但作为实践判断标准是不够用的：逆深度方差到底需要多大才算"足够大"？当它不够大时，BA 的行为会如何偏离命题描述的理想情形？

本章把这个抽象前提转化为三件可操作的事。

**其一，给出可计算的代数判别式。** 逆深度方差通过 $\det H_x = N^2 f_x^4 \operatorname{Var}(a)$ 直接控制约化 Hessian 的可逆性。这个判别式可以从任何深度估计结果中直接计算。$\det H_x = 0$ 意味着系统精确退化，法方程无唯一解；$\det H_x > 0$ 意味着第三章的响应公式给出唯一确定的结果。

**其二，描述软退化的行为。** 精确退化（所有点同一深度）是极端情形；更常见的软退化（对着墙面、地板等近平面场景）中，$\operatorname{Var}(a) > 0$ 但很小，$\det H_x > 0$ 但条件数极大。此时响应公式在形式上成立，但解在"软零空间方向"上极为敏感——它被数值精度和先验权重主导，而不是被观测几何主导。这种情形下 BA probe 的输出不可靠，直接使用会放大误差。

**其三，给出代码中可信度判断的理论依据。** 条件数 $\kappa(H_x)$ 量化了上述不可靠程度。当前代码没有把它简单当作唯一门控，而是分成两层使用：`classify_prior_state()` 使用主点不确定度、内参误差、Schur 条件数和是否可以 rerun 来做硬状态判断；几何残差只进入 `gate()` / `gate_channels()`，用于对各 prior 通道做软降权。

### 4.1　精确退化：恒定深度场景

当所有点深度相同 $Z_j \equiv Z_0$，$\operatorname{Var}(a) = 0$，$\det H_x = 0$。$H_x$ 退化，零特征向量为

$$v_{\text{null}} = (1, -a_0)^T \propto (Z_0, -1)^T.$$

对应自由度方向 $(\Delta t_x, \delta\phi_y) \propto (Z_0, -1)$：沿光轴移动距离 $Z_0$ 并同时旋转 $-1\,\text{rad}$，对所有近轴恒定深度点的重投影坐标无任何差别。这是"平移-旋转不可区分"现象在一阶线性化版本中的精确体现。

强迫向量 $b_x = Nf_x^2\beta_x(0, 1)^T$ 在 $v_{\text{null}}$ 方向上的投影为 $v_{\text{null}}^T b_x = -Nf_x^2\beta_x \neq 0$，法方程不相容。这意味着 BA 在恒定深度场景里**无法**仅通过调整 $(\Delta t_x, \delta\phi_y)$ 消除 $\Delta c_x$ 带来的残差，必须调整点的深度——退化回类单视图行为，与第二章的结论闭环。

### 4.2　软退化：逆深度方差小但非零

当场景接近但不精确为恒定深度（如对着墙面），$\operatorname{Var}(a) > 0$ 但极小，$H_x$ 满秩，条件数

$$\kappa(H_x) \approx \frac{\overline{a^2}}{\operatorname{Var}(a)}.$$

条件数极大时，法方程的解沿软零空间方向 $(Z_0, -1)$ 极为敏感——$\kappa$ 量化了输出对输入扰动的放大倍数。深度估计误差、先验权重的小扰动都会在这个方向上被放大 $\kappa$ 倍，使得 BA probe 给出不稳定的 $(\Delta t_x, \delta\phi_y)$ 估计。正确的判断标准是相对逆深度方差 $\operatorname{Var}(a)/\overline{a^2}$——只有它足够大（即深度变化幅度相对于平均深度不可忽略），约化 Hessian 才有好的数值条件。

### 4.3　均匀深度分布：解析界

对深度 $Z$ 在 $[Z_1, Z_2]$ 上均匀分布（$Z_1 < Z_2$），令 $r = Z_2/Z_1 > 1$，精确计算：

$$\mathbb{E}[1/Z] = \frac{\ln r}{Z_2 - Z_1}, \qquad \mathbb{E}[1/Z^2] = \frac{1}{Z_1 Z_2}.$$

由此得 $\operatorname{Var}(1/Z) = 1/(Z_1 Z_2) - (\ln r)^2/(Z_2-Z_1)^2 > 0$（对所有 $r > 1$ 成立），条件数

$$\kappa \approx \frac{1/(Z_1 Z_2)}{\operatorname{Var}(1/Z)}.$$

对典型室内场景 $Z_1 = 0.5\,\text{m}$，$Z_2 = 5\,\text{m}$（$r = 10$），$\kappa \approx 3$，良好可辨识。对近平面场景 $Z_1 = 0.9\,\text{m}$，$Z_2 = 1.1\,\text{m}$（$r = 1.22$），$\kappa \approx 13$，可辨识但开始恶化。当 $r \to 1$ 时 $\kappa \to \infty$，对应精确退化。

### 4.4　条件数作为可信度门控

理论上，最简单的可信度门控可以只依赖条件数：

$$\text{gate}(\kappa) = \sigma\!\left(-\frac{\kappa - \kappa_{\text{thresh}}}{\kappa_{\text{slope}}}\right),$$

$\sigma$ 是 sigmoid 函数，$\kappa_{\text{thresh}}$ 和 $\kappa_{\text{slope}}$ 是超参数。当 $\kappa \gg \kappa_{\text{thresh}}$ 时门控接近 0，BA probe 结果被抑制；当 $\kappa$ 小时门控接近 1，结果更可信。

当前 Python 实现采用更保守的两层判断。`principal_point_stability_metrics()` 从 Schur response 中记录主点响应灵敏度和 Schur 矩阵条件数；`classify_prior_state()` 再结合主点标准差、内参误差、Schur condition 和是否可以 rerun，把 prior 分成 `corrected`、`debiased` 或 `filtered`。注意当前实现中，若可 rerun 且主点标准差足够小，状态会先被判为 `corrected` 并设置 `rerun_recommended = true`；高 Schur condition 只会阻断不可 rerun 的 direct correction 分支，而不会自动阻断更安全的 rerun 分支。随后 `gate()` 与 `gate_channels()` 使用

$$\sigma(\tau-\eta_K e_K-\eta_R r)$$

这一类形式，根据内参误差 $e_K$ 和几何残差 $r$ 对 pointmap、depth、normal、pose 等通道分别降权。也就是说，第四章的条件数给出的是"是否可辨识"的核心代数信号；代码中真正使用时，硬状态机还会结合估计不确定度和 rerun 可用性，软门控再结合实际 prior 几何残差。

### 4.5　为什么是逆深度方差而不是深度方差

投影方程在近轴近似下是关于逆深度 $a = 1/Z$ 线性的：$x = X/Z = Xa$。因此，观测对内参误差的分辨能力取决于 $a$ 的分布，而不是 $Z$ 的分布。

实践推论：近处点比远处点更有利于内参辨识。对于均匀分布的 $Z$，$\operatorname{Var}(1/Z)$ 主要由 $1/Z_{\min}$ 控制（$1/Z_{\min} \gg 1/Z_{\max}$）。一个有近处纹理物体的场景，即使深度范围不宽，也可能比一个只有远处物体的宽深度范围场景更容易辨识主点误差。这与 COLMAP 的经验一致：近处特征点对焦距估计的贡献最大。

反之，深度方差 $\operatorname{Var}(Z)$ 大的场景不一定对应 $\operatorname{Var}(1/Z)$ 大——远处点的深度差异可以很大，但它们的逆深度集中在接近零的区域，对内参辨识的贡献可以忽略不计。正确的可辨识性指标始终是 $\kappa(H_x)$，而不是场景深度范围。

---

## 第五章　从理论到实践：当前项目已经做到哪里

### 5.0　不能直接把 BA 的 yaw/pitch 当成内参观测

第三章给出了一个很诱人的近轴公式：

$$\delta\phi_y \approx \beta_x = \frac{c_x^*-\hat{c}_x}{\hat f_x}, \qquad
\delta\phi_x \approx -\beta_y = -\frac{c_y^*-\hat{c}_y}{\hat f_y}.$$

如果我们真的有一个**外部测到的位姿偏差** $\delta\phi$，并且它和本文的 gauge、坐标系、左扰动约定一致，那么可以形式上反解

$$\Delta c_x \approx \hat f_x\,\delta\phi_y,\qquad
\Delta c_y \approx -\hat f_y\,\delta\phi_x.$$

在完整 Schur 响应下也类似。第三章的一阶映射是

$$\Delta\Xi = R_K\Delta\theta_K,\qquad R_K=-S^{-1}\Gamma_K.$$

若有独立的位姿偏差观测 $\Delta\Xi_{\text{obs}}$，可以解一个带权最小二乘：

$$\min_{\Delta\theta_K}\|W(R_K\Delta\theta_K-\Delta\Xi_{\text{obs}})\|^2+\lambda\|\Delta\theta_K\|^2.$$

但这不是当前项目已经完成的主路径。原因很简单：BA 自己优化出来的 yaw/pitch 偏转不是独立观测，而是错误内参、点变量、位姿 gauge 和先验权重共同作用后的结果。把这个结果再倒回去估计内参，容易形成循环论证：先让 BA 用位姿吸收内参误差，再把这个吸收量当作内参误差的测量。除非有外部 pose prior、IMU、标定板、已知姿态或强 gauge 约束，否则这一步并不稳健。

因此，本项目目前采取的实践策略是：**用几何先估可靠的 shared $K$；用 Schur 响应判断和校正 priors；不要把自由 BA 的 shared-K 结果当作最终内参。**

### 5.1　当前实践部分到底在验证什么

第五章不是要宣称"已经有了最终标定器"。它要回答一个更窄的问题：前四章说主点误差会被 BA 和 foundation prior 以特定方式吸收，那么在当前代码里，哪些环节已经能被可靠执行，哪些环节还只能作为诊断？

当前项目已经闭合的是一条**约束资格审查管道**：

1. 先不用 foundation prior，从多视图几何估计一个 shared $K$；
2. 用 Schur response 判断这个场景中内参误差会如何推动位姿，以及该响应是否病态；
3. 在 MoGe 输出上比较三条处理路径：`shifted`、`corrected`、`rerun`；
4. 用 point/depth/normal 指标和通道门控判断哪些 prior 有资格进入未来的联合优化。

所以本章实验的核心不是"哪个方案分数最高"这么粗糙，而是一个更具体的问题：

$$\text{output-space correction 离 rerun 还有多远？}$$

这里的 `rerun` 表示让同一个 foundation model 在正确相机约定下重新前向推理；`corrected` 表示不重新推理，只对已有输出施加 $H$ 相关的外部几何映射。二者之间的差距就是 corrected-rerun gap。若 gap 很小，说明 $H$-based 校正足以把 foundation prior 变成可靠软约束；若 gap 很大，说明输出后校正还没有通过资格审查，未来 joint optimizer 不能无条件信任它。

这个定位也解释了为什么当前没有直接把所有东西塞进 Stage B BA。若过早耦合进一个联合目标，最终数值可能改善，但我们会失去一个关键可辨识性：到底是 shared $K$ 估计起作用、MoGe 内参注入起作用、外部 corrected path 起作用，还是门控把坏项压掉了。

### 5.2　May 7 checkpoint 的实验对象和控制变量

本章使用的 fresh checkpoint 来自同一个入口：

```bash
PYTHONPATH=python python \
  python/run_courtroom_stage_ab.py \
  --num-images N \
  --seed 7 \
  --output "/path/to/workspace may7/courtroom_stage_ab_intrinsicsN.json" \
  --work-root /path/to/workspace
```

实际记录了两次 fresh run：

| run | 图像 | 输出 JSON | 中间产物目录 |
|---|---|---|---|
| 3 图 | `00166.jpg` - `00168.jpg` | `python/output/checkpoint may7/1/courtroom_stage_ab_intrinsics3.json` | `stage_ab/checkpoint_may7/1/` |
| 6 图 | `00166.jpg` - `00171.jpg` | `python/output/checkpoint may7/2/courtroom_stage_ab_intrinsics6.json` | `stage_ab/checkpoint_may7/2/` |

两次运行都使用 Tanks and Temples Courtroom 序列、`seed = 7` 和同一个合成主点偏移：

$$\Delta c_x=-40.5889\text{ px},\qquad \Delta c_y=-45.2499\text{ px}.$$

这里的 $\Delta c$ 是相机主点在内参中的物理偏移。代码生成偏移图像时调用

```python
shift_image_principal_point(image, delta_cx=-delta_cx, delta_cy=-delta_cy)
```

负号不是随意约定，而是因为图像 warp 方向和相机主点物理偏移方向相反。生成出的 `shifted_images/` 对应的真实 shifted 内参是

$$K_{\text{shift,true}}=(f_x,f_y,c_x+\Delta c_x,c_y+\Delta c_y).$$

一次 run 的完整流程如下。

1. 从 Courtroom 序列取连续图像，保存到 `base_images/`。
2. 用上述主点偏移生成 `shifted_images/`。
3. 对 `base_images/` 跑 COLMAP，得到 `base_shared`，作为本次实验的 base-camera 约定。
4. 将 COLMAP 观测到的二维特征坐标整体加上 $(\Delta c_x,\Delta c_y)$，得到 shifted-camera 下应看到的观测。
5. 用 `SeparableSharedIntrinsicSolver` 从这些 shifted 观测中估计 `estimated_shifted_intrinsics`。这一步只用多视图几何，不用 MoGe 输出。
6. 用 `SharedKBundleAdjuster` 和 `compute_shared_k_schur_response()` 做 BA probe，记录 reprojection RMS、Schur condition 和主点响应灵敏度；这些量只用于诊断，不作为最终 $K$。
7. 用 `classify_prior_state()` 判断先验是否有资格进入 corrected/rerun 分支。
8. 对每帧运行 MoGe，并记录 `baseline / shifted / corrected / rerun` 输出。
9. 计算逐帧指标、门控值和聚合指标，写入 JSON。

这套设计里最重要的控制变量是：`shifted`、`corrected`、`rerun` 三条路径使用同一组图像、同一个 estimated $K$、同一个 MoGe checkpoint、同一个 base reference。这样表格里的差异才可以解释为"处理路径不同"造成的差异，而不是数据、模型或内参估计换了。

### 5.3　MoGe 实验中的四条输出

`python/run_courtroom_stage_ab.py` 中实际有四类 MoGe 输出。`baseline` 不是待比较方案，而是参考系；表格里只列后三条路径。

```text
baseline:
  MoGe(base_image, intrinsics = base_shared)

shifted:
  MoGe(shifted_image, intrinsics = estimated_shifted_intrinsics)

corrected:
  shifted_output = MoGe(shifted_image, intrinsics = estimated_shifted_intrinsics)
  correct_*(shifted_output, current_intrinsics = estimated_shifted_intrinsics,
            target_intrinsics = base_shared)

rerun:
  recentered_image = recenter_image_from_estimated_intrinsics(
      shifted_image, estimated_shifted_intrinsics -> base_shared)
  MoGe(recentered_image, intrinsics = base_shared)
```

这个定义里有一个容易误读的点：当前 fresh checkpoint 已经处在 MoGe 支持 `intrinsics=` 注入之后。也就是说，`shifted` 不是旧版"MoGe 完全不知道真实内参"的 raw wrong-K baseline；它已经把 `estimated_shifted_intrinsics` 传给了 MoGe。于是当前的 `corrected` 不是"从 raw wrong-K 输出救回来"，而是在已经注入 estimated $K$ 的 `shifted` 输出上，再叠一层外部 $H$ 校正。这个路径有意保留下来，是为了检验"额外的输出后几何校正是否仍有净收益"。

`rerun` 的含义也要说精确。它不是把 `corrected` 再处理一次，而是先把偏移图像重映射回 `base_shared` 的相机约定，再让 MoGe 重新前向推理。换句话说，`rerun` 测的是：同一个 foundation model 如果从一开始就在正确相机约定下工作，能达到什么输出。它是当前 checkpoint 中 corrected path 的近似上界。

状态机里的 `prior_state.state = "corrected"` 和数据桶里的 `corrected_*` 也不是一回事。前者表示"内参估计稳定，先验有资格进入校正/重跑分支"；后者表示"实际采用 `correct_*` 外部映射得到的数据产物"。因此 JSON 中出现

```text
prior_state.state = "corrected"
rerun_recommended = true
recommended_prior_mode = "rerun"
```

并不矛盾：状态机说这个 prior 可救，路径选择说在可重跑时应优先采用 `rerun` 桶。

### 5.4　指标从哪里来，怎么算

路径指标不是外部真值误差，也不是 COLMAP 重投影误差。它们是同一 checkpoint 内部的相对消融指标：以

$$\text{baseline}=\operatorname{MoGe}(\text{base image},K_{\text{base}})$$

作为参考，比较 `shifted / corrected / rerun` 三条路径离 baseline 输出有多远。这样做的目的不是评价 MoGe 本身的绝对重建精度，而是隔离主点偏移和不同处理路径对 foundation prior 的影响。

这个 reference 是合理的，因为 `shifted_image` 是从同一张 `base_image` 合成出来的主点偏移版本；在理想修复下，回到 `base_shared` 相机约定后的 prior 应该重新接近 baseline prior。也就是说，本实验是在问"合成的相机约定扰动被消除后，输出能否回到原来的 MoGe 几何支路"，而不是在问"MoGe 离真实场景还有多远"。

具体函数在 `python/run_courtroom_stage_ab.py`：

- `masked_point_rmse()` 计算点图 RMSE；
- `masked_depth_mae()` 计算深度 MAE；
- `masked_normal_angle_deg()` 计算法向平均夹角。

每帧先取共同有效像素集合

$$M=\{u:\text{baseline.mask}(u)>0,\ \text{shifted.mask}(u)>0,\ \text{rerun.mask}(u)>0\}.$$

`corrected` 来自 `shifted` 输出，所以使用同一组 shifted 有效区域；最终评估统一放在 $M$ 上，避免三条路径因为 mask 不同而不可比。三个指标为

$$
\operatorname{pointRMSE}
=\sqrt{\frac{1}{|M|}\sum_{u\in M}\|P_{\text{path}}(u)-P_{\text{base}}(u)\|_2^2},
$$

$$
\operatorname{depthMAE}
=\frac{1}{|M|}\sum_{u\in M}|D_{\text{path}}(u)-D_{\text{base}}(u)|,
$$

$$
\operatorname{normalError}
=\frac{1}{|M|}\sum_{u\in M}\arccos\!\left(n_{\text{path}}(u)^\top n_{\text{base}}(u)\right).
$$

normal error 以角度为单位。point/depth 的单位继承 MoGe 输出尺度，因此只适合同一次 checkpoint 内部比较，不应跨数据集、跨模型版本解释成绝对物理误差。

JSON 中的 `frame_metrics` 保存逐帧值；`aggregate_metrics` 对逐帧同名字段做算术平均。下表的 `point RMSE`、`depth MAE`、`normal error` 分别对应 `*_point_rmse`、`*_depth_mae`、`*_normal_deg`。`selected_metrics` 是根据 `recommended_prior_mode` 选出的最终推荐路径指标，本 checkpoint 中等于 `rerun` 指标；它不是聚合表的计算来源。

此外，`correspondence_residual`、`depth_geometry_residual` 和 `normal_geometry_residual` 是门控用的几何残差，不是下表这三个路径误差。六图 run 中有两帧没有可用对应点，所以 correspondence/depth 残差为 `Infinity`；这会进入门控判断，但不影响 point/depth/normal 路径表的定义。

### 5.5　fresh checkpoint 的结果

先看内参估计是否足够可靠。若 estimated $K$ 本身错得很大，后面的 corrected-rerun gap 就无法解释。May 7 checkpoint 中 shared $K$ 估计结果如下。

| run | obs | shifted $c_x$ error | shifted $c_y$ error | pp std | solver cond | Schur cond | prior decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 3 图 | 18 | +0.0096 px | -0.0019 px | 0.4056 px | 19.9 | $8.68\times10^{11}$ | state `corrected`, choose `rerun` |
| 6 图 | 2981 | +0.0616 px | +0.0861 px | 0.0749 px | 87.1 | $2.19\times10^{15}$ | state `corrected`, choose `rerun` |

这张表有两个结论。第一，separable shared-$K$ 估计的主点误差在 0.1 px 以内；对本实验的几十像素主点偏移来说，$K$ 估计已经不是主要瓶颈。第二，Schur condition 很大，说明"从 BA 位姿响应反解内参"仍然病态；这正是本章 5.0 不把 BA yaw/pitch 当作内参观测的原因。

然后看三条路径的 MoGe prior 误差。

| run | path | point RMSE | depth MAE | normal error |
|---|---|---:|---:|---:|
| 3 图 | shifted | 0.8492 | 0.4534 | 22.9915° |
| 3 图 | corrected | 0.9956 | 0.5446 | 22.8427° |
| 3 图 | rerun | 0.2614 | 0.1235 | 4.6767° |
| 6 图 | shifted | 0.7900 | 0.4224 | 20.9849° |
| 6 图 | corrected | 0.8691 | 0.5083 | 20.9255° |
| 6 图 | rerun | 0.3517 | 0.1995 | 4.2742° |

结果很明确：在当前 injected-K 入口里，`shifted -> corrected` 对 point/depth 没有净收益，反而恶化；normal 只有极小改善。三图 run 中 point RMSE 从 `0.8492` 变成 `0.9956`，depth MAE 从 `0.4534` 变成 `0.5446`。六图 run 中同样恶化为 `0.7900 -> 0.8691` 和 `0.4224 -> 0.5083`。

这不是说 $H^{-1}$、$H^T$ 校正公式是错的，而是说明在当前实验入口里，`corrected` 插入的位置已经不同于旧的 raw wrong-K 修复问题。MoGe 已经收到 estimated $K$，再对输出施加完整外部校正，很容易变成二次修正。若以后要证明 corrected path 作为"不能重跑时的 fallback"到底有多强，需要单独设计 raw wrong-K 输出的实验；May 7 fresh run 回答的是当前最先进入口中 corrected-rerun gap 的问题。

`rerun` 的收益则稳定得多。三图 run 的 normal error 降到 `4.6767°`，六图 run 降到 `4.2742°`；point/depth 也同步下降。这个结果支持白皮书附录 C 和 MoGe 内参注入章节的判断：foundation model 对相机约定的响应不只是一个可在输出端完全消去的线性 $H$ 变换。让模型在正确相机约定下重新前向推理，是当前闭合程度最高的路径。

门控结果也有独立意义。

| run | gate | point gate | depth gate | normal gate | 退化帧 |
|---|---:|---:|---:|---:|---|
| 3 图 | 0.8337 | 0.8337 | 0.8430 | 0.8267 | 0/3 |
| 6 图 | 0.4552 | 0.4552 | 0.4691 | 0.8041 | 2/6 |

六图 run 中 `00170.jpg` 和 `00171.jpg` 的 correspondence count 为 0，correspondence/depth residual 为 `Infinity`，全局 gate、pointmap gate 和 depth gate 被压到 0；但 normal gate 仍约为 0.82。这个现象说明门控不是简单地把整帧删掉，而是在区分不同 prior 通道：没有多视图对应点时，不应相信 point/depth 的 response-based 几何校正；法向通道仍可保留较弱资格。

### 5.6　代码和白皮书附录在本章中的地位

下面这张表把"文件在哪里、意义是什么、当前结果如何"集中说明。读者不需要回到白皮书附录才能知道这些材料是否已经落地。

| 对象 | 文件 | 教材中的意义 | 当前结果 |
|---|---|---|---|
| 失配矩阵与内参对象 | `python/pinhole_calib/intrinsics.py` | 定义 $H=\hat K^{-1}K$、主点偏移和 normalized intrinsics 转换 | 被 stage_ab 和 prior adapter 共同使用 |
| shared $K$ 估计 | `python/pinhole_calib/separable_solver.py` | 在信任 foundation prior 前，先从多视图几何估计相机约定 | fresh run 中 shifted 主点误差小于 0.1 px |
| BA/Schur probe | `python/pinhole_calib/local_ba.py` | 计算 $R_K=-S^{-1}\Gamma_K$，诊断内参误差如何推位姿 | Schur condition 很大，因此只做 probe，不反解最终 $K$ |
| prior 校正映射 | `python/pinhole_calib/prior_adapter.py` | 实现 pointmap、depth、normal、pose 的偏差感知校正 | point/depth/normal 已进入 checkpoint；pose correction 有代码和测试，但 MoGe stage_ab 没有真实 pose prior |
| 图像重映射 | `python/pinhole_calib/image_ops.py` | 生成 synthetic principal-point shift，并执行 recenter-and-rerun | May 7 checkpoint 使用它区分 shifted 与 rerun |
| checkpoint 入口 | `python/run_courtroom_stage_ab.py` | 串起 COLMAP、shared $K$、Schur probe、MoGe、corrected/rerun、门控和 JSON | 产生两个 fresh JSON 和逐帧/聚合指标 |
| MoGe 内参注入 | `/path/to/workspace`, `/path/to/workspace` | 让 MoGe `infer(..., intrinsics=...)` 使用完整 normalized intrinsics 和正确射线方向 | `moge_py_compile.log` 通过；fresh checkpoint 依赖此 patch |
| 单元测试 | `python/tests/test_prior_adapter.py`, `python/tests/test_local_ba.py`, `python/tests/test_separable_solver.py`, `python/tests/test_image_ops.py` | 检查局部组件不是只停在文本推导 | `unittest.log` 显示 24 个测试通过 |
| Lean 局部证明 | `lean/PinholeCalib/*.lean` | 形式化单视图盲区、近轴主点响应、$H_x$ 可辨识性、法向与仿射交换等局部命题 | 支撑公式边界，不宣称形式化了完整 SfM 系统 |

白皮书附录 C/D/E/F/G/H 对应到当前项目时，应这样理解：

- 附录 C 的 corrected-rerun gap 已被 May 7 fresh ablation 支持：输出后校正不能替代 rerun。
- 附录 D 的状态策略已经落到 `classify_prior_state()`、`rerun_recommended` 和 `recommended_prior_mode`。
- 附录 E 的"先估 $K$ 再信 prior"已经落到 `SeparableSharedIntrinsicSolver`，并在 fresh run 中给出小于 0.1 px 的主点误差。
- 附录 F 的 point/depth/normal 校正映射有代码和测试；pose 校正尚未进入 MoGe stage_ab 主指标。
- 附录 G 的门控和分通道权重已经在 JSON 中实际出数，六图 run 的两帧退化样例验证了它不是装饰项。
- 附录 H 的六步调度已经完成无先验初始化、shared $K$ 估计、诊断、路径选择、门控和报告输出；真正带 activated priors 的 Stage B BA 还没有实现。

### 5.7　当前推荐的实践路径

把本章实验翻译成操作规则，目前项目给出的答案是：

1. 先用多视图几何估计 shared $K$，不要从自由 BA 的 yaw/pitch 反推内参。
2. 计算 BA Schur response，但把它当作诊断和校正算子，不当作最终标定器。
3. 区分状态机结果和最终数据桶：`prior_state.state = "corrected"` 只表示先验有资格进入校正/重跑分支；`recommended_prior_mode = "rerun"` 才表示最终推荐使用 rerun 输出。
4. 若 $K$ 稳定且 foundation model 可重跑，优先 recenter-and-rerun，并在 MoGe 推理时注入完整 intrinsics。
5. 若不能重跑，才使用 direct correction / corrected path；此时 pointmap 用 $H^{-1}$，normal 用 $H^T$，depth 做重采样或仿射校正，pose 用近轴公式或 Schur response，但这些 prior 必须门控。
6. 若内参不确定、Schur response 病态或几何残差过大，应过滤或显著降权。高 Schur condition 应阻断 response-based raw correction，但不应自动阻断更安全的 rerun path。

### 5.8　当前还没有完成的部分

当前项目没有完整解决"从 BA 吸收的 yaw/pitch 自动反修内参"这个问题。已经有的是正向响应和 prior 校正：

$$\Delta\theta_K \longrightarrow \Delta\Xi \longrightarrow \text{correct priors}.
$$

还没有稳定实现的是反向估计：

$$\Delta\Xi_{\text{obs}} \longrightarrow \Delta\theta_K.
$$

这条反向链路需要独立的位姿偏差来源、明确的 gauge 对齐、可靠的权重矩阵和退化检测。当前 `stage_ab` 还没有真实 FM pose outputs，也没有把 Schur response 放进完整 joint optimizer 中。

相对于论文设想，当前仍缺的是最终联合求解层，而不是白皮书附录里的组件本身。更准确地说，5.6 节列出的组件多数已经有代码、测试或 checkpoint 对应；本节只列还没有闭合成系统的部分。

当前仍缺：

- 同时包含 correspondence、reprojection、shared intrinsics 和 activated FM priors（corrected/debiased/rerun 输出）的完整联合目标；
- 把 Schur response 用在实际优化循环里，而不是只做 probe/diagnostic；
- 在优化循环中真实估计每帧 depth affine $(a_t,b_t)$；
- 基于真实 pose prior 的反向内参估计或 pose-prior correction；
- `corrected / debiased / filtered / rerun` 从 summary-time recommendation 和消融桶，变成真正的优化调度。

所以，本章的实践结论应写得克制一些：**项目目前已经能可靠地估 shared $K$、判断几何是否适合使用 prior、在 checkpoint 中比较 shifted/corrected/rerun 三路，并证明 rerun 是当前最强闭环；corrected path 仍是有意义的 fallback 和资格审查工具，但还不能替代 rerun；同时，项目还没有把 BA 的 yaw/pitch 吸收量变成一个完整、闭环、可作为最终标定器的内参反估算法。**

---

## 附录 C　Corrected-Rerun Gap 的数学根源

设 foundation model 为映射 $\mathrm{FM}(\text{image},K)$，输出点图 $P$、深度 $D$、法向 $N$。

**Corrected path 的隐含假设。** 若模型对内参变换是线性等变的，即对任意 $H$，

$$\mathrm{FM}(I_{\text{shift}},\hat K) \approx H\cdot\mathrm{FM}(I_{\text{base}},K^*),$$

则在输出端左乘 $H^{-1}$ 就能精确恢复 baseline 输出。这个等变性在几何意义上对应：模型只用射线方向做推理，不依赖图像坐标本身。

**为什么实际上不成立。** 现代 foundation model 在图像空间做卷积或注意力，低层特征（边缘、纹理梯度）依赖像素坐标的绝对位置。主点偏移把图像的"视觉重心"移到了不同位置，导致模型内部特征响应发生非线性变化；这部分变化不是一个 $H$ 作用可以在输出端消去的。

**Rerun path 的意义。** `recenter_image` 先把偏移图像重映射回目标相机约定，使得 MoGe 看到的图像与无偏情形在像素坐标上尽量一致，从而在输入端消除主点偏移。Rerun 输出是"模型在正确相机约定下能做到什么"的近似上界，而不是对 corrected path 的再次处理。

**Gap 的量化。** Corrected-rerun gap 就是两条路径输出之差在 point/depth/normal 指标上的大小。May 7 checkpoint 中 normal error 从 corrected 的约 22.9° 降到 rerun 的约 4.7°，说明当前入口的线性等变近似误差主要体现在法向上。

---

## 附录 D　Prior State Classification 的代数条件

`classify_prior_state()` 的当前代码输入包括：主点估计标准差 $\sigma_K$（由 separable solver 的协方差矩阵取对角得到）、主点旋转响应灵敏度（记录到 JSON 供诊断）、Schur response 条件数 $\kappa$、内参误差 $e_K$，以及 `rerun_available`。几何残差 $r$ 不进入这个硬状态机；它在后续 `gate()` / `gate_channels()` 中使用。

判断逻辑按代码分支顺序是：

$$
\text{state} =
\begin{cases}
\texttt{filtered} & \text{若 } \sigma_K \ge \sigma_{\text{filter}},\\
\texttt{corrected} & \text{若可 rerun 且 } \sigma_K \le \sigma_{\text{corrected}},\\
\texttt{filtered} & \text{若 } e_K \ge e_{\text{filter}}\ \text{或}\ \kappa \ge \kappa_{\text{filter}},\\
\texttt{debiased} & \text{否则}.
\end{cases}
$$

默认阈值对应 `PriorStateConfig(corrected_principal_point_std_px_max=2.0, filtered_principal_point_std_px_max=10.0, filtered_intrinsics_error_max=0.10, filtered_schur_condition_max=1e14)`。因此，`filtered` 表示内参不确定，或不可 rerun/direct-correction 分支已经被内参误差或 Schur 条件数阻断；`debiased` 表示不能 rerun 但尚可尝试保守 direct correction；`corrected` 在当前实现里主要表示"主点估计稳定且可 rerun"，随后会推荐 rerun。

`rerun_recommended` 是附加标志，当前实现中它等于 `state == "corrected" and rerun_available`。`run_courtroom_stage_ab.py` 再把它映射成报告路径：若 `rerun_recommended` 为真，`recommended_prior_mode = "rerun"`；否则若 `state == "debiased"`，`recommended_prior_mode = "corrected"`；其余为 `"filtered"`。这也是为什么 May 7 JSON 中会出现 `prior_state.state = "corrected"` 但最终选择 `recommended_prior_mode = "rerun"`。

---

## 附录 E　Separable Shared-$K$ 估计的线性系统

设 COLMAP 给出 $M$ 帧位姿 $\{T_t\}$ 和 $N$ 个三维点 $\{X_j\}$，共有观测 $(u_{tj}, v_{tj})$。固定位姿和点，内参 $(f_x, c_x, f_y, c_y)$ 只出现在投影方程的最后一步：

$$u_{tj} = f_x \cdot \frac{X_{tj}}{Z_{tj}} + c_x, \qquad v_{tj} = f_y \cdot \frac{Y_{tj}}{Z_{tj}} + c_y.$$

其中 $(X_{tj}, Y_{tj}, Z_{tj}) = T_t X_j$ 是已知量。两个通道完全解耦：$x$ 通道只含 $(f_x, c_x)$，$y$ 通道只含 $(f_y, c_y)$。

对 $x$ 通道，堆叠所有观测得到线性系统

$$\begin{pmatrix} x_1 & 1 \\ x_2 & 1 \\ \vdots \end{pmatrix} \begin{pmatrix} f_x \\ c_x \end{pmatrix} = \begin{pmatrix} u_1 \\ u_2 \\ \vdots \end{pmatrix}, \qquad x_k = X_{tk}/Z_{tk},$$

用最小二乘解出 $(f_x, c_x)$；$y$ 通道完全对称。协方差矩阵 $(A^T A)^{-1}$ 的对角给出 $\sigma_{f_x}^2, \sigma_{c_x}^2$，后者就是进入 `classify_prior_state()` 的主点不确定度 $\sigma_K$。

这个子问题比完整 BA 小：不优化位姿，不优化点，只解四个参数。它稳定、快速，是在信任 foundation prior 之前先落地一个可靠 $K$ 的最直接路径。

---

## 附录 F　Prior 校正映射的几何推导

失配矩阵 $H = \hat K^{-1} K^*$ 作用在相机坐标系的三维点上。已知 foundation model 用 $\hat K$ 推理，得到带偏的输出；希望把它校正到 $K^*$ 的约定下。

**点图校正。** 设 $P$ 是以相机坐标表示的点图，$H$ 对它的作用是 $HP$。要把偏差去掉，需左乘逆：

$$P_{\text{corr}} = H^{-1} P_{\text{shift}}.$$

精确计算 $H^{-1}$：由 $H$ 的上三角结构，

$$H^{-1} = \begin{pmatrix} 1/\alpha_x & 0 & -\beta_x/\alpha_x \\ 0 & 1/\alpha_y & -\beta_y/\alpha_y \\ 0 & 0 & 1 \end{pmatrix}.$$

**法向校正。** 法向量在坐标变换下按逆转置变换：若 true $\to$ shifted 的点变换为 $P_{\text{shift}} = H P_{\text{true}}$，则前向法向为 $n_{\text{shift}} \propto H^{-T} n_{\text{true}}$。但这里要做的是 shifted $\to$ true 的校正，点图使用逆变换 $P_{\text{corr}} = H^{-1}P_{\text{shift}}$，所以法向应使用 $(H^{-1})^{-T}=H^T$：

$$n_{\text{corr}} = \frac{H^T n_{\text{shift}}}{\|H^T n_{\text{shift}}\|}.$$

需要归一化是因为 $H$ 不是正交矩阵，$H^T$ 一般改变法向的模长。

**深度校正。** 深度 $D = Z$，而 $H$ 保持深度不变（$H$ 第三行为 $(0,0,1)$，见 1.3 节）。因此纯主点误差下深度无需尺度校正；但像素坐标移位后，深度图的采样位置发生变化，需要对深度图做重映射：把偏移坐标系下的深度值投影回目标坐标系的像素网格。

**位姿校正。** 近轴极限下，第三章给出

$$\Delta\xi = (0,0,0,-\beta_y,\beta_x,0)^T.$$

完整 Schur response 版本：$\Delta\xi_t = -[e_t^T S^{-1} \Gamma_K]\Delta\theta_K$，按帧数值计算。校正后位姿为 $T_{\text{corr}} = \exp(-\Delta\xi^\wedge) T_{\text{shift}}$。

---

## 附录 G　分通道门控的数学形式

单一条件数门控（第四章 4.4 节的理论形式）：

$$g = \sigma\!\left(-\frac{\kappa - \kappa_{\text{thresh}}}{\kappa_{\text{slope}}}\right).$$

当前代码的通用形式对每个通道分别计算：

$$g_c = \sigma\!\left(\tau_c - \eta_K e_K - \eta_R r_c\right),$$

其中 $e_K = \|(\Delta c_x, \Delta c_y)\| / f$ 是归一化主点误差，$r_c$ 是通道 $c$（pointmap / depth / normal / pose）的几何残差，$\tau_c, \eta_K, \eta_R$ 是超参数。

分通道设计的理由：同一帧里，一个模型的法向可能比点图可靠得多（或相反）；几何残差应当按通道独立量化，而不是用同一个标量 gate 压掉整帧。

退化帧的表现（见 5.5 节）：当帧没有多视图对应点时，$r_{\text{point}}, r_{\text{depth}} = \infty$，从而 $g_{\text{point}} = g_{\text{depth}} \approx 0$；但法向通道的几何残差独立计算，仍可保留较小但非零的 $g_{\text{normal}}$。

---

## 附录 H　六步调度的逻辑结构

当前 `run_courtroom_stage_ab.py` 实现的六步流程，用数学语言写出每步的输入输出：

**步骤 1：无先验初始化。** 在 `base_images` 上运行 COLMAP，得到位姿集合 $\{T_t^{\text{base}}\}$ 和稀疏点云 $\{X_j\}$，以及初始内参 $K_{\text{base}}$。这一步完全不依赖 foundation model。

**步骤 2：Shared $K$ 估计。** 用附录 E 的 separable solver，固定 $\{T_t, X_j\}$，从 shifted 观测中估计 $K_{\text{est}}$。输出：$K_{\text{est}}$ 和协方差 $\Sigma_K$。

**步骤 3：诊断。** 计算 Schur response $R_K = -S^{-1}\Gamma_K$，提取条件数 $\kappa$ 和主点响应灵敏度；主点不确定度 $\sigma_K$ 来自 separable solver 的协方差诊断。这一步不修改任何估计，只产生状态机需要的诊断量。

**步骤 4：路径选择。** `classify_prior_state()` 根据 $(\sigma_K, e_K, \kappa)$ 和 `rerun_available` 输出状态 $\in \{\texttt{corrected}, \texttt{debiased}, \texttt{filtered}\}$ 和 `rerun_recommended`。

**步骤 5：门控。** 在得到 MoGe 输出和 corrected prior 候选后，计算 pointmap/depth/normal 的几何残差 $r_c$，再按通道计算 $g_c$，标记哪些通道在未来联合优化中有资格作为软约束。

**步骤 6：报告。** 计算 point RMSE / depth MAE / normal error，写入 JSON。`selected_metrics` 取 `recommended_prior_mode` 对应路径的指标作为本次 checkpoint 的推荐答案。

这六步的数学依赖链是线性的：步骤 2 依赖步骤 1 的位姿；步骤 3 依赖步骤 2 的 $K_{\text{est}}$；步骤 4 依赖步骤 3 的诊断量；步骤 5 依赖步骤 4 的状态；步骤 6 只做测量。没有循环依赖，所以每步的结论可以独立评估，不会因为后面的步骤改变而被前面的结论追溯性地推翻。
