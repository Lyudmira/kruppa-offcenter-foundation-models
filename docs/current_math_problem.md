# 非中心主点图像如何被 3D foundation / world model 误解：问题定义与待审阅数学命题

本文档是发给数学组审阅的工作草稿。这里的命题不是已经证明的结论，而是我们目前对问题的理解、直觉和需要被检查的数学表述。请重点审阅：定义是否自洽、命题是否正确、近似条件是否缺失、以及哪些地方其实不可证明或方向错误。

## 0. 背景与目标

我们研究的实际问题是：一段图像来自非中心主点相机，或者等价地，来自一个 off-axis crop / off-center rectified pinhole image。真实相机内参为

```text
K* =
[ fx*  0   cx*
  0    fy* cy*
  0    0   1  ].
```

但是若干 3D foundation / world model 在推理时默认使用中心主点或近似中心主点内参

```text
Khat =
[ fxhat  0      What/2
  0      fyhat  Hhat/2
  0      0      1      ].
```

即使某些系统声称支持自定义内参，实际实验中我们观察到：随着人为构造的 principal point offset 增大，下游输出的 PLY / 3DGS 场景逐渐损坏，直到不可辨识。这说明“把正确内参作为 metadata 传给模型”至少在当前系统中不是可靠解法。

我们的目标不是在这里证明某个已有实现正确，而是定义一个数学问题：

> 如果 foundation model 只能可靠理解中心主点图像，那么给定一个真实非中心主点图像及其内参 `K*`，是否可以构造一个几何上等价、但符合模型中心主点先验的 canonical image / canonical video，使模型产出的 3D 场景不再随主点偏移增大而崩坏？

我们希望数学组帮助判断：下面的失配矩阵、射线重参数化、单视图不可辨识、多视图可辨识、以及 rerender/canonicalization 思路是否成立。

## 1. 成像模型与符号

设一帧图像中像素齐次坐标为

```text
x = (u, v, 1)^T.
```

真实相机对应的归一化射线方向为

```text
r*(x) = K*^{-1} x.
```

foundation model 实际使用或隐含假设的归一化射线方向为

```text
rhat(x) = Khat^{-1} x.
```

如果 `K* != Khat`，则同一个像素被解释为不同的相机射线。我们定义内参失配矩阵

```text
H := Khat^{-1} K*.
```

于是

```text
rhat(K* p / p_z) = Khat^{-1} K* (p / p_z) = H (p / p_z),
```

其中 `p = (X,Y,Z)^T` 是真实相机坐标系下的 3D 点。

若

```text
K* =
[ fx* 0 cx*
  0 fy* cy*
  0 0 1 ],

Khat =
[ fxhat 0 cxhat
  0 fyhat cyhat
  0 0 1 ],
```

则

```text
H =
[ alpha_x  0        beta_x
  0        alpha_y  beta_y
  0        0        1      ],

alpha_x = fx* / fxhat,
alpha_y = fy* / fyhat,
beta_x  = (cx* - cxhat) / fxhat,
beta_y  = (cy* - cyhat) / fyhat.
```

纯主点误差时，`alpha_x = alpha_y = 1`，因此

```text
H p = (X + beta_x Z, Y + beta_y Z, Z)^T.
```

我们目前的理解是：主点偏移在 3D 相机坐标中不是刚体平移，而是随深度 `Z` 成比例的横向剪切。请数学组检查这个解释是否严谨，以及它应当作用在点、射线、还是归一化坐标上。

## 2. Foundation model 的抽象化

我们不假设模型内部可解释，只把它抽象成一个映射：

```text
FM(I; A) -> G,
```

其中：

- `I` 是输入图像或视频；
- `A` 是模型实际使用的相机约定，可能显式为 `Khat`，也可能隐式为中心主点先验；
- `G` 是输出几何，可以是 depth map、point map、camera poses、PLY、或 3DGS。

我们怀疑许多模型并不是严格的相机等变映射。也就是说，一般不能假设存在简单几何算子 `C_H` 使得

```text
FM(I_off; Khat) = C_H FM(I_center; K*)
```

或

```text
C_H^{-1} FM(I_off; Khat) = FM(I_center; K*).
```

这个怀疑来自实验观察：输出端点云/3DGS 校正或内参 metadata 注入没有稳定阻止损坏，而输入端重新制造中心主点图像似乎才是必要方向。但这目前不是定理。

## 3. 我们希望证明或反驳的核心命题

### 命题 A：单视图无法仅由重投影一致性识别主点失配

给定一张图像、任意错误内参 `Khat`、任意相机位姿 `That`，对每个像素只要允许独立选择深度，就可以构造一组三维点，使它们在 `Khat` 下精确重投影回原像素。

换句话说，单视图中的 depth / point map 可以总是自洽，不能说明内参假设正确。

我们希望确认的形式：

给定真实相机坐标点 `p_i*` 和像素

```text
x_i ~ K* p_i*,
```

对任意 `Khat`、任意正深度 `rho_i > 0`，定义

```text
phat_i = rho_i Khat^{-1} x_i.
```

则

```text
Khat phat_i ~ x_i.
```

这似乎是平凡成立的，但它的含义很重要：foundation model 在单帧上产出一个看似合理的 depth map，不足以证明它理解了真实主点。

请审阅：这个命题是否过于平凡？它是否足够支持“单视图指标无法诊断非中心主点”的论断？

### 命题 B：纯主点误差在近轴多视图中主要表现为 yaw/pitch 偏差

在近轴条件下，投影近似为

```text
u = f X/Z + cx,
v = f Y/Z + cy.
```

若 `cx` 有偏差 `Delta cx`，归一化主点偏移为

```text
beta_x = Delta cx / f.
```

对 `x` 通道，横向平移 `Delta t_x` 对归一化坐标的影响近似为

```text
Delta x_translation ~ Delta t_x / Z,
```

而绕 y 轴的小旋转 `delta phi_y` 对归一化坐标的影响近似为

```text
Delta x_rotation ~ delta phi_y.
```

主点误差 `beta_x` 是与图像位置和深度无关的常数偏移。因此我们目前猜测：如果多视图共享结构、且逆深度分布足够非退化，则优化器更倾向于把 `beta_x` 吸收为 yaw：

```text
delta phi_y ~= beta_x.
```

同理，

```text
delta phi_x ~= - beta_y.
```

更完整的近轴响应可能是

```text
Delta xi ~= (0, 0, 0, -beta_y, beta_x, 0)^T,
```

其中前三项为平移，后三项为旋转。

请数学组检查：

- 这个结论是否只在 pose-only 固定结构下成立，还是在 BA 消点后也成立？
- 需要哪些非退化条件？
- 逆深度方差 `Var(1/Z)` 是否真的是关键量？
- 平面场景、纯旋转、恒定深度、弱基线下会如何退化？

### 命题 C：输出端线性校正一般不足以等价于输入端重成像

若模型是严格几何等变的，且只通过相机射线推理，则可能存在一个由 `H` 诱导的输出端校正：

```text
P_corr = H^{-1} P_wrong
```

对 point map 成立；对 normal 可能是

```text
n_corr proportional to H^T n_wrong.
```

但是我们怀疑真实 foundation model 不满足这种等变性。原因可能包括：

- 模型的视觉特征在像素网格上计算，不只依赖射线方向；
- 主点偏移改变了图像内容在网络坐标系中的位置分布；
- depth / pose / FoV 是由模型共同推断的，错误主点可能已被非线性吸收到这些 latent quantities 中；
- 输出 PLY/3DGS 不是简单的每像素 point map，可能已经包含跨帧融合、优化和生成式先验。

因此，即使存在几何上的 `H^{-1}`，它也可能只修正了一阶射线失配，不能还原模型内部因错误相机先验产生的非线性解释偏差。

请审阅：这个命题能否被形式化？我们能否证明“除非 FM 对 `H` 等变，否则输出端校正不保证等价于 rerun”？是否有更合适的数学语言描述这个 gap？

### 命题 D：输入端 canonicalization / recenter-and-rerender 是更合适的问题

我们希望构造一个新图像或新视频 `I_canon`，使它满足两点：

1. 它被中心主点相机 `Khat` 成像；
2. 它与原始非中心主点图像 `I_off` 表示同一个物理场景，至少在可见区域和可恢复几何上尽量一致。

理想形式是：存在某个场景辐射场或几何体 `S`，使

```text
I_off   = Render(S, K*,    T*)
I_canon = Render(S, Khat,  T_canon)
```

然后把 `I_canon` 输入 foundation model：

```text
G_canon = FM(I_canon; Khat).
```

问题是我们没有真实 `S`。可用的中间量可能包括：

- 原始图像 `I_off`；
- 估计出的 `K*`；
- foundation model 在错误相机约定下产出的 `G_wrong`；
- 其他系统产出的 PLY / 3DGS；
- 多帧之间的相对位姿或匹配。

因此实践上可能需要一个闭环：

```text
I_off, K*
  -> FM / world model 得到粗几何 G_wrong
  -> 根据 K* 与 Khat 的射线差异对 G_wrong 做几何重参数化
  -> 用重参数化几何重新渲染 I_canon
  -> 重新输入 FM / world model
```

请数学组审阅：这个闭环是否有合理的固定点解释？`G_wrong` 已经吸收了错误主点时，能否作为重渲染中介？需要哪些额外约束才能避免循环错误？

## 4. 射线重参数化的候选公式

假设某一帧中模型输出了每像素深度 `zhat(u,v)`，并且模型使用的是 `Khat`。则其点图为

```text
P_wrong(u,v) = zhat(u,v) Khat^{-1} [u,v,1]^T.
```

真实非中心相机下，同一像素的射线应为

```text
r*(u,v) = K*^{-1} [u,v,1]^T.
```

一种朴素校正是保持某种 depth 参数不变，把点搬到真实射线上：

```text
P_raycorr(u,v) = lambda(u,v) K*^{-1} [u,v,1]^T.
```

但 `lambda` 应该如何定义并不清楚。候选包括：

1. 保持 `Z` 深度：

   ```text
   lambda such that e3^T P_raycorr = e3^T P_wrong.
   ```

2. 保持欧氏距离：

   ```text
   ||P_raycorr|| = ||P_wrong||.
   ```

3. 使用 `H^{-1}` 直接作用：

   ```text
   P_raycorr = H^{-1} P_wrong.
   ```

4. 通过多视图投影一致性重新优化 `lambda`。

我们不确定哪个定义在物理上正确。若 `P_wrong` 已经是模型在错误相机先验下产生的非线性解释，那么任何逐点公式都可能只是一阶近似。

请数学组重点审阅：在什么假设下 `H^{-1} P_wrong` 是正确校正？在什么假设下必须重新估计 depth / lambda？

## 5. 与实验现象的连接

我们构造了多组 518x518 图像，保持图像序列和尺寸一致，只改变水平 principal point offset：

```text
xoff+0, xoff-10, xoff-25, xoff-50, xoff-75, xoff-100
```

对应的中心偏移从 `0 px` 增加到 `-100 px`。图像肉眼看起来只是裁窗逐渐右移，但下游 PLY / 3DGS 输出会逐步损坏。我们希望用这些实验支持以下待审阅说法：

1. 非中心主点对 foundation/world model 不是小 perturbation；
2. 损坏程度随 `|beta_x| = |cx* - cxhat| / f` 增大而增大；
3. 如果系统真正有效使用 `K*`，损坏曲线应该显著变平；
4. 实际损坏继续发生，说明内参输入没有进入关键推理路径，或进入得太晚；
5. 需要输入端 canonicalization，而不是只传 metadata。

请数学组指出：这些实验最多能证明什么？哪些说法只是工程观察，不能作为数学结论？

## 6. 我们希望数学组回答的问题

1. `H = Khat^{-1} K*` 是否是描述 foundation-model camera mismatch 的正确对象？还是应该使用 `K*^{-1} Khat` 或像素平面 homography？
2. “主点偏移是深度相关剪切而不是平移”这一说法在哪个空间中成立？相机坐标、归一化射线、还是点图坐标？
3. 单视图不可辨识命题是否足够严谨？是否需要加入正深度、可见性、遮挡、采样网格等条件？
4. 近轴下 `delta phi_y ~= beta_x`、`delta phi_x ~= -beta_y` 是否正确？若正确，它是固定点云刚性拟合结论、pose-only BA 结论、还是 full BA Schur 消点后的结论？
5. 多视图可辨识的最小非退化条件是什么？逆深度方差、基线、非平面性之间的关系如何表述？
6. 输出端校正 `P_corr = H^{-1} P_wrong` 的必要假设是什么？它是否只对理想 point map 成立？
7. 对 normal 使用 `H^T` 的公式是否正确？方向、归一化、坐标系约定是否有误？
8. 如果 foundation model 不对 `H` 等变，是否可以形式化 corrected-rerun gap？
9. 使用 `G_wrong` 作为中间几何来重新渲染 `I_canon` 是否有理论依据？还是会因为 `G_wrong` 已经吸收错误主点而不可逆？
10. 是否存在一个更直接的图像域 warp，从 `I_off` 和 `K*` 生成中心主点图像，而不经过 3D 几何？如果没有，缺失的信息具体是什么？
