# 研究计划书（第二稿）

---

## 1. 标题与定位

- **中文题目**：字节预算下的判别式率失真伪特征压缩：面向预训练视觉-语言模型的持续学习
- **英文题目**：*Byte-Budgeted Discriminative Rate-Distortion Compression of Gaussian Pseudo-Features for Continual Learning*
- **目标投稿会议**：**ICML**（聚焦理论可分析的率失真建模、可证近最优的离散资源分配算法，以及严格的 Byte-Accuracy 帕累托实证边界）

---

## 2. 研究背景与问题


基于预训练视觉-语言模型（如 CLIP ViT-B/16）的无回放持续学习（Exemplar-Free Continual Learning, EFCL）近年来广泛采用**高斯伪特征重放**范式：为已学类别存储特征统计量，在新任务阶段采样伪特征以抑制灾难性遗忘。然而，现有方法在**存储字节预算（Byte Budget）**与**类判别保真度（Discriminative Fidelity）**之间面临尖锐的二元矛盾：

1. **全协方差存储代价过高**：保留每个类别的完整均值与协方差矩阵（如 SLCA、FeCAM）能够维持类内特征相关性与精细决策边界，但单类存储复杂度为 $O(d^2)$。以 ViT-B/16（$d=512$，FP32）为例，仅对称半协方差矩阵每类即需约 $512\text{ KB}$，在长任务序列或大规模类别库下难以满足严格内存约束。
2. **朴素压缩破坏判别结构**：退化为仅存均值（$2\text{ KB/类}$）或对角协方差（$4\text{ KB/类}$）虽大幅降低存储，却丢弃了决定混淆类分离度的非对角相关结构；而简单的统一降秩（固定秩 PCA/SVD）或统一量化存在两大缺陷：
   - **空间各向同性缺陷**：标准 SVD 最小化欧氏重建误差，将大量字节浪费在类内高方差但与分类无关的冗余方向（如背景、光照变化）上；
   - **类间分配僵化缺陷**：不同类别的协方差谱衰减速度差异显著，所有类别共享固定秩与固定位宽无法达到给定的全局字节-精度帕累托最优。

**核心问题**：在给定的总存储字节预算 $B_{\text{total}}$ 下，如何为每个已学类别联合选择**判别最优的低秩子空间**、**截断秩 $r_c$** 与**量化位宽 $b_c$**，以最小化压缩后伪特征分布与原始分布之间的**判别加权分布失真**？

---

## 3. 核心创新：字节预算下的判别式率失真压缩

本工作提出**唯一核心创新**：面向伪特征重放的**判别式率失真（Discriminative Rate-Distortion, D-RD）压缩框架**，将**文本先验判别子空间选择**与**自适应秩-位宽联合分配**统一于判别加权 2-Wasserstein 率失真优化问题中。

### 3.1 概率假设与文本先验判别加权度量

**显式概率假设**：对每个类别 $c \in \{1, \dots, C\}$，假设冻结（或微调后）视觉编码器提取的 $d$ 维特征服从多元高斯分布：
$$P_c = \mathcal{N}(\mu_c, \Sigma_c), \quad \Sigma_c = \Sigma_c^{\text{emp}} + \epsilon I_d$$
其中 $\mu_c \in \mathbb{R}^d$ 与 $\Sigma_c^{\text{emp}} \in \mathbb{R}^{d \times d}$ 为经验均值与经验协方差，$\epsilon > 0$ 为全局共享的各向同性正则项（用于防止小样本下 $\Sigma_c^{\text{emp}}$ 秩亏，且无需按类存储）。

**文本先验判别权重矩阵（子空间选择策略）**：标准 2-Wasserstein 距离对所有特征维度赋予相同权重。为使有限字节优先保留易混淆类别间的判别方向，利用冻结 CLIP 文本编码器提供的类别语义先验（推理阶段本来即需保留，额外存储开销为零），定义类特异对称正定（SPD）权重矩阵 $W_c \succ 0$：
$$W_c = I_d + \alpha \sum_{k \in \mathcal{N}_K(c)} \pi_{c,k} \, u_{c,k} u_{c,k}^\top, \qquad u_{c,k} = \frac{t_c - t_k}{\|t_c - t_k\|_2}$$
其中 $t_c \in \mathbb{R}^d$ 为类别 $c$ 的单位化文本嵌入，$\mathcal{N}_K(c)$ 为已见类别中与 $t_c$ 余弦相似度最高的 $K$ 个近邻竞争类，$\pi_{c,k} = \frac{\exp(\tau t_c^\top t_k)}{\sum_{j \in \mathcal{N}_K(c)} \exp(\tau t_c^\top t_j)}$ 为归一化竞争权重，$\alpha \ge 0$ 控制判别先验强度。该构造具有三项良好性质：
- **严格正定且良态**：$W_c$ 的特征值严格位于 $[1, 1+\alpha]$ 内，条件数 $\kappa(W_c) \le 1+\alpha$，且解析迹为 $\text{Tr}(W_c) = d + \alpha$；
- **无缝退化与回退机制**：当 $\alpha = 0$ 时，$W_c = I_d$，框架严格退化为各向同性 SVD 压缩；若预实验（见第 5.1 节）表明图文判别方向不对齐，可将 $u_{c,k}$ 无缝替换为当前任务视觉类间散布方向（视觉 LDA）或直接令 $\alpha = 0$，无需修改后续任何理论推导。

基于 $W_c$ 定义**判别加权 2-Wasserstein 距离平方**：
$$W_{2, W_c}^2(P_c, \hat{P}_c) \triangleq \inf_{\gamma \in \Pi(P_c, \hat{P}_c)} \mathbb{E}_{(X, \hat{X}) \sim \gamma}\!\left[\|W_c^{1/2}(X - \hat{X})\|_2^2\right]$$

### 3.2 率失真上界的严格形式化

对加权经验协方差进行特征分解：
$$\tilde{\Sigma}_c \triangleq W_c^{1/2} \Sigma_c^{\text{emp}} W_c^{1/2} = \tilde{U}_c \tilde{\Lambda}_c \tilde{U}_c^\top, \quad \tilde{\lambda}_{c,1} \ge \tilde{\lambda}_{c,2} \ge \dots \ge \tilde{\lambda}_{c,d} \ge 0$$
定义原始特征空间中的满秩分解因子 $L_c = W_c^{-1/2} \tilde{U}_c \tilde{\Lambda}_c^{1/2} \in \mathbb{R}^{d \times d}$，易验证 $L_c L_c^\top = \Sigma_c^{\text{emp}}$。

**压缩参数化**：对类别 $c$，截取 $L_c$ 的前 $r_c$ 列得到低秩因子 $L_{c,r_c} \in \mathbb{R}^{d \times r_c}$；使用对称逐列均匀标量量化算子 $Q_{b_c}(\cdot)$ 将其量化为 $b_c$ 位定点矩阵 $\hat{L}_{c, r_c, b_c} = Q_{b_c}(L_{c, r_c})$，并将均值量化为 $\hat{\mu}_c = Q_{b_\mu}(\mu_c)$。测试/重放时，伪特征按如下方式采样：
$$\hat{X}_c = \hat{\mu}_c + \hat{L}_{c, r_c, b_c} z_1 + \sqrt{\epsilon} \, z_2, \quad z_1 \sim \mathcal{N}(0, I_{r_c}), \; z_2 \sim \mathcal{N}(0, I_d)$$
记重构分布为 $\hat{P}_c = \mathcal{N}(\hat{\mu}_c, \hat{L}_{c, r_c, b_c}\hat{L}_{c, r_c, b_c}^\top + \epsilon I_d)$。令 $\bar{L}_{c, r_c} = [L_{c, r_c}, \mathbf{0}_{d \times (d - r_c)}]$ 与 $\bar{\hat{L}}_{c, r_c, b_c} = [\hat{L}_{c, r_c, b_c}, \mathbf{0}_{d \times (d - r_c)}]$ 为零填充后的 $d \times d$ 矩阵。

**命题 1（判别加权 Wasserstein 失真的确定性分解上界）**  
在上述高斯假设下，压缩分布 $\hat{P}_c$ 与原始分布 $P_c$ 之间的判别加权 2-Wasserstein 距离平方满足确定性上界：
$$W_{2, W_c}^2(P_c, \hat{P}_c) \le D_c(r_c, b_c) \triangleq D_{\text{mean}, c}(b_\mu) + D_{\text{trunc}, c}(r_c) + D_{\text{quant}, c}(r_c, b_c)$$
各项具有如下显式形式：
1. **均值量化失真项**：
   $$D_{\text{mean}, c}(b_\mu) = \|W_c^{1/2}(\mu_c - \hat{\mu}_c)\|_2^2$$
2. **低秩截断失真项**（仅由被丢弃的加权特征值之和决定）：
   $$D_{\text{trunc}, c}(r_c) = \|W_c^{1/2}(L_c - \bar{L}_{c, r_c})\|_F^2 = \sum_{i = r_c + 1}^{d} \tilde{\lambda}_{c,i}$$
3. **因子量化噪声项**：
   $$D_{\text{quant}, c}(r_c, b_c) = \|W_c^{1/2}(\bar{L}_{c, r_c} - \bar{\hat{L}}_{c, r_c, b_c})\|_F^2 = \sum_{j=1}^{r_c} \|W_c^{1/2} e_{c,j}(b_c)\|_2^2$$
   其中 $e_{c,j}(b_c) = l_{c,j} - Q_{b_c}(l_{c,j})$ 为第 $j$ 列的量化误差向量。

**证明概要**：构造共享噪声耦合 $X = \mu_c + L_c Z_1 + \sqrt{\epsilon} Z_2$ 与 $\hat{X} = \hat{\mu}_c + \bar{\hat{L}}_{c, r_c, b_c} Z_1 + \sqrt{\epsilon} Z_2$（$Z_1, Z_2 \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_d)$）。各向同性正则项 $\sqrt{\epsilon} Z_2$ 在 $X - \hat{X}$ 中精确抵消；由 $\mathbb{E}[Z_1]=0, \mathbb{E}[Z_1 Z_1^\top]=I_d$ 可得
$$W_{2, W_c}^2(P_c, \hat{P}_c) \le \mathbb{E}\!\left[\|W_c^{1/2}(X - \hat{X})\|_2^2\right] = \|W_c^{1/2}(\mu_c - \hat{\mu}_c)\|_2^2 + \|W_c^{1/2}(L_c - \bar{\hat{L}}_{c, r_c, b_c})\|_F^2.$$
进一步，因截断误差矩阵 $E_{\text{trunc}} = W_c^{1/2}(L_c - \bar{L}_{c, r_c})$ 仅在第 $r_c+1, \dots, d$ 列非零，而量化误差矩阵 $E_{\text{quant}} = W_c^{1/2}(\bar{L}_{c, r_c} - \bar{\hat{L}}_{c, r_c, b_c})$ 仅在第 $1, \dots, r_c$ 列非零，二者的 Frobenius 内积**恒等于零**（$\langle E_{\text{trunc}}, E_{\text{quant}} \rangle_F \equiv 0$），从而得到上述精确加法分解。$\square$

**均匀量化误差的解析期望形式**：对每列 $l_{c,j}$ 采用对称均匀量化，令动态范围半宽 $\eta_{c,j} = \|l_{c,j}\|_\infty$，量化步长 $\Delta_{c,j}(b_c) = \frac{2\eta_{c,j}}{2^{b_c} - 1}$。在经典 Bennett 高码率均匀白噪声假设下（量化误差各分量零均值、互不相关且方差为 $\Delta_{c,j}^2 / 12$），因子量化失真的期望为：
$$\mathbb{E}\!\left[D_{\text{quant}, c}(r_c, b_c)\right] = \sum_{j=1}^{r_c} \frac{\Delta_{c,j}(b_c)^2}{12} \text{Tr}(W_c) = \frac{d + \alpha}{3 (2^{b_c} - 1)^2} \sum_{j=1}^{r_c} \eta_{c,j}^2$$
同理，均值量化期望失真为 $\mathbb{E}[D_{\text{mean}, c}(b_\mu)] = \frac{d+\alpha}{3(2^{b_\mu}-1)^2}\|\mu_c\|_\infty^2$。

**关于耦合条件与低位宽偏差的严格说明**：
1. **分解无交叉项的条件**：命题 1 的加法分解源于截断误差与量化误差的列支撑集严格不相交，因此在耦合上界层面**无需假设两项统计独立**；但在精确 Bures-Wasserstein 距离（而非上界）中，量化扰动会引起最优正交对齐矩阵的二阶偏移，该偏移在高码率下为高阶小量，且命题 1 始终保持合法的确定性上界。
2. **变量耦合与低位宽处理**：截断秩 $r_c$ 与位宽 $b_c$ 在目标函数中存在显式耦合——增大 $r_c$ 会单调降低 $D_{\text{trunc}, c}$，但同时增加 $D_{\text{quant}, c}$ 中的累加列数；此外，Bennett 均匀白噪声近似在极低位宽（$b_c \in \{2, 3\}$）下存在偏差。为此，**解析公式仅用于揭示率失真缩放规律，而实际优化阶段直接在离散网格 $(r_c, b_c)$ 上计算命题 1 的精确经验量化失真 $D_{\text{quant}, c}(r_c, b_c)$**，既完全保留了 $r_c$ 与 $b_c$ 的耦合关系，又彻底消除了低位宽近似误差。

### 3.3 字节预算下的自适应秩-位宽联合分配

**比特/字节存储模型**：固定均值量化位宽 $b_\mu$（如 8-bit），类别 $c$ 选择配置 $(r_c, b_c) \in \{0, 1, \dots, r_{\max}\} \times \mathcal{B}$（例如 $\mathcal{B} = \{2, 3, 4, 6, 8\}$）所需的精确存储比特数为：
$$R_c(r_c, b_c) = d \cdot b_\mu + r_c \cdot (d \cdot b_c + b_{\text{scale}}) + b_{\text{meta}}$$
其中 $b_{\text{scale}}$ 为每列 FP16 缩放因子开销（16 bits），$b_{\text{meta}}$ 为类头元信息开销（记录 $r_c, b_c$ 与均值缩放因子，共 32 bits）。

**全局约束优化问题**：给定总字节预算 $B_{\text{total}}$（即 $8 B_{\text{total}}$ 比特），求解：
$$\min_{\{(r_c, b_c)\}_{c=1}^{C}} \sum_{c=1}^{C} D_c(r_c, b_c) \quad \text{s.t.} \quad \sum_{c=1}^{C} R_c(r_c, b_c) \le 8 B_{\text{total}}$$

**基于下凸包的边际效益贪心算法（Shoham-Gersho / BFOS 求解器）**：由于每个类别的离散率失真点集 $\{(R_c(r, b), D_c(r, b))\}$ 存在非帕累托支配点，先对每类提取率失真曲线的**下凸包** $\mathcal{H}_c = \{(R_c^{(0)}, D_c^{(0)}), \dots, (R_c^{(K_c)}, D_c^{(K_c)})\}$（满足码率严格递增 $R_c^{(k)} > R_c^{(k-1)}$、失真严格递减 $D_c^{(k)} < D_c^{(k-1)}$，且边际效益单调递减）：
$$\lambda_c^{(k)} \triangleq \frac{D_c^{(k-1)} - D_c^{(k)}}{R_c^{(k)} - R_c^{(k-1)}} > 0, \qquad \lambda_c^{(1)} > \lambda_c^{(2)} > \dots > \lambda_c^{(K_c)} > 0$$

```text
算法 1：字节预算下的自适应秩-位宽联合分配（Convex-Hull Marginal Greedy）
输入：各类别候选率失真点集 {(R_c(r,b), D_c(r,b))} (c=1..C)，总比特预算 B_bits = 8 * B_total
输出：各类别最优配置 {(r_c*, b_c*)}

1. For c = 1 to C:
2.     提取点集 {(R_c(r,b), D_c(r,b))} 的下凸包 H_c = {(R_c^(0), D_c^(0)), ..., (R_c^(K_c), D_c^(K_c))}
3.     初始化指针 k_c <- 0  (对应最小码率点，如 r_c = 0 仅均值)
4. 计算已用预算 R_used <- sum_{c=1}^C R_c^(0)
5. 构建最大堆 Q，插入所有满足 k_c < K_c 的类别，键值为边际效益 lambda_c^(k_c + 1)
6. While Q 非空:
7.     弹出堆顶最大边际效益类别 c*
8.     delta_R <- R_{c*}^(k_{c*} + 1) - R_{c*}^(k_{c*})
9.     If R_used + delta_R <= B_bits:
10.        k_{c*} <- k_{c*} + 1
11.        R_used <- R_used + delta_R
12.        If k_{c*} < K_{c*}:
13.            将 (c*, lambda_{c*}^(k_{c*} + 1)) 重新压入最大堆 Q
14. 返回各 k_c 对应的 (r_c*, b_c*)
```

**持续任务流中的动态预算适配**：当任务总数未知且全局字节预算 $B_{\text{total}}$ 恒定时，新任务 $t$ 到来后，旧类无需访问原始图像，仅需对其已存压缩因子 $\hat{L}_{c, r_c, b_c}$ 执行单调降压缩（裁剪末尾列 $r'_c \le r_c$ 或再量化至更低位宽 $b'_c \le b_c$），将其与新类共同纳入算法 1 进行全局重分配即可严格满足恒定字节预算。

---

## 4. 配套技术

为构成完整的无回放持续学习训练与推理流水线，采用以下三项简洁配套设计（均不作为独立理论创新点）：

### 4.1 提示优化中的旧类伪特征判别约束

在第 $t$ 个任务的视觉提示微调（Prompt Tuning）与线性分类头更新阶段，从旧类 $c \in \mathcal{Y}_{1:t-1}$ 的压缩高斯分布中采样伪特征 $\hat{x}_c$，与当前任务真实样本特征 $x_i$ 联合优化。除标准交叉熵损失 $\mathcal{L}_{\text{CE}}$ 外，施加面向旧类与新类决策边界的监督对比/余弦间隔损失（Cosine Margin / Supervised Contrastive Loss）：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}} + \lambda_{\text{margin}} \mathcal{L}_{\text{margin}}(\{x_i\}_{i \in \mathcal{B}_t}, \{\hat{x}_c\}_{c \in \mathcal{Y}_{1:t-1}})$$
该约束在特征空间中显式维持新旧类原型间的角间隔，抑制提示参数更新导致的特征空间坍塌与旧类混淆。

### 4.2 测试时双头 Logits 融合流水线

推理阶段结合冻结 CLIP 文本编码器的零样本分类头与持续训练得到的伪特征线性分类头，输出融合后的类别分数：
$$s(x) = (1 - \beta) \, s_{\text{text}}(x) + \beta \, s_{\text{linear}}(x)$$
其中 $s_{\text{text}}(x)$ 为归一化视觉特征与类别文本嵌入的余弦相似度 logits，$s_{\text{linear}}(x)$ 为线性头 logits，$\beta \in [0, 1]$ 为融合权重。该双头融合作为测试时的完整默认流水线。

### 4.3 轻量级统计漂移补偿（工程细节）

当提示微调引起特征空间轻度漂移时，可在任务 $t$ 训练结束后采用无需旧类图像的轻量级后处理校准：利用当前任务样本在更新前后的特征变化，按经典 SDC（Semantic Drift Compensation）核加权平均估计旧类均值漂移 $\Delta \mu_c$，并额外乘以当前任务前后特征总方差的全局缩放比 $\gamma_t = \sqrt{\text{Tr}(\Sigma_{\text{new}}^{(t)}) / \text{Tr}(\Sigma_{\text{old}}^{(t)})}$ 对旧类压缩因子做各向同性尺度校正：
$$\hat{\mu}_c \leftarrow \hat{\mu}_c + \Delta \mu_c, \qquad \hat{L}_c \leftarrow \gamma_t \hat{L}_c$$
该步骤仅作为控制特征尺度偏移的简单工程细节，将在消融实验中验证其实际收益。

---

## 5. 实验规划

### 5.1 快速验证预实验（Go / No-Go 门控实验）

在启动完整持续学习训练前，首先执行一项低成本、高信息量的几何对齐预实验，直接检验**文本先验判别子空间**这一核心假设是否成立：

- **实验设置**：在 **CIFAR-100** 上使用冻结的 **CLIP ViT-B/16** 提取全部训练样本的视觉特征与 100 个类别的文本嵌入。
- **测量指标**：对每个类别 $c$（取其 $K=10$ 个最近邻竞争类），分别构造：
  1. **视觉判别子空间** $\mathcal{S}_{\text{vis}, c}$：由类内共享协方差逆加权的视觉 Fisher/LDA 判别方向 $\{\Sigma_W^{-1}(\mu_c - \mu_k)\}_{k \in \mathcal{N}_K(c)}$ 经正交化张成；
  2. **文本差分方向子空间** $\mathcal{S}_{\text{text}, c}$：由文本嵌入差分向量 $\{t_c - t_k\}_{k \in \mathcal{N}_K(c)}$ 经正交化张成。
  通过计算正交基矩阵内积 $Q_{\text{vis}, c}^\top Q_{\text{text}, c}$ 的奇异值 $\sigma_i = \cos \theta_i$，得到两子空间的主角度（Principal Angles）$\theta_1 \le \dots \le \theta_K \in [0^\circ, 90^\circ]$，并统计全部 100 个类别的中位主角度分布。
- **明确决策准则（决定文本锚定方案的去留）**：
  - 若**中位主角度 $\le 60^\circ$**（表明文本差分空间与真实视觉判别空间存在显著非随机对齐，远优于 $d=512$ 维随机子空间的近 $90^\circ$ 期望夹角）：保留文本先验权重矩阵 $W_c$（$\alpha > 0$）进入主实验；
  - 若**中位主角度 $> 60^\circ$**：立即触发预设回退，弃用文本差分先验，将 $W_c$ 回退为**任务内视觉 LDA 散度加权**或**标准各向同性 SVD**（$\alpha = 0$），将论文核心完全聚焦于自适应秩-位宽率失真压缩本身。

### 5.2 主实验与帕累托前沿评测

- **基准与协议**：
  - 数据集：**CIFAR-100**（10 任务，每任务 10 类）与 **ImageNet-R**（10 任务，每任务 20 类）；
  - 骨干网络：**CLIP ViT-B/16**；
  - 算力与复现设定：**单卡单种子**（固定随机种子，严格对齐所有基线的数据划分与训练轮数）；
  - 评估指标：最终平均准确率 $A_T$、增量平均准确率 $\bar{A}$、遗忘率 $F_T$，以及**单类平均存储字节数（Bytes/Class）**。
- **核心实验图：Byte-Accuracy 帕累托曲线**：
  - 在多档严格字节预算（如 $0.5\text{ KB}, 1\text{ KB}, 2\text{ KB}, 4\text{ KB}, 8\text{ KB}, 16\text{ KB}$ / 类）下绘制完整 Byte-Accuracy 曲线；
  - **对比基线**：
    1. 性能上界：FP32 全协方差高斯重放（约 $512\text{ KB/类}$）；
    2. 经典紧凑统计基线：FP32 仅均值原型（$2\text{ KB/类}$）、FP32 对角协方差（$4\text{ KB/类}$）；
    3. 朴素压缩基线：统一固定秩 SVD + 统一固定位宽量化（同等字节预算下的均匀分配基线）；
    4. 既有无回放持续学习方法（如 CLIP Zero-Shot、SLCA、FeCAM、RanPAC 等在各自原生存储开销下的坐标点）。
  - **预期核心结论**：在 $1\text{–}4\text{ KB/类}$ 的极端紧凑区间内，本文方法在同等字节预算下显著支配统一分配基线与 FP32 对角高斯，并以不到全协方差 $1\%$ 的存储代价逼近 FP32 全协方差准确率上界。

### 5.3 系统消融实验设计

在固定典型字节预算（如 $1\text{ KB/类}$ 与 $2\text{ KB/类}$）下开展五组定向消融：

| 消融编号 | 消融维度 | 对比变体 | 验证目的 |
| :--- | :--- | :--- | :--- |
| **A1** | **联合分配策略** | 本文自适应 $(r_c, b_c)$ vs. 固定位宽变秩 vs. 固定秩变位宽 vs. 类间均匀预算 | 验证凸包边际贪心联合分配的独立增益 |
| **A2** | **子空间选择策略** | 文本先验 $W_c$ vs. 视觉 LDA $W_c$ vs. 各向同性 SVD（$\alpha=0$） | 验证判别加权相对于标准 SVD 的真实收益（受 5.1 预实验门控） |
| **A3** | **双头融合权重策略** | 固定融合 $\beta$ vs. **失真感知自适应融合 $\beta_c(D_c)$** vs. 仅线性头 vs. 仅文本头 | 将原“失真感知融合”作为消融项，检验按类压缩失真动态调节权重是否带来边际收益 |
| **A4** | **提示判别约束** | 含对比/间隔损失 vs. 仅交叉熵损失 | 验证伪特征边界约束对抑制旧类遗忘的贡献 |
| **A5** | **轻量级漂移补偿** | 均值偏移 + 协方差缩放 vs. 仅均值偏移（SDC）vs. 无漂移补偿 | 验证工程细节对不同特征漂移幅度的敏感性 |

---

## 6. 理论贡献小结

### 6.1 方法的理论保证

1. **判别加权 Wasserstein 率失真精确上界（命题 1）**：在高斯伪特征假设下，证明了低秩截断误差与因子量化误差因列支撑集正交而在耦合上界中精确解耦，给出了融合特征值尾部和与量化噪声的闭式上界，并将文本先验子空间选择统一纳入加权谱截断框架（$\alpha=0$ 时无缝退化为经典 Eckart-Young-Mirsky 最优截断）。
2. **离散资源分配的近最优性保证**：由于算法 1 在每类下凸包上按严格递减的边际效益 $\lambda_c^{(k)}$ 贪心推进，根据 Everett 定理与经典率失真分配理论（Shoham & Gersho），每一步迭代均精确求解某个拉格朗日乘子 $\lambda$ 对应的无约束松弛问题 $\min \sum_c (D_c + \lambda R_c)$；对于任意给定预算 $B_{\text{total}}$，所得离散解与理论最优解的失真差距不超过单步最大失真步长 $\max_c \Delta D_c$，且时间复杂度仅为 $O(C r_{\max}|\mathcal{B}|\log(r_{\max}|\mathcal{B}|) + M \log C)$（毫秒级 CPU 开销）。

### 6.2 实验的可证伪性

本方案针对关键假设均设立了清晰、不可规避的证伪判据：
- **文本先验假设可证伪**：5.1 节的 CIFAR-100 主角度预实验给出硬阈值（中位主角度 $> 60^\circ$ 即证伪并触发回退），避免在图文空间错位的情况下强行包装无效先验；
- **联合分配优势可证伪**：若在 Byte-Accuracy 帕累托曲线上，自适应 $(r_c, b_c)$ 分配无法在相同字节预算下稳定超越固定秩/固定位宽压缩或 FP32 对角高斯基线，则核心率失真优化假设即被证伪；
- **辅助组件增益可证伪**：失真感知双头融合（A3）与轻量级漂移补偿（A5）均被明确降级为消融项与工程细节，完全以单卡受控消融数据裁定其留存与否，杜绝无实质贡献的模块堆砌。
