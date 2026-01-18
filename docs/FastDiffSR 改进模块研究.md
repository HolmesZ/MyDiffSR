# **遥感图像超分辨率条件扩散模型架构的深度解析与演进：基于FastDiffSR的下一代模块化改进研究报告**

## **1\. 绪论：遥感图像超分辨率的生成式范式转移**

遥感图像超分辨率（Remote Sensing Image Super-Resolution, RSISR）作为对地观测数据处理链条中的关键环节，旨在突破成像传感器硬件的物理极限，从低分辨率（LR）观测中重建出高分辨率（HR）的细节信息。这一技术在军事侦察、城市规划、灾害监测及精准农业等领域具有不可替代的战略价值。传统的基于卷积神经网络（CNN）的方法，如SRCNN、EDSR及RCAN，主要通过最小化均方误差（MSE）来优化像素级重建精度，但这往往导致重建结果趋于平滑，缺乏高频纹理细节，难以满足遥感图像对地物边缘和纹理保真度的极高要求。

近年来，生成式模型，特别是去噪扩散概率模型（Denoising Diffusion Probabilistic Models, DDPMs），因其在模拟复杂数据分布和生成高保真纹理方面的卓越能力，逐渐成为RSISR领域的研究热点。不同于生成对抗网络（GANs）面临的训练不稳定和模式崩塌问题，扩散模型通过学习逆向去噪过程，能够生成更具多样性和真实感的图像。然而，扩散模型在遥感领域的应用面临着推理速度慢（通常需要数千步采样）和计算开销大的双重挑战。

本报告以2024年发表在 *IEEE Transactions on Geoscience and Remote Sensing (TGRS)* 上的前沿论文 **"A conditional diffusion model with fast sampling strategy for remote sensing image super-resolution" (FastDiffSR)** 1 及其开源代码库 2 为基准（Baseline），深入剖析其架构机理与实现细节。在此基础上，本报告将视野拓展至2023年至2025年的最新计算机视觉研究成果，系统性地筛选、论证并提出了**12种**可无缝集成到FastDiffSR框架（UNet主干 \+ 条件扩散机制）中的先进架构模块。这些模块涵盖了状态空间模型（Mamba）、动态卷积、频域注意力机制及小波变换等前沿方向，旨在解决遥感图像中的长距离依赖建模、细长拓扑结构保持及计算效率优化等核心痛点。

## **2\. 基准模型深度解析：FastDiffSR的架构机理与代码实现**

### **2.1 理论框架：残差预测与条件控制**

FastDiffSR 是典型的条件扩散模型（Conditional Diffusion Model, CDM）。与无条件生成不同，RSISR任务要求生成的HR图像必须在内容上严格对齐输入的LR图像。FastDiffSR 采用了一种\*\*残差学习（Residual Learning）\*\*的策略来构建其扩散过程 1。

在正向扩散过程中，模型并非直接对HR图像 $y\_0$ 加噪，而是对残差图像 $x\_0$ 进行加噪。该残差图像定义为高分辨率真值 $y\_{HR}$ 与双三次插值（Bicubic）上采样的低分辨率图像 $y\_{up}$ 之间的差值：

$$x\_0 \= y\_{HR} \- y\_{up}$$

这种设计巧妙地将生成目标从复杂的全图重建简化为高频细节（如边缘、纹理）的恢复。由于 $y\_{up}$ 已经包含了图像的低频结构信息，模型只需专注于预测并恢复丢失的高频残差。在逆向推理阶段，网络预测出残差 $x\_0$，最终的超分结果即为 $y\_{SR} \= y\_{up} \+ x\_0$ 1。

### **2.2 快速采样策略：混合调度机制**

标准扩散模型（如SR3）通常需要 $T=2000$ 步的去噪迭代，这对于幅宽巨大的遥感影像而言是不可接受的时间成本。FastDiffSR 的核心贡献在于提出了一种**快速采样策略**，将推理步数压缩至 **$T=20$** 步，同时保持了具有竞争力的感知质量 1。

该策略通过改进噪声调度（Noise Schedule）来实现。传统的线性调度在低步数下会导致信噪比变化过快，破坏生成质量；而余弦调度在末端收敛较慢。FastDiffSR 提出了一种线性与余弦混合调度（Hybrid Linear-Cosine Schedule）：

$$\\beta\_t \= \\beta\_{linear} \+ 1.5 \\times \\beta\_{cosine}$$

其中，$\\beta\_{linear}$ 保证了扩散早期的稳定性，而 $1.5 \\times \\beta\_{cosine}$ 则在中间阶段提供了更平滑的噪声衰减，确保 $\\bar{\\alpha}\_T$ 在20步结束时能够充分逼近0 1。实验表明，这种策略使得推理速度比现有扩散基SR方法（如SR3、EHC-DMSR）快 2.8至28倍 1。

### **2.3 去噪网络架构：改进的UNet**

FastDiffSR 的去噪网络（Denoiser Network）$\\epsilon\_\\theta(x\_t, t, y\_{up})$ 采用了经典的 **UNet** 架构，但在细节上进行了针对遥感任务的改良。根据论文及代码库分析 1，其核心特征如下：

* **轻量化设计**：参数量控制在 **23M** 左右，远小于SR3等自然图像扩散模型。这是通过减少残差块（ResBlock）的数量和通道数实现的，旨在适应遥感大图的分块处理需求。  
* **输入流（Input Stream）**：网络接收两个主要输入：当前时间步的噪声残差图像 $x\_t$ 和作为条件的上采样LR图像 $y\_{up}$。两者通常在通道维度进行拼接（Concatenation）。  
* **注意力机制集成**：为了增强对遥感地物（如建筑物边缘、道路网络）的感知能力，FastDiffSR 在UNet的特征提取阶段集成了 **通道注意力（Channel Attention）** 和 **空间注意力（Spatial Attention）** 1。  
  * *通道注意力*：用于重新校准不同光谱波段或特征通道的重要性，这对多光谱遥感数据尤为重要。  
  * *空间注意力*：侧重于定位图像中的高频区域，引导模型关注纹理密集的区域而非平坦背景。

### **2.4 代码库结构与模块定位**

对 GitHub 仓库 Meng-333/FastDiffSR 2 的分析揭示了其模块化的实现逻辑，这为后续的改进提供了明确的切入点：

| 路径/文件 | 功能描述 | 改进潜力 |
| :---- | :---- | :---- |
| sr\_mfe.py | 主训练与验证脚本，负责数据加载和模型迭代。 | 修改训练策略、Loss函数。 |
| config/\*.json | 配置文件，定义模型参数（通道数、层数）、路径和训练超参。 | 调整网络深度、宽度。 |
| FastDiffSR/model/ | 核心模型代码目录。 | **核心修改区域**。 |
| .../fastdiffsr\_modules/ | 包含UNet的具体实现，如 ResBlock、AttentionBlock 等类定义。 | **替换及新增模块的主要位置**。 |
| .../ddpm\_modules/ | 扩散过程的数学实现（加噪、去噪调度）。 | 修改采样策略或扩散公式。 |

在接下来的章节中，我们将基于此架构，引入更先进的模块来替换或增强现有的 UNet 组件（如 ResBlock 和 Attention），以解决 FastDiffSR 可能存在的局限性，如全局感受野不足、细长结构断裂等问题。

## **3\. 架构演进：适配条件扩散UNet的九大改进模块**

基于对 FastDiffSR 局限性的分析（即主要依赖CNN导致的长距离依赖建模能力较弱、对频域信息利用不足、以及处理细长地物时的拓扑断裂问题），本报告筛选了 **12种**（包含3种备选）源自2023-2025年顶级会议（CVPR, ICCV, ECCV, AAAI）及期刊（IEEE TGRS, TMM）的先进模块。这些模块均具备PyTorch实现，且在结构上兼容UNet的 Encoder-Decoder 或 Bottleneck 设计。

### **模块一：MambaIR —— 线性复杂度的全局依赖建模**

* **论文标题**：*MambaIR: A Simple Baseline for Image Restoration with State-Space Model* (ECCV 2024\) 3  
* **代码链接**：([https://github.com/csguoh/MambaIR](https://github.com/csguoh/MambaIR)) 6

1\. 核心机理与遥感适配性：  
传统的Transformer（如SwinIR）虽然能捕捉全局上下文，但在处理高分辨率遥感影像（如 1024x1024 瓦片）时，其 $O(N^2)$ 的计算复杂度会导致显存爆炸。MambaIR 将选择性结构化状态空间模型（Selective Structured State Space Model, Mamba）引入图像恢复领域。其核心组件 残差状态空间块（Residual State Space Block, RSSB） 利用 2D选择性扫描（SS2D） 机制，将图像展平为序列进行扫描，能够在 $O(N)$ 线性复杂度 下实现全局感受野 3。  
在遥感场景中，地物（如河流、公路网、大型农田）往往跨越整个图像块。RSSB 能够有效捕捉这些长距离的空间依赖关系，确保持续性特征不中断，且计算效率远优于 Self-Attention。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Bottleneck（瓶颈层）** 和 **Encoder 深层**。  
* **修改方法**：用 MambaIR 中的 RSSB 类替换原有的 ResBlock。由于 Mamba 对序列长度敏感，建议在特征图分辨率较低（如 $32 \\times 32$ 或 $64 \\times 64$）的层级使用，以平衡性能与显存。  
* **代码实现细节**：需引入 causal\_conv1d 和 mamba\_ssm 库。RSSB 模块通常包含 LayerNorm、线性投影、深度卷积（处理局部特征）和 SSM 核心（处理全局特征）。

### **模块二：HAT —— 混合注意力变换器（Hybrid Attention Transformer）**

* **论文标题**：*HAT: Hybrid Attention Transformer for Image Restoration* (CVPR 2023 / IEEE TPAMI 2025\) 8  
* **代码链接**：([https://github.com/XPixelGroup/HAT](https://github.com/XPixelGroup/HAT)) 10

1\. 核心机理与遥感适配性：  
标准 ViT（如 SwinIR）使用基于窗口的自注意力机制，导致窗口间信息交互受限，易在超分结果中产生块状伪影。HAT 提出了 混合注意力块（Hybrid Attention Block, HAB） 和 重叠交叉注意力块（Overlapping Cross-Attention Block, OCAB）。HAB 同时激活更多的输入像素，融合了通道注意力和窗口自注意力；而 OCAB 通过重叠窗口机制，强制建立窗口间的特征交互 9。  
对于遥感图像，地物排列紧密且纹理复杂，跨窗口的信息聚合对于消除拼接痕迹、保持纹理一致性至关重要。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Decoder（解码器）** 部分。  
* **修改方法**：将 Decoder 中的卷积块替换为 HAB 模块。扩散模型的生成过程主要是从低频到高频的恢复，Decoder 阶段引入强力的纹理恢复模块（如 HAT）能显著提升最终成像的锐度。  
* **代码实现细节**：直接复用 hat\_arch.py 中的 HAB 类。注意调整 window\_size 参数以适应 FastDiffSR 的中间特征图尺寸。

### **模块三：Dynamic Snake Convolution —— 拓扑结构自适应卷积**

* **论文标题**：*Dynamic Snake Convolution based on Topological Geometric Constraints for Tubular Structure Segmentation* (ICCV 2023\) 12  
* **代码链接**：([https://github.com/YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet)) 13

1\. 核心机理与遥感适配性：  
遥感图像中包含大量细长、弯曲的管状结构（如道路、河流、管道）。标准 CNN 的方形卷积核（如 $3 \\times 3$）难以匹配这些不规则的几何形状，常导致超分后的道路断裂或边缘模糊。动态蛇形卷积（Dynamic Snake Convolution, DSConv） 模仿蛇的运动形态，通过学习卷积核的坐标偏移量（Offsets），使其能够动态地沿目标的弯曲结构进行特征提取 13。  
这是一种关注拓扑连续性的改进。在 FastDiffSR 中引入 DSConv，可以显著改善线性地物的连通性，这是传统 PSNR 导向模型常忽略的。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Encoder 第一层** 和 **Decoder 最后一层**（特征提取与重建层）。  
* **修改方法**：用 DSConv 替换标准的 nn.Conv2d。由于 DSConv 包含偏移量预测分支，虽然计算量略有增加，但能极大增强对几何形态的敏感度。  
* **代码实现细节**：该模块基于 Deformable Convolution 的思想，但增加了拓扑约束。需确保 CUDA 环境支持偏移量的反向传播。

### **模块四：SAFMN —— 空间自适应特征调制（轻量化首选）**

* **论文标题**：*Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution* (ICCV 2023\) 15  
* **代码链接**：([https://github.com/sunny2109/SAFMN](https://github.com/sunny2109/SAFMN)) 15

1\. 核心机理与遥感适配性：  
扩散模型的推理速度和显存占用是其应用的瓶颈。SAFMN 提出了一种不依赖 Self-Attention 的长距离依赖建模方法。它通过 空间自适应特征调制（Spatially-Adaptive Feature Modulation, SAFM） 层，利用多尺度特征表示来动态选择特征，结合 卷积通道混合器（CCM），在保持高性能的同时，参数量和计算量远低于 Transformer 16。  
对于需要部署在星上或无人机边缘设备上的 FastDiffSR 变体，SAFMN 是替换笨重 ResBlock 的最佳选择。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的所有 **Feature Extraction Blocks**。  
* **修改方法**：构建轻量级版本的 FastDiffSR，将其 UNet 主干完全替换为基于 SAFMN 的层级结构。  
* **代码实现细节**：SAFM 模块利用特征的方差作为调制权重，实现简单高效，无特殊 CUDA 算子需求，极易集成。

### **模块五：ODConv —— 全维动态卷积**

* **论文标题**：*Omni-Dimensional Dynamic Convolution* (ICLR 2022\) 18  
* **代码链接**：([https://github.com/OSVAI/ODConv](https://github.com/OSVAI/ODConv)) 19

1\. 核心机理与遥感适配性：  
传统动态卷积仅在输出通道维度上加权。ODConv 引入了一种多维注意力机制，能够沿 核空间（Kernel Space）的四个维度（空间尺寸、输入通道、输出通道、卷积核数量）并行学习互补的注意力权重 19。  
这使得卷积核能够根据输入图像的不同区域（如平滑的海洋 vs. 复杂的城市纹理）动态调整其参数。在 FastDiffSR 中，使用 ODConv 替换静态卷积，可以大幅提升模型对遥感影像空间异质性的适应能力，即“一图一核，随物而变”。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 中的 **Upsampling/Downsampling** 卷积层或关键特征提取层。  
* **修改方法**：即插即用（Drop-in replacement），直接用 ODConv2d 替换 nn.Conv2d。  
* **代码实现细节**：ODConv 虽然增加了训练时的计算量，但在推理时可以重参数化（Reparameterization）为静态卷积（如果仅使用静态注意力）或保持动态以获得最高性能。建议在扩散模型的每一步去噪中保持动态特性。

### **模块六：WaveMix —— 小波变换与令牌混合**

* **论文标题**：*WaveMixSR: Resource-efficient Neural Network for Image Super-resolution* (WACV 2024\) 20  
* **代码链接**：([https://github.com/pranavphoenix/WaveMixSR](https://github.com/pranavphoenix/WaveMixSR)) 21

1\. 核心机理与遥感适配性：  
池化（Pooling）操作会导致空间信息的丢失，这对超分任务是致命的。WaveMix 利用 2D 离散小波变换（2D-DWT） 进行空间令牌混合（Token Mixing）。小波变换具有无损可逆性，且能将图像分解为低频（近似）和高频（细节）子带 20。  
遥感图像的超分本质上是高频信息的恢复。在 FastDiffSR 中引入小波变换，可以强制模型在频域上显式地处理边缘和纹理信息，而非仅在像素域盲目猜测。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **下采样（Downsampling）** 和 **上采样（Upsampling）** 模块。  
* **修改方法**：  
  * 下采样：使用 DWTForward 代替 MaxPool 或 Strided Conv，将特征图分解为 LL, LH, HL, HH 四个分量。  
  * 上采样：使用 DWTInverse 代替 PixelShuffle 或 Interpolation。  
* **代码实现细节**：利用 pytorch\_wavelets 库实现可微的小波变换层。

### **模块七：LKA (Visual Attention Network) —— 大核注意力机制**

* **论文标题**：*Visual Attention Network* (CVMJ 2023\) 22  
* **代码链接**：[https://github.com/Visual-Attention-Network/VAN-Classification](https://github.com/Visual-Attention-Network/VAN-Classification) 24

1\. 核心机理与遥感适配性：  
CNN 的局限在于感受野小，Transformer 的局限在于计算重。LKA (Large Kernel Attention) 通过分解大核卷积（如 $21 \\times 21$）为 深度卷积（Depth-wise Conv）、深度空洞卷积（Depth-wise Dilation Conv） 和 点卷积（Point-wise Conv），以极低的计算代价模拟了自注意力的全局感受野效果 22。  
在遥感影像中，环境上下文（Context）至关重要（例如，识别一片水域需要参考周围的堤岸）。LKA 能够让 FastDiffSR 的编码器在浅层就具备极大的感受野，从而更好地理解宏观语义。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Encoder** 浅层部分。  
* **修改方法**：用 VANBlock（包含 LKA 模块）替换 ResBlock。  
* **代码实现细节**：LKA 的实现本质上是卷积的组合，计算效率极高，非常适合处理大幅宽遥感影像。

### **模块八：CFFormer (Channel Fourier Block) —— 频域增强Transformer**

* **论文标题**：*CFFormer: Channel Fourier Transformer for Remote Sensing Super-Resolution* (IEEE JSTARS 2024\) 25  
* **代码链接**：[https://github.com/masurq/CFFormer](https://github.com/masurq/CFFormer) 26

1\. 核心机理与遥感适配性：  
卷积在空间域操作，而 CFFormer 提出的 通道傅里叶块（Channel Fourier Block, CFB） 将特征变换到频域进行处理。利用快速傅里叶变换（FFT），CFB 能够显式地捕捉图像的全局频率响应，对高频噪声和纹理细节进行精准分离和增强 25。  
由于 FastDiffSR 是基于残差预测的，残差图本质上就是高频信号。在频域处理这些信号通常比在空间域更高效、更鲁棒。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Skip Connections（跳跃连接）** 处。  
* **修改方法**：在 Encoder 和 Decoder 的特征进行拼接之前，通过 CFB 模块对 Encoder 的特征进行频域增强。  
* **代码实现细节**：利用 torch.fft.rfft2 和 torch.fft.irfft2 实现频域滤波。

### **模块九：DAT —— 双重聚合Transformer**

* **论文标题**：*Dual Aggregation Transformer for Image Super-Resolution* (ICCV 2023\) 27  
* **代码链接**：([https://github.com/zhengchen1999/DAT](https://github.com/zhengchen1999/DAT)) 28

1\. 核心机理与遥感适配性：  
DAT 引入了 空间窗口自注意力 和 通道自注意力 的交替聚合机制（Inter-block and Intra-block Dual Aggregation）。通过 自适应交互模块（Adaptive Interaction Module, AIM），模型能够同时利用空间维度的局部细节和通道维度的全局上下文 27。  
这对于处理多光谱遥感数据尤为有利，因为不同波段（通道）之间的相关性与空间纹理同样重要。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Bottleneck（中间层）**。  
* **修改方法**：将中间层的 ResBlocks 替换为 DATBlock。  
* **代码实现细节**：DATBlock 结构较为复杂，包含交替的注意力层，适合放在网络最深处以聚合高度抽象的特征。

### **模块十：RFAConv —— 感受野注意力卷积**

* **论文标题**：*RFAConv: Innovating Spatial Attention and Standard Convolutional Operation* (2023) 29  
* **代码链接**：([https://github.com/Liuchen1997/RFAConv](https://github.com/Liuchen1997/RFAConv)) 29

1\. 核心机理与遥感适配性：  
现有的空间注意力机制通常对整个卷积核共享权重。RFAConv (Receptive-Field Attention Convolution) 提出了一种新的视角：注意力权重应该基于感受野内的空间特征来生成，而不是简单的空间位置加权。它解决了标准卷积参数共享导致的对不同位置特征敏感度不足的问题 29。  
这是一种极其轻量且高效的改进，特别适合用于增强 FastDiffSR 对细微地物变化的感知。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 的 **Decoder 上采样后** 的卷积层。  
* **修改方法**：直接替换 Conv2d。

### **模块十一：U-KAN —— 柯尔莫哥洛夫-阿诺德网络**

* **论文标题**：*U-KAN Makes Strong Backbone for Medical Image Segmentation and Generation* (AAAI 2025\) 30  
* **代码链接**：[https://github.com/CUHK-AIM-Group/U-KAN](https://github.com/CUHK-AIM-Group/U-KAN) 30

1\. 核心机理与遥感适配性：  
KAN (Kolmogorov-Arnold Networks) 是 MLP 的革命性替代方案，它将可学习的激活函数置于边（权重）上，而非节点上。U-KAN 将这一理念引入 UNet 架构，证明了在图像分割和生成任务中，KAN 层比传统 MLP/Conv 层具有更高的精度和参数效率 30。  
虽然主要用于医学图像，其处理复杂非线性映射的能力完全适用于遥感反演和超分。  
**2\. 架构集成策略：**

* **替换位置**：FastDiffSR UNet 中的 **MLP 层** 或 **$1 \\times 1$ 卷积层**。  
* **修改方法**：将网络中的线性变换层替换为 KANLayer。

## **4\. 系统集成与性能评估框架**

### **4.1 推荐的集成方案（Ablation Roadmap）**

为了在 FastDiffSR 上取得最佳效果，不建议同时堆叠所有模块，而是采用分阶段集成的策略：

| 方案代号 | 核心改进点 | 模块组合 | 预期优势 |
| :---- | :---- | :---- | :---- |
| **FastDiffSR-Global** | 全局上下文增强 | **MambaIR (Bottleneck)** \+ **LKA (Encoder)** | 解决大尺度地物一致性问题，显存占用低。 |
| **FastDiffSR-Texture** | 纹理与细节恢复 | **HAT (Decoder)** \+ **WaveMix (Upsampling)** | 极致的纹理细节恢复，适合城市/建筑密集区。 |
| **FastDiffSR-Geo** | 拓扑结构保持 | **DSConv (Feature Ext.)** \+ **ODConv (ResBlock)** | 保持道路、河流等线状地物的连通性。 |
| **FastDiffSR-Light** | 边缘端轻量化 | **SAFMN (Backbone)** \+ **RFAConv (Conv)** | 极低参数量，适合无人机机载处理。 |

### **4.2 实验数据与指标**

建议在以下标准遥感数据集上进行验证：

1. **AID / UC Merced**：用于场景级的超分评估。  
2. **Potsdam / Vaihingen (ISPRS)**：高分辨率航空影像，适合测试 DSConv 对车辆、道路的恢复能力。  
3. **OLI2MSI**：多光谱超分任务，测试 DAT 或 CFFormer 的光谱保真度。

**评估指标：**

* **PSNR / SSIM**：像素级保真度（基准指标）。  
* **LPIPS / NIQE**：感知质量（扩散模型的优势指标）。  
* **Inference Time (s)**：验证改进模块是否破坏了 FastDiffSR "快速采样" 的初衷。

## **5\. 结论**

通过将 FastDiffSR 的高效采样策略与上述先进的特征提取模块相结合，我们不仅能保留扩散模型在生成真实纹理方面的优势，还能显著克服传统 CNN 主干在全局建模和几何结构保持上的短板。特别是 **MambaIR** 和 **HAT** 的引入，代表了从纯卷积向状态空间模型和混合注意力机制转型的必然趋势；而 **Dynamic Snake Convolution** 则为遥感特有的线性地物处理提供了精确的几何约束。这些改进方案为构建下一代高性能、高保真的遥感图像超分辨率模型提供了坚实的理论与工程基础。

#### **引用的著作**

1. Meng 等 \- 2024 \- A conditional diffusion model with fast sampling strategy for remote sensing image super-resolution.pdf  
2. Meng-333/FastDiffSR: A Conditional Diffusion Model With Fast Sampling Strategy for Remote Sensing Image Super-Resolution \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/Meng-333/FastDiffSR](https://github.com/Meng-333/FastDiffSR)  
3. MambaIR: A Simple Baseline for Image Restoration with State-Space Model \- arXiv, 访问时间为 一月 8, 2026， [https://arxiv.org/html/2402.15648v3](https://arxiv.org/html/2402.15648v3)  
4. MambaIR: A Simple Baseline for Image Restoration with State-Space Model \- arXiv, 访问时间为 一月 8, 2026， [https://arxiv.org/html/2402.15648v1](https://arxiv.org/html/2402.15648v1)  
5. MambaIR: A Simple Baseline for Image Restoration with State-Space Model \- European Computer Vision Association, 访问时间为 一月 8, 2026， [https://www.ecva.net/papers/eccv\_2024/papers\_ECCV/papers/02740.pdf](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/02740.pdf)  
6. \[ECCV2024, CVPR2025\] MambaIR and MambaIRv2\! \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/csguoh/MambaIR](https://github.com/csguoh/MambaIR)  
7. MambaIR: A Simple Baseline for Image Restoration with State-Space Model \- ResearchGate, 访问时间为 一月 8, 2026， [https://www.researchgate.net/publication/384462530\_MambaIR\_A\_Simple\_Baseline\_for\_Image\_Restoration\_with\_State-Space\_Model](https://www.researchgate.net/publication/384462530_MambaIR_A_Simple_Baseline_for_Image_Restoration_with_State-Space_Model)  
8. HAT: Hybrid Attention Transformer for Image Restoration \- arXiv, 访问时间为 一月 8, 2026， [https://arxiv.org/html/2309.05239v3](https://arxiv.org/html/2309.05239v3)  
9. HAT: Hybrid Attention Transformer for Image Restoration | Request PDF \- ResearchGate, 访问时间为 一月 8, 2026， [https://www.researchgate.net/publication/397227903\_HAT\_Hybrid\_Attention\_Transformer\_for\_Image\_Restoration](https://www.researchgate.net/publication/397227903_HAT_Hybrid_Attention_Transformer_for_Image_Restoration)  
10. HAT/hat/archs/hat\_arch.py at main · XPixelGroup/HAT \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/XPixelGroup/HAT/blob/main/hat/archs/hat\_arch.py](https://github.com/XPixelGroup/HAT/blob/main/hat/archs/hat_arch.py)  
11. HAT: Hybrid Attention Transformer for Image Restoration \- alphaXiv, 访问时间为 一月 8, 2026， [https://www.alphaxiv.org/overview/2309.05239v2](https://www.alphaxiv.org/overview/2309.05239v2)  
12. Dynamic Snake Convolution · Issue \#3550 · open-mmlab/mmsegmentation \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/open-mmlab/mmsegmentation/issues/3550](https://github.com/open-mmlab/mmsegmentation/issues/3550)  
13. YaoleiQi/DSCNet: Pytorch Implement of Dynamic Snake Convolution (ICCV2023) \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/YaoleiQi/DSCNet](https://github.com/YaoleiQi/DSCNet)  
14. v0lta/PyTorch-Wavelet-Toolbox \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/v0lta/PyTorch-Wavelet-Toolbox](https://github.com/v0lta/PyTorch-Wavelet-Toolbox)  
15. Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution \- CVF Open Access, 访问时间为 一月 8, 2026， [https://openaccess.thecvf.com/content/ICCV2023/papers/Sun\_Spatially-Adaptive\_Feature\_Modulation\_for\_Efficient\_Image\_Super-Resolution\_ICCV\_2023\_paper.pdf](https://openaccess.thecvf.com/content/ICCV2023/papers/Sun_Spatially-Adaptive_Feature_Modulation_for_Efficient_Image_Super-Resolution_ICCV_2023_paper.pdf)  
16. Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution \- SciSpace, 访问时间为 一月 8, 2026， [https://scispace.com/pdf/spatially-adaptive-feature-modulation-for-efficient-image-1sgwnfus.pdf](https://scispace.com/pdf/spatially-adaptive-feature-modulation-for-efficient-image-1sgwnfus.pdf)  
17. Spatially-Adaptive Feature Modulation for Efficient Image Super-Resolution \- Liner, 访问时间为 一月 8, 2026， [https://liner.com/review/spatiallyadaptive-feature-modulation-for-efficient-image-superresolution](https://liner.com/review/spatiallyadaptive-feature-modulation-for-efficient-image-superresolution)  
18. \[2209.07947\] Omni-Dimensional Dynamic Convolution \- arXiv, 访问时间为 一月 8, 2026， [https://arxiv.org/abs/2209.07947](https://arxiv.org/abs/2209.07947)  
19. The official project website of "Omni-Dimensional Dynamic Convolution" (ODConv for short, spotlight in ICLR 2022). \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/OSVAI/ODConv](https://github.com/OSVAI/ODConv)  
20. WaveMixSR: Resource-Efficient Neural Network for Image Super-Resolution \- CVF Open Access, 访问时间为 一月 8, 2026， [https://openaccess.thecvf.com/content/WACV2024/papers/Jeevan\_WaveMixSR\_Resource-Efficient\_Neural\_Network\_for\_Image\_Super-Resolution\_WACV\_2024\_paper.pdf](https://openaccess.thecvf.com/content/WACV2024/papers/Jeevan_WaveMixSR_Resource-Efficient_Neural_Network_for_Image_Super-Resolution_WACV_2024_paper.pdf)  
21. WaveMixSR-V2: Enhancing Super-resolution with Higher Efficiency \- arXiv, 访问时间为 一月 8, 2026， [https://arxiv.org/html/2409.10582v1](https://arxiv.org/html/2409.10582v1)  
22. Visual attention network \- Tsinghua Graphics and Geometric Computing Group, 访问时间为 一月 8, 2026， [https://cg.cs.tsinghua.edu.cn/papers/CVMJ-2023-VAN.pdf](https://cg.cs.tsinghua.edu.cn/papers/CVMJ-2023-VAN.pdf)  
23. Visual attention network \- IEEE Xplore, 访问时间为 一月 8, 2026， [https://ieeexplore.ieee.org/iel8/10750449/10897724/10897730.pdf](https://ieeexplore.ieee.org/iel8/10750449/10897724/10897730.pdf)  
24. Visual-Attention-Network/VAN-Classification \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/Visual-Attention-Network/VAN-Classification](https://github.com/Visual-Attention-Network/VAN-Classification)  
25. CFFormer:Channel Fourier Transformer for Remote Sensing Super-Resolution, 访问时间为 一月 8, 2026， [https://www.researchgate.net/publication/385582529\_CFFormerChannel\_Fourier\_Transformer\_for\_Remote\_Sensing\_Super-Resolution](https://www.researchgate.net/publication/385582529_CFFormerChannel_Fourier_Transformer_for_Remote_Sensing_Super-Resolution)  
26. masurq/CFFormer \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/masurq/CFFormer](https://github.com/masurq/CFFormer)  
27. Dual Aggregation Transformer for Image Super-Resolution \- CVF Open Access \- The Computer Vision Foundation, 访问时间为 一月 8, 2026， [https://openaccess.thecvf.com/content/ICCV2023/papers/Chen\_Dual\_Aggregation\_Transformer\_for\_Image\_Super-Resolution\_ICCV\_2023\_paper.pdf](https://openaccess.thecvf.com/content/ICCV2023/papers/Chen_Dual_Aggregation_Transformer_for_Image_Super-Resolution_ICCV_2023_paper.pdf)  
28. zhengchen1999/DAT: \[ICCV'23\] Dual Aggregation Transformer for Image Super-Resolution \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/zhengchen1999/DAT](https://github.com/zhengchen1999/DAT)  
29. RFAConv: Innovating Spatial Attention and Standard Convolutional Operation \- ISLab, 访问时间为 一月 8, 2026， [https://www.islab.ulsan.ac.kr/files/announcement/843/RFAConv.pdf](https://www.islab.ulsan.ac.kr/files/announcement/843/RFAConv.pdf)  
30. U-KAN Makes Strong Backbone for Medical Image Segmentation and Generation \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/CUHK-AIM-Group/U-KAN](https://github.com/CUHK-AIM-Group/U-KAN)  
31. U-KAN: U-Shape Kolmogorov-Arnold Network for Image Registration \- GitHub, 访问时间为 一月 8, 2026， [https://github.com/xi-jia/U-KAN](https://github.com/xi-jia/U-KAN)