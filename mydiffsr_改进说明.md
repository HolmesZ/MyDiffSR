# mydiffsr 改进说明（面向光学遥感图像超分辨率）

> 基于 FastDiffSR 的改进版本，融合 MambaIR 的 SS2D/RSSB 以增强全局建模能力；用于光学遥感图像 SR（×4/×8 等）。

---

## 1. 改进解决的问题
**FastDiffSR 的瓶颈**：原始 UNet 以 CNN/ResBlock 为主，感受野偏局部，面对遥感图像中的长条结构（道路、河流、农田边界）时，容易出现**结构断裂、纹理不连续**。

**mydiffsr 的目标**：
- 在 **不破坏 FastDiffSR 快速采样机制（T=20）** 的前提下，提升全局依赖建模能力。
- 提高遥感场景的 **结构连续性** 与 **整体一致性**。

---

## 2. 改进原理（SS2D/RSSB 引入）
### 2.1 RSSB（Residual State Space Block）
- 来自 MambaIR 的核心模块。
- 结构：**LN → SS2D → CAB → 残差**。
- 作用：既保持局部纹理细节，又获得全局依赖建模能力。

**结构说明（LN → SS2D → CAB → 残差）**  
- **LN（LayerNorm）**：对每个位置的通道特征做归一化，稳定训练并缓解特征尺度波动；对扩散条件噪声更鲁棒。  
- **SS2D**：二维选择性扫描模块，沿多方向对特征序列化并扫描，实现**线性复杂度的长程依赖建模**，补足 CNN 局部感受野不足。  
- **CAB（Channel Attention Block）**：通道注意力 + 局部卷积增强，强调对纹理/边缘等细节通道的响应，避免全局建模带来的“细节变软”。  
- **残差连接**：保留原始特征并与新特征相加，保证信息不丢失、训练更稳定，同时让全局特征作为“增量”叠加到原特征之上。  

### 2.2 SS2D（2D Selective Scan）
- 通过二维方向扫描实现 **线性复杂度 O(N)** 的长距离建模。
- 相比 Transformer 的 O(N²) 注意力，在高分辨率遥感图像上更省显存与计算。

### 2.3 放置位置（和 FastDiffSR 架构的对应关系）
- **Encoder 深层（低分辨率层级）+ Bottleneck** 替换为 RSSB。
- 原有浅层特征提取仍使用卷积/ResBlock。
- 这样在低分辨率阶段进行全局建模，计算成本可控，同时最大化结构一致性提升。

---

## 3. 改进后的代码结构（关键文件）
```
FastDiffSR/
├── model/
│   ├── mydiffsr_modules/
│   │   ├── diffusion.py          # 扩散流程（沿用 fastdiffsr，残差扩散）
│   │   └── unet.py               # ✅ 改进重点：加入 RSSB/SS2D
│   ├── networks.py               # ✅ 注册 mydiffsr 入口
│   └── model.py                  # 训练/测试逻辑不变
├── config/
│   ├── sr_mydiffsr_train_64_256.json
│   ├── sr_mydiffsr_test_64_256.json
│   └── sr_mydiffsr_infer_x4.json
```

---

## 4. 改进的核心代码（关键片段 + 注释）
> 代码位于 `FastDiffSR/model/mydiffsr_modules/unet.py`，以下为结构化摘录，便于汇报展示。

### 4.1 SS2D（核心全局依赖模块）
```python
class SS2D(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=3, expand=2.0, ...):
        # 选择性状态空间模型（二维扫描）
        # 线性复杂度 O(N)，适合高分辨率遥感图
        self.in_proj = nn.Linear(d_model, self.d_inner * 2)
        self.conv2d = nn.Conv2d(..., groups=self.d_inner)  # 深度卷积增强局部细节
        self.selective_scan = selective_scan_fn            # mamba_ssm 核心算子
        self.out_proj = nn.Linear(self.d_inner, d_model)

    def forward(self, x):
        # x: [B, H, W, C]
        # 2D selective scan → 全局依赖建模
        ...
        return out
```

### 4.2 RSSB（残差状态空间块）
```python
class RSSB(nn.Module):
    def __init__(self, dim, dim_out, d_state=16, d_conv=3, expand=2.0):
        # RSSB = LN + SS2D + CAB + Residual
        self.ln_1 = nn.LayerNorm(dim_out)
        self.self_attention = SS2D(d_model=dim_out, d_state=d_state, d_conv=d_conv, expand=expand)
        self.conv_blk = CAB(dim_out)  # 局部纹理增强（通道注意力）

    def forward(self, x, time_emb):
        # time_emb: 扩散噪声条件（与 FastDiffSR 对齐）
        x = self.in_proj(x)
        if self.noise_func is not None:
            x = self.noise_func(x, time_emb)
        x_in = x.permute(0, 2, 3, 1)
        x_attn = x_in + self.self_attention(self.ln_1(x_in))
        x_attn = x_attn + self.conv_blk(self.ln_2(x_attn).permute(0,3,1,2)).permute(0,2,3,1)
        return x_attn.permute(0, 3, 1, 2)
```

### 4.3 UNet 中 RSSB 的接入（关键逻辑）
```python
# 在低分辨率层 (<= 64×64) 和 Bottleneck 使用 RSSB，其他层保持 ResBlock
use_rssb_stage = use_rssb and rssb_in_down and (now_res <= rssb_res)
block_cls = RSSBBlocWithAttn if use_rssb_stage else ResnetBlocWithAttn
```

---

## 5. 改进后的模型命名
- 模型名称：**mydiffsr**
- 训练/测试/推理均通过 `which_model_G = "mydiffsr"` 调用

---

## 6. 训练 / 测试 / 推理命令（已修改）
> 在 `mambair-sr` 环境下运行（确保 mamba-ssm / causal-conv1d 可用）

### 6.1 训练
```
mamba activate mambair-sr
cd /home/bd/super_resolution/FastDiffSR/FastDiffSR
python sr_mfe.py -p train -c config/sr_mydiffsr_train_64_256.json
```

### 6.2 测试（val）
```
mamba activate mambair-sr
cd /home/bd/super_resolution/FastDiffSR/FastDiffSR
python sr_mfe.py -p val -c config/sr_mydiffsr_test_64_256.json
```

### 6.3 推理（infer）
```
mamba activate mambair-sr
cd /home/bd/super_resolution/FastDiffSR/FastDiffSR
python infer.py -p val -c config/sr_mydiffsr_infer_x4.json
```

---

## 7. 总结
- **问题**：FastDiffSR 主要依赖 CNN，难以建模遥感图像长距离结构。
- **改进**：引入 MambaIR 的 RSSB/SS2D，放置在低分辨率层级与瓶颈。
- **效果**：增强全局一致性、结构连续性，同时保持 FastDiffSR 采样效率。

---

## 8. 参考文献
- Meng et al., 2024. *A conditional diffusion model with fast sampling strategy for remote sensing image super-resolution.*
- Guo et al., 2024. *MambaIR: A Simple Baseline for Image Restoration with State-Space Model.*
