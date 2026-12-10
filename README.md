# MGK
该代码是MGK的源代码
# MAK-Attention
MLLA-based Attention with Grouped Normalization and KAN Q/K Projection

## Introduction
MAK-Attention is an improved linear attention module built upon the MLLA (Mamba-Like Linear Attention) architecture. It introduces two targeted optimizations to address numerical instability under high-resolution inputs and weak discriminability of low-contrast features, while retaining the core linear attention complexity and local enhancement capabilities of the original MLLA.

This module is a standalone attention component and can be flexibly embedded into vision backbones such as SwinV2. It is especially suitable for fine-grained recognition, degraded image understanding and other scenarios requiring robust feature modeling.

## Core Improvements
### 1. Grouped Attention Normalization
The original MLLA applies global hard normalization, which easily causes numerical instability and skewed attention distribution on high-resolution feature maps.
- The channel dimension is divided into `num_groups` independent groups.
- Mean and standard deviation are calculated within each group separately for normalization.
- Balances attention values spatially, improves training stability, and suppresses extreme activation in high-brightness foggy regions.
- **No learnable parameters**, with negligible computational overhead.

### 2. KAN-based Q/K Projection
Replaces the original linear projection layer for Q/K generation with a two-layer Kolmogorov-Arnold Network (KAN).
- Introduces piecewise nonlinear modeling capability through B-spline basis functions + SiLU base activation.
- Enhances the network's ability to mine discriminative information from low-contrast, degraded features.
- V directly reuses the normalized input features to avoid introducing additional nonlinear distortion.

## Module Architecture
```
Input Feature (B, C, H, W)
        │
        ▼
Grouped Attention Normalization
        │
        ▼
Flatten to sequence (B, N, C)
        │
        ├─────────────────────┐
        │                     │
        ▼                     ▼
KAN Projection          V = normalized input
(Q & K generation)
        │
        ▼
ELU + 1  Kernelization
        │
        ▼
RoPE Rotary Position Embedding
        │
        ▼
Linear Attention Computation
        │
        ▼
LePE Local Enhancement (3×3 depthwise conv)
        │
        ▼
Output Feature (B, C, H, W)
```

The ELU+1 attention kernel, RoPE position encoding, linear attention formula and LePE local enhancement are fully consistent with the original MLLA design.

## Requirements
- Python >= 3.8
- PyTorch >= 1.10
- No third-party dependencies other than PyTorch

## Usage
### Basic Example
```python
import torch
from mak_attention import MAKAttention

# Initialize module
module = MAKAttention(
    dim=64,         # input channel dimension
    num_heads=4,    # number of attention heads
    num_groups=8    # number of groups for grouped normalization
)

# Forward pass
x = torch.randn(2, 64, 14, 14)  # input: (B, C, H, W)
out = module(x)
print(out.shape)  # output: (2, 64, 14, 14)
```

### Run Self-check
Execute the script directly to verify shape consistency and count parameters:
```bash
python mak_attention.py
```

Typical output:
```
输入: torch.Size([2, 64, 14, 14])  →  输出: torch.Size([2, 64, 14, 14])
总参数: 0.XXX M
  KAN 投影层:    0.XXX M  (改进二)
  分组归一化:    0  (改进一，无可学习参数)
```

## Parameters
| Parameter | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `dim` | int | 64 | Input/output channel dimension |
| `input_resolution` | tuple | None | Optional input resolution preset |
| `num_heads` | int | 4 | Number of attention heads |
| `qkv_bias` | bool | True | Whether to use bias in projection |
| `num_groups` | int | 8 | Number of groups for grouped normalization |

## Notes
1. **Input shape**: The module expects input in `(B, C, H, W)` channel-first format.
2. **Computational overhead**: KAN projection introduces more parameters and FLOPs compared to linear layers; it is recommended to deploy it only in the later stages of the backbone (e.g. Stage 3 / Stage 4 of SwinV2) to balance performance and efficiency.
3. **Standalone module**: This repository provides only the MAK-Attention unit. To use it in SwinV2, replace the original window attention or add it as a parallel compensation branch.
4. **Grid range**: The default KAN grid range is `(-1, 1)`. Normalize input features accordingly before feeding into the KAN layer.

## Reference
- MLLA: Mamba-Like Linear Attention
- KAN: Kolmogorov-Arnold Networks
- RoPE: Rotary Position Embedding
