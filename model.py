import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy import ndimage

# -------------------------- 原模型保留模块 --------------------------
def init_weight(m):
    """保留原权重初始化逻辑"""
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_normal_(m.weight)
    if isinstance(m, torch.nn.BatchNorm2d):
        m.weight.data.normal_(1.0, 0.02)
        m.bias.data.fill_(0)
    elif isinstance(m, torch.nn.Conv2d):
        m.weight.data.normal_(0.0, 0.02)

class Projection(torch.nn.Module):
    """保留原投影模块"""
    def __init__(self, in_planes, out_planes=None, n_layers=1, layer_type=0):
        super(Projection, self).__init__()
        if out_planes is None:
            out_planes = in_planes
        self.layers = torch.nn.Sequential()
        _in = None
        _out = None
        for i in range(n_layers):
            _in = in_planes if i == 0 else _out
            _out = out_planes
            self.layers.add_module(f"{i}fc", torch.nn.Linear(_in, _out))
            if i < n_layers - 1:
                if layer_type > 1:
                    self.layers.add_module(f"{i}relu", torch.nn.LeakyReLU(.2))
        self.apply(init_weight)

    def forward(self, x):
        x = self.layers(x)
        return x

class PatchMaker:
    """保留原 Patch 生成模块"""
    def __init__(self, patchsize, top_k=0, stride=None):
        self.patchsize = patchsize
        self.stride = stride
        self.top_k = top_k

    def patchify(self, features, return_spatial_info=False):
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1)
        unfolded_features = unfolder(features)
        number_of_total_patches = []
        for s in features.shape[-2:]:
            n_patches = (s + 2 * padding - 1 * (self.patchsize - 1) - 1) / self.stride + 1
            number_of_total_patches.append(int(n_patches))
        unfolded_features = unfolded_features.reshape(
            *features.shape[:2], self.patchsize, self.patchsize, -1
        )
        unfolded_features = unfolded_features.permute(0, 4, 1, 2, 3)
        if return_spatial_info:
            return unfolded_features, number_of_total_patches
        return unfolded_features

    def unpatch_scores(self, x, batchsize):
        return x.reshape(batchsize, -1, *x.shape[1:])

    def score(self, x):
        x = x[:, :, 0]
        x = torch.max(x, dim=1).values
        return x

# -------------------------- 注意力模块 (前移至特征提取阶段) --------------------------
class CASAttention(nn.Module):
    """通道-空间注意力融合模块（Channel-Aware Spatial Attention）"""
    def __init__(self, dim, num_heads=8, bias=False):
        super().__init__()
        self.num_heads = num_heads
        self.scale = dim ** -0.5
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)
        self.layer_norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, C, H, W = x.shape
        x_reshape = x.permute(0, 2, 3, 1).reshape(B, H*W, C)
        x_norm = self.layer_norm(x_reshape)
        x_norm = x_norm.permute(0, 2, 1).reshape(B, C, H, W)

        qkv = self.qkv(x_norm).chunk(3, dim=1)
        q, k, v = [
            split.reshape(B * self.num_heads, -1, H * W)
            for split in qkv
        ]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        x_attn = (attn @ v).reshape(B, C, H, W)

        return self.proj(x_attn) + x

class CBAM(nn.Module):
    """卷积块注意力模块（Convolutional Block Attention Module）"""
    def __init__(self, dim, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # 防止降维通道数变成 0 的保护机制
        mid_dim = max(1, dim // reduction)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, mid_dim, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_dim, dim, 1, bias=False)
        )
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 通道注意力
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        channel_attn = self.sigmoid(avg_out + max_out)
        x = x * channel_attn

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_attn = self.spatial(torch.cat([avg_out, max_out], dim=1))
        x = x * spatial_attn

        return x

# -------------------------- 修复后的判别器 --------------------------
class Discriminator(torch.nn.Module):
    """
    判别器：纯净版 MLP
    不再包含导致空间坍塌的注意力机制，仅用于区分一维特征向量的真伪。
    """
    def __init__(self, in_planes, n_layers=2, hidden=256):
        super(Discriminator, self).__init__()
        # 直接使用全连接层处理 1D 向量
        self.fc_layers = nn.Sequential(
            nn.Linear(in_planes, hidden),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),  # 防过拟合
            nn.Linear(hidden, 1),
            nn.Sigmoid()      # 输出置信度（0-1）
        )
        self.apply(init_weight)

    def forward(self, x):
        # x 已经是 [B, C] 的一维特征，直接分类
        return self.fc_layers(x)