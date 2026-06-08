import os
import time
from io import BytesIO
from typing import Dict, List, Tuple
import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
try:
    import cv2
except Exception:
    cv2 = None
st.set_page_config(
    page_title="Pix2Pix 人脸素描生成系统",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #f8fbff 0%, #eef4fc 100%);
        }
        .main-title {
            font-size: 2.15rem;
            font-weight: 800;
            color: #163b72;
            margin-bottom: 0.4rem;
            letter-spacing: 0.02em;
        }
        .section-title {
            font-size: 1rem;
            font-weight: 700;
            color: #224b85;
            margin-bottom: 0.5rem;
        }
        .metric-label {
            color: #6b7f97;
            font-size: 0.88rem;
            margin-bottom: 0.1rem;
        }
        .metric-value {
            color: #173a70;
            font-size: 1.02rem;
            font-weight: 700;
            word-break: break-word;
        }
        .info-chip {
            display: inline-block;
            padding: 0.28rem 0.7rem;
            background: rgba(237, 244, 252, 0.9);
            border: 1px solid #d7e4f7;
            border-radius: 999px;
            color: #1e4d8f;
            font-size: 0.88rem;
            margin-right: 0.45rem;
            margin-bottom: 0.45rem;
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid #1f5fbf;
            background: linear-gradient(90deg, #245fb8 0%, #4285f4 100%);
            color: white;
            font-weight: 600;
            min-height: 2.55rem;
        }
        .stDownloadButton > button {
            border-radius: 10px;
            border: 1px solid #0f8a62;
            background: linear-gradient(90deg, #10926a 0%, #26b17f 100%);
            color: white;
            font-weight: 600;
            min-height: 2.55rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #f8fbff 0%, #eef4fc 100%);
            border-right: 1px solid #d8e3f5;
        }
        div[data-testid="stImage"] img {
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)
# =========================
# 原始 Pix2Pix 生成器
# =========================
class UNetDown(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, normalize: bool = True, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4, 2, 1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
class UNetUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor, skip_input: torch.Tensor) -> torch.Tensor:
        x = self.model(x)
        return torch.cat((x, skip_input), 1)
class GeneratorUNet(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 3):
        super().__init__()
        self.down1 = UNetDown(in_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5)
        self.down7 = UNetDown(512, 512, dropout=0.5)
        self.down8 = UNetDown(512, 512, normalize=False, dropout=0.5)
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512, dropout=0.5)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, 2, 1),
            nn.Tanh(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)
        return self.final(u7)

# =========================
# 改进模型生成器 (V1/V3 保留用于兼容旧模型)
# =========================
class InceptionResBlock(nn.Module):
    def __init__(self, in_channels: int):
        super().__init__()
        mid_channels = in_channels // 4
        self.branch1 = nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False)
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=False),
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=False),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, bias=False),
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(3, 1, 1),
            nn.Conv2d(in_channels, mid_channels, 1, 1, 0, bias=False),
        )
        self.bn = nn.BatchNorm2d(in_channels)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch1(x)
        b2 = self.branch2(x)
        b3 = self.branch3(x)
        b4 = self.branch4(x)
        out = torch.cat([b1, b2, b3, b4], dim=1)
        return self.relu(self.bn(out) + x)

class ImprovedGeneratorV1(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.inception_block = InceptionResBlock(256)
        self.down4 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),
        )
        self.down5 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),
        )
        self.down6 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(512, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(1024, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(1024, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(512, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.up5 = nn.Sequential(
            nn.ConvTranspose2d(256, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, 2, 1),
            nn.Tanh(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d3_inception = self.inception_block(d3)
        d4 = self.down4(d3_inception)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6)
        u1 = torch.cat([u1, d5], dim=1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d4], dim=1)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d3_inception], dim=1)
        u4 = self.up4(u3)
        u4 = torch.cat([u4, d2], dim=1)
        u5 = self.up5(u4)
        u5 = torch.cat([u5, d1], dim=1)
        return self.final(u5)

class UpConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class ImprovedGeneratorV3(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.inception_block = InceptionResBlock(256)
        self.down4 = nn.Sequential(
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),
        )
        self.down5 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.5),
        )
        self.down6 = nn.Sequential(
            nn.Conv2d(512, 512, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.up1 = UpConvBlock(512, 512, dropout=0.5)
        self.up2 = UpConvBlock(1024, 512, dropout=0.5)
        self.up3 = UpConvBlock(1024, 256)
        self.up4 = UpConvBlock(512, 128)
        self.up5 = UpConvBlock(256, 64)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1),
            nn.Tanh(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d3_inception = self.inception_block(d3)
        d4 = self.down4(d3_inception)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        u1 = self.up1(d6)
        u1 = torch.cat([u1, d5], dim=1)
        u2 = self.up2(u1)
        u2 = torch.cat([u2, d4], dim=1)
        u3 = self.up3(u2)
        u3 = torch.cat([u3, d3_inception], dim=1)
        u4 = self.up4(u3)
        u4 = torch.cat([u4, d2], dim=1)
        u5 = self.up5(u4)
        u5 = torch.cat([u5, d1], dim=1)
        return self.final(u5)

class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.pool(x))
        return x * w

class DownBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, norm: bool = True, dropout: float = 0.0):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=False)]
        if norm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

class UpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        layers = [
            nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        self.block = nn.Sequential(*layers)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

# =========================
# Scribble 结构兼容层
# =========================

class ScribbleSketchGeneratorV1(nn.Module):
    """
    兼容 v1.2 / v1.3 这一类较早的 scribble_aux 结构：
    scribble 分支存在，但 sketch 分支只与 d 特征拼接，不与 s 特征多层融合。
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.down1 = DownBlock(in_channels, 64, norm=False)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.inception = InceptionResBlock(256)
        self.se = SEBlock(256)

        self.down4 = DownBlock(256, 512, dropout=0.25)
        self.down5 = DownBlock(512, 512, dropout=0.25)
        self.down6 = DownBlock(512, 512, norm=False)

        # scribble decoder
        self.s_up1 = UpBlock(512, 512, dropout=0.25)
        self.s_up2 = UpBlock(1024, 512, dropout=0.25)
        self.s_up3 = UpBlock(1024, 256)
        self.s_up4 = UpBlock(512, 128)
        self.s_up5 = UpBlock(256, 64)
        self.scribble_out = nn.ConvTranspose2d(128, 1, 4, 2, 1)

        # sketch decoder (old scribble_aux)
        self.k_up1 = UpBlock(512, 512, dropout=0.25)
        self.k_up2 = UpBlock(1024, 512, dropout=0.25)
        self.k_up3 = UpBlock(1024, 256)
        self.k_up4 = UpBlock(512, 128)
        self.k_up5 = UpBlock(256, 64)
        self.final_up = nn.ConvTranspose2d(128, 64, 4, 2, 1)
        self.final_refine = nn.Sequential(
            nn.Conv2d(65, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d3b = self.se(self.inception(d3))
        d4 = self.down4(d3b)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        # scribble branch
        s1 = self.s_up1(d6)
        s1 = torch.cat([s1, d5], dim=1)
        s2 = self.s_up2(s1)
        s2 = torch.cat([s2, d4], dim=1)
        s3 = self.s_up3(s2)
        s3 = torch.cat([s3, d3b], dim=1)
        s4 = self.s_up4(s3)
        s4 = torch.cat([s4, d2], dim=1)
        s5 = self.s_up5(s4)
        s5 = torch.cat([s5, d1], dim=1)
        scribble_logits = self.scribble_out(s5)
        scribble_prob = torch.sigmoid(scribble_logits)

        # sketch branch (only uses encoder skips)
        k1 = self.k_up1(d6)
        k1 = torch.cat([k1, d5], dim=1)
        k2 = self.k_up2(k1)
        k2 = torch.cat([k2, d4], dim=1)
        k3 = self.k_up3(k2)
        k3 = torch.cat([k3, d3b], dim=1)
        k4 = self.k_up4(k3)
        k4 = torch.cat([k4, d2], dim=1)
        k5 = self.k_up5(k4)
        k5 = torch.cat([k5, d1], dim=1)
        kf = self.final_up(k5)
        scribble_resized = torch.nn.functional.interpolate(scribble_prob, size=kf.shape[-2:], mode="bilinear", align_corners=False)
        sketch = self.final_refine(torch.cat([kf, scribble_resized], dim=1))
        return sketch, scribble_logits

# =========================
# 最新的 ScribbleSketchGenerator (匹配你训练代码的版本)
# =========================
class ScribbleSketchGeneratorV2(nn.Module):
    """
    兼容你最新训练代码的版本：
    k_up 系列在拼接时同时融合了 d 特征和 s 特征
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 1):
        super().__init__()
        self.down1 = DownBlock(in_channels, 64, norm=False)
        self.down2 = DownBlock(64, 128)
        self.down3 = DownBlock(128, 256)
        self.inception = InceptionResBlock(256)
        self.se = SEBlock(256)
        self.down4 = DownBlock(256, 512, dropout=0.25)
        self.down5 = DownBlock(512, 512, dropout=0.25)
        self.down6 = DownBlock(512, 512, norm=False)

        # scribble decoder
        self.s_up1 = UpBlock(512, 512, dropout=0.25)
        self.s_up2 = UpBlock(1024, 512, dropout=0.25)
        self.s_up3 = UpBlock(1024, 256)
        self.s_up4 = UpBlock(512, 128)
        self.s_up5 = UpBlock(256, 64)
        self.scribble_out = nn.ConvTranspose2d(128, 1, 4, 2, 1)

        # sketch decoder (更新通道数以匹配融合后的特征)
        # k_up1: 只接 d6 -> 512
        # k_up2: 接 k1(512) + d5(512) + s1(512) -> 1536
        # k_up3: 接 k2(512) + d4(512) + s2(512) -> 1536
        # k_up4: 接 k3(256) + d3b(256) + s3(256) -> 768
        # k_up5: 接 k4(128) + d2(128) + s4(128) -> 384
        self.k_up1 = UpBlock(512, 512, dropout=0.25)
        self.k_up2 = UpBlock(1536, 512, dropout=0.25)
        self.k_up3 = UpBlock(1536, 256)
        self.k_up4 = UpBlock(768, 128)
        self.k_up5 = UpBlock(384, 64)
        
        # final_up: 接 k5(64) + d1(64) + s5(64) -> 192
        self.final_up = nn.ConvTranspose2d(192, 64, 4, 2, 1)
        self.final_refine = nn.Sequential(
            nn.Conv2d(65, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, 3, 1, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d3b = self.se(self.inception(d3))
        d4 = self.down4(d3b)
        d5 = self.down5(d4)
        d6 = self.down6(d5)

        # scribble branch
        s1 = self.s_up1(d6)
        s1_cat = torch.cat([s1, d5], dim=1)
        s2 = self.s_up2(s1_cat)
        s2_cat = torch.cat([s2, d4], dim=1)
        s3 = self.s_up3(s2_cat)
        s3_cat = torch.cat([s3, d3b], dim=1)
        s4 = self.s_up4(s3_cat)
        s4_cat = torch.cat([s4, d2], dim=1)
        s5 = self.s_up5(s4_cat)
        s5_cat = torch.cat([s5, d1], dim=1)
        scribble_logits = self.scribble_out(s5_cat)
        scribble_prob = torch.sigmoid(scribble_logits)

        # sketch branch with multi-level fusion (完全匹配训练代码)
        k1 = self.k_up1(d6)
        k1 = torch.cat([k1, d5, s1], dim=1)
        k2 = self.k_up2(k1)
        k2 = torch.cat([k2, d4, s2], dim=1)
        k3 = self.k_up3(k2)
        k3 = torch.cat([k3, d3b, s3], dim=1)
        k4 = self.k_up4(k3)
        k4 = torch.cat([k4, d2, s4], dim=1)
        k5 = self.k_up5(k4)
        k5 = torch.cat([k5, d1, s5], dim=1)

        kf = self.final_up(k5)
        scribble_resized = torch.nn.functional.interpolate(scribble_prob, size=kf.shape[-2:], mode="bilinear", align_corners=False)
        sketch = self.final_refine(torch.cat([kf, scribble_resized], dim=1))
        return sketch, scribble_logits

# =========================
# 工具函数
# =========================
def scan_models(model_dir: str) -> List[str]:
    if not os.path.isdir(model_dir):
        return []
    files = [f for f in os.listdir(model_dir) if f.lower().endswith((".pth", ".pt"))]
    def priority(name: str) -> Tuple[int, str]:
        lower = name.lower()
        if lower == "best_finetune_generator.pth":
            return (0, lower)
        if lower == "improved.pth":
            return (1, lower)
        if lower == "pix2pix.pth":
            return (2, lower)
        if lower == "best_pretrain_generator.pth":
            return (3, lower)
        return (4, lower)
    files.sort(key=priority)
    return files

def strip_module_prefix(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if state_dict and all(key.startswith("module.") for key in state_dict.keys()):
        return {key[7:]: value for key, value in state_dict.items()}
    return state_dict

def extract_state_dict(obj) -> Tuple[Dict[str, torch.Tensor], str]:
    if isinstance(obj, dict):
        if obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
            return strip_module_prefix(obj), "state_dict"
        for key in [
            "state_dict",
            "model_state_dict",
            "generator_state_dict",
            "netG",
            "generator",
            "G",
        ]:
            value = obj.get(key)
            if isinstance(value, dict) and value and all(isinstance(v, torch.Tensor) for v in value.values()):
                return strip_module_prefix(value), key
    raise RuntimeError("无法识别当前模型文件格式。")

def infer_io_channels(state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int]:
    in_channels = 3
    out_channels = 3
    for key in [
        "down1.model.0.weight",
        "down1.0.weight",
        "down1.block.0.weight",
    ]:
        weight = state_dict.get(key)
        if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
            in_channels = int(weight.shape[1])
            break
    for key in [
        "final_refine.2.bias",
        "final.0.bias",
        "final.1.bias",
        "final_refine.0.bias",
        "scribble_out.bias",
    ]:
        bias = state_dict.get(key)
        if isinstance(bias, torch.Tensor):
            if key == "final_refine.0.bias":
                continue
            out_channels = int(bias.shape[0])
            return in_channels, out_channels
    for key in [
        "final_refine.2.weight",
        "final.0.weight",
        "final.1.weight",
        "scribble_out.weight",
    ]:
        weight = state_dict.get(key)
        if isinstance(weight, torch.Tensor) and weight.ndim >= 2:
            out_channels = int(weight.shape[0])
            return in_channels, out_channels
    return in_channels, out_channels

def detect_architecture(model_name: str, state_dict: Dict[str, torch.Tensor]) -> str:
    lower_name = os.path.basename(model_name).lower()
    keys = set(state_dict.keys())
    
    # 优先检测最新的 Scribble 模型 (通过 k_up2 的权重形状判断)
    if (
        any(key.startswith("s_up") for key in keys)
        or any(key.startswith("k_up") for key in keys)
        or "scribble_out.weight" in keys
        or any(key.startswith("final_refine.") for key in keys)
        or any(key.startswith("se.fc.") for key in keys)
        or any(key.startswith("inception.") for key in keys)
    ):
        # 额外检查：如果 k_up2.block.0.weight 的输入通道是 1536，则是最新版本
        # 但为了兼容，统一返回 "scribble_aux"，由类定义处理
        return "scribble_aux"
        
    if any(key.startswith("up1.block.") for key in keys) or "final.1.weight" in keys:
        return "improved_v3"
    if "pix2pix" in lower_name:
        return "pix2pix"
    if "scribble" in lower_name:
        return "scribble_aux"
    if "improved" in lower_name or "best_finetune" in lower_name or "best_pretrain" in lower_name:
        return "improved_v1"
    if any(key.startswith("inception_block.") for key in keys):
        return "improved_v1"
    if any(key.startswith("down8.") or key.startswith("up7.") for key in keys):
        return "pix2pix"
    if any(key.startswith("down6.0.weight") and not any(k.startswith("down7.") for k in keys) for key in keys):
        return "improved_v1"
    return "pix2pix"

def detect_scribble_variant(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    通过关键权重形状判断 scribble_aux 是旧版还是最新版。
    旧版：k_up2 / k_up3 / k_up4 / k_up5 / final_up 只接 encoder skip
    新版：这些层额外接入 scribble branch 的多层融合特征
    """
    w = state_dict.get("k_up2.block.0.weight")
    if isinstance(w, torch.Tensor) and w.ndim >= 2:
        in_ch = int(w.shape[0])
        if in_ch >= 1536:
            return "scribble_aux_v2"
        return "scribble_aux_v1"
    w = state_dict.get("final_up.weight")
    if isinstance(w, torch.Tensor) and w.ndim >= 2:
        in_ch = int(w.shape[0])
        if in_ch >= 192:
            return "scribble_aux_v2"
        return "scribble_aux_v1"
    return "scribble_aux_v1"

@st.cache_resource(show_spinner="正在加载模型...")
def load_model(model_path: str, device_name: str, file_mtime: float, file_size: int):
    del file_mtime, file_size
    device = torch.device(device_name)
    try:
        obj = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        obj = torch.load(model_path, map_location=device)
    if isinstance(obj, nn.Module):
        model = obj.to(device)
        model.eval()
        return model, obj.__class__.__name__
    state_dict, _ = extract_state_dict(obj)
    in_channels, out_channels = infer_io_channels(state_dict)
    architecture = detect_architecture(model_path, state_dict)
    
    if architecture == "scribble_aux":
        scribble_variant = detect_scribble_variant(state_dict)
        if scribble_variant == "scribble_aux_v2":
            model = ScribbleSketchGeneratorV2(in_channels=in_channels, out_channels=out_channels).to(device)
        else:
            model = ScribbleSketchGeneratorV1(in_channels=in_channels, out_channels=out_channels).to(device)
        architecture = scribble_variant
    elif architecture == "improved_v3":
        model = ImprovedGeneratorV3(in_channels=in_channels, out_channels=out_channels).to(device)
    elif architecture == "improved_v1":
        model = ImprovedGeneratorV1(in_channels=in_channels, out_channels=out_channels).to(device)
    else:
        model = GeneratorUNet(in_channels=in_channels, out_channels=out_channels).to(device)
        
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            f"当前模型无法按 {architecture} 架构加载。\n"
            f"推断输入通道={in_channels}，输出通道={out_channels}。\n"
            f"原始报错：{exc}"
        ) from exc
    model.eval()
    return model, architecture

@st.cache_resource(show_spinner=False)
def get_alignment_backend(device_name: str):
    if cv2 is None:
        return {"name": "none", "detector": None}
    # 优先尝试 InsightFace；失败则回退到 facenet-pytorch MTCNN
    try:
        from insightface.app import FaceAnalysis
        providers = ["CPUExecutionProvider"]
        if str(device_name).startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        app = FaceAnalysis(name="buffalo_l", providers=providers)
        ctx_id = 0 if str(device_name).startswith("cuda") else -1
        app.prepare(ctx_id=ctx_id, det_size=(640, 640))
        return {"name": "InsightFace", "detector": app}
    except Exception:
        pass
    try:
        from facenet_pytorch import MTCNN
        mtcnn = MTCNN(keep_all=True, device=(device_name if str(device_name).startswith("cuda") else "cpu"))
        return {"name": "MTCNN", "detector": mtcnn}
    except Exception:
        return {"name": "none", "detector": None}

def detect_five_points(image: Image.Image, device_name: str):
    backend = get_alignment_backend(device_name)
    arr_rgb = np.array(image.convert("RGB"))
    if backend["name"] == "InsightFace":
        try:
            arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
            faces = backend["detector"].get(arr_bgr)
            if not faces:
                return None, backend["name"]
            face = max(faces, key=lambda f: float((f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1])))
            pts = np.asarray(face.kps, dtype=np.float32)
            return pts, backend["name"]
        except Exception:
            return None, backend["name"]
    if backend["name"] == "MTCNN":
        try:
            boxes, probs, landmarks = backend["detector"].detect(arr_rgb, landmarks=True)
            if boxes is None or landmarks is None or len(boxes) == 0:
                return None, backend["name"]
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            idx = int(np.argmax(areas))
            pts = np.asarray(landmarks[idx], dtype=np.float32)
            return pts, backend["name"]
        except Exception:
            return None, backend["name"]
    return None, "none"

def get_template_5pts(target_size: int) -> np.ndarray:
    # ArcFace 112 模板，按当前输入尺寸缩放
    template = np.array([
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ], dtype=np.float32)
    return template * (float(target_size) / 112.0)

def try_align_face(image: Image.Image, target_size: int, device_name: str):
    if cv2 is None:
        return None
    pts, backend_name = detect_five_points(image, device_name)
    if pts is None or pts.shape != (5, 2):
        return None
    dst = get_template_5pts(target_size)
    M, _ = cv2.estimateAffinePartial2D(pts.astype(np.float32), dst.astype(np.float32), method=cv2.LMEDS)
    if M is None:
        return None
    arr_rgb = np.array(image.convert("RGB"))
    aligned = cv2.warpAffine(
        arr_rgb, M, (target_size, target_size),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )
    aligned_img = Image.fromarray(aligned.astype("uint8"), mode="RGB")
    meta = {
        "mode": "affine_align",
        "backend": backend_name,
        "affine": M.tolist(),
        "original_w": image.size[0],
        "original_h": image.size[1],
        "target_size": target_size,
    }
    return aligned_img, meta

def reflect_pad_image(image: Image.Image, target_size: int = 256) -> Tuple[Image.Image, Dict[str, int]]:
    image = image.convert("RGB")
    original_w, original_h = image.size
    scale = min(target_size / original_w, target_size / original_h)
    new_w = max(1, int(round(original_w * scale)))
    new_h = max(1, int(round(original_h * scale)))
    resized = image.resize((new_w, new_h), Image.BICUBIC)
    arr = np.array(resized)
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_mode = "reflect" if new_w > 1 and new_h > 1 else "edge"
    arr = np.pad(
        arr,
        ((pad_top, pad_bottom), (pad_left, pad_right), (0, 0)),
        mode=pad_mode,
    )
    padded = Image.fromarray(arr.astype("uint8"), mode="RGB")
    meta = {
        "original_w": original_w,
        "original_h": original_h,
        "resized_w": new_w,
        "resized_h": new_h,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "target_size": target_size,
    }
    return padded, meta

def preprocess_image_keep_ratio(image: Image.Image, image_size: int = 256, use_alignment: bool = False, device_name: str = "cpu") -> Tuple[torch.Tensor, Dict[str, int]]:
    meta = None
    prepared = None
    if use_alignment:
        aligned = try_align_face(image, image_size, device_name)
        if aligned is not None:
            prepared, meta = aligned
    if prepared is None or meta is None:
        prepared, meta = reflect_pad_image(image, target_size=image_size)
        meta["mode"] = "reflect_pad"
        meta["backend"] = "none"
    tensor = transforms.ToTensor()(prepared)
    tensor = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])(tensor)
    return tensor.unsqueeze(0), meta

def tensor_to_pil_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu()
    tensor = (tensor * 0.5 + 0.5).clamp(0, 1)
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        return transforms.ToPILImage()(tensor).convert("L")
    return transforms.ToPILImage()(tensor).convert("RGB")

def postprocess_to_original_size(tensor: torch.Tensor, meta: Dict[str, int]) -> Image.Image:
    tensor = tensor.squeeze(0)
    image = tensor_to_pil_image(tensor)
    if meta.get("mode") == "affine_align" and cv2 is not None:
        M = np.asarray(meta["affine"], dtype=np.float32)
        invM = cv2.invertAffineTransform(M)
        arr = np.array(image)
        border_value = 255 if arr.ndim == 2 else (255, 255, 255)
        restored = cv2.warpAffine(
            arr, invM, (meta["original_w"], meta["original_h"]),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value
        )
        return Image.fromarray(restored.astype("uint8"))
    left = meta["pad_left"]
    top = meta["pad_top"]
    right = left + meta["resized_w"]
    bottom = top + meta["resized_h"]
    image = image.crop((left, top, right, bottom))
    return image.resize((meta["original_w"], meta["original_h"]), Image.BICUBIC)

def pil_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

def save_image_to_dir(image: Image.Image, output_dir: str, filename: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, filename)
    image.save(save_path)
    return save_path

def clear_generation_state():
    for key in [
        "result_image",
        "result_model",
        "result_filename",
        "inference_seconds",
        "result_size",
        "result_mode",
        "preprocess_mode",
        "align_backend",
    ]:
        st.session_state.pop(key, None)

# =========================
# 侧边栏
# =========================
with st.sidebar:
    st.markdown("### ⚙️ 参数面板")
    MODEL_DIR = st.text_input("模型目录", value=r"C:\pythonwork\save_model")
    OUTPUT_DIR = st.text_input("导出目录", value=r"C:\pythonwork\streamlit_outputs")
    IMAGE_SIZE = st.selectbox("模型输入尺寸", [256, 512], index=0)
    DISPLAY_WIDTH = st.slider("页面显示宽度", min_value=260, max_value=760, value=420, step=20)
    USE_FACE_ALIGN = st.checkbox("启用人脸刚性对齐", value=True)
    if st.button("刷新模型列表"):
        st.cache_resource.clear()
        st.rerun()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.info(f"当前推理设备：{device}")
    model_files = scan_models(MODEL_DIR)
    if model_files:
        default_index = 0
        for preferred in ["best_finetune_generator.pth", "improved.pth", "pix2pix.pth"]:
            for i, name in enumerate(model_files):
                if name.lower() == preferred:
                    default_index = i
                    break
            else:
                continue
            break
        selected_model = st.selectbox("切换模型", model_files, index=default_index)
    else:
        selected_model = None
        st.warning("当前目录下未检测到 .pth/.pt 模型文件。")

# =========================
# 主界面
# =========================
st.markdown("<div class='main-title'>基于 Pix2Pix 的人脸素描生成系统</div>", unsafe_allow_html=True)
info_cols = st.columns(4)
with info_cols[0]:
    st.markdown("<div class='metric-label'>模型目录</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-value'>{os.path.basename(MODEL_DIR) or MODEL_DIR}</div>", unsafe_allow_html=True)
with info_cols[1]:
    st.markdown("<div class='metric-label'>当前模型</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-value'>{selected_model if selected_model else '未检测到模型'}</div>", unsafe_allow_html=True)
with info_cols[2]:
    st.markdown("<div class='metric-label'>输入尺寸</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-value'>{IMAGE_SIZE} × {IMAGE_SIZE}</div>", unsafe_allow_html=True)
with info_cols[3]:
    st.markdown("<div class='metric-label'>推理设备</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='metric-value'>{str(device).upper()}</div>", unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "上传 JPG / JPEG / PNG 格式的人脸图片",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    current_file_token = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("last_file_token") != current_file_token:
        clear_generation_state()
        st.session_state["last_file_token"] = current_file_token
    input_image = Image.open(uploaded_file).convert("RGB")
    toolbar_cols = st.columns([1.1, 1, 2.2])
    with toolbar_cols[0]:
        run_clicked = st.button("开始生成素描", type="primary", use_container_width=True, disabled=not bool(selected_model))
    with toolbar_cols[1]:
        clear_clicked = st.button("清空当前结果", use_container_width=True)
    with toolbar_cols[2]:
        st.empty()
    if clear_clicked:
        clear_generation_state()
        st.rerun()
    if run_clicked and selected_model:
        clear_generation_state()
        model_path = os.path.join(MODEL_DIR, selected_model)
        with st.spinner("正在执行模型推理..."):
            file_stat = os.stat(model_path)
            model, result_mode = load_model(model_path, str(device), file_stat.st_mtime, file_stat.st_size)
            input_tensor, meta = preprocess_image_keep_ratio(input_image, IMAGE_SIZE, use_alignment=USE_FACE_ALIGN, device_name=str(device))
            input_tensor = input_tensor.to(device)
            start = time.perf_counter()
            with torch.inference_mode():
                model_output = model(input_tensor)
                output_tensor = model_output[0] if isinstance(model_output, (tuple, list)) else model_output
            elapsed = time.perf_counter() - start
            result_image = postprocess_to_original_size(output_tensor, meta)
        st.session_state["result_image"] = result_image
        st.session_state["result_model"] = selected_model
        st.session_state["result_filename"] = os.path.splitext(uploaded_file.name)[0]
        st.session_state["inference_seconds"] = elapsed
        st.session_state["result_size"] = result_image.size
        st.session_state["result_mode"] = result_mode
        st.session_state["preprocess_mode"] = meta.get("mode", "reflect_pad")
        st.session_state["align_backend"] = meta.get("backend", "none")
    image_col, result_col = st.columns(2)
    with image_col:
        st.markdown("<div class='section-title'>原始输入图像</div>", unsafe_allow_html=True)
        st.image(input_image, caption=f"原图尺寸：{input_image.size[0]} × {input_image.size[1]}", width=DISPLAY_WIDTH)
        st.markdown(
            f"<span class='info-chip'>文件名：{uploaded_file.name}</span>"
            f"<span class='info-chip'>RGB</span>"
            f"<span class='info-chip'>保持原比例显示</span>"
            f"<span class='info-chip'>对齐：{'开' if USE_FACE_ALIGN else '关'}</span>",
            unsafe_allow_html=True,
        )
    with result_col:
        st.markdown("<div class='section-title'>生成结果</div>", unsafe_allow_html=True)
        if not selected_model:
            st.error("请先确认模型目录中存在可用模型文件。")
        elif "result_image" in st.session_state:
            st.image(
                st.session_state["result_image"],
                caption=f"输出尺寸：{st.session_state['result_size'][0]} × {st.session_state['result_size'][1]}",
                width=DISPLAY_WIDTH,
            )
            st.markdown(
                f"<span class='info-chip'>模型：{st.session_state['result_model']}</span>"
                f"<span class='info-chip'>架构：{st.session_state['result_mode']}</span>"
                f"<span class='info-chip'>预处理：{st.session_state.get('preprocess_mode', 'reflect_pad')}</span>"
                f"<span class='info-chip'>对齐后端：{st.session_state.get('align_backend', 'none')}</span>"
                f"<span class='info-chip'>推理耗时：{st.session_state['inference_seconds']:.3f} s</span>",
                unsafe_allow_html=True,
            )
            export_name = f"sketch_{os.path.splitext(st.session_state['result_model'])[0]}_{st.session_state['result_filename']}.png"
            png_data = pil_to_png_bytes(st.session_state["result_image"])
            export_cols = st.columns(2)
            with export_cols[0]:
                st.download_button(
                    label="下载 PNG 图像",
                    data=png_data,
                    file_name=export_name,
                    mime="image/png",
                    use_container_width=True,
                )
            with export_cols[1]:
                if st.button("保存到本地输出目录", use_container_width=True):
                    save_path = save_image_to_dir(st.session_state["result_image"], OUTPUT_DIR, export_name)
                    st.success(f"已保存：{save_path}")
        else:
            st.empty()
else:
    st.info("请先上传一张人脸图像。")