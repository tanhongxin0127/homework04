import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple
from dataclasses import dataclass
import numpy as np
import cv2

class GaussianRenderer(nn.Module):
    def __init__(self, image_height: int, image_width: int):
        super().__init__()
        self.H = image_height
        self.W = image_width
        
        # Pre-compute pixel coordinates grid
        y, x = torch.meshgrid(
            torch.arange(image_height, dtype=torch.float32),
            torch.arange(image_width, dtype=torch.float32),
            indexing='ij'
        )
        # Shape: (H, W, 2)
        self.register_buffer('pixels', torch.stack([x, y], dim=-1))

    def compute_projection(
        self,
        means3D: torch.Tensor,     # (N, 3)
        covs3D: torch.Tensor,      # (N, 3, 3)
        K: torch.Tensor,           # (3, 3)
        R: torch.Tensor,           # (3, 3)
        t: torch.Tensor            # (3)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = means3D.shape[0]
        
        # 1. 将 3D 中心点从世界坐标系变换到相机坐标系
        means_cam = torch.matmul(means3D, R.T) + t.unsqueeze(0)  # (N, 3)
        
        # 提取相机坐标系下的 x, y, z
        tx = means_cam[:, 0]
        ty = means_cam[:, 1]
        tz = means_cam[:, 2]
        
        # 2. 投影到 2D 像素平面
        means2D_homo = torch.matmul(means_cam, K.T)  # (N, 3)
        means2D = means2D_homo[:, :2] / (tz.unsqueeze(1) + 1e-6)  # (N, 2), 加上 1e-6 防止除零
        
        # 3. 构造透视投影的雅可比矩阵 J
        fx = K[0, 0]
        fy = K[1, 1]
        
        J = torch.zeros((N, 2, 3), device=means3D.device)
        tz_sq = tz ** 2 + 1e-6
        
        J[:, 0, 0] = fx / tz
        J[:, 0, 2] = -(fx * tx) / tz_sq
        J[:, 1, 1] = fy / tz
        J[:, 1, 2] = -(fy * ty) / tz_sq
        
        # 4. 计算 2D 协方差矩阵: Covs2D = J * R * Covs3D * R^T * J^T
        R_batch = R.unsqueeze(0).expand(N, -1, -1)  # 将 R 扩展为 batch 形式
        T = torch.bmm(J, R_batch)
        covs2D = torch.bmm(T, torch.bmm(covs3D, T.transpose(1, 2)))
        
        # (关键优化) 低通滤波: 在对角线上加一个极小值
        covs2D[:, 0, 0] += 0.3
        covs2D[:, 1, 1] += 0.3
        
        depths = tz
        return means2D, covs2D, depths

    def compute_gaussian_values(
        self,
        means2D: torch.Tensor,    # (N, 2)
        covs2D: torch.Tensor,     # (N, 2, 2)
        pixels: torch.Tensor      # (H, W, 2)
    ) -> torch.Tensor:           # (N, H, W)
        N = means2D.shape[0]
        H, W = pixels.shape[:2]
        
        # Compute offset from mean (N, H, W, 2)
        dx = pixels.unsqueeze(0) - means2D.reshape(N, 1, 1, 2)
        
        # Add small epsilon to diagonal for numerical stability
        eps = 1e-4
        covs2D = covs2D + eps * torch.eye(2, device=covs2D.device).unsqueeze(0)
        
        # 对 2x2 协方差矩阵求逆: inv(Cov) = [d -b; -c a] / det(Cov)
        a = covs2D[:, 0, 0]
        b = covs2D[:, 0, 1]
        c = covs2D[:, 1, 0]
        d = covs2D[:, 1, 1]
        
        det = a * d - b * c
        det = torch.clamp(det, min=1e-6)
        
        # 计算逆矩阵的四个元素 (N, 1, 1) 方便后续广播
        inv_a = (d / det).view(N, 1, 1)
        inv_b = (-b / det).view(N, 1, 1)
        inv_c = (-c / det).view(N, 1, 1)
        inv_d = (a / det).view(N, 1, 1)
        
        dx_x = dx[..., 0]  # (N, H, W)
        dx_y = dx[..., 1]  # (N, H, W)
        
        # 计算马哈拉诺比斯距离的指数部分
        power = -0.5 * (
            dx_x * inv_a * dx_x +
            dx_x * inv_b * dx_y +
            dx_y * inv_c * dx_x +
            dx_y * inv_d * dx_y
        )
        
        # 截断机制，只渲染距离中心 3 个标准差以内的像素
        mask = power > -4.5 
        
        # 计算归一化系数并求得高斯响应值
        norm = 1.0 / (2.0 * np.pi * torch.sqrt(det)).view(N, 1, 1)
        gaussian = norm * torch.exp(power) * mask
    
        return gaussian

    def forward(
            self,
            means3D: torch.Tensor,          # (N, 3)
            covs3d: torch.Tensor,           # (N, 3, 3)
            colors: torch.Tensor,           # (N, 3)
            opacities: torch.Tensor,        # (N, 1)
            K: torch.Tensor,                # (3, 3)
            R: torch.Tensor,                # (3, 3)
            t: torch.Tensor                 # (3, 1)
    ) -> torch.Tensor:
        N = means3D.shape[0]
        
        # 1. Project to 2D
        means2D, covs2D, depths = self.compute_projection(means3D, covs3d, K, R, t)
        
        # 2. Depth mask
        valid_mask = (depths > 1.) & (depths < 50.0)  # (N,)
        
        # 3. Sort by depth
        indices = torch.argsort(depths, dim=0, descending=False)  # (N, )
        means2D = means2D[indices]      # (N, 2)
        covs2D = covs2D[indices]       # (N, 2, 2)
        colors = colors[indices]       # (N, 3)
        opacities = opacities[indices] # (N, 1)
        valid_mask = valid_mask[indices] # (N,)
        
        # 4. Compute gaussian values
        gaussian_values = self.compute_gaussian_values(means2D, covs2D, self.pixels)  # (N, H, W)
        
        # 5. Apply valid mask
        gaussian_values = gaussian_values * valid_mask.view(N, 1, 1)  # (N, H, W)
        
        # 6. Alpha composition setup
        alphas = opacities.view(N, 1, 1) * gaussian_values  # (N, H, W)
        colors = colors.view(N, 3, 1, 1).expand(-1, -1, self.H, self.W)  # (N, 3, H, W)
        colors = colors.permute(0, 2, 3, 1)  # (N, H, W, 3)
        
        # 7. Compute weights
        one_minus_alpha = 1.0 - alphas + 1e-10  # 加 eps 防止全黑
        ones = torch.ones((1, self.H, self.W), dtype=alphas.dtype, device=alphas.device)
        T_padded = torch.cat([ones, one_minus_alpha], dim=0)
        T = torch.cumprod(T_padded, dim=0)
        T = T[:-1]
        weights = T * alphas
        
        # 8. Final rendering
        rendered = (weights.unsqueeze(-1) * colors).sum(dim=0)  # (H, W, 3)
        
        return rendered