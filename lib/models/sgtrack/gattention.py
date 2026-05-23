import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import scipy.io as sio
import torch.nn.functional as F
import math
from einops import rearrange
from einops.layers.torch import Rearrange
from functools import partial
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg
import time


class Unfold(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()

        self.kernel_size = kernel_size

        weights = torch.eye(kernel_size ** 2)
        weights = weights.reshape(kernel_size ** 2, 1, kernel_size, kernel_size)
        self.weights = nn.Parameter(weights, requires_grad=False)

    def forward(self, x):
        b, c, h, w = x.shape
        x = F.conv2d(x.reshape(b * c, 1, h, w), self.weights, stride=1, padding=self.kernel_size // 2)
        return x.reshape(b, c * 9, h * w)


class Fold(nn.Module):
    def __init__(self, kernel_size=3):
        super().__init__()

        self.kernel_size = kernel_size

        weights = torch.eye(kernel_size ** 2)
        weights = weights.reshape(kernel_size ** 2, 1, kernel_size, kernel_size)
        self.weights = nn.Parameter(weights, requires_grad=False)

    def forward(self, x):
        b, _, h, w = x.shape
        x = F.conv_transpose2d(x, self.weights, stride=1, padding=self.kernel_size // 2)
        return x

class GRMAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias, attn_drop=0., divide=False, early=True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.attn_drop = nn.Dropout(attn_drop)

        self.divide = divide
        self.early = early
        if self.divide:
            if not self.early:
                self.divide_global_transform = nn.Sequential(
                    nn.Linear(dim, 384)
                )
                self.divide_local_transform = nn.Sequential(
                    nn.Linear(dim, 384)
                )
            self.divide_predict = nn.Sequential(
                nn.Linear(dim * 2, 384) if self.early else nn.Identity(),
                nn.GELU(),
                nn.Linear(384, 192),
                nn.GELU(),
                nn.Linear(192, 2),
                nn.LogSoftmax(dim=-1)
            )

    def softmax_with_policy(self, attn, policy, eps=1e-6):
        B, H, N, N = attn.size()
        group1 = policy[:, :, 0].reshape(B, 1, N, 1) @ policy[:, :, 0].reshape(B, 1, 1, N)
        group2 = policy[:, :, 1].reshape(B, 1, N, 1) @ policy[:, :, 1].reshape(B, 1, 1, N)
        group3 = policy[:, :, 0].reshape(B, 1, N, 1) @ policy[:, :, 2].reshape(B, 1, 1, N) + \
                 policy[:, :, 1].reshape(B, 1, N, 1) @ policy[:, :, 2].reshape(B, 1, 1, N) + \
                 policy[:, :, 2].reshape(B, 1, N, 1) @ policy[:, :, 2].reshape(B, 1, 1, N) + \
                 policy[:, :, 2].reshape(B, 1, N, 1) @ policy[:, :, 0].reshape(B, 1, 1, N) + \
                 policy[:, :, 2].reshape(B, 1, N, 1) @ policy[:, :, 1].reshape(B, 1, 1, N)
        attn_policy = group1 + group2 + group3
        eye = torch.eye(N, dtype=attn_policy.dtype, device=attn_policy.device).view(1, 1, N, N)
        attn_policy = attn_policy + (1.0 - attn_policy) * eye

        # For stable training
        max_att, _ = torch.max(attn, dim=-1, keepdim=True)
        attn = attn - max_att
        attn = attn.to(torch.float32).exp_() * attn_policy.to(torch.float32)
        attn = (attn + eps / N) / (attn.sum(dim=-1, keepdim=True) + eps)
        return attn.type_as(max_att)

    def attn_in_group(self, q, k, v):
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(1, -1, self.dim)
        return x

    def forward(self, q, k, v, search_feat_len, threshold=0., ratio=0.):
        B, hn, N, dim = q.shape
        X = q.reshape(B, N, -1)
        # print("gggg")

        if self.divide:
            tgt_rep = X[:, :-search_feat_len]
            tgt_rep = F.adaptive_max_pool1d(tgt_rep.transpose(1, 2), output_size=1).transpose(1, 2)

            tgt_rep = tgt_rep.expand(-1, search_feat_len, -1)
            divide_prediction = self.divide_predict(torch.cat((X[:, -search_feat_len:], tgt_rep), dim=-1))

            if self.training:
                # During training
                decision = F.gumbel_softmax(divide_prediction, hard=True)
            else:
                # During inference
                if threshold:
                    # Manual rank based selection
                    decision_rank = (F.softmax(divide_prediction, dim=-1)[:, :, 0] < threshold).long()
                else:
                    # Auto rank based selection
                    decision_rank = torch.argsort(divide_prediction, dim=-1, descending=True)[:, :, 0]

                decision = F.one_hot(decision_rank, num_classes=2)

                if ratio:
                    # Ratio based selection
                    K = int(search_feat_len * ratio)
                  
                    _, indices = torch.topk(divide_prediction[:, :, 1], k=K, dim=-1)
                    force_back = torch.zeros(B, K, dtype=decision.dtype, device=decision.device)
                    force_over = torch.ones(B, K, dtype=decision.dtype, device=decision.device)
                    decision[:, :, 0] = torch.scatter(decision[:, :, 0], -1, indices, force_back)
                    decision[:, :, 1] = torch.scatter(decision[:, :, 1], -1, indices, force_over)

            blank_policy = torch.zeros(B, search_feat_len, 1, dtype=divide_prediction.dtype,
                                       device=divide_prediction.device)
            template_policy = torch.zeros(B, N - search_feat_len, 3, dtype=divide_prediction.dtype,
                                          device=divide_prediction.device)
            template_policy[:, :, 0] = 1
            policy = torch.cat([template_policy, torch.cat([blank_policy, decision], dim=-1)], dim=1)

            # Conduct three categories together
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = self.softmax_with_policy(attn, policy)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, -1)
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).contiguous().reshape(B, N, -1)

        #x = x[:, -search_feat_len:]
        return x



















