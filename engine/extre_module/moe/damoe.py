import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class OnnxSafeAdaptiveAvgPool2d(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.output_size = output_size  # 例如 (None, 1) 或 (1, None)

    def forward(self, x):
        N, C, H, W = x.shape
        oh = self.output_size[0]  # 目标 H，None 表示保持原始 H
        ow = self.output_size[1]  # 目标 W，None 表示保持原始 W
        kH = 1 if oh is None else H // oh
        kW = 1 if ow is None else W // ow
        return F.avg_pool2d(x, kernel_size=(kH, kW), stride=(kH, kW))
        
def get_safe_groups(channels: int, desired_groups: int = 8) -> int:
    groups = min(desired_groups, channels)
    while channels % groups != 0:
        groups -= 1
    return max(1, groups)

class MoELoss(nn.Module):
    def __init__(self, balance_loss_coeff=0.01, z_loss_coeff=1e-3, num_experts=4, top_k=2):
        super().__init__()
        self.balance_loss_coeff = balance_loss_coeff
        self.z_loss_coeff = z_loss_coeff
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, router_probs, router_logits, expert_indices):
        importance = router_probs.mean(dim=0)
        usage_mask = torch.zeros_like(router_probs)
        for k in range(self.top_k):
            usage_mask.scatter_(1, expert_indices[:, k].unsqueeze(1), 1.0)
        usage = usage_mask.mean(dim=0)
        
        balance_loss = self.num_experts * torch.sum(importance * usage.detach())
        
        z_loss = torch.mean(torch.logsumexp(router_logits, dim=1)**2)
        
        return (self.balance_loss_coeff * balance_loss) + (self.z_loss_coeff * z_loss)


class CoordinateAttentionExpert(nn.Module):
    def __init__(self, inp, oup, groups=32):
        super().__init__()
        

        self.align_conv = nn.Sequential(
            nn.Conv2d(inp, oup, 1, bias=False),
            nn.BatchNorm2d(oup),
            nn.SiLU(inplace=True)
        ) if inp != oup else nn.Identity()

        self.pool_h = OnnxSafeAdaptiveAvgPool2d((None, 1))
        self.pool_w = OnnxSafeAdaptiveAvgPool2d((1, None))

        mip = max(8, oup // 32) 

        self.conv1 = nn.Conv2d(oup, mip, kernel_size=1, stride=1, padding=0)
        self.bn1 = nn.BatchNorm2d(mip)
        self.act = nn.SiLU(inplace=True)
        
        self.conv_h = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        self.conv_w = nn.Conv2d(mip, oup, kernel_size=1, stride=1, padding=0)
        
    def forward(self, x):
        x = self.align_conv(x)
        identity = x
        
        n, c, h, w = x.size()
        x_h = x.mean(dim=-1, keepdim=True)
        x_w = x.mean(dim=-2, keepdim=True).permute(0, 1, 3, 2)

        y = torch.cat([x_h, x_w], dim=2)
        y = self.conv1(y)
        y = self.bn1(y)
        y = self.act(y)
        
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()

        out = identity * a_h * a_w
        return out

class DilatedContextExpert(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size, 
                      padding=padding, dilation=dilation, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        return self.conv(x)

class LocalDetailExpert(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    def forward(self, x):
        return self.conv(x)


class FineGrainedRouter(nn.Module):
    def __init__(self, in_channels, num_experts, top_k=2, noise_std=1.0, training=True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.noise_std = noise_std
        
        reduced_channels = max(in_channels // 4, 16)
        
        self.router_net = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(get_safe_groups(reduced_channels, 4), reduced_channels),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(reduced_channels, num_experts, 1, bias=True)
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        logits = self.router_net(x) # [B, E, 1, 1]
        logits = logits.view(x.shape[0], self.num_experts) # [B, E]

        if self.training and self.noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.noise_std

        probs = self.softmax(logits)
        topk_vals, topk_indices = torch.topk(probs, self.top_k, dim=1)
        topk_vals = topk_vals / (topk_vals.sum(dim=1, keepdim=True) + 1e-8)
        
        loss_dict = {}
        if self.training:
            loss_dict['router_logits'] = logits
            loss_dict['router_probs'] = probs
            loss_dict['topk_indices'] = topk_indices
            
        return topk_vals, topk_indices, loss_dict


class DetailAwareMoE(nn.Module):
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        num_experts: int = 4, 
        top_k: int = 2,
        balance_loss_coeff: float = 0.01,
        router_z_loss_coeff: float = 1e-3
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.out_channels = out_channels
        
        self.router = FineGrainedRouter(in_channels, num_experts, top_k=top_k)
        
        self.experts = nn.ModuleList()
        self.experts.append(LocalDetailExpert(in_channels, out_channels))
        self.experts.append(CoordinateAttentionExpert(in_channels, out_channels))
        self.experts.append(DilatedContextExpert(in_channels, out_channels, dilation=2))
        for _ in range(num_experts - 3):
            self.experts.append(LocalDetailExpert(in_channels, out_channels))

        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True)
        )
        
        self.moe_loss_fn = MoELoss(balance_loss_coeff, router_z_loss_coeff, num_experts, top_k)
        self.aux_loss = torch.tensor(0.0)

    def forward(self, x):
        B, C, H, W = x.shape
        
        routing_weights, routing_indices, loss_dict = self.router(x)

        shared_out = self.shared_conv(x)

        expert_output = torch.zeros(B, self.out_channels, H, W, device=x.device, dtype=x.dtype)
        indices_flat = routing_indices.view(B, self.top_k)
        weights_flat = routing_weights.view(B, self.top_k)
        
        for i in range(self.num_experts):
            mask = (indices_flat == i)
            if mask.any():
                batch_idx, k_idx = torch.where(mask)
                sub_input = x[batch_idx]
                sub_out = self.experts[i](sub_input)
                w = weights_flat[batch_idx, k_idx].view(-1, 1, 1, 1)
                expert_output.index_add_(0, batch_idx, sub_out * w)
        
        final_output = shared_out + expert_output

        if self.training and loss_dict:
            self.aux_loss = self.moe_loss_fn(
                loss_dict['router_probs'], 
                loss_dict['router_logits'], 
                loss_dict['topk_indices']
            )
        else:
            self.aux_loss = torch.tensor(0.0, device=x.device)
            
        return final_output

if __name__ == "__main__":
    model = DetailAwareMoE(in_channels=64, out_channels=128).cuda()
    dummy_input = torch.randn(2, 64, 64, 64).cuda()
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    if model.training:
        print(f"Aux Loss: {model.aux_loss.item()}")