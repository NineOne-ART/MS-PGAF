import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# -------------------------
# 基础模块
# -------------------------
class ConvBNReLU(nn.Module):
    """标准 3x3 卷积块"""
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ShiftBlock(nn.Module):
    """
    简化版 Shift Block：
    将通道分成 5 组：上/下/左/右/保持不变，分别做 roll，增强局部空间关系。
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels

    def forward(self, x):
        B, C, H, W = x.shape
        # 通道分组
        split = C // 5
        c1 = split
        c2 = split
        c3 = split
        c4 = split
        c5 = C - c1 - c2 - c3 - c4  # 多出来的放在最后一组

        x1, x2, x3, x4, x5 = torch.split(x, [c1, c2, c3, c4, c5], dim=1)

        # 各方向 shift（roll）
        x1 = torch.roll(x1, shifts=(-1, 0), dims=(2, 3))  # 上
        x2 = torch.roll(x2, shifts=(1, 0),  dims=(2, 3))  # 下
        x3 = torch.roll(x3, shifts=(0, -1), dims=(2, 3))  # 左
        x4 = torch.roll(x4, shifts=(0, 1),  dims=(2, 3))  # 右
        # x5 不动

        out = torch.cat([x1, x2, x3, x4, x5], dim=1)
        return out


class AFTEBlock(nn.Module):
    """
    Prior-guided Attention Fusion Transformer Encoder（多头版）
    - Q, V 来自 lesion 特征 Fl
    - K = Kl(Fl) + gate * Kp(Fp) （Fp 来自 vessel 辅助分支）
    """
    def __init__(self, in_ch, prior_ch, hidden_dim=None, num_heads=4):
        super().__init__()
        self.in_ch     = in_ch
        self.prior_ch  = prior_ch
        self.num_heads = num_heads

        if hidden_dim is None:
            hidden_dim = in_ch
        assert hidden_dim % num_heads == 0, "hidden_dim 必须能整除 num_heads"

        self.hidden_dim = hidden_dim
        self.head_dim   = hidden_dim // num_heads

        # 线性映射到注意力空间
        self.q_proj   = nn.Conv2d(in_ch,   hidden_dim, kernel_size=1, bias=False)
        self.k_l_proj = nn.Conv2d(in_ch,   hidden_dim, kernel_size=1, bias=False)
        self.v_proj   = nn.Conv2d(in_ch,   hidden_dim, kernel_size=1, bias=False)
        self.k_p_proj = nn.Conv2d(prior_ch, hidden_dim, kernel_size=1, bias=False)

        # 输出投影
        self.out_proj = nn.Conv2d(hidden_dim, in_ch, kernel_size=1, bias=False)

        # gate：根据 prior feature 的 GAP 生成 (B,1,1,1) 的权重 g
        self.gate_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(prior_ch, max(prior_ch // 4, 4), kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(max(prior_ch // 4, 4), 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, F_l, F_p, detach_vessel: bool = False):
        """
        F_l: lesion 特征 (B, C, H, W)
        F_p: prior/vessel 特征 (B, Cp, H, W)
        detach_vessel: True 时，不对 prior 分支回传梯度（相当于强 prior）
        """
        if detach_vessel:
            F_p_used = F_p.detach()
        else:
            F_p_used = F_p

        B, C, H, W = F_l.shape
        _, _, Hp, Wp = F_p_used.shape
        assert H == Hp and W == Wp, "AFTE: Fl 和 Fp 空间尺寸必须一致"

        # 1) gate
        g = self.gate_fc(F_p_used)  # (B,1,1,1)

        # 2) Q, K, V
        Q   = self.q_proj(F_l)         # (B, Dh, H, W)
        K_l = self.k_l_proj(F_l)
        K_p = self.k_p_proj(F_p_used)
        V   = self.v_proj(F_l)

        # 3) K_fusion = K_l + g * K_p
        K_fusion = K_l + g * K_p

        # 4) 多头注意力：空间展平
        B, Dh, H, W = Q.shape
        N = H * W
        h = self.num_heads
        d = self.head_dim    # Dh = h * d

        # reshape: (B, Dh, H, W) -> (B, h, N, d) 或 (B,h,d,N)
        Qh = Q.view(B, h, d, N).permute(0, 1, 3, 2)          # (B, h, N, d)
        Kh = K_fusion.view(B, h, d, N)                       # (B, h, d, N)
        Vh = V.view(B, h, d, N).permute(0, 1, 3, 2)          # (B, h, N, d)

        scale = d ** -0.5
        attn_scores  = torch.matmul(Qh, Kh) * scale          # (B, h, N, N)
        attn_weights = F.softmax(attn_scores, dim=-1)        # (B, h, N, N)

        out_h = torch.matmul(attn_weights, Vh)               # (B, h, N, d)
        out_h = out_h.permute(0, 1, 3, 2).contiguous()       # (B, h, d, N)
        out   = out_h.view(B, Dh, H, W)                      # (B, Dh, H, W)

        # 5) 输出投影 + 残差
        out = self.out_proj(out)
        out = out + F_l
        return out



class UpBlock(nn.Module):
    """上采样 + skip 的解码块"""
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)

    def forward(self, x, skip):
        # 上采样到 skip 尺寸
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# -------------------------
# 单尺度 PGAF + vessel 辅助网络
# -------------------------
class PGAFSingleScaleNet(nn.Module):
    """
    单尺度 PGAF 主干（作为多尺度网络的共享 backbone）：
    - 输入：RGB 图像 (B, 3, H, W)
    - 输出：
        lesion_logits: (B, num_classes, H, W)
        aux: dict，包含多尺度 deep supervision + vessel 辅助输出等
    """
    def __init__(self, num_classes=4, backbone='resnet34', pretrained=False, num_heads=4):
        super().__init__()
        self.num_classes = num_classes
        self.num_heads   = num_heads

        # 1) ResNet 编码器（共享）
        if backbone == 'resnet34':
            resnet = models.resnet34(
                weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
            )
            enc_chs = [64, 64, 128, 256, 512]  # conv1 + layer1..4
        else:
            raise NotImplementedError("目前只实现 resnet34，有需要可以再扩展")

        self.conv1   = resnet.conv1
        self.bn1     = resnet.bn1
        self.relu    = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1  # c1: 1/4
        self.layer2 = resnet.layer2  # c2: 1/8
        self.layer3 = resnet.layer3  # c3: 1/16
        self.layer4 = resnet.layer4  # c4: 1/32

        c1, c2, c3, c4 = enc_chs[1], enc_chs[2], enc_chs[3], enc_chs[4]

        # 2) VesselDecoder：完整血管辅助解码器
        v_ch3 = 256  # 1/16
        v_ch2 = 128  # 1/8
        v_ch1 = 64   # 1/4
        self.vessel_decoder = VesselDecoder(
            c1=c1, c2=c2, c3=c3, c4=c4,
            v_ch3=v_ch3, v_ch2=v_ch2, v_ch1=v_ch1
        )

        # 3) Shift + 多头 AFTE（在 1/8, 1/16 尺度）
        self.shift_c2 = ShiftBlock(c2)
        self.shift_c3 = ShiftBlock(c3)

        # AFTE 的 prior_ch 来自 vessel decoder 的 v2/v3 通道
        self.afte_c2 = AFTEBlock(
            in_ch=c2,
            prior_ch=v_ch2,
            hidden_dim=c2,
            num_heads=num_heads
        )
        self.afte_c3 = AFTEBlock(
            in_ch=c3,
            prior_ch=v_ch3,
            hidden_dim=c3,
            num_heads=num_heads
        )

        # 4) Lesion 解码器（UNet 风格，带深度监督）
        self.bottleneck = ConvBNReLU(c4, c4)

        self.up3 = UpBlock(in_ch=c4,   skip_ch=c3, out_ch=256)  # 1/32->1/16
        self.up2 = UpBlock(in_ch=256,  skip_ch=c2, out_ch=128)  # 1/16->1/8
        self.up1 = UpBlock(in_ch=128,  skip_ch=c1, out_ch=64)   # 1/8->1/4

        self.dec_conv_last = ConvBNReLU(64, 64)

        # 深度监督头（1/4, 1/2, 1）
        self.head_1_4 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.head_1_2 = nn.Conv2d(64, num_classes, kernel_size=1)
        self.head_1_1 = nn.Conv2d(64, num_classes, kernel_size=1)

    def encode(self, x):
        """
        ResNet 编码器，返回各层特征：
        c1: 1/4, c2: 1/8, c3: 1/16, c4: 1/32
        """
        x = self.conv1(x)   # 1/2
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x) # 1/4

        c1 = self.layer1(x)  # 1/4
        c2 = self.layer2(c1) # 1/8
        c3 = self.layer3(c2) # 1/16
        c4 = self.layer4(c3) # 1/32

        return c1, c2, c3, c4

    def forward(
        self,
        x,
        detach_vessel_in_afte: bool = False,
        return_vessel: bool = True,
        return_deep_supervision: bool = True
    ):
        """
        x: (B, 3, H, W)
        detach_vessel_in_afte:
            - True: AFTE 中使用的 vessel 特征不回传梯度（强 prior 模式）
            - False: AFTE 中 vessel 特征可被端到端更新
        """
        B, C, H, W = x.shape

        # 1) 编码
        c1, c2, c3, c4 = self.encode(x)  # 1/4, 1/8, 1/16, 1/32

        # 2) vessel 辅助解码器：得到 v2(1/8), v3(1/16) + vessel mask
        v2, v3, vessel_logits, vessel_logits_low = self.vessel_decoder(
            c1, c2, c3, c4, H_img=H, W_img=W
        )

        # 3) Shift + AFTE（结构先验引导）
        c2_shift = self.shift_c2(c2)
        c3_shift = self.shift_c3(c3)

        # AFTE 的 prior 特征用 v2/v3（结构信息更丰富）
        c2_p = self.afte_c2(c2_shift, v2, detach_vessel=detach_vessel_in_afte)
        c3_p = self.afte_c3(c3_shift, v3, detach_vessel=detach_vessel_in_afte)

        # 4) Lesion 解码
        bottleneck = self.bottleneck(c4)  # 1/32

        d3 = self.up3(bottleneck, c3_p)   # -> 1/16
        d2 = self.up2(d3, c2_p)           # -> 1/8
        d1 = self.up1(d2, c1)             # -> 1/4

        d1 = self.dec_conv_last(d1)       # refine

        # 深度监督：1/4, 1/2, 1
        logits_1_4 = self.head_1_4(d1)  # (B,C,H/4,W/4)

        feats_1_2  = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        logits_1_2 = self.head_1_2(feats_1_2)  # (B,C,H/2,W/2)

        feats_1_1  = F.interpolate(feats_1_2, scale_factor=2.0, mode="bilinear", align_corners=False)
        logits_1_1 = self.head_1_1(feats_1_1)  # (B,C,H,W)

        out = logits_1_1

        aux = {}
        if return_deep_supervision:
            aux["logits_1_4"] = logits_1_4
            aux["logits_1_2"] = logits_1_2
            aux["logits_1_1"] = logits_1_1

        if return_vessel:
            aux["vessel_logits"]      = vessel_logits       # 原图大小
            aux["vessel_logits_low"]  = vessel_logits_low   # 1/4 尺度

        return out, aux



# ==========================================
# SE 通道注意力，用在 Auxiliary CNN 里
# ==========================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc(w)
        return x * w


# ==========================================
# 多尺度 Auxiliary CNN 融合头
# 输入：3 个尺度的 logits (B, C, H, W)
# 输出：融合后的 logits_final (B, C, H, W)
# ==========================================
class AuxiliaryFusionHead(nn.Module):
    def __init__(self, num_classes, mid_channels=32):
        super().__init__()
        in_ch = num_classes * 3  # Global / Mid / Local 三个尺度拼接

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(mid_channels, reduction=8)
        self.out_conv = nn.Conv2d(mid_channels, num_classes, kernel_size=1, bias=True)

    def forward(self, logits_global, logits_mid, logits_local):
        """
        logits_*: (B, C, H, W)，C = num_classes，空间尺寸已对齐
        """
        # 1) 通道拼接
        z = torch.cat([logits_global, logits_mid, logits_local], dim=1)  # (B, 3C, H, W)

        # 2) 两层卷积
        z = self.conv1(z)
        z = self.conv2(z)

        # 3) SE 通道注意力
        z = self.se(z)

        # 4) 输出 4 通道 logits
        out = self.out_conv(z)  # (B, C, H, W)
        return out

class VesselDecoder(nn.Module):
    """
    血管辅助解码器：
    - 输入 encoder 的 c1(1/4), c2(1/8), c3(1/16), c4(1/32)
    - 输出：
        v2: 1/8 尺度的 vessel feature（供 AFTE(C2) 使用）
        v3: 1/16 尺度的 vessel feature（供 AFTE(C3) 使用）
        vessel_logits: 上采样到原图尺寸的 1 通道 mask（辅助损失）
        vessel_logits_low: 1/4 尺度的低分辨率 mask（可选）
    """
    def __init__(self, c1, c2, c3, c4,
                 v_ch3=256, v_ch2=128, v_ch1=64):
        super().__init__()
        self.bottleneck = ConvBNReLU(c4, c4)

        # 1/32 -> 1/16
        self.v_up3 = UpBlock(in_ch=c4, skip_ch=c3, out_ch=v_ch3)  # 输出 v3 (1/16)
        # 1/16 -> 1/8
        self.v_up2 = UpBlock(in_ch=v_ch3, skip_ch=c2, out_ch=v_ch2)  # 输出 v2 (1/8)
        # 1/8 -> 1/4
        self.v_up1 = UpBlock(in_ch=v_ch2, skip_ch=c1, out_ch=v_ch1)  # 输出 v1 (1/4)

        self.vessel_conv = nn.Conv2d(v_ch1, 1, kernel_size=1)

        self.v_ch3 = v_ch3
        self.v_ch2 = v_ch2
        self.v_ch1 = v_ch1

    def forward(self, c1, c2, c3, c4, H_img, W_img):
        # bottleneck
        x  = self.bottleneck(c4)     # 1/32
        v3 = self.v_up3(x, c3)       # 1/16
        v2 = self.v_up2(v3, c2)      # 1/8
        v1 = self.v_up1(v2, c1)      # 1/4

        vessel_logits_low = self.vessel_conv(v1)  # (B,1,H/4,W/4)
        vessel_logits = F.interpolate(
            vessel_logits_low,
            size=(H_img, W_img),
            mode="bilinear",
            align_corners=False
        )

        return v2, v3, vessel_logits, vessel_logits_low


class MultiScalePGAFNet(nn.Module):
    """
    多尺度 MS-PGAF-DR 主体（不含 Stage 0/1/2 训练逻辑）
    - 使用同一个 PGAFSingleScaleNet 在多个尺度上共享参数
    - 尺度内：单尺度 PGAF 完成编码/AFTE/解码 + vessel 辅助任务
    - 尺度间：AuxiliaryFusionHead 融合 Global / Mid / Local 三张预测图
    """
    def __init__(
        self,
        num_classes=4,
        backbone='resnet34',
        pretrained_backbone=False,
        use_local=True
    ):
        super().__init__()
        self.num_classes = num_classes
        self.use_local   = use_local

        # 单尺度 PGAF backbone，共享给 Global / Mid / Local
        self.backbone = PGAFSingleScaleNet(
            num_classes=num_classes,
            backbone=backbone,
            pretrained=pretrained_backbone
        )

        # 多尺度 Auxiliary CNN 融合头
        self.fusion_head = AuxiliaryFusionHead(num_classes=num_classes, mid_channels=32)

    # ------------------------------
    # 将 local patch logits 聚合回整图
    # ------------------------------
    def _aggregate_local_patches(
            self,
            patch_logits,
            local_meta,
            batch_size,
            ref_size
    ):
        """
        patch_logits: (N_patches, C, H_patch, W_patch)
        local_meta: dict，必须包含：
            - 'batch_indices': LongTensor[N_patches]，每个 patch 属于哪个 batch 样本（0..B-1）
            - 'top':  LongTensor[N_patches]，该 patch 在 ref 尺度上的起始 y 坐标
            - 'left': LongTensor[N_patches]，该 patch 在 ref 尺度上的起始 x 坐标
            - 'height': LongTensor[N_patches]，该 patch 在 ref 尺度中的高度
            - 'width':  LongTensor[N_patches]，该 patch 在 ref 尺度中的宽度
        batch_size: B
        ref_size: (H_ref, W_ref)，通常是 mid 尺度大小
        """
        device = patch_logits.device
        C = patch_logits.size(1)
        H_ref, W_ref = ref_size

        local_sum = torch.zeros(batch_size, C, H_ref, W_ref, device=device)
        local_count = torch.zeros(batch_size, 1, H_ref, W_ref, device=device)

        batch_indices = local_meta["batch_indices"].to(device)
        top = local_meta["top"].to(device)
        left = local_meta["left"].to(device)
        ph = local_meta["height"].to(device)
        pw = local_meta["width"].to(device)

        N = patch_logits.size(0)
        for i in range(N):
            b = int(batch_indices[i].item())
            y0 = int(top[i].item())
            x0 = int(left[i].item())
            h = int(ph[i].item())
            w = int(pw[i].item())

            y1 = min(y0 + h, H_ref)
            x1 = min(x0 + w, W_ref)
            h_eff = y1 - y0
            w_eff = x1 - x0
            if h_eff <= 0 or w_eff <= 0:
                continue

            patch_logit = F.interpolate(
                patch_logits[i:i + 1],
                size=(h_eff, w_eff),
                mode="bilinear",
                align_corners=False
            )  # (1,C,h_eff,w_eff)

            local_sum[b, :, y0:y1, x0:x1] += patch_logit[0]
            local_count[b, :, y0:y1, x0:x1] += 1.0

        local_count = torch.clamp(local_count, min=1.0)
        local_agg = local_sum / local_count
        return local_agg

    # ------------------------------
    # 多尺度 forward
    # ------------------------------
    def forward(
        self,
        x_global,
        x_mid,
        x_local=None,
        local_meta=None,
        detach_vessel_in_afte: bool = False,
        return_vessel: bool = True,
        return_deep_supervision: bool = False
    ):
        """
        x_global: (B, 3, H_g, W_g)，比如 512x512
        x_mid:    (B, 3, H_m, W_m)，比如 1024x1024（作为融合基准尺寸）
        x_local:  可以是：
            - None：不使用 Local 分支
            - (B, K, 3, H_l, W_l)
            - 或 (B*K, 3, H_l, W_l)
        local_meta: dict，用于将 Local patch 映射回 Mid 尺度：
            必须包含：
                - 'batch_indices': LongTensor[N_patches]
                - 'top': LongTensor[N_patches]
                - 'left': LongTensor[N_patches]
            可选：
                - 'height', 'width'
            坐标均在 Mid 尺度下定义
        detach_vessel_in_afte:
            Stage1: False
            Stage2 前几轮：True（先当强 prior）
            Stage2 后：False（允许端到端更新）
        return_vessel / return_deep_supervision:
            控制是否把单尺度 backbone 的 aux 输出全部返回
        """
        B = x_global.size(0)
        device = x_global.device

        # -----------------------
        # 1) Global 分支
        # -----------------------
        logits_g, aux_g = self.backbone(
            x_global,
            detach_vessel_in_afte=detach_vessel_in_afte,
            return_vessel=return_vessel,
            return_deep_supervision=return_deep_supervision
        )  # logits_g: (B, C, H_g, W_g)

        # -----------------------
        # 2) Mid 分支（作为空间基准）
        # -----------------------
        logits_m, aux_m = self.backbone(
            x_mid,
            detach_vessel_in_afte=detach_vessel_in_afte,
            return_vessel=return_vessel,
            return_deep_supervision=return_deep_supervision
        )  # logits_m: (B, C, H_m, W_m)
        _, C_mid, H_ref, W_ref = logits_m.shape

        # 将 Global logits 上采样到 Mid 尺度
        logits_g_up = F.interpolate(
            logits_g,
            size=(H_ref, W_ref),
            mode="bilinear",
            align_corners=False
        )

        # -----------------------
        # 3) Local 分支（可选）
        # -----------------------
        if self.use_local and x_local is not None and local_meta is not None:
            # 统一处理 shape: (N_patches, 3, H_l, W_l)
            if x_local.dim() == 5:
                # (B, K, 3, H_l, W_l) -> (B*K, 3, H_l, W_l)
                B_local, K, Cx, Hl, Wl = x_local.shape
                x_local_flat = x_local.view(B_local * K, Cx, Hl, Wl)
            elif x_local.dim() == 4:
                x_local_flat = x_local
            else:
                raise ValueError("x_local 维度必须是 4 或 5")

            # 调用同一个 backbone 进行 Local patch 的 PGAF 分割
            logits_l_flat, aux_l = self.backbone(
                x_local_flat,
                detach_vessel_in_afte=detach_vessel_in_afte,
                return_vessel=return_vessel,
                return_deep_supervision=return_deep_supervision
            )  # (N_patches, C, H_l', W_l')

            # 将 patch logits 聚合回 Mid 尺度整图
            logits_l_agg = self._aggregate_local_patches(
                patch_logits=logits_l_flat,
                local_meta=local_meta,
                batch_size=B,
                ref_size=(H_ref, W_ref)
            )  # (B, C, H_ref, W_ref)
        else:
            # 如果不使用 Local 分支，则用零图占位（不影响训练）
            logits_l_agg = torch.zeros(B, self.num_classes, H_ref, W_ref, device=device)
            aux_l = None

        # -----------------------
        # 4) Auxiliary CNN 融合三个尺度
        # -----------------------
        logits_final = self.fusion_head(
            logits_global=logits_g_up,
            logits_mid=logits_m,
            logits_local=logits_l_agg
        )  # (B, C, H_ref, W_ref)

        # -----------------------
        # 5) 组织 aux 输出，方便计算多尺度损失
        # -----------------------
        aux_out = {
            "global": {
                "lesion_logits": logits_g,  # 原始 Global 输出
                "aux": aux_g
            },
            "mid": {
                "lesion_logits": logits_m,
                "aux": aux_m
            },
            "local": {
                "lesion_logits": logits_l_agg,
                "aux": aux_l
            },
            "fusion": {
                "lesion_logits": logits_final,
                "global_up": logits_g_up,
                "local_agg": logits_l_agg
            }
        }

        return logits_final, aux_out


