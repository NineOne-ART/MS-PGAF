import torch
import torch.nn.functional as F


def _seg_bce_dice_loss(logits, targets, eps=1e-6):
    """
    logits:  (B, C, H, W)
    targets: (B, C, H, W), 0/1 或 [0,1] 概率
    返回: loss, (bce, dice_loss)
    """
    targets = targets.float()
    bce = F.binary_cross_entropy_with_logits(logits, targets)

    probs = torch.sigmoid(logits)
    dims = (0, 2, 3)  # 按 batch + 空间平均，保留通道维度
    intersection = (probs * targets).sum(dims)
    denom = probs.sum(dims) + targets.sum(dims) + eps
    dice = 2.0 * intersection / denom
    dice_loss = 1.0 - dice.mean()
    return bce + dice_loss, (bce, dice_loss)


def _deep_supervision_seg_loss(aux_logits_dict, mask_full,
                               w_1_4=0.2, w_1_2=0.3, w_1_1=0.5):
    """
    aux_logits_dict: 来自 PGAFSingleScaleNet 的 aux，例如：
        {
            "logits_1_4": (B,C,H/4,W/4),
            "logits_1_2": (B,C,H/2,W/2),
            "logits_1_1": (B,C,H,W),
            ...
        }
    mask_full: (B, C, H_full, W_full)，对应 logits_1_1 尺寸（或可被插值到各层）
    """
    loss_total = 0.0
    loss_items = {}

    for key, w in [("logits_1_4", w_1_4),
                   ("logits_1_2", w_1_2),
                   ("logits_1_1", w_1_1)]:
        if key not in aux_logits_dict or aux_logits_dict[key] is None or w == 0.0:
            continue
        logits = aux_logits_dict[key]
        _, _, Ht, Wt = logits.shape
        mask_t = F.interpolate(mask_full.float(), size=(Ht, Wt), mode="nearest")
        seg_loss, (bce, dice_loss) = _seg_bce_dice_loss(logits, mask_t)
        loss_total = loss_total + w * seg_loss
        loss_items[f"{key}_seg"] = seg_loss.detach()
        loss_items[f"{key}_bce"] = bce.detach()
        loss_items[f"{key}_dice"] = dice_loss.detach()

    return loss_total, loss_items


def compute_multiscale_loss(
    aux_out,
    masks_global,
    masks_mid,
    masks_local,
    vessel_gt,
    stage,
    gamma1,
    gamma2,
    use_local=True,
):
    """
    组合多尺度 + 深度监督 + vessel 辅助任务的总损失。

    参数
    ----
    aux_out: 来自 MultiScalePGAFNet 的 aux_out 字典：
        {
            "global": {"lesion_logits": logits_g, "aux": aux_g},
            "mid":    {"lesion_logits": logits_m, "aux": aux_m},
            "local":  {"lesion_logits": logits_l_agg, "aux": aux_l},
            "fusion": {"lesion_logits": logits_final,
                       "global_up": logits_g_up,
                       "local_agg": logits_l_agg},
        }

    masks_global: (B, C, Hg, Wg) Global 尺度的病灶 mask
    masks_mid:    (B, C, Hm, Wm) Mid 尺度的病灶 mask（也是 fusion 主输出的基准）
    masks_local:  (B, C, Hl, Wl) 或 None：
                  - 如果不为 None 且尺寸与 local logits 一致，则用它作为 local 分支的监督
                  - 否则使用 masks_mid 插值到 local 尺度
    vessel_gt:    (B, 1, Hm, Wm) 或其它尺寸的血管伪标签；内部会插值到各尺度
    stage:        1 或 2（也可以传 "stage1"/"stage2"），控制使用 gamma1 还是 gamma2
    gamma1:       Stage1 对 vessel 辅助损失的权重
    gamma2:       Stage2 对 vessel 辅助损失的权重
    use_local:    训练时是否启用 local 分支（和模型里的 use_local 一致）

    返回
    ----
    loss_dict: dict，至少包含：
        - "loss_total"
        - "loss_lesion"
        - "loss_vessel"
        - "loss_global"
        - "loss_mid"
        - "loss_local"
        - "loss_fusion"
        以及若干辅助日志项（各尺度的 bce/dice）
    """
    device = aux_out["fusion"]["lesion_logits"].device

    # -----------------------------
    # 1) 各尺度 lesion segmentation loss
    # -----------------------------
    loss_items = {}

    # Global 分支：用 deep supervision + global mask
    global_aux = aux_out["global"]["aux"]
    global_mask = masks_global.to(device)
    loss_global, items_g = _deep_supervision_seg_loss(global_aux, global_mask)
    loss_items.update({f"global_{k}": v for k, v in items_g.items()})

    # Mid 分支
    mid_aux = aux_out["mid"]["aux"]
    mid_mask = masks_mid.to(device)
    loss_mid, items_m = _deep_supervision_seg_loss(mid_aux, mid_mask)
    loss_items.update({f"mid_{k}": v for k, v in items_m.items()})

    # Local 分支（只用聚合后的 logits，1 个尺度）
    logits_local_agg = aux_out["local"]["lesion_logits"]
    if use_local and logits_local_agg is not None:
        _, _, Hl, Wl = logits_local_agg.shape
        if masks_local is not None and masks_local.shape[-2:] == (Hl, Wl):
            local_mask = masks_local.to(device)
        else:
            # 没有单独的 local mask，则用 mid mask 插值作为监督
            local_mask = F.interpolate(mid_mask.float(), size=(Hl, Wl), mode="nearest")
        loss_local_seg, (local_bce, local_dice) = _seg_bce_dice_loss(
            logits_local_agg, local_mask
        )
    else:
        loss_local_seg = torch.zeros([], device=device)
        local_bce = torch.zeros([], device=device)
        local_dice = torch.zeros([], device=device)

    loss_items["local_seg"] = loss_local_seg.detach()
    loss_items["local_bce"] = local_bce.detach()
    loss_items["local_dice"] = local_dice.detach()

    # Fusion 分支（主输出）：用 fusion logits + mid mask
    logits_fusion = aux_out["fusion"]["lesion_logits"]
    _, _, Hf, Wf = logits_fusion.shape
    fusion_mask = F.interpolate(mid_mask.float(), size=(Hf, Wf), mode="nearest")
    loss_fusion_seg, (fusion_bce, fusion_dice) = _seg_bce_dice_loss(
        logits_fusion, fusion_mask
    )
    loss_items["fusion_seg"] = loss_fusion_seg.detach()
    loss_items["fusion_bce"] = fusion_bce.detach()
    loss_items["fusion_dice"] = fusion_dice.detach()

    # 组合 lesion loss（权重按我们之前的设计定死）
    # 0.15 * (G + M + L) + 0.55 * Fusion
    lesion_weight_g = 0.15
    lesion_weight_m = 0.15
    lesion_weight_l = 0.15 if use_local else 0.0
    lesion_weight_f = 0.55 if use_local else 0.7  # 如果没有 local 分支，把权重多给 fusion

    loss_lesion = (
        lesion_weight_g * loss_global
        + lesion_weight_m * loss_mid
        + lesion_weight_l * loss_local_seg
        + lesion_weight_f * loss_fusion_seg
    )

    # -----------------------------
    # 2) 血管辅助损失（Global + Mid）
    # -----------------------------
    vessel_gt = vessel_gt.to(device).float()
    vessel_loss = torch.zeros([], device=device)

    # Global 尺度
    if "vessel_logits" in global_aux and global_aux["vessel_logits"] is not None:
        v_logits_g = global_aux["vessel_logits"]
        _, _, Hg, Wg = v_logits_g.shape
        v_gt_g = F.interpolate(vessel_gt, size=(Hg, Wg), mode="nearest")
        v_loss_g = F.binary_cross_entropy_with_logits(v_logits_g, v_gt_g)
        vessel_loss = vessel_loss + 0.5 * v_loss_g
        loss_items["vessel_global_bce"] = v_loss_g.detach()
    else:
        loss_items["vessel_global_bce"] = torch.zeros([], device=device)

    # Mid 尺度
    if "vessel_logits" in mid_aux and mid_aux["vessel_logits"] is not None:
        v_logits_m = mid_aux["vessel_logits"]
        _, _, Hm, Wm = v_logits_m.shape
        v_gt_m = F.interpolate(vessel_gt, size=(Hm, Wm), mode="nearest")
        v_loss_m = F.binary_cross_entropy_with_logits(v_logits_m, v_gt_m)
        vessel_loss = vessel_loss + 0.5 * v_loss_m
        loss_items["vessel_mid_bce"] = v_loss_m.detach()
    else:
        loss_items["vessel_mid_bce"] = torch.zeros([], device=device)

    # Stage 控制 vessel loss 的权重
    if isinstance(stage, str):
        stage_str = stage.lower()
        if "1" in stage_str:
            stage_id = 1
        elif "2" in stage_str:
            stage_id = 2
        else:
            stage_id = 0
    else:
        stage_id = int(stage)

    if stage_id == 1:
        gamma = gamma1
    elif stage_id == 2:
        gamma = gamma2
    else:
        gamma = 0.0

    loss_vessel = gamma * vessel_loss

    # -----------------------------
    # 3) 总损失
    # -----------------------------
    loss_total = loss_lesion + loss_vessel

    loss_dict = {
        "loss_total": loss_total,
        "loss_lesion": loss_lesion,
        "loss_vessel": loss_vessel,
        "loss_global": loss_global,
        "loss_mid": loss_mid,
        "loss_local": loss_local_seg,
        "loss_fusion": loss_fusion_seg,
    }
    loss_dict.update(loss_items)

    return loss_dict
