import os
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score

# 你自己的模块
from models_pgaf_single import MultiScalePGAFNet
from datas_ddr_multiscale import DDRMultiScaleDataset, ddr_multiscale_collate_fn
from losses_pgaf import compute_multiscale_loss

# ----------------------------------------
# 一些通用工具
# ----------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True  # 图像任务开启 benchmark 更快

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


# ----------------------------------------
# 评价指标：Dice / IoU / AUPR
# ----------------------------------------
@torch.no_grad()
def update_dice_iou_sums(
    probs, targets,  # (B,C,H,W) after sigmoid
    dice_intersection, dice_union,  # shape (C,)
    iou_intersection, iou_union,
    eps=1e-6
):
    """
    probs:   float, 0-1
    targets: 0/1
    累积分子/分母，epoch 结束再算均值
    """
    B, C, H, W = probs.shape
    preds_bin = (probs > 0.5).float()
    targets = targets.float()

    # Dice: 2*intersection / (sum_pred + sum_true)
    inter = (preds_bin * targets).sum(dim=(0, 2, 3))  # (C,)
    sum_pred = preds_bin.sum(dim=(0, 2, 3))
    sum_true = targets.sum(dim=(0, 2, 3))
    union_dice = sum_pred + sum_true

    dice_intersection += inter
    dice_union += union_dice

    # IoU: intersection / (union)
    union_iou = sum_pred + sum_true - inter
    iou_intersection += inter
    iou_union += union_iou

    return dice_intersection, dice_union, iou_intersection, iou_union


@torch.no_grad()
def update_aupr_sums(
    probs, targets,  # (B,C,H,W)
    aupr_sum, aupr_count
):
    """
    用 batch-wise AUPR 近似整 epoch AUPR:
      每个 batch、每个类算一次 average_precision_score，取平均
    """
    B, C, H, W = probs.shape
    targets = targets.float()

    probs_np = probs.detach().cpu().numpy()
    targets_np = targets.detach().cpu().numpy()

    for c in range(C):
        y_true = targets_np[:, c].reshape(-1)
        y_score = probs_np[:, c].reshape(-1)

        # 如果该 batch 这个类几乎全是 0，则 AP 无意义，跳过
        if np.sum(y_true) < 5:
            continue

        try:
            ap = average_precision_score(y_true, y_score)
        except ValueError:
            continue

        aupr_sum[c] += ap
        aupr_count[c] += 1

    return aupr_sum, aupr_count


def compute_epoch_metrics(
    dice_intersection, dice_union,
    iou_intersection, iou_union,
    aupr_sum, aupr_count,
    eps=1e-6
):
    # Dice / IoU
    dice_per_class = (2 * dice_intersection + eps) / (dice_union + eps)
    iou_per_class = (iou_intersection + eps) / (iou_union + eps)

    dice_mean = dice_per_class.mean().item()
    iou_mean = iou_per_class.mean().item()

    # AUPR
    C = len(aupr_sum)
    aupr_per_class = np.zeros(C, dtype=np.float32)
    for c in range(C):
        if aupr_count[c] > 0:
            aupr_per_class[c] = aupr_sum[c] / aupr_count[c]
        else:
            aupr_per_class[c] = 0.0
    aupr_mean = float(aupr_per_class.mean())

    return dice_per_class, dice_mean, iou_per_class, iou_mean, aupr_per_class, aupr_mean


# ----------------------------------------
# 单 epoch 训练 / 验证
# ----------------------------------------
from tqdm import tqdm  # 导入tqdm

def train_one_epoch(
    model,
    dataloader,
    optimizer,
    scaler,
    device,
    stage,            # 1 or 2
    gamma1, gamma2,   # vessel loss 权重
    use_amp=True,
    use_strong_prior=False,  # Stage2 是否启用强 prior（血管特征 detach）
):
    model.train()
    running_loss = 0.0
    num_samples = 0

    # 使用 tqdm 显示训练进度
    for batch in tqdm(dataloader, desc="Training", unit="batch"):
        x_global = batch["img_global"].to(device, non_blocking=True)
        x_mid = batch["img_mid"].to(device, non_blocking=True)
        x_local = batch["img_local"].to(device, non_blocking=True)

        local_meta = {
            "batch_indices": batch["local_batch_indices"].to(device, non_blocking=True),
            "top": batch["local_top"].to(device, non_blocking=True),
            "left": batch["local_left"].to(device, non_blocking=True),
            "height": batch["local_height"].to(device, non_blocking=True),
            "width": batch["local_width"].to(device, non_blocking=True),
        }

        masks_global = batch["mask_global"].to(device, non_blocking=True)
        masks_mid = batch["mask_mid"].to(device, non_blocking=True)
        vessel_gt = batch["vessel_mid"].to(device, non_blocking=True)

        B = x_global.size(0)
        num_samples += B

        # Stage2 是否使用强 prior（血管不回传梯度）
        if stage == 1:
            detach_flag = False
        else:
            # 由外部 use_strong_prior 控制：True 时血管分支只作为先验，不回传梯度
            detach_flag = use_strong_prior

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            logits_final, aux_out = model(
                x_global=x_global,
                x_mid=x_mid,
                x_local=x_local,
                local_meta=local_meta,
                detach_vessel_in_afte=detach_flag,
                return_vessel=True,
                return_deep_supervision=True,
            )

            loss_dict = compute_multiscale_loss(
                aux_out=aux_out,
                masks_global=masks_global,
                masks_mid=masks_mid,
                masks_local=None,
                vessel_gt=vessel_gt,
                stage=stage,
                gamma1=gamma1,
                gamma2=gamma2,
                use_local=model.use_local,
            )
            loss = loss_dict["loss_total"]

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * B

    epoch_loss = running_loss / max(1, num_samples)
    return epoch_loss

@torch.no_grad()
def evaluate(
    model,
    dataloader,
    device,
    stage,
    gamma1, gamma2,
    use_amp=True,
    args=None,  # 添加 args 参数
    epoch=None  # 添加 epoch 参数
):
    model.eval()
    running_loss = 0.0
    num_samples = 0

    # 累积指标
    C = 4  # DDR 四类病灶
    dice_intersection = torch.zeros(C, device=device)
    dice_union = torch.zeros(C, device=device)
    iou_intersection = torch.zeros(C, device=device)
    iou_union = torch.zeros(C, device=device)
    aupr_sum = np.zeros(C, dtype=np.float64)
    aupr_count = np.zeros(C, dtype=np.int64)

    # 使用 tqdm 显示验证进度
    for batch in tqdm(dataloader, desc="Evaluating", unit="batch"):
        x_global = batch["img_global"].to(device, non_blocking=True)
        x_mid = batch["img_mid"].to(device, non_blocking=True)
        x_local = batch["img_local"].to(device, non_blocking=True)

        local_meta = {
            "batch_indices": batch["local_batch_indices"].to(device, non_blocking=True),
            "top": batch["local_top"].to(device, non_blocking=True),
            "left": batch["local_left"].to(device, non_blocking=True),
            "height": batch["local_height"].to(device, non_blocking=True),
            "width": batch["local_width"].to(device, non_blocking=True),
        }

        masks_global = batch["mask_global"].to(device, non_blocking=True)
        masks_mid = batch["mask_mid"].to(device, non_blocking=True)
        vessel_gt = batch["vessel_mid"].to(device, non_blocking=True)

        B = x_global.size(0)
        num_samples += B

        # Stage2 detach_flag 可以在外部控制，这里先默认 False
        detach_flag = False

        with autocast(enabled=use_amp):
            logits_final, aux_out = model(
                x_global=x_global,
                x_mid=x_mid,
                x_local=x_local,
                local_meta=local_meta,
                detach_vessel_in_afte=detach_flag,
                return_vessel=True,
                return_deep_supervision=True,
            )

            loss_dict = compute_multiscale_loss(
                aux_out=aux_out,
                masks_global=masks_global,
                masks_mid=masks_mid,
                masks_local=None,
                vessel_gt=vessel_gt,
                stage=stage,
                gamma1=gamma1,
                gamma2=gamma2,
                use_local=model.use_local,
            )
            loss = loss_dict["loss_total"]

        running_loss += loss.item() * B

        # 评价指标：对 fusion 主输出做指标
        probs = torch.sigmoid(logits_final)          # (B,C,Hm,Wm)
        # mid mask 插值到 fusion 尺寸（一般一样）
        _, _, Hf, Wf = probs.shape
        mask_eval = torch.nn.functional.interpolate(
            masks_mid.float(), size=(Hf, Wf), mode="nearest"
        )

        dice_intersection, dice_union, iou_intersection, iou_union = update_dice_iou_sums(
            probs, mask_eval,
            dice_intersection, dice_union,
            iou_intersection, iou_union,
        )
        aupr_sum, aupr_count = update_aupr_sums(
            probs, mask_eval,
            aupr_sum, aupr_count
        )

    val_loss = running_loss / max(1, num_samples)
    (dice_per_class, dice_mean,
     iou_per_class, iou_mean,
     aupr_per_class, aupr_mean) = compute_epoch_metrics(
        dice_intersection, dice_union,
        iou_intersection, iou_union,
        aupr_sum, aupr_count
    )

    metrics = {
        "val_loss": val_loss,
        "dice_per_class": dice_per_class.detach().cpu().numpy(),
        "dice_mean": dice_mean,
        "iou_per_class": iou_per_class.detach().cpu().numpy(),
        "iou_mean": iou_mean,
        "aupr_per_class": aupr_per_class,
        "aupr_mean": aupr_mean,
    }

    return metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str,
                        default=r"D:\Project_smy\Retina\Seg\IDRiD")
    parser.add_argument("--output_dir", type=str,
                        default=r"D:\student\sun\seg\output_ddr_ms_pgaf")
    parser.add_argument("--img_size_global", type=int, default=512)
    parser.add_argument("--img_size_mid", type=int, default=1024)
    parser.add_argument("--patch_size", type=int, default=512)
    parser.add_argument("--patches_per_image", type=int, default=4)

    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument("--stage1_epochs", type=int, default=80)
    parser.add_argument("--stage2_epochs", type=int, default=200)
    parser.add_argument("--lr_stage1", type=float, default=2e-4)
    parser.add_argument("--lr_stage2", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)

    parser.add_argument("--gamma1", type=float, default=0.5)   # Stage1 vessel loss 权重
    parser.add_argument("--gamma2", type=float, default=0.15)  # Stage2 vessel loss 权重

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_amp", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()

    ensure_dir(args.output_dir)
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # -------------------------
    # 构建数据集 / DataLoader
    # -------------------------
    train_set = DDRMultiScaleDataset(
        root_dir=args.data_root,
        split="train",
        img_size_global=args.img_size_global,
        img_size_mid=args.img_size_mid,
        patch_size_local=args.patch_size,
        patches_per_image=args.patches_per_image,
        use_augmentation=True,
    )
    val_set = DDRMultiScaleDataset(
        root_dir=args.data_root,
        split="val",
        img_size_global=args.img_size_global,
        img_size_mid=args.img_size_mid,
        patch_size_local=args.patch_size,
        patches_per_image=args.patches_per_image,
        use_augmentation=False,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=ddr_multiscale_collate_fn,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=ddr_multiscale_collate_fn,
    )

    # -------------------------
    # 构建模型
    # -------------------------
    model = MultiScalePGAFNet(
        num_classes=4,
        backbone="resnet34",
        pretrained_backbone=True,
        use_local=True,
    ).to(device)

    # -------------------------
    # 保存指标文件头
    # -------------------------
    metrics_file = os.path.join(args.output_dir, "epoch_metrics.csv")
    if not os.path.exists(metrics_file):
        with open(metrics_file, "w") as f:
            f.write("epoch," + ",".join([f"Dice_Class_{i}" for i in range(1, 5)]) + ",Dice_Mean," +
                    ",".join([f"IoU_Class_{i}" for i in range(1, 5)]) + ",IoU_Mean," +
                    ",".join([f"AUPR_Class_{i}" for i in range(1, 5)]) + ",AUPR_Mean\n")

    # ========== Stage 1 ==========
    print("========== Stage 1: 多任务结构预训练 ==========")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr_stage1,
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage1_epochs
    )
    scaler = GradScaler(enabled=args.use_amp)

    best_dice = 0.0
    best_ckpt_path_stage1 = os.path.join(args.output_dir, "stage1_best.pth")

    for epoch in range(1, args.stage1_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device,
            stage=1, gamma1=args.gamma1, gamma2=args.gamma2,
            use_amp=args.use_amp,
        )
        scheduler.step()
        metrics = evaluate(
            model, val_loader, device,
            stage=1, gamma1=args.gamma1, gamma2=args.gamma2,
            use_amp=args.use_amp,
            args=args,  # 传递 args
            epoch=epoch  # 传递 epoch
        )

        # 保存每轮指标
        with open(metrics_file, "a") as f:
            f.write(f"{epoch},{','.join(map(str, metrics['dice_per_class']))},{metrics['dice_mean']},"
                    f"{','.join(map(str, metrics['iou_per_class']))},{metrics['iou_mean']},"
                    f"{','.join(map(str, metrics['aupr_per_class']))},{metrics['aupr_mean']}\n")

        t1 = time.time()
        print(
            f"[Stage1][Epoch {epoch}/{args.stage1_epochs}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {metrics['val_loss']:.4f}, "
            f"Val Dice Mean: {metrics['dice_mean']:.4f}, "
            f"Val IoU Mean: {metrics['iou_mean']:.4f}, "
            f"Val AUPR Mean: {metrics['aupr_mean']:.4f}, "
            f"Time: {(t1 - t0) / 60:.2f} min"
        )

        if metrics["dice_mean"] > best_dice:
            best_dice = metrics["dice_mean"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "dice_mean": best_dice,
                },
                best_ckpt_path_stage1
            )
            print(f"  >>> Stage1: 保存新 best 模型，Dice Mean = {best_dice:.4f}")

    # ========== Stage 2 ==========
    print("========== Stage 2: 病灶主导精调 ==========")
    # 载入 Stage1 的 best 权重
    if os.path.exists(best_ckpt_path_stage1):
        ckpt = torch.load(best_ckpt_path_stage1, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        print(f"  已加载 Stage1 best 模型 (epoch={ckpt['epoch']}, dice={ckpt['dice_mean']:.4f})")
    else:
        print("  Warning: 未找到 Stage1 best 模型，直接用当前权重进入 Stage2")

    # Stage2 使用新的优化器 / scheduler
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr_stage2,
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.stage2_epochs
    )
    scaler = GradScaler(enabled=args.use_amp)

    best_dice_stage2 = 0.0
    best_ckpt_path_stage2 = os.path.join(args.output_dir, "stage2_best.pth")

    # 设定一个 Stage2 内部的“强 prior 热身轮数”，前 warmup_epochs 个 epoch 使用 detach_vessel_in_afte=True
    warmup_epochs = 10

    for epoch in range(1, args.stage2_epochs + 1):
        t0 = time.time()

        current_stage = 2
        # 前 warmup_epochs 轮使用强 prior（血管分支只作为先验，不参与反向传播）
        use_strong_prior = (epoch <= warmup_epochs)

        train_loss = train_one_epoch(
            model, train_loader, optimizer, scaler, device,
            stage=current_stage,
            gamma1=args.gamma1,
            gamma2=args.gamma2,
            use_amp=args.use_amp,
            use_strong_prior=use_strong_prior,
        )
        scheduler.step()

        metrics = evaluate(
            model, val_loader, device,
            stage=current_stage,
            gamma1=args.gamma1,
            gamma2=args.gamma2,
            use_amp=args.use_amp,
        )

        # 保存每轮指标
        with open(metrics_file, "a") as f:
            f.write(f"{epoch},{','.join(map(str, metrics['dice_per_class']))},{metrics['dice_mean']},"
                    f"{','.join(map(str, metrics['iou_per_class']))},{metrics['iou_mean']},"
                    f"{','.join(map(str, metrics['aupr_per_class']))},{metrics['aupr_mean']}\n")

        t1 = time.time()
        print(
            f"[Stage2][Epoch {epoch}/{args.stage2_epochs}] "
            f"Train Loss: {train_loss:.4f}, "
            f"Val Loss: {metrics['val_loss']:.4f}, "
            f"Val Dice Mean: {metrics['dice_mean']:.4f}, "
            f"Val IoU Mean: {metrics['iou_mean']:.4f}, "
            f"Val AUPR Mean: {metrics['aupr_mean']:.4f}, "
            f"Time: {(t1 - t0) / 60:.2f} min"
        )

        if metrics["dice_mean"] > best_dice_stage2:
            best_dice_stage2 = metrics["dice_mean"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "dice_mean": best_dice_stage2,
                },
                best_ckpt_path_stage2
            )
            print(f"  >>> Stage2: 保存新 best 模型，Dice Mean = {best_dice_stage2:.4f}")

    print("训练结束.")
    print(f"Stage1 best dice: {best_dice:.4f}")
    print(f"Stage2 best dice: {best_dice_stage2:.4f}")


if __name__ == "__main__":
    main()



