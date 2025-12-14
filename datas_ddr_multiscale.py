import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]


def _load_image_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _load_mask_gray(path, shape=None):
    """
    读取单类 mask，返回 0/1 numpy 数组 (H,W)
    不存在则返回全 0。
    shape: 如传入，则 resize 到该 (H,W)（最近邻）
    """
    if not os.path.exists(path):
        if shape is None:
            raise FileNotFoundError(f"Mask path not found and no shape given: {path}")
        return np.zeros(shape, dtype=np.uint8)

    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        if shape is None:
            raise FileNotFoundError(f"Mask read failed and no shape given: {path}")
        return np.zeros(shape, dtype=np.uint8)

    if shape is not None and (m.shape[0] != shape[0] or m.shape[1] != shape[1]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)

    # 转成 0/1
    m_bin = (m > 0).astype(np.uint8)
    return m_bin


def _resize_image(img, size_hw):
    """
    img: HxWx3, numpy
    size_hw: (H_new, W_new)
    """
    H_new, W_new = size_hw
    return cv2.resize(img, (W_new, H_new), interpolation=cv2.INTER_AREA)


def _resize_mask_multi(mask, size_hw):
    """
    mask: HxWxC, numpy (单通道可以先扩一维)
    size_hw: (H_new, W_new)
    使用最近邻
    """
    H_new, W_new = size_hw
    C = mask.shape[2]
    out = np.zeros((H_new, W_new, C), dtype=mask.dtype)
    for c in range(C):
        out[:, :, c] = cv2.resize(mask[:, :, c], (W_new, H_new),
                                  interpolation=cv2.INTER_NEAREST)
    return out


class DDRMultiScaleDataset(Dataset):
    """
    DDR 多尺度 Dataset，适配 MultiScalePGAFNet & compute_multiscale_loss

    返回：
        {
            "img_global": (3, Hg, Wg),
            "img_mid":    (3, Hm, Wm),
            "img_local":  (K, 3, Hl, Wl),
            "mask_global":(C, Hg, Wg),
            "mask_mid":   (C, Hm, Wm),
            "vessel_mid": (1, Hm, Wm),
            "local_top":  (K,),
            "local_left": (K,),
            "local_height": (K,),  # 一般全是 Hl
            "local_width":  (K,),  # 一般全是 Wl
            "id": img_id
        }
    """

    def __init__(
        self,
        root_dir,
        split="train",
        img_size_global=512,
        img_size_mid=1024,
        patch_size_local=512,
        patches_per_image=4,
        use_augmentation=True,
    ):
        """
        root_dir: DDR lesion_segmentation 根目录
        split: "train" / "val" / "test"
        img_size_global: Global 尺度（正方形）
        img_size_mid:    Mid 尺度（正方形），同时也是 fusion 输出的基准尺寸
        patch_size_local: Local patch 尺度（在 mid 上裁剪）
        patches_per_image: 每张图裁多少个 Local patch
        """
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.img_size_global = img_size_global
        self.img_size_mid = img_size_mid
        self.patch_size = patch_size_local
        self.patches_per_image = patches_per_image
        self.use_augmentation = use_augmentation

        base_dir = os.path.join(root_dir, split)
        self.images_dir = os.path.join(base_dir, "images")
        self.ex_dir = os.path.join(base_dir, "EX")
        self.he_dir = os.path.join(base_dir, "HE")
        self.ma_dir = os.path.join(base_dir, "MA")
        self.se_dir = os.path.join(base_dir, "SE")
        self.vessel_dir = os.path.join(base_dir, "vessel")  # Stage0 生成

        img_names = [f for f in os.listdir(self.images_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".bmp"))]
        img_names.sort()
        self.ids = [os.path.splitext(n)[0] for n in img_names]

    def __len__(self):
        return len(self.ids)

    def _load_lesion_mask(self, mask_dir, img_id, lesion_suffix, shape):
        """
        同时兼容两种命名方式：
        1) DDR:   mask_dir / img_id + ".tif"
        2) IDRiD: mask_dir / img_id + f"_{lesion_suffix}.tif"
           例如: IDRiD_01_EX.tif, IDRiD_01_HE.tif 等

        lesion_suffix: "EX" / "HE" / "MA" / "SE"
        shape: (H, W)，用于 resize 或全 0 占位
        """
        # Pattern 1: DDR 风格: IDRiD_01.tif
        path1 = os.path.join(mask_dir, img_id + ".tif")
        if os.path.exists(path1):
            return _load_mask_gray(path1, shape=shape)

        # Pattern 2: IDRiD 风格: IDRiD_01_EX.tif
        path2 = os.path.join(mask_dir, f"{img_id}_{lesion_suffix}.tif")
        if os.path.exists(path2):
            return _load_mask_gray(path2, shape=shape)

        # 如果你担心有其他扩展名，可以再兜底扫描一次
        for ext in [".png", ".jpg", ".jpeg", ".bmp"]:
            p = os.path.join(mask_dir, f"{img_id}_{lesion_suffix}{ext}")
            if os.path.exists(p):
                return _load_mask_gray(p, shape=shape)

        # 都没找到就返回全 0（保持当前 _load_mask_gray 的语义）
        return np.zeros(shape, dtype=np.uint8)

    def _build_multi_scale(self, img, mask_4c, vessel):
        """
        以 mid 尺度为基准：
            1. 先把原图 / mask / vessel resize 到 (Hm, Wm)
            2. 再从 mid derive global / local
        img: HxWx3
        mask_4c: HxWx4
        vessel: HxW (0/255 or 0/1)
        """
        Hm = Wm = self.img_size_mid
        Hg = Wg = self.img_size_global
        Hl = Wl = self.patch_size

        # 1) resize 到 mid 尺度
        img_mid = _resize_image(img, (Hm, Wm))                   # Hm x Wm x 3
        mask_mid = _resize_mask_multi(mask_4c, (Hm, Wm))         # Hm x Wm x 4

        if vessel.ndim == 2:
            vessel_mid = cv2.resize(vessel, (Wm, Hm),
                                    interpolation=cv2.INTER_NEAREST)
        else:
            # 万一是 HxWx1
            vessel_mid = cv2.resize(vessel[:, :, 0], (Wm, Hm),
                                    interpolation=cv2.INTER_NEAREST)
        vessel_mid = (vessel_mid > 0).astype(np.uint8)  # 0/1

        # 2) global = mid 再 resize
        img_global = _resize_image(img_mid, (Hg, Wg))
        mask_global = _resize_mask_multi(mask_mid, (Hg, Wg))

        # 3) Local patch 在 mid 上裁剪
        local_patches = []
        local_tops = []
        local_lefts = []
        local_heights = []
        local_widths = []

        # 中心 patch 先固定一个，剩下随机
        center_y = Hm // 2 - Hl // 2
        center_x = Wm // 2 - Wl // 2
        center_y = max(0, min(center_y, Hm - Hl))
        center_x = max(0, min(center_x, Wm - Wl))

        coords = [(center_y, center_x)]

        # 随机 patch（简单版本：在全图均匀随机）
        for _ in range(self.patches_per_image - 1):
            y0 = np.random.randint(0, max(1, Hm - Hl + 1))
            x0 = np.random.randint(0, max(1, Wm - Wl + 1))
            coords.append((y0, x0))

        for (y0, x0) in coords:
            y1 = y0 + Hl
            x1 = x0 + Wl
            y1 = min(y1, Hm)
            x1 = min(x1, Wm)
            y0 = y1 - Hl
            x0 = x1 - Wl

            patch_img = img_mid[y0:y1, x0:x1, :]   # Hl x Wl x 3
            local_patches.append(patch_img)
            local_tops.append(y0)
            local_lefts.append(x0)
            local_heights.append(Hl)
            local_widths.append(Wl)

        local_patches = np.stack(local_patches, axis=0)  # K x Hl x Wl x 3
        local_tops = np.array(local_tops, dtype=np.int64)
        local_lefts = np.array(local_lefts, dtype=np.int64)
        local_heights = np.array(local_heights, dtype=np.int64)
        local_widths = np.array(local_widths, dtype=np.int64)

        return (img_global, mask_global,
                img_mid, mask_mid,
                local_patches,
                vessel_mid,
                local_tops, local_lefts, local_heights, local_widths)

    def _random_flip_rotate(self, img, mask, vessel):
        """
        img: HxWx3
        mask: HxWxC
        vessel: HxW
        简单几何增强（只在 mid 尺度上做一次）
        """
        # 随机水平翻转
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()
            vessel = np.flip(vessel, axis=1).copy()

        # 随机垂直翻转
        if np.random.rand() < 0.5:
            img = np.flip(img, axis=0).copy()
            mask = np.flip(mask, axis=0).copy()
            vessel = np.flip(vessel, axis=0).copy()

        # 随机 90° 旋转
        k = np.random.randint(0, 4)
        if k > 0:
            img = np.rot90(img, k, axes=(0, 1)).copy()
            mask = np.rot90(mask, k, axes=(0, 1)).copy()
            vessel = np.rot90(vessel, k, axes=(0, 1)).copy()

        return img, mask, vessel

    def __getitem__(self, idx):
        img_id = self.ids[idx]

        # 1) 读原图
        img_path = os.path.join(self.images_dir, img_id + ".jpg")
        if not os.path.exists(img_path):
            # 兼容 .png/.tif
            for ext in [".png", ".tif", ".bmp", ".jpeg"]:
                p = os.path.join(self.images_dir, img_id + ext)
                if os.path.exists(p):
                    img_path = p
                    break
        img = _load_image_rgb(img_path)

        H0, W0, _ = img.shape

        # 2) 读四类病灶 mask（原尺寸）
        mask_ex = self._load_lesion_mask(self.ex_dir, img_id, "EX", (H0, W0))
        mask_he = self._load_lesion_mask(self.he_dir, img_id, "HE", (H0, W0))
        mask_ma = self._load_lesion_mask(self.ma_dir, img_id, "MA", (H0, W0))
        mask_se = self._load_lesion_mask(self.se_dir, img_id, "SE", (H0, W0))

        # 通道顺序约定 [EX, HE, MA, SE]
        mask_4c = np.stack([mask_ex, mask_he, mask_ma, mask_se], axis=-1)  # HxWx4

        # 3) 读 Stage0 生成的 vessel 伪标签（原尺寸）
        vessel_path = os.path.join(self.vessel_dir, img_id + ".png")
        if not os.path.exists(vessel_path):
            # 如果没跑 Stage0，可以用全 0 占位，但建议你一定先跑 Stage0
            vessel = np.zeros((H0, W0), dtype=np.uint8)
        else:
            vessel = cv2.imread(vessel_path, cv2.IMREAD_GRAYSCALE)
            if vessel is None:
                vessel = np.zeros((H0, W0), dtype=np.uint8)

        # 4) 构建多尺度（以 mid 为基准）
        (img_global, mask_global,
         img_mid, mask_mid,
         local_patches,
         vessel_mid,
         local_tops, local_lefts, local_heights, local_widths) = self._build_multi_scale(
            img, mask_4c, vessel
        )

        # 5) 在 mid 尺度上做一次几何增强（train 时）
        if self.split == "train" and self.use_augmentation:
            img_mid, mask_mid, vessel_mid = self._random_flip_rotate(
                img_mid, mask_mid, vessel_mid
            )
            # global/local 基于增强后的 mid 再重建更严谨，
            # 这里简单起见：global 从增强后的 mid 再缩放
            Hm, Wm, _ = img_mid.shape
            img_global = _resize_image(img_mid, (self.img_size_global, self.img_size_global))
            mask_global = _resize_mask_multi(mask_mid, (self.img_size_global, self.img_size_global))

            # local patch 重新裁剪一次，与增强后的 mid 对齐
            (img_global, mask_global,
             img_mid, mask_mid,
             local_patches,
             vessel_mid,
             local_tops, local_lefts, local_heights, local_widths) = self._build_multi_scale(
                img_mid, mask_mid, vessel_mid
            )

        # 6) 转 Tensor + 归一化
        # img_global/mid/local: HxWx3 -> 3xHxW, float32, 0-1 -> 标准化
        def to_tensor_img(img_np):
            img_f = img_np.astype(np.float32) / 255.0
            img_chw = np.transpose(img_f, (2, 0, 1))  # 3xHxW
            img_t = torch.from_numpy(img_chw)
            # ImageNet 标准化
            for c in range(3):
                img_t[c] = (img_t[c] - IMG_MEAN[c]) / IMG_STD[c]
            return img_t

        img_global_t = to_tensor_img(img_global)
        img_mid_t = to_tensor_img(img_mid)

        K = local_patches.shape[0]
        img_local_t = torch.stack([to_tensor_img(local_patches[k]) for k in range(K)], dim=0)  # Kx3xHlxWl

        # mask: HxWxC -> CxHxW (0/1)
        def to_tensor_mask(mask_np):
            if mask_np.ndim == 2:
                mask_np = mask_np[:, :, None]
            mask_chw = np.transpose(mask_np, (2, 0, 1)).astype(np.float32)
            return torch.from_numpy(mask_chw)

        mask_global_t = to_tensor_mask(mask_global)
        mask_mid_t = to_tensor_mask(mask_mid)
        vessel_mid_t = torch.from_numpy(vessel_mid.astype(np.float32)[None, ...])  # 1xHm xWm

        sample = {
            "img_global": img_global_t,
            "img_mid": img_mid_t,
            "img_local": img_local_t,  # Kx3xHlxWl

            "mask_global": mask_global_t,  # 4xHg xWg
            "mask_mid": mask_mid_t,        # 4xHm xWm
            "vessel_mid": vessel_mid_t,    # 1xHm xWm

            "local_top": torch.from_numpy(local_tops),
            "local_left": torch.from_numpy(local_lefts),
            "local_height": torch.from_numpy(local_heights),
            "local_width": torch.from_numpy(local_widths),

            "id": img_id,
        }
        return sample


def ddr_multiscale_collate_fn(batch):
    """
    batch: list[dict] from DDRMultiScaleDataset.__getitem__
    """
    B = len(batch)

    # 1) stack global/mid/masks/vessel
    img_global = torch.stack([b["img_global"] for b in batch], dim=0)
    img_mid    = torch.stack([b["img_mid"] for b in batch], dim=0)

    mask_global = torch.stack([b["mask_global"] for b in batch], dim=0)
    mask_mid    = torch.stack([b["mask_mid"] for b in batch], dim=0)
    vessel_mid  = torch.stack([b["vessel_mid"] for b in batch], dim=0)

    # 2) local patches 展平为 (B*K,3,Hl,Wl)
    local_patches_list = []
    batch_indices_list = []
    top_list = []
    left_list = []
    height_list = []
    width_list = []

    for b_idx, sample in enumerate(batch):
        img_local = sample["img_local"]  # Kx3xHlxWl
        K = img_local.shape[0]
        local_patches_list.append(img_local)

        batch_indices_list.append(torch.full((K,), b_idx, dtype=torch.long))
        top_list.append(sample["local_top"].long())
        left_list.append(sample["local_left"].long())
        height_list.append(sample["local_height"].long())
        width_list.append(sample["local_width"].long())

    img_local = torch.cat(local_patches_list, dim=0)  # (B*K,3,Hl,Wl)
    batch_indices = torch.cat(batch_indices_list, dim=0)
    local_top = torch.cat(top_list, dim=0)
    local_left = torch.cat(left_list, dim=0)
    local_height = torch.cat(height_list, dim=0)
    local_width = torch.cat(width_list, dim=0)

    ids = [b["id"] for b in batch]

    return {
        "img_global": img_global,
        "img_mid": img_mid,
        "img_local": img_local,

        "mask_global": mask_global,
        "mask_mid": mask_mid,
        # masks_local 可以不传，compute_multiscale_loss 会自动用 mid mask 插值
        # "mask_local": ...,

        "vessel_mid": vessel_mid,

        "local_batch_indices": batch_indices,
        "local_top": local_top,
        "local_left": local_left,
        "local_height": local_height,
        "local_width": local_width,

        "ids": ids,
    }
