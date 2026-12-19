"""Dataset adapter for the numeric image IDs and one-based labels used by MGANet."""

import pickle
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F


class Leafvein(Dataset):
    """Read a split and apply matching geometric transforms to the image and mask."""

    def __init__(
        self,
        args,
        crop=None,
        hflip=None,
        vflip=None,
        rotate=None,
        erase=None,
        mode="train",
    ):
        root = Path(args.data_dir) / args.dataset
        self.mode = mode
        self.crop = crop
        self.hflip = hflip
        self.vflip = vflip
        self.erase = erase
        self.rotate = rotate
        self.mask_dir = root / "l2_mask"
        self.need_mask = getattr(args, "seg_included", True) or getattr(
            args, "maskguided", False
        )
        self.num_classes = args.num_classes
        # Only use a trusted source for the original dataset's pickled label file.
        with (root / "labels.pkl").open("rb") as handle:
            self.label = pickle.load(handle)
        self.img_files = sorted(
            path
            for path in (root / mode).iterdir()
            if path.is_file()
            and path.suffix.lower()
            in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        )
        if not self.img_files:
            raise ValueError(f"No images in {root / mode}")
        self.transforms = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __getitem__(self, idx):
        path = self.img_files[idx]
        image_id = int(path.stem)
        label = int(self.label[image_id]) - 1
        if not 0 <= label < self.num_classes:
            raise ValueError(f"Label outside 1..{self.num_classes} for {path.name}")
        with Image.open(path) as image:
            img = image.convert("RGB")
        if self.need_mask:
            with Image.open(self.mask_dir / f"{image_id}.png") as source:
                if source.size != img.size or len(source.getbands()) != 1:
                    raise ValueError(
                        f"Expected a single-channel mask matching {path.name}"
                    )
                mask = source.copy()
        else:
            # Keep the same batch structure when no masks are needed.
            mask = Image.new("L", img.size)

        if self.hflip and random.random() < 0.5:
            img, mask = F.hflip(img), F.hflip(mask)
        if self.vflip and random.random() < 0.5:
            img, mask = F.vflip(img), F.vflip(mask)
        img = self.transforms(img)
        mask = torch.from_numpy((np.asarray(mask) > 0).astype(np.float32))

        if self.crop:
            height, width = self.crop
            pad_h = max(0, height - img.shape[1])
            pad_w = max(0, width - img.shape[2])
            pad = (0, pad_w, 0, pad_h)
            img = torch.nn.functional.pad(img, pad)
            mask = torch.nn.functional.pad(mask, pad)
            dh, dw = img.shape[1] - height, img.shape[2] - width
            if self.mode == "train":
                i, j = random.randint(0, dh), random.randint(0, dw)
            else:
                i, j = dh // 2, dw // 2
            img = img[:, i : i + height, j : j + width]
            mask = mask[i : i + height, j : j + width]
        if self.mode == "train" and self.erase and random.random() < 0.5:
            i, j, h, w, v = transforms.RandomErasing.get_params(
                img, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=[0.0]
            )
            img = F.erase(img, i, j, h, w, v)
            mask = F.erase(mask.unsqueeze(0), i, j, h, w, v)[0]
        return img, label, mask

    def __len__(self):
        return len(self.img_files)
