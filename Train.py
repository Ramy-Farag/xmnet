"""Train the image classifier, the vein decoder, or both with a shared encoder."""

import argparse
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from backboneModels import STAGES, XMNET
from leafvein2 import Leafvein
from utils import get_folder_path, iou_binary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("data"),
        help="Directory containing dataset folders",
    )
    parser.add_argument(
        "--dataset",
        choices=["soybean_1_1", "soybean_2_1", "btf", "hainan_leaf"],
        default="soybean_2_1",
        help="Dataset folder",
    )
    parser.add_argument(
        "--num_classes", type=int, default=200, help="Number of class labels"
    )
    parser.add_argument(
        "--backbone_class",
        choices=sorted(STAGES),
        default="densenet161",
        help="Torchvision encoder",
    )
    parser.add_argument(
        "--cls_included",
        action="store_true",
        help="Optimize classification cross-entropy",
    )
    parser.add_argument(
        "--seg_included", action="store_true", help="Optimize binary mask loss"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--xmnet",
        action="store_true",
        help="Learn spatial attention from channel mean and maximum",
    )
    mode.add_argument("--mmanet", action="store_true", help="Use mean attention")
    parser.add_argument(
        "--maskguided",
        action="store_true",
        help="Add attention supervision from the masks",
    )
    parser.add_argument(
        "--unet",
        action="store_true",
        help="Select U-Net instead of the U-Net 3+ decoder",
    )
    parser.add_argument(
        "--freeze_all",
        action="store_true",
        help="Freeze the encoder and classification head during segmentation",
    )
    parser.add_argument(
        "--model_path", type=Path, help="Initialize weights from a trusted checkpoint"
    )
    parser.add_argument(
        "--no_pretrained",
        action="store_true",
        help="Skip the ImageNet weights download",
    )
    parser.add_argument(
        "--lr", default=0.05, type=float, help="Initial SGD learning rate"
    )
    parser.add_argument("--max_epoch", default=150, type=int, help="Training epochs")
    parser.add_argument(
        "--seg_size",
        default=448,
        type=int,
        help="Square crop size in pixels, divisible by 32",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        help="Images per batch (32 by default, 8 when loading a checkpoint)",
    )
    parser.add_argument(
        "--dataparallel", action="store_true", help="Use DataParallel on CUDA"
    )
    parser.add_argument(
        "--amp", action="store_true", help="Enable mixed precision on CUDA"
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=150,
        help="Optuna trials after classification, 0 to skip XGBoost",
    )
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 8 if args.model_path else 32
    if not (args.cls_included or args.seg_included):
        parser.error("select --cls_included, --seg_included, or both")
    if args.maskguided and not (args.xmnet or args.mmanet):
        parser.error("--maskguided requires --xmnet or --mmanet")
    if args.freeze_all and not args.seg_included:
        parser.error("--freeze_all requires --seg_included")
    if args.seg_size < 32 or args.seg_size % 32:
        parser.error("--seg_size must be a positive multiple of 32")
    if (
        args.batch_size < 1
        or args.max_epoch < 1
        or args.trials < 0
        or args.num_classes < 2
    ):
        parser.error("check batch size, epochs, trial count and class count")
    return args


def build_model(args):
    model = XMNET(
        backbone_name=args.backbone_class,
        num_classes=args.num_classes,
        MANet=args.mmanet,
        XMNET=args.xmnet,
        mask_guided=args.maskguided,
        seg_included=args.seg_included,
        freeze_all=args.freeze_all,
        Unet=args.unet,
        pretrained=not args.no_pretrained and args.model_path is None,
    )
    if args.model_path:
        checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
        # A classification checkpoint has no decoder, center or encoder aliases.
        state = checkpoint.get("net", checkpoint)
        missing, unexpected = model.load_state_dict(state, strict=False)
        required = [
            key
            for key in missing
            if key.startswith(("features.", "classifier.", "attention."))
        ]
        if (
            required
            or unexpected
            or (missing and any(k.startswith("decoder_layers.") for k in state))
        ):
            raise ValueError(
                "The checkpoint and model do not match. Check the backbone, tasks and class count."
            )
    return model


def run_epoch(net, loader, args, device, optimizer=None, scaler=None):
    training = optimizer is not None
    net.train(training)
    if training and args.freeze_all:
        model = net.module if isinstance(net, nn.DataParallel) else net
        model.features.eval()

    total_loss, correct, count, iou = 0.0, 0, 0, 0.0
    with torch.set_grad_enabled(training):
        for images, targets, masks in loader:
            images, targets = images.to(device), targets.to(device)
            if args.maskguided or args.seg_included:
                masks = F.interpolate(
                    masks[:, None].to(device),
                    size=(args.seg_size // 2,) * 2,
                    mode="bilinear",
                    align_corners=False,
                )
            if training:
                optimizer.zero_grad()
            with torch.autocast(
                "cuda", enabled=training and args.amp and device.type == "cuda"
            ):
                outputs, _ = net(images, masks if args.maskguided else None)
                loss = 0.0
                if args.cls_included:
                    loss = loss + F.cross_entropy(outputs["out"], targets)
                if args.seg_included:
                    logits = outputs["Final_seg"]
                    loss = loss + F.binary_cross_entropy_with_logits(logits, masks)
                    iou += iou_binary(logits.detach() > 0, masks)
                if args.maskguided:
                    loss = loss + 0.1 * F.mse_loss(outputs["fg_att"], outputs["mask"])
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.item()
            correct += (outputs["out"].argmax(dim=1) == targets).sum().item()
            count += targets.size(0)
    metrics = {"loss": total_loss / len(loader)}
    if args.cls_included:
        metrics["accuracy"] = correct / count
    if args.seg_included:
        metrics["iou"] = iou / len(loader)
    return metrics


@torch.inference_mode()
def extract_features(net, loader, device):
    net.eval()
    features, labels = [], []
    for images, targets, _ in loader:
        _, pooled = net(images.to(device))
        features.append(pooled.cpu())
        labels.append(targets)
    return torch.cat(features).numpy(), torch.cat(labels).numpy()


def fit_xgboost(net, train, test, args, device, folder):
    """Tune a linear booster on pooled training features. Score the selected fit once."""
    import optuna
    from sklearn.metrics import log_loss
    from xgboost import XGBClassifier

    x_train, y_train = extract_features(
        net, DataLoader(train, batch_size=16, shuffle=True), device
    )
    if not np.array_equal(np.unique(y_train), np.arange(args.num_classes)):
        raise ValueError(
            "XGBoost requires all classes in the training split. Check --num_classes."
        )

    def classifier(params):
        objective = (
            {"objective": "binary:logistic"}
            if args.num_classes == 2
            else {"objective": "multi:softprob", "num_class": args.num_classes}
        )
        return XGBClassifier(
            **objective,
            booster="gblinear",
            random_state=1,
            **params,
        )

    def objective(trial):
        params = {
            key: trial.suggest_float(key, 1e-8, 1.0, log=True)
            for key in ("lambda", "alpha", "eta")
        }
        booster = classifier(params)
        booster.fit(x_train, y_train)
        return log_loss(y_train, booster.predict_proba(x_train))

    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=1)
    )
    study.optimize(objective, n_trials=args.trials)
    booster = classifier(study.best_params)
    booster.fit(x_train, y_train)
    x_test, y_test = extract_features(net, DataLoader(test, batch_size=16), device)
    score = float(booster.score(x_test, y_test))
    booster.get_booster().save_model(folder / "booster.json")
    results = {
        "parameters": study.best_params,
        "train_log_loss": study.best_value,
        "test_accuracy": score,
    }
    (folder / "xgboost.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"XGBoost test accuracy {score:.2%}")


def main(argv=None):
    args = parse_args(argv)
    np.random.seed(1)
    random.seed(1)
    torch.manual_seed(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    crop = [args.seg_size] * 2
    train = Leafvein(args, crop=crop, hflip=True, mode="train")
    test = Leafvein(args, crop=crop, mode="test")
    trainloader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    testloader = DataLoader(test, batch_size=args.batch_size)
    model = build_model(args).to(device)
    net = (
        nn.DataParallel(model) if args.dataparallel and device.type == "cuda" else model
    )
    optimizer = torch.optim.SGD(
        net.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epoch
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")

    name = get_folder_path(args)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = Path("results") / args.backbone_class / name / stamp
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps(vars(args), default=str, indent=2) + "\n"
    )
    checkpoint = Path("checkpoint") / f"{name}_{stamp}.pth"
    checkpoint.parent.mkdir(exist_ok=True)
    print(f"{device} | {len(train)} training and {len(test)} test images | {folder}")

    best_loss = float("inf")
    with (folder / "metrics.csv").open("w", newline="") as handle:
        for epoch in range(args.max_epoch):
            train_metrics = run_epoch(net, trainloader, args, device, optimizer, scaler)
            test_metrics = run_epoch(net, testloader, args, device)
            scheduler.step()
            row = {"epoch": epoch + 1}
            for split, metrics in [("train", train_metrics), ("test", test_metrics)]:
                row.update({f"{split}_{k}": v for k, v in metrics.items()})
            if epoch == 0:
                writer = csv.DictWriter(handle, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            handle.flush()
            print(" | ".join(f"{k} {v:.5g}" for k, v in row.items()))
            if train_metrics["loss"] < best_loss:
                best_loss = train_metrics["loss"]
                torch.save(
                    {
                        "net": model.state_dict(),
                        "epoch": epoch,
                        "Test_acc": test_metrics.get("accuracy", 0) * 100,
                        "test_iou": test_metrics.get("iou", 0) * 100,
                    },
                    checkpoint,
                )
    print(f"Best training loss {best_loss:.5g} | checkpoint {checkpoint}")
    if args.cls_included and args.trials:
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)["net"]
        )
        fit_xgboost(net, train, test, args, device, folder)


if __name__ == "__main__":
    main()
