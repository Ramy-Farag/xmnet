def get_folder_path(args):
    """Build a run label from the requested tasks and attention variant."""
    parts = ["MMANet" if args.mmanet else "XMNet" if args.xmnet else "Original"]
    if args.maskguided:
        parts.append("mask_guided")
    if args.cls_included:
        parts.append("Classification")
    if args.seg_included:
        parts.extend(["Segmentation", "Unet" if args.unet else "Unet3Plus"])
    return "_".join(parts)


def iou_binary(preds, labels, EMPTY=1e-9):
    """Return batch intersection over union. Two empty masks score one."""
    preds, labels = preds.bool(), labels.bool()
    intersection = (preds & labels).float().sum()
    union = (preds | labels).float().sum()
    return ((intersection + EMPTY) / (union + EMPTY)).item()
