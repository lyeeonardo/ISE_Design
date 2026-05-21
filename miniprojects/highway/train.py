from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from checkpoint_utils import make_checkpoint
from detrac_dataset import CLASS_TO_ID, HfDetracCsvDataset, UADetracMultiSequenceDataset, collate_fn
from metrics import match_predictions, precision_recall_f1
from modeling import build_model


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def split_indices(total_size: int, val_ratio: float, seed: int):
    idxs = list(range(total_size))
    random.Random(seed).shuffle(idxs)
    split = int(total_size * (1 - val_ratio))
    train_idx = idxs[:split]
    val_idx = idxs[split:]
    if len(val_idx) == 0:
        val_idx = train_idx[:1]
    if len(train_idx) == 0:
        train_idx = val_idx[:1]
    return train_idx, val_idx


def build_dataset(args):
    annotations_dir = Path(args.annotations_dir)
    images_root = Path(args.images_root)
    dataset_format = args.dataset_format

    if dataset_format == "auto":
        if list(annotations_dir.glob("**/MVI_*.xml")):
            dataset_format = "xml"
        elif list(images_root.glob("detrac_*_MVI_*/annotations.csv")):
            dataset_format = "csv"
        else:
            raise ValueError("Could not auto-detect dataset format. Expected MVI_*.xml or detrac_*_MVI_*/annotations.csv.")

    if dataset_format == "xml":
        return UADetracMultiSequenceDataset(
            annotations_dir=annotations_dir,
            images_root=images_root,
            max_sequences=args.max_sequences,
            max_frames_per_sequence=args.max_frames_per_sequence,
        )

    if dataset_format == "csv":
        return HfDetracCsvDataset(
            root=images_root,
            max_sequences=args.max_sequences,
            max_frames_per_sequence=args.max_frames_per_sequence,
        )

    raise ValueError(f"Unsupported dataset_format: {dataset_format}")


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total_tp, total_fp, total_fn = 0, 0, 0
    for images, targets in tqdm(loader, desc="Validating", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for out, tgt in zip(outputs, targets):
            tp, fp, fn = match_predictions(
                out["boxes"].cpu(),
                out["labels"].cpu(),
                out["scores"].cpu(),
                tgt["boxes"],
                tgt["labels"],
                iou_thr=0.5,
                score_thr=0.5,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

    p, r, f1 = precision_recall_f1(total_tp, total_fp, total_fn)
    return p, r, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations_dir", type=str, required=True, help="Root folder containing MVI_*.xml")
    parser.add_argument("--images_root", type=str, required=True, help="Root folder containing MVI_* image folders")
    parser.add_argument("--dataset_format", type=str, default="auto", choices=["auto", "xml", "csv"])
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--max_sequences", type=int, default=2, help="Use first N sequences for quick debug. 0 = all.")
    parser.add_argument(
        "--max_frames_per_sequence",
        type=int,
        default=100,
        help="Use first N frames per sequence for quick debug. 0 = all.",
    )
    parser.add_argument("--model_name", type=str, default="small", choices=["small", "resnet50"])
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True, help="Use CUDA AMP when available.")
    args = parser.parse_args()

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_dataset = build_dataset(args)
    train_idx, val_idx = split_indices(len(full_dataset), args.val_ratio, args.seed)
    train_dataset = Subset(full_dataset, train_idx)
    val_dataset = Subset(full_dataset, val_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )

    num_classes = len(CLASS_TO_ID) + 1
    model = build_model(num_classes=num_classes, model_name=args.model_name).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.1)
    use_amp = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_losses = []
    val_f1_scores = []
    best_f1 = -1.0

    print(f"Training samples: {len(train_dataset)}, Validation samples: {len(val_dataset)}")
    print(f"Model: {args.model_name}, Device: {device}, AMP: {use_amp}")

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images, targets)
                loss = sum(loss_dict.values())

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        scheduler.step()

        avg_train_loss = running_loss / max(len(train_loader), 1)
        train_losses.append(avg_train_loss)

        _, _, val_f1 = validate(model, val_loader, device)
        val_f1_scores.append(val_f1)

        print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}, val_f1={val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1 = val_f1
            checkpoint = make_checkpoint(
                state_dict=model.state_dict(),
                model_name=args.model_name,
                class_to_id=CLASS_TO_ID,
                epoch=epoch + 1,
                val_f1=val_f1,
            )
            torch.save(checkpoint, output_dir / "model.pt")

    plt.figure(figsize=(7, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "loss_curve.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(val_f1_scores, label="Val F1")
    plt.title("Validation F1 per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("F1")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "val_f1_curve.png")
    plt.close()

    print(f"Best model saved to: {output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
