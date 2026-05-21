from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from checkpoint_utils import split_checkpoint
from detrac_dataset import CLASS_TO_ID, UADetracDataset, collate_fn
from metrics import compute_map50, match_predictions, precision_recall_f1
from modeling import build_model


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True)
    parser.add_argument("--xml_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="small", choices=["small", "resnet50"])
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--max_frames", type=int, default=0, help="Use first N frames for quick debug. 0 = all.")
    args = parser.parse_args()

    dataset = UADetracDataset(Path(args.image_dir), Path(args.xml_path))
    if args.max_frames > 0:
        dataset.frame_ids = sorted(dataset.frame_ids)[: args.max_frames]
        if len(dataset.frame_ids) == 0:
            raise ValueError("No frames available after max_frames filtering.")
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    state_dict, model_name, checkpoint_class_to_id = split_checkpoint(checkpoint, args.model_name)
    if checkpoint_class_to_id is not None and checkpoint_class_to_id != CLASS_TO_ID:
        raise ValueError(f"Checkpoint class map does not match this project: {checkpoint_class_to_id}")

    model = build_model(num_classes=len(CLASS_TO_ID) + 1, model_name=model_name)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    total_tp, total_fp, total_fn = 0, 0, 0
    all_outputs = []
    all_targets = []

    for images, targets in tqdm(loader, desc="Testing"):
        outputs = model([img.to(device) for img in images])
        outputs_cpu = [{k: v.detach().cpu() for k, v in o.items()} for o in outputs]

        for out, tgt in zip(outputs_cpu, targets):
            tp, fp, fn = match_predictions(
                out["boxes"],
                out["labels"],
                out["scores"],
                tgt["boxes"],
                tgt["labels"],
                iou_thr=0.5,
                score_thr=0.5,
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn

        all_outputs.extend(outputs_cpu)
        all_targets.extend(targets)

    precision, recall, f1 = precision_recall_f1(total_tp, total_fp, total_fn)
    map50 = compute_map50(all_outputs, all_targets, num_classes, iou_thr=0.5)

    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"mAP@0.5:   {map50:.4f}")


if __name__ == "__main__":
    main()
