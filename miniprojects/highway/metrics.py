from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]), dtype=torch.float32)

    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / torch.clamp(union, min=1e-6)


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_labels: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_thr: float = 0.5,
    score_thr: float = 0.5,
) -> Tuple[int, int, int]:
    keep = pred_scores >= score_thr
    pred_boxes = pred_boxes[keep]
    pred_labels = pred_labels[keep]

    matched_gt = set()
    tp, fp = 0, 0

    for i in range(pred_boxes.shape[0]):
        same_label_idx = torch.where(gt_labels == pred_labels[i])[0]
        if same_label_idx.numel() == 0:
            fp += 1
            continue

        ious = box_iou(pred_boxes[i : i + 1], gt_boxes[same_label_idx]).squeeze(0)
        best_iou, best_idx = torch.max(ious, dim=0)
        gt_global_idx = int(same_label_idx[best_idx].item())
        if best_iou.item() >= iou_thr and gt_global_idx not in matched_gt:
            tp += 1
            matched_gt.add(gt_global_idx)
        else:
            fp += 1

    fn = gt_boxes.shape[0] - len(matched_gt)
    return tp, fp, fn


def precision_recall_f1(tp: int, fp: int, fn: int) -> Tuple[float, float, float]:
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return precision, recall, f1


def compute_map50(
    outputs: List[Dict[str, torch.Tensor]],
    targets: List[Dict[str, torch.Tensor]],
    num_classes: int,
    iou_thr: float = 0.5,
) -> float:
    per_class_preds = defaultdict(list)
    per_class_gts = defaultdict(int)

    for img_idx, (out, tgt) in enumerate(zip(outputs, targets)):
        gt_boxes = tgt["boxes"].cpu()
        gt_labels = tgt["labels"].cpu()
        for c in range(1, num_classes):
            per_class_gts[c] += int((gt_labels == c).sum().item())

        boxes = out["boxes"].cpu()
        labels = out["labels"].cpu()
        scores = out["scores"].cpu()
        for i in range(boxes.shape[0]):
            c = int(labels[i].item())
            per_class_preds[c].append((img_idx, float(scores[i].item()), boxes[i]))

    ap_list = []
    for c in range(1, num_classes):
        preds = sorted(per_class_preds[c], key=lambda x: x[1], reverse=True)
        n_gt = per_class_gts[c]
        if n_gt == 0:
            continue

        used = set()
        tps, fps = [], []
        for img_idx, _score, pbox in preds:
            gt_boxes = targets[img_idx]["boxes"].cpu()
            gt_labels = targets[img_idx]["labels"].cpu()
            idx = torch.where(gt_labels == c)[0]
            if idx.numel() == 0:
                tps.append(0)
                fps.append(1)
                continue

            ious = box_iou(pbox.unsqueeze(0), gt_boxes[idx]).squeeze(0)
            best_iou, best_local = torch.max(ious, dim=0)
            best_gt = int(idx[best_local].item())
            key = (img_idx, best_gt)
            if best_iou.item() >= iou_thr and key not in used:
                used.add(key)
                tps.append(1)
                fps.append(0)
            else:
                tps.append(0)
                fps.append(1)

        tps = torch.tensor(tps).cumsum(0)
        fps = torch.tensor(fps).cumsum(0)
        recalls = tps / max(n_gt, 1)
        precisions = tps / torch.clamp(tps + fps, min=1e-9)

        ap = 0.0
        prev_recall = 0.0
        for p, r in zip(precisions, recalls):
            r_val = float(r.item())
            p_val = float(p.item())
            ap += p_val * max(r_val - prev_recall, 0.0)
            prev_recall = r_val
        ap_list.append(ap)

    if not ap_list:
        return 0.0
    return float(sum(ap_list) / len(ap_list))
