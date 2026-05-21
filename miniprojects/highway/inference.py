from __future__ import annotations

import argparse
import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import cv2
import torch
import torchvision

from checkpoint_utils import split_checkpoint
from counting import CountEvent, DirectionalLineCounter, TrackClassVotes
from detrac_dataset import CLASS_TO_ID, ID_TO_CLASS
from metrics import box_iou
from modeling import build_model


COCO_VEHICLE_LABEL_TO_PROJECT_LABEL = {
    3: CLASS_TO_ID["car"],
    4: CLASS_TO_ID["others"],
    6: CLASS_TO_ID["bus"],
    8: CLASS_TO_ID["others"],
}


class SimpleTracker:
    def __init__(self, iou_thr: float = 0.3, max_miss: int = 20, center_dist_thr: float = 80.0):
        self.iou_thr = iou_thr
        self.max_miss = max_miss
        self.center_dist_thr = center_dist_thr
        self.tracks: Dict[int, Dict] = {}
        self.next_id = 1

    def update(self, boxes: torch.Tensor):
        box_to_track = {}
        active_ids = list(self.tracks.keys())
        prev_ids = set(active_ids)
        assigned_boxes = set()
        assigned_tracks = set()

        if active_ids and boxes.numel() > 0:
            track_boxes = torch.tensor([self.tracks[t]["box"] for t in active_ids], dtype=torch.float32)
            ious = box_iou(boxes, track_boxes)
            candidates = []
            for box_idx in range(ious.shape[0]):
                for track_idx in range(ious.shape[1]):
                    iou = float(ious[box_idx, track_idx].item())
                    if iou >= self.iou_thr:
                        candidates.append((iou, box_idx, active_ids[track_idx]))

            for _iou, box_idx, track_id in sorted(candidates, reverse=True):
                if box_idx in assigned_boxes or track_id in assigned_tracks:
                    continue
                assigned_boxes.add(box_idx)
                assigned_tracks.add(track_id)
                box_to_track[box_idx] = track_id

        unmatched_boxes = [idx for idx in range(boxes.shape[0]) if idx not in assigned_boxes]
        unmatched_tracks = [tid for tid in active_ids if tid not in assigned_tracks]
        center_candidates = []
        for box_idx in unmatched_boxes:
            box_center = center_of(boxes[box_idx])
            for track_id in unmatched_tracks:
                track_center = self.tracks[track_id].get("center")
                if track_center is None:
                    track_center = center_of(torch.tensor(self.tracks[track_id]["box"], dtype=torch.float32))
                dist = ((box_center[0] - track_center[0]) ** 2 + (box_center[1] - track_center[1]) ** 2) ** 0.5
                if dist <= self.center_dist_thr:
                    center_candidates.append((dist, box_idx, track_id))

        for _dist, box_idx, track_id in sorted(center_candidates):
            if box_idx in assigned_boxes or track_id in assigned_tracks:
                continue
            assigned_boxes.add(box_idx)
            assigned_tracks.add(track_id)
            box_to_track[box_idx] = track_id

        for b in range(boxes.shape[0]):
            if b in box_to_track:
                tid = box_to_track[b]
            else:
                tid = self.next_id
                self.next_id += 1
                box_to_track[b] = tid
            self.tracks[tid] = {"box": boxes[b].tolist(), "center": center_of(boxes[b]), "miss": 0}

        for tid in prev_ids:
            if tid not in assigned_tracks:
                self.tracks[tid]["miss"] += 1
                if self.tracks[tid]["miss"] > self.max_miss:
                    self.tracks.pop(tid)

        return box_to_track


def center_of(box: torch.Tensor) -> Tuple[float, float]:
    x1, y1, x2, y2 = box.tolist()
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def format_hhmmss(total_seconds: float) -> str:
    sec = int(max(total_seconds, 0))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def parse_label_filter(label_filter: str) -> set[int]:
    value = label_filter.strip().lower()
    if value in {"", "all", "*"}:
        return set(CLASS_TO_ID.values())

    labels = set()
    for raw_token in value.split(","):
        token = raw_token.strip().lower()
        if not token:
            continue
        if token.isdigit():
            label_id = int(token)
            if label_id not in ID_TO_CLASS:
                raise ValueError(f"Unknown label id in --label_filter: {label_id}")
            labels.add(label_id)
            continue
        if token not in CLASS_TO_ID:
            valid = ", ".join(sorted(CLASS_TO_ID))
            raise ValueError(f"Unknown label name in --label_filter: {token}. Valid labels: {valid}")
        labels.add(CLASS_TO_ID[token])

    if not labels:
        raise ValueError("--label_filter did not include any valid labels")
    return labels


def direction_label(direction: str) -> str:
    return "left-to-right" if direction == "ltr" else "right-to-left"


def format_type_counts(counts_by_label: dict[int, int]) -> list[str]:
    lines = ["Per-type left-to-right vehicle counts:"]
    for label_id in sorted(ID_TO_CLASS):
        lines.append(f"  {ID_TO_CLASS[label_id]}: {counts_by_label.get(label_id, 0)}")
    return lines


def load_detection_model(model_path: str, device: torch.device, fallback_model_name: str):
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    state_dict, model_name, checkpoint_class_to_id = split_checkpoint(checkpoint, fallback_model_name)
    if checkpoint_class_to_id is not None and checkpoint_class_to_id != CLASS_TO_ID:
        raise ValueError(f"Checkpoint class map does not match this project: {checkpoint_class_to_id}")

    model = build_model(num_classes=len(CLASS_TO_ID) + 1, model_name=model_name)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, model_name


def build_coco_type_model(device: torch.device):
    model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_320_fpn(weights="DEFAULT")
    model.to(device)
    model.eval()
    return model


def match_coco_types(
    boxes: torch.Tensor,
    coco_output: dict[str, torch.Tensor],
    score_thr: float,
    iou_thr: float,
) -> dict[int, tuple[int, float]]:
    coco_boxes = coco_output["boxes"].detach().cpu()
    coco_labels = coco_output["labels"].detach().cpu()
    coco_scores = coco_output["scores"].detach().cpu()
    keep = torch.tensor(
        [
            int(label.item()) in COCO_VEHICLE_LABEL_TO_PROJECT_LABEL and float(score.item()) >= score_thr
            for label, score in zip(coco_labels, coco_scores)
        ],
        dtype=torch.bool,
    )
    coco_boxes = coco_boxes[keep]
    coco_labels = coco_labels[keep]
    coco_scores = coco_scores[keep]
    if boxes.numel() == 0 or coco_boxes.numel() == 0:
        return {}

    ious = box_iou(boxes, coco_boxes)
    matches: dict[int, tuple[int, float]] = {}
    for box_idx in range(ious.shape[0]):
        best_iou, best_j = torch.max(ious[box_idx], dim=0)
        if float(best_iou.item()) < iou_thr:
            continue
        coco_label = int(coco_labels[int(best_j.item())].item())
        project_label = COCO_VEHICLE_LABEL_TO_PROJECT_LABEL[coco_label]
        matches[box_idx] = (project_label, float(coco_scores[int(best_j.item())].item()))
    return matches


def write_event_csv(event_csv_path: str, events: list[CountEvent]):
    if not event_csv_path:
        return

    path = Path(event_csv_path)
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "timestamp_sec",
                "track_id",
                "class",
                "label",
                "score",
                "center_x",
                "center_y",
                "line_x",
                "direction",
            ],
        )
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "timestamp_sec": f"{event.timestamp_sec:.3f}",
                    "track_id": event.track_id,
                    "class": ID_TO_CLASS.get(event.label, "others"),
                    "label": event.label,
                    "score": "" if event.score is None else f"{event.score:.4f}",
                    "center_x": f"{event.center_x:.2f}",
                    "center_y": f"{event.center_y:.2f}",
                    "line_x": f"{event.line_x:.2f}",
                    "direction": event.direction,
                }
            )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="small", choices=["small", "resnet50"])
    parser.add_argument("--output_path", type=str, default="annotated_output.mp4")
    parser.add_argument("--no_output_video", action="store_true", help="Skip writing annotated video for faster sweeps.")
    parser.add_argument("--score_thr", type=float, default=0.5)
    parser.add_argument("--flow_window_sec", type=int, default=60)
    parser.add_argument("--max_seconds", type=float, default=0.0, help="Process only the first N seconds. 0 = full video.")
    parser.add_argument("--direction", type=str, default="ltr", choices=["ltr", "rtl"])
    parser.add_argument("--line_x_ratio", type=float, default=0.5, help="Vertical count line as a ratio of frame width.")
    parser.add_argument(
        "--label_filter",
        type=str,
        default="all",
        help="Comma-separated class names or ids to count/draw. Use 'all' for car,bus,van,others.",
    )
    parser.add_argument("--event_csv_path", type=str, default="", help="Optional path to save count events as CSV.")
    parser.add_argument("--type_source", type=str, default="detector", choices=["detector", "coco"])
    parser.add_argument("--type_score_thr", type=float, default=0.35)
    parser.add_argument("--type_iou_thr", type=float, default=0.3)
    parser.add_argument("--expected_count", type=int, default=0, help="Optional expected total count for acceptance check.")
    parser.add_argument("--count_tolerance_pct", type=float, default=0.10, help="Tolerance for --expected_count.")
    parser.add_argument("--tracker_iou_thr", type=float, default=0.3)
    parser.add_argument("--tracker_max_miss", type=int, default=15)
    parser.add_argument("--tracker_center_dist_thr", type=float, default=80.0)
    parser.add_argument("--show", action="store_true", help="Show real-time monitoring window.")
    parser.add_argument("--summary_path", type=str, default="", help="Optional path to save run summary text.")
    args = parser.parse_args()

    if not 0.0 <= args.line_x_ratio <= 1.0:
        raise ValueError("--line_x_ratio must be between 0.0 and 1.0")
    if args.count_tolerance_pct < 0:
        raise ValueError("--count_tolerance_pct must be non-negative")

    allowed_labels = parse_label_filter(args.label_filter)
    counted_direction = direction_label(args.direction)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded_model_name = load_detection_model(args.model_path, device, args.model_name)
    type_model = build_coco_type_model(device) if args.type_source == "coco" else None

    cap = cv2.VideoCapture(args.video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    render_output = not args.no_output_video or args.show
    if not args.no_output_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        output_path = Path(args.output_path)
        if output_path.parent != Path("."):
            output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Cannot open output video writer: {args.output_path}")

    tracker = SimpleTracker(
        iou_thr=args.tracker_iou_thr,
        max_miss=args.tracker_max_miss,
        center_dist_thr=args.tracker_center_dist_thr,
    )
    line_x = int(width * args.line_x_ratio)
    counter = DirectionalLineCounter(line_x=line_x, direction=args.direction, allowed_labels=allowed_labels)
    class_votes = TrackClassVotes()

    pass_events = deque()
    count_events: list[CountEvent] = []

    max_load = 0
    max_flow_in_window = 0

    frame_idx = 0
    start_dt = datetime.now()
    t_start = time.perf_counter()
    while True:
        if args.max_seconds > 0 and fps > 0 and frame_idx / fps >= args.max_seconds:
            break

        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1
        sec_now = frame_idx / fps

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0) / 255.0
        image_for_model = image[0].to(device)
        output = model([image_for_model])[0]
        coco_output = None
        if type_model is not None:
            coco_output = type_model([image_for_model])[0]

        boxes = output["boxes"].detach().cpu()
        labels = output["labels"].detach().cpu()
        scores = output["scores"].detach().cpu()
        keep = scores >= args.score_thr
        keep = keep & torch.tensor([int(label.item()) in allowed_labels for label in labels], dtype=torch.bool)
        boxes = boxes[keep]
        labels = labels[keep]
        scores = scores[keep]
        coco_type_matches = {}
        if coco_output is not None:
            coco_type_matches = match_coco_types(
                boxes=boxes,
                coco_output=coco_output,
                score_thr=args.type_score_thr,
                iou_thr=args.type_iou_thr,
            )

        max_load = max(max_load, int(boxes.shape[0]))
        box_to_track = tracker.update(boxes)

        for i in range(boxes.shape[0]):
            box = boxes[i]
            label = int(labels[i].item())
            score = float(scores[i].item())
            x1, y1, x2, y2 = [int(v) for v in box.tolist()]
            track_id = box_to_track.get(i, -1)
            type_label, type_score = coco_type_matches.get(i, (label, score))
            class_votes.update(track_id=track_id, label=type_label, score=type_score)
            counted_label = class_votes.best_label(track_id=track_id, fallback_label=label)

            center = center_of(box)
            event = counter.update(track_id=track_id, center=center, label=counted_label, timestamp_sec=sec_now, score=score)
            if event is not None:
                count_events.append(event)
                pass_events.append(sec_now)

            if render_output:
                cls_name = ID_TO_CLASS.get(counted_label, "others")
                text = f"{cls_name} {score:.2f} ID:{track_id}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
                cv2.putText(frame, text, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

        while pass_events and sec_now - pass_events[0] > args.flow_window_sec:
            pass_events.popleft()
        flow_now = len(pass_events)
        max_flow_in_window = max(max_flow_in_window, flow_now)

        if render_output:
            cv2.line(frame, (line_x, 0), (line_x, height), (0, 0, 255), 2)
            cv2.putText(frame, f"Current load: {boxes.shape[0]}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 255, 255), 2)
            cv2.putText(frame, f"Max load: {max_load}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 255, 255), 2)
            cv2.putText(
                frame,
                f"{counted_direction.title()} count: {counter.total_count}",
                (20, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (30, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                f"Flow in {args.flow_window_sec}s: {flow_now} (max: {max_flow_in_window})",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (30, 255, 255),
                2,
            )

        if writer is not None:
            writer.write(frame)
        if args.show:
            cv2.imshow("Real-time Traffic Monitoring", frame)
            # Press q to stop early.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("Stopped by user (pressed q).")
                break

    cap.release()
    if writer is not None:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed_sec = time.perf_counter() - t_start
    end_dt = datetime.now()
    processed_frames = frame_idx
    video_duration_sec = processed_frames / fps if fps > 0 else 0.0
    avg_infer_fps = processed_frames / elapsed_sec if elapsed_sec > 0 else 0.0
    realtime_x = video_duration_sec / elapsed_sec if elapsed_sec > 0 else 0.0
    label_names = ", ".join(ID_TO_CLASS[label] for label in sorted(allowed_labels))
    total_count_label = f"Total {counted_direction} vehicle count"
    type_count_lines = format_type_counts(counter.counts_by_label)
    acceptance_lines = []
    if args.expected_count > 0:
        tolerance = args.expected_count * args.count_tolerance_pct
        lower_count = int(round(args.expected_count - tolerance))
        upper_count = int(round(args.expected_count + tolerance))
        status = "PASS" if lower_count <= counter.total_count <= upper_count else "FAIL"
        acceptance_lines = [
            f"Expected count: {args.expected_count}",
            f"Accepted count range: {lower_count}-{upper_count}",
            f"Count acceptance: {status}",
        ]

    summary_lines = [
        "=== Inference Summary ===",
        f"Processed frames: {processed_frames}",
        f"Video duration: {video_duration_sec:.2f} sec",
        f"Max seconds limit: {args.max_seconds if args.max_seconds > 0 else 'full video'}",
        f"Wall-clock time: {elapsed_sec:.2f} sec",
        f"Total runtime (HH:MM:SS): {format_hhmmss(elapsed_sec)}",
        f"Started at: {start_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Finished at: {end_dt.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model: {loaded_model_name}",
        f"Type source: {args.type_source}",
        f"Average processing speed: {avg_infer_fps:.2f} FPS",
        f"Real-time factor: {realtime_x:.2f}x",
        f"Direction: {counted_direction}",
        f"Vertical count line x: {line_x} ({args.line_x_ratio:.3f} of width)",
        f"Counted labels: {label_names}",
        f"{total_count_label}: {counter.total_count}",
        *type_count_lines,
        *acceptance_lines,
        f"Maximum road load (single-frame max vehicles): {max_load}",
        f"Maximum traffic flow in {args.flow_window_sec}s window: {max_flow_in_window}",
        f"Output video: {'disabled' if args.no_output_video else args.output_path}",
    ]
    if args.event_csv_path:
        summary_lines.append(f"Event CSV: {args.event_csv_path}")

    if args.no_output_video:
        print("Annotated video disabled")
    else:
        print(f"Saved annotated video to: {args.output_path}")
    print(f"{total_count_label}: {counter.total_count}")
    print("\n".join(type_count_lines))
    for line in acceptance_lines:
        print(line)
    print(f"Maximum road load (single-frame max vehicles): {max_load}")
    print(f"Maximum traffic flow in {args.flow_window_sec}s window: {max_flow_in_window}")
    print("\n".join(summary_lines))

    if args.summary_path:
        summary_path = Path(args.summary_path)
        if summary_path.parent != Path("."):
            summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines) + "\n")
        print(f"Saved summary to: {args.summary_path}")

    write_event_csv(args.event_csv_path, count_events)
    if args.event_csv_path:
        print(f"Saved event CSV to: {args.event_csv_path}")


if __name__ == "__main__":
    main()
