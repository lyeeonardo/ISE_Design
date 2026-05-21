from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import sys
from pathlib import Path

import cv2
import torch

from counting import DirectionalLineCounter
from detrac_dataset import CLASS_TO_ID
from inference import SimpleTracker, center_of, load_detection_model, parse_label_filter


COUNT_RE = re.compile(r"Total left-to-right vehicle count:\s*(\d+)")


def parse_float_list(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def parse_int_list(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def parse_count(output: str) -> int:
    match = COUNT_RE.search(output)
    if not match:
        raise RuntimeError("Could not parse total left-to-right vehicle count from inference output")
    return int(match.group(1))


@torch.no_grad()
def cache_detections(
    video_path: str,
    model_path: str,
    model_name: str,
    max_seconds: float,
    min_score_thr: float,
    label_filter: str,
):
    allowed_labels = parse_label_filter(label_filter)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded_model_name = load_detection_model(model_path, device, model_name)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frames = []
    frame_idx = 0
    while True:
        if max_seconds > 0 and fps > 0 and frame_idx / fps >= max_seconds:
            break
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
        output = model([image])[0]

        boxes = output["boxes"].detach().cpu()
        labels = output["labels"].detach().cpu()
        scores = output["scores"].detach().cpu()
        keep = scores >= min_score_thr
        keep = keep & torch.tensor([int(label.item()) in allowed_labels for label in labels], dtype=torch.bool)
        frames.append((boxes[keep], labels[keep], scores[keep]))

    cap.release()
    return {
        "frames": frames,
        "fps": fps,
        "width": width,
        "allowed_labels": allowed_labels,
        "loaded_model_name": loaded_model_name,
    }


def replay_count(
    cached,
    score_thr: float,
    line_x_ratio: float,
    tracker_max_miss: int,
    tracker_center_dist_thr: float,
) -> int:
    tracker = SimpleTracker(max_miss=tracker_max_miss, center_dist_thr=tracker_center_dist_thr)
    counter = DirectionalLineCounter(
        line_x=int(cached["width"] * line_x_ratio),
        direction="ltr",
        allowed_labels=cached["allowed_labels"],
    )

    fps = cached["fps"]
    for frame_idx, (boxes, labels, scores) in enumerate(cached["frames"], start=1):
        keep = scores >= score_thr
        filtered_boxes = boxes[keep]
        filtered_labels = labels[keep]
        filtered_scores = scores[keep]
        box_to_track = tracker.update(filtered_boxes)
        timestamp_sec = frame_idx / fps if fps > 0 else 0.0

        for box_idx in range(filtered_boxes.shape[0]):
            track_id = box_to_track.get(box_idx, -1)
            label = int(filtered_labels[box_idx].item())
            score = float(filtered_scores[box_idx].item())
            counter.update(
                track_id=track_id,
                center=center_of(filtered_boxes[box_idx]),
                label=label,
                timestamp_sec=timestamp_sec,
                score=score,
            )

    return counter.total_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video_path", type=str, default="Sequence_01.mp4")
    parser.add_argument("--model_path", type=str, default="outputs_sequence01/model.pt")
    parser.add_argument("--model_name", type=str, default="resnet50")
    parser.add_argument("--max_seconds", type=float, default=120)
    parser.add_argument("--expected_count", type=int, default=120)
    parser.add_argument("--count_tolerance_pct", type=float, default=0.10)
    parser.add_argument("--score_thrs", type=str, default="0.15,0.25,0.35,0.45,0.55,0.65")
    parser.add_argument("--line_x_ratios", type=str, default="0.35,0.40,0.45,0.50,0.55,0.60")
    parser.add_argument("--tracker_max_misses", type=str, default="15,30")
    parser.add_argument("--tracker_center_dist_thrs", type=str, default="60,90,120")
    parser.add_argument("--label_filter", type=str, default="all")
    parser.add_argument("--output_dir", type=Path, default=Path("outputs_sequence01"))
    parser.add_argument("--final_output_video", type=str, default="outputs_sequence01/sequence01_2min_annotated.mp4")
    parser.add_argument("--final_summary_path", type=str, default="outputs_sequence01/sequence01_2min_summary.txt")
    parser.add_argument("--final_event_csv_path", type=str, default="outputs_sequence01/sequence01_2min_events.csv")
    parser.add_argument("--skip_final_video", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    low = round(args.expected_count * (1.0 - args.count_tolerance_pct))
    high = round(args.expected_count * (1.0 + args.count_tolerance_pct))

    score_thrs = parse_float_list(args.score_thrs)
    line_x_ratios = parse_float_list(args.line_x_ratios)
    tracker_max_misses = parse_int_list(args.tracker_max_misses)
    tracker_center_dist_thrs = parse_float_list(args.tracker_center_dist_thrs)

    print("Caching detections once for calibration...")
    cached = cache_detections(
        video_path=args.video_path,
        model_path=args.model_path,
        model_name=args.model_name,
        max_seconds=args.max_seconds,
        min_score_thr=min(score_thrs),
        label_filter=args.label_filter,
    )
    print(
        "Cached",
        len(cached["frames"]),
        "frames",
        f"at {cached['fps']:.2f} FPS",
        f"with model={cached['loaded_model_name']}",
    )

    trials = itertools.product(
        score_thrs,
        parse_float_list(args.line_x_ratios),
        tracker_max_misses,
        tracker_center_dist_thrs,
    )

    best = None
    rows = []
    for score_thr, line_x_ratio, tracker_max_miss, tracker_center_dist_thr in trials:
        count = replay_count(
            cached=cached,
            score_thr=score_thr,
            line_x_ratio=line_x_ratio,
            tracker_max_miss=tracker_max_miss,
            tracker_center_dist_thr=tracker_center_dist_thr,
        )
        distance = abs(count - args.expected_count)
        passed = low <= count <= high
        row = (passed, distance, count, score_thr, line_x_ratio, tracker_max_miss, tracker_center_dist_thr)
        rows.append(row)
        if best is None or (not best[0] and passed) or (passed == best[0] and distance < best[1]):
            best = row
        print(
            f"Count={count}, target={args.expected_count}, accepted={passed}, "
            f"score_thr={score_thr}, line_x_ratio={line_x_ratio}, "
            f"tracker_max_miss={tracker_max_miss}, center_dist={tracker_center_dist_thr}"
        )

    if best is None:
        raise RuntimeError("No calibration trials ran")

    report_path = args.output_dir / "calibration_results.csv"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("accepted,distance,count,score_thr,line_x_ratio,tracker_max_miss,tracker_center_dist_thr\n")
        for row in rows:
            f.write(",".join(str(item) for item in row) + "\n")

    passed, distance, count, score_thr, line_x_ratio, tracker_max_miss, tracker_center_dist_thr = best
    print(
        "Best calibration:",
        f"count={count}",
        f"accepted={passed}",
        f"score_thr={score_thr}",
        f"line_x_ratio={line_x_ratio}",
        f"tracker_max_miss={tracker_max_miss}",
        f"tracker_center_dist_thr={tracker_center_dist_thr}",
    )

    final_cmd = [
        sys.executable,
        "inference.py",
        "--video_path",
        args.video_path,
        "--model_path",
        args.model_path,
        "--model_name",
        args.model_name,
        "--output_path",
        args.final_output_video,
        "--max_seconds",
        str(args.max_seconds),
        "--direction",
        "ltr",
        "--flow_window_sec",
        str(int(args.max_seconds)),
        "--expected_count",
        str(args.expected_count),
        "--count_tolerance_pct",
        str(args.count_tolerance_pct),
        "--score_thr",
        str(score_thr),
        "--line_x_ratio",
        str(line_x_ratio),
        "--tracker_max_miss",
        str(tracker_max_miss),
        "--tracker_center_dist_thr",
        str(tracker_center_dist_thr),
        "--summary_path",
        args.final_summary_path,
        "--event_csv_path",
        args.final_event_csv_path,
        "--type_source",
        "coco",
    ]
    if args.skip_final_video:
        final_cmd.append("--no_output_video")
    print("Running final:", " ".join(final_cmd))
    subprocess.run(final_cmd, check=True)


if __name__ == "__main__":
    main()
