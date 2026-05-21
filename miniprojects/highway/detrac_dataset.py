from __future__ import annotations

import xml.etree.ElementTree as ET
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import torch
from torch.utils.data import Dataset


CLASS_TO_ID = {
    "car": 1,
    "bus": 2,
    "van": 3,
    "others": 4,
}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}


def collate_fn(batch):
    return tuple(zip(*batch))


def parse_detrac_xml(xml_path: Path) -> Dict[int, List[Tuple[int, float, float, float, float]]]:
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    frames: Dict[int, List[Tuple[int, float, float, float, float]]] = {}
    for frame in root.findall(".//frame"):
        fid = int(frame.get("num"))
        target_list = frame.find("target_list")
        if target_list is None:
            continue

        boxes = []
        for target in target_list.findall("target"):
            attr = target.find("attribute")
            box = target.find("box")
            if attr is None or box is None:
                continue

            label_name = attr.get("vehicle_type", "others").lower()
            label = CLASS_TO_ID.get(label_name, CLASS_TO_ID["others"])

            left = float(box.get("left", "0"))
            top = float(box.get("top", "0"))
            width = float(box.get("width", "0"))
            height = float(box.get("height", "0"))
            x2 = left + width
            y2 = top + height
            boxes.append((label, left, top, x2, y2))

        if boxes:
            frames[fid] = boxes

    return frames


class UADetracDataset(Dataset):
    def __init__(self, image_dir: Path, xml_path: Path, frame_ids: List[int] | None = None):
        self.image_dir = Path(image_dir)
        self.frames = parse_detrac_xml(Path(xml_path))
        all_ids = sorted(self.frames.keys())
        self.frame_ids = frame_ids if frame_ids is not None else all_ids

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, index: int):
        fid = self.frame_ids[index]
        image_path = self.image_dir / f"img{fid:05d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        for label, x1, y1, x2, y2 in self.frames[fid]:
            boxes.append([x1, y1, x2, y2])
            labels.append(label)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([fid], dtype=torch.int64),
        }

        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, target


def find_sequence_image_dir(images_root: Path, sequence_name: str) -> Path | None:
    """Finds a sequence folder that contains imgXXXXX.jpg frames."""
    images_root = Path(images_root)
    direct = images_root / sequence_name
    if direct.exists() and direct.is_dir():
        return direct

    candidates = list(images_root.glob(f"**/{sequence_name}"))
    for c in candidates:
        if c.is_dir():
            return c
    return None


class UADetracMultiSequenceDataset(Dataset):
    def __init__(
        self,
        annotations_dir: Path,
        images_root: Path,
        max_sequences: int = 0,
        max_frames_per_sequence: int = 0,
        sequence_filter: List[str] | None = None,
    ):
        self.annotations_dir = Path(annotations_dir)
        self.images_root = Path(images_root)
        self.samples: List[Tuple[Path, int, List[Tuple[int, float, float, float, float]]]] = []

        xml_files = sorted(self.annotations_dir.glob("**/MVI_*.xml"))
        if sequence_filter:
            seq_set = set(sequence_filter)
            xml_files = [p for p in xml_files if p.stem in seq_set]
        if max_sequences > 0:
            xml_files = xml_files[:max_sequences]

        for xml_path in xml_files:
            seq_name = xml_path.stem
            image_dir = find_sequence_image_dir(self.images_root, seq_name)
            if image_dir is None:
                continue

            frames = parse_detrac_xml(xml_path)
            frame_ids = sorted(frames.keys())
            if max_frames_per_sequence > 0:
                frame_ids = frame_ids[:max_frames_per_sequence]

            for fid in frame_ids:
                self.samples.append((image_dir, fid, frames[fid]))

        if len(self.samples) == 0:
            raise ValueError(
                "No training samples found. Check annotations_dir/images_root and extracted MVI_* frame folders."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_dir, fid, frame_boxes = self.samples[index]
        image_path = image_dir / f"img{fid:05d}.jpg"
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        for label, x1, y1, x2, y2 in frame_boxes:
            boxes.append([x1, y1, x2, y2])
            labels.append(label)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([fid], dtype=torch.int64),
        }
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, target


class HfDetracCsvDataset(Dataset):
    def __init__(
        self,
        root: Path,
        max_sequences: int = 0,
        max_frames_per_sequence: int = 0,
    ):
        self.root = Path(root)
        self.samples: List[Tuple[Path, List[Tuple[int, float, float, float, float]]]] = []

        sequence_dirs = sorted(path for path in self.root.glob("detrac_*_MVI_*") if path.is_dir())
        if max_sequences > 0:
            sequence_dirs = sequence_dirs[:max_sequences]

        for sequence_dir in sequence_dirs:
            csv_path = sequence_dir / "annotations.csv"
            if not csv_path.exists():
                continue

            frames: Dict[str, List[Tuple[int, float, float, float, float]]] = {}
            with csv_path.open(newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row.get("class", "").strip().lower() != "vehicle":
                        continue
                    filename = row.get("filename", "").strip()
                    if not filename:
                        continue

                    x1 = float(row["xmin"])
                    y1 = float(row["ymin"])
                    x2 = float(row["xmax"])
                    y2 = float(row["ymax"])
                    if x2 <= x1 or y2 <= y1:
                        continue

                    frames.setdefault(filename, []).append((CLASS_TO_ID["car"], x1, y1, x2, y2))

            filenames = sorted(frames)
            if max_frames_per_sequence > 0:
                filenames = filenames[:max_frames_per_sequence]
            for filename in filenames:
                image_path = sequence_dir / filename
                if image_path.exists() and frames[filename]:
                    self.samples.append((image_path, frames[filename]))

        if len(self.samples) == 0:
            raise ValueError(f"No CSV training samples found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, frame_boxes = self.samples[index]
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        boxes = []
        labels = []
        for label, x1, y1, x2, y2 in frame_boxes:
            boxes.append([x1, y1, x2, y2])
            labels.append(label)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([index], dtype=torch.int64),
        }
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        return image, target
