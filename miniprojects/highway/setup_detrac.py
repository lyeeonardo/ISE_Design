from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path


DETRAC_URL = "https://zenodo.org/api/records/14030107/files/UA-DETRAC.zip/content"
DETRAC_MD5 = "7c95672c6de412888df774b7a3d1e11f"
HF_TRAIN_URL = "https://huggingface.co/datasets/abhineet123/ua_detrac/resolve/main/ua_detrac_training_set.zip"
HF_TRAIN_SHA256 = "7045ffc28bb247248e2c16f8329c7131751fe1135bc96e327aef8816508ffaf9"


def md5sum(path: Path, chunk_size: int = 1024 * 1024 * 16) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256sum(path: Path, chunk_size: int = 1024 * 1024 * 16) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, attempts: int = 3):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            downloaded = tmp_path.stat().st_size if tmp_path.exists() else 0
            headers = {"Range": f"bytes={downloaded}-"} if downloaded else {}
            request = urllib.request.Request(url, headers=headers)

            with urllib.request.urlopen(request, timeout=120) as response:
                status = getattr(response, "status", 200)
                mode = "ab" if downloaded and status == 206 else "wb"
                if mode == "wb":
                    downloaded = 0

                total_header = response.headers.get("Content-Length")
                total = int(total_header) + downloaded if total_header else 0
                next_report = downloaded
                with tmp_path.open(mode) as f:
                    while True:
                        chunk = response.read(1024 * 1024 * 8)
                        if not chunk:
                            break
                        f.write(chunk)
                        downloaded += len(chunk)
                        if downloaded >= next_report:
                            if total:
                                print(f"Downloaded {downloaded / 1e9:.2f} / {total / 1e9:.2f} GB")
                            else:
                                print(f"Downloaded {downloaded / 1e9:.2f} GB")
                            next_report = downloaded + 500_000_000

            tmp_path.replace(destination)
            return
        except Exception as exc:
            last_error = exc
            print(f"Download attempt {attempt}/{attempts} failed: {exc}")
    raise RuntimeError(f"Download failed after {attempts} attempts") from last_error


def extract_zip(archive: Path, extract_dir: Path):
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / ".ua_detrac_extract_complete"
    if marker.exists():
        print(f"Using existing extraction: {extract_dir}")
        return

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extract_dir)
    marker.write_text("ok\n", encoding="utf-8")


def find_xml_root(extract_dir: Path) -> Path:
    parents = Counter(path.parent for path in extract_dir.rglob("MVI_*.xml"))
    if not parents:
        raise RuntimeError(f"No MVI_*.xml files found under {extract_dir}")
    return parents.most_common(1)[0][0]


def find_csv_root(extract_dir: Path) -> Path:
    parents = Counter(path.parent.parent for path in extract_dir.glob("detrac_*_MVI_*/annotations.csv"))
    if not parents:
        raise RuntimeError(f"No detrac_*_MVI_*/annotations.csv files found under {extract_dir}")
    return parents.most_common(1)[0][0]


def find_images_root(extract_dir: Path) -> Path:
    parents: Counter[Path] = Counter()
    for path in extract_dir.rglob("MVI_*"):
        if not path.is_dir():
            continue
        try:
            has_frames = any(path.glob("img*.jpg"))
        except OSError:
            has_frames = False
        if has_frames:
            parents[path.parent] += 1

    if not parents:
        raise RuntimeError(f"No MVI_* folders containing img*.jpg files found under {extract_dir}")
    return parents.most_common(1)[0][0]


def ensure_repo_link(source: Path, link_path: Path):
    source = source.resolve()
    if link_path.is_symlink():
        if link_path.resolve() == source:
            print(f"Link already exists: {link_path} -> {source}")
            return
        link_path.unlink()

    if link_path.exists():
        if link_path.resolve() == source:
            return
        raise RuntimeError(f"{link_path} already exists and is not the expected link target")

    try:
        link_path.symlink_to(source, target_is_directory=True)
        print(f"Created link: {link_path} -> {source}")
    except OSError:
        shutil.copytree(source, link_path)
        print(f"Copied dataset folder: {source} -> {link_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["auto", "zenodo", "hf"], default="auto")
    parser.add_argument("--data_dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, default=None)
    parser.add_argument("--url", type=str, default="")
    parser.add_argument("--expected_md5", type=str, default="")
    parser.add_argument("--expected_sha256", type=str, default="")
    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    args = parser.parse_args()

    source = args.source
    if source == "auto":
        source = "zenodo"

    if args.url:
        url = args.url
    elif source == "hf":
        url = HF_TRAIN_URL
    else:
        url = DETRAC_URL

    archive = args.archive
    if archive is None:
        archive = args.data_dir / ("ua_detrac_training_set.zip" if source == "hf" else "UA-DETRAC.zip")

    expected_md5 = args.expected_md5 or (DETRAC_MD5 if source == "zenodo" else "")
    expected_sha256 = args.expected_sha256 or (HF_TRAIN_SHA256 if source == "hf" else "")
    extract_dir = args.data_dir / archive.stem

    if not args.skip_download and not archive.exists():
        try:
            download(url, archive)
        except Exception:
            if args.source != "auto":
                raise
            print("Zenodo download failed; falling back to Hugging Face training archive.")
            source = "hf"
            url = HF_TRAIN_URL
            archive = args.data_dir / "ua_detrac_training_set.zip"
            expected_md5 = ""
            expected_sha256 = HF_TRAIN_SHA256
            extract_dir = args.data_dir / archive.stem
            download(url, archive)
    elif archive.exists():
        print(f"Using existing archive: {archive}")
    else:
        raise FileNotFoundError(f"Archive not found with --skip_download: {archive}")

    if expected_md5:
        actual_md5 = md5sum(archive)
        if actual_md5 != expected_md5:
            raise RuntimeError(f"MD5 mismatch for {archive}: expected {expected_md5}, got {actual_md5}")
        print(f"MD5 verified: {actual_md5}")
    if expected_sha256:
        actual_sha256 = sha256sum(archive)
        if actual_sha256 != expected_sha256:
            raise RuntimeError(f"SHA256 mismatch for {archive}: expected {expected_sha256}, got {actual_sha256}")
        print(f"SHA256 verified: {actual_sha256}")

    marker = extract_dir / ".ua_detrac_extract_complete"
    if args.force_extract and marker.exists():
        marker.unlink()
    extract_zip(archive, extract_dir)

    try:
        xml_root = find_xml_root(extract_dir)
        images_root = find_images_root(extract_dir)
        print(f"Detected XML root: {xml_root}")
        print(f"Detected images root: {images_root}")

        ensure_repo_link(xml_root, Path("DETRAC-Train-Annotations-XML"))
        ensure_repo_link(images_root, Path("DETRAC-Images"))

        xml_count = len(list(Path("DETRAC-Train-Annotations-XML").glob("MVI_*.xml")))
        seq_count = len([path for path in Path("DETRAC-Images").glob("MVI_*") if path.is_dir()])
        print(f"Ready: {xml_count} XML files, {seq_count} image sequences")
    except RuntimeError as exc:
        csv_root = find_csv_root(extract_dir)
        print(exc)
        print(f"Detected HF CSV root: {csv_root}")
        ensure_repo_link(csv_root, Path("DETRAC-Images"))
        seq_count = len(list(Path("DETRAC-Images").glob("detrac_*_MVI_*")))
        print(f"Ready for --dataset_format csv: {seq_count} CSV/image sequences")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    main()
