# Usage: python3 data/prepare_val_set.py --num 13 --mode random --seed 42 --require-sr --lr-size 64 --hr-size 256
# 从训练集中划分验证集

import argparse
from pathlib import Path
import shutil
import random
from typing import List, Set


def collect_basenames(dir_path: Path, ext: str) -> Set[str]:
    if not dir_path.exists():
        return set()
    return {
        p.stem
        for p in dir_path.iterdir()
        if p.is_file() and p.suffix.lower() == ext.lower()
    }


def select_basenames(basenames: List[str], num: int, mode: str, seed: int) -> List[str]:
    if len(basenames) == 0:
        return []
    if mode == "random":
        rnd = random.Random(seed)
        # If requested num exceeds available, cap it
        n = min(num, len(basenames))
        return rnd.sample(basenames, n)
    else:  # first
        return basenames[: min(num, len(basenames))]


def ensure_dirs(dirs: List[Path]):
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def copy_file(src: Path, dst: Path, overwrite: bool):
    if dst.exists():
        if not overwrite:
            return
        else:
            # Replace existing file
            dst.unlink()
    shutil.copy2(src, dst)


def prepare_val_set(
    train_root: Path,
    val_root: Path,
    num: int,
    mode: str,
    seed: int,
    ext: str,
    dry_run: bool,
    overwrite: bool,
    require_sr: bool,
    lr_size: int,
    hr_size: int,
):
    # Derive subdir names based on requested scales
    hr_subdir = f"hr_{hr_size}"
    lr_subdir = f"lr_{lr_size}"
    sr_subdir = f"sr_{lr_size}_{hr_size}"

    # Source subdirs
    hr_src = train_root / hr_subdir
    lr_src = train_root / lr_subdir
    sr_src = train_root / sr_subdir

    # Dest subdirs
    hr_dst = val_root / hr_subdir
    lr_dst = val_root / lr_subdir
    sr_dst = val_root / sr_subdir

    # Validate source
    for p in [hr_src, lr_src] + ([sr_src] if require_sr else []):
        if not p.exists():
            raise FileNotFoundError(f"Source folder not found: {p}")

    # Collect basenames for intersection
    hr_names = collect_basenames(hr_src, ext)
    lr_names = collect_basenames(lr_src, ext)
    if require_sr:
        sr_names = collect_basenames(sr_src, ext)
        common = sorted(list(hr_names & lr_names & sr_names))
    else:
        common = sorted(list(hr_names & lr_names))

    if len(common) == 0:
        raise RuntimeError("No common basenames found across required folders.")

    selected = select_basenames(common, num, mode, seed)

    # Create destination directories
    ensure_dirs([hr_dst, lr_dst] + ([sr_dst] if require_sr else []))

    # Copy
    copied = 0
    for stem in selected:
        hr_src_file = hr_src / f"{stem}{ext}"
        lr_src_file = lr_src / f"{stem}{ext}"
        if require_sr:
            sr_src_file = sr_src / f"{stem}{ext}"

        hr_dst_file = hr_dst / f"{stem}{ext}"
        lr_dst_file = lr_dst / f"{stem}{ext}"
        if require_sr:
            sr_dst_file = sr_dst / f"{stem}{ext}"

        # Safety: ensure sources exist
        if not (
            hr_src_file.exists()
            and lr_src_file.exists()
            and (sr_src_file.exists() if require_sr else True)
        ):
            # Skip incomplete triplets
            continue

        if not dry_run:
            copy_file(hr_src_file, hr_dst_file, overwrite)
            copy_file(lr_src_file, lr_dst_file, overwrite)
            if require_sr:
                copy_file(sr_src_file, sr_dst_file, overwrite)

        copied += 1

    return copied, len(common)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare validation set by copying matched LR/HR/SR files from training root."
    )
    parser.add_argument(
        "--train-root",
        type=str,
        default=None,
        help="Source training root. Default: dataset/Train_{lr_size}_{hr_size}",
    )
    parser.add_argument(
        "--val-root",
        type=str,
        default=None,
        help="Destination validation root. Default: dataset/val_{lr_size}_{hr_size}",
    )
    parser.add_argument(
        "--lr-size",
        type=int,
        default=64,
        help="LR patch size used for folder naming (e.g., 32 or 64)",
    )
    parser.add_argument(
        "--hr-size",
        type=int,
        default=256,
        help="HR patch size used for folder naming (e.g., 256)",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=13,
        help="Number of matched samples to copy",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["random", "first"],
        default="random",
        help="Selection mode: random or first",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed when mode=random",
    )
    parser.add_argument(
        "--ext",
        type=str,
        default=".tif",
        help="File extension to match (including dot)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="If set, do not copy, only report counts",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="If set, overwrite files in destination",
    )
    parser.add_argument(
        "--require-sr",
        action="store_true",
        help="Require SR folder and include SR files in matching/copying",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    train_root = (
        Path(args.train_root)
        if args.train_root
        else Path(f"dataset/Train_{args.lr_size}_{args.hr_size}")
    )
    val_root = (
        Path(args.val_root)
        if args.val_root
        else Path(f"dataset/val_{args.lr_size}_{args.hr_size}")
    )

    copied, common = prepare_val_set(
        train_root=train_root,
        val_root=val_root,
        num=args.num,
        mode=args.mode,
        seed=args.seed,
        ext=args.ext,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        require_sr=args.require_sr,
        lr_size=args.lr_size,
        hr_size=args.hr_size,
    )

    print(
        f"Found {common} common basenames. Selected and {'would ' if args.dry_run else ''}copied {copied} samples to '{val_root}'."
    )


if __name__ == "__main__":
    main()
