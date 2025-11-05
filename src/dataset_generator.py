#!/usr/bin/env python3
import os
from pathlib import Path
from random import Random
from argparse import ArgumentParser
from tqdm import tqdm
import time
from collections import defaultdict
from logger import logger


def create_symlink(src_path: Path, dst_dir: Path):
    """
    Create a symbolic link for a given file in the destination directory.

    :param src_path: Path to the source file.
    :param dst_dir: Directory where the symlink should be created.
    """
    # src = Path(src_path).resolve()
    # dst_dir = Path(dst_dir).resolve()
    dst_dir.mkdir(parents=True, exist_ok=True)

    link_path = dst_dir / src_path.name

    # Remove existing symlink or file if it already exists
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()

    os.symlink(src_path, link_path)

def split_documents(pages: list[Path], ratio: float=0.9):
    # Group pages by document prefix
    docs = defaultdict(list)
    for p in pages:
        doc_uuid = p.name.split("_")[0]
        docs[doc_uuid].append(p)

    # Convert to list of (doc, pages)
    doc_list = list(docs.items())
    # Sort by descending size (greedy often works better)
    doc_list.sort(key=lambda x: len(x[1]), reverse=True)

    total_pages = sum(len(p) for _, p in doc_list)
    target_A = total_pages * ratio

    group_A, group_B = [], []
    count_A = 0

    for _, doc_pages in doc_list:
        # Greedily assign to the group that keeps A closer to target
        if abs((count_A + len(doc_pages)) - target_A) < abs(count_A - target_A):
            group_A.extend(doc_pages)
            count_A += len(doc_pages)
        else:
            group_B.extend(doc_pages)

    return group_A, group_B

def split_and_symlink_files(
    input_dir: Path,
    output_dir_train: Path,
    output_dir_test: Path,
    ratio: float = 0.9,
    seed: int = 42,
    count: int = -1,
    document_aware: bool = False
):
    """
    Split files from a directory into train, test and create symlinks in separate output dirs.

    :param input_dir: Directory to load files from.
    :output_dir_train: Output directory for the train group.
    :output_dir_test: Output directory for the test group.
    :param ratio: Ratio of train-test split
    """

    if not input_dir.is_dir():
        raise NotADirectoryError(f"{input_dir} is not a valid directory")

    files = [f for f in input_dir.iterdir() if f.is_file()]

    if not files:
        logger.warning("No files found in input directory.")
        return

    Random(seed).shuffle(files)
    if count == -1:
        pass
    else:
        files = files[:count]
    
    if document_aware:
        train_files, test_files = split_documents(files, ratio)
    else:
        split_index = int(len(files) * ratio)
        train_files = files[:split_index]
        test_files = files[split_index:]

    logger.info(f"Total files from {input_dir}: {len(files)} | Train: {len(train_files)} | Test: {len(test_files)}")

    # Create symlinks for both groups
    for f in tqdm(train_files, desc="Linking train"):
        create_symlink(f, output_dir_train)
    for f in tqdm(test_files, desc="Linking test"):
        create_symlink(f, output_dir_test)


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Split files from a directory and create symlinks in separate output directories."
    )

    parser.add_argument("input_dir", help="Path to directory containing input files")
    parser.add_argument("output_dir", help="Output directory for first group")
    parser.add_argument("-c", "--class_name", type=str, help="Class name")

    parser.add_argument(
        "--ratio",
        type=float,
        default=0.9,
        help="Split ratio for first group (default: 0.9)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=-1,
        help="Number of files to process. Use -1 for all (default: -1)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir) / Path("_".join([
        time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime()),
        f"{args.ratio:.2}"
    ]))
    print(f"Outputting to: {output_dir.resolve().absolute()}")

    split_and_symlink_files(
        Path(args.input_dir),
        output_dir / "train" / args.class_name,
        output_dir / "test" / args.class_name,
        seed=args.seed,
        count=args.count,
    )
