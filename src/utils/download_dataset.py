"""
Download the first N images from a specified split of the
hotosm/vhr-building-segmentation HuggingFace dataset.

Images and their corresponding masks are saved as PNG files in the
specified output directory.
"""

import io
import logging
import pyarrow.parquet as pq

from PIL import Image
from pathlib import Path
from typing import Literal

from huggingface_hub import HfFileSystem


DATASET_PATH = "hf://datasets/hotosm/vhr-building-segmentation/data"
VALID_SPLITS = ("train", "test", "validation")

logger = logging.getLogger(__name__)


def download_images(
    num_images: int = 10,
    split: Literal["train", "test", "validation"] = "test",
    output_dir: str = "./downloaded_images",
    dataset_path: str = DATASET_PATH,
) -> None:
    """
    Download the first N images and masks from a given split of the
    HuggingFace dataset and save them as PNG files.

    ---------
    Arguments
    ---------
    num_images : int
        Number of images to download (default: 10).
    split : str
        Dataset split to download from. One of "train", "test", or
        "validation" (default: "test").
    output_dir : str
        Directory to save the downloaded images and masks
        (default: ./downloaded_images).
    dataset_path : str
        HuggingFace dataset path using hf:// protocol.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split '{split}'. Must be one of {VALID_SPLITS}")

    output_path = Path(output_dir)
    images_dir = output_path / "images"
    masks_dir = output_path / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    # Connect to HuggingFace filesystem
    hf_fs = HfFileSystem()

    # Find parquet files for the requested split
    all_files = [f["name"] for f in hf_fs.ls(dataset_path)]
    split_files = sorted(
        [f for f in all_files if split in f and f.endswith(".parquet")]
    )

    if not split_files:
        logger.error("No %s parquet files found at %s", split, dataset_path)
        return

    logger.info("Found %d %s parquet file(s)", len(split_files), split)

    downloaded = 0

    for parquet_file in split_files:
        if downloaded >= num_images:
            break

        logger.info("Reading from: %s", parquet_file)

        # Read the parquet file via HfFileSystem
        with hf_fs.open(parquet_file, "rb") as f:
            table = pq.read_table(f)

        # Iterate over rows in the parquet table
        for row_idx in range(table.num_rows):
            if downloaded >= num_images:
                break

            # Extract image
            img_data = table.column("image")[row_idx].as_py()
            if isinstance(img_data, dict) and "bytes" in img_data:
                image = Image.open(io.BytesIO(img_data["bytes"])).convert("RGB")
            else:
                logger.warning("Unexpected image format at row %d, skipping", row_idx)
                continue

            # Extract mask
            mask_data = table.column("mask")[row_idx].as_py()
            if isinstance(mask_data, dict) and "bytes" in mask_data:
                mask = Image.open(io.BytesIO(mask_data["bytes"])).convert("L")
            else:
                logger.warning("Unexpected mask format at row %d, skipping", row_idx)
                continue

            # Save image and mask
            img_filename = f"{split}_{downloaded:04d}.png"
            mask_filename = f"{split}_{downloaded:04d}_mask.png"

            image.save(images_dir / img_filename)
            mask.save(masks_dir / mask_filename)

            downloaded += 1
            logger.info("Downloaded %d/%d: %s", downloaded, num_images, img_filename)

    logger.info(
        "Done. Downloaded %d images to %s", downloaded, str(output_path.resolve())
    )
    return
