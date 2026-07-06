"""
Entrypoint script to download images from the HuggingFace test set.

Usage:
    python run_dataset_downloader.py --num-images 10 --output-dir ./downloaded_images
"""

import argparse
import logging

from utils.download_dataset import download_images, DATASET_PATH, VALID_SPLITS


def main():
    """Parse arguments and run the download."""
    parser = argparse.ArgumentParser(
        description="Download first N images from a HuggingFace dataset split"
    )
    parser.add_argument(
        "--num-images",
        type=int,
        default=10,
        help="Number of images to download (default: 10)",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=VALID_SPLITS,
        help="Dataset split to download from (default: test)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./downloaded_images",
        help="Output directory for images and masks (default: ./downloaded_images)",
    )
    parser.add_argument(
        "--dataset-path",
        type=str,
        default=DATASET_PATH,
        help="HuggingFace dataset path (default: hotosm/vhr-building-segmentation)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    download_images(
        num_images=args.num_images,
        split=args.split,
        output_dir=args.output_dir,
        dataset_path=args.dataset_path,
    )
    return


if __name__ == "__main__":
    main()
