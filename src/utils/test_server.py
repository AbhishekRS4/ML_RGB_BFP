"""
Send POST requests to the deployed Ray Serve model for all images in a
given directory and save the predicted segmentation masks to an output
directory.

Usage (via entrypoint):
    python run_send_request.py --input-dir ./downloaded_images/images \
                               --output-dir ./inference_results \
                               --endpoint http://localhost:8000/predict
"""

import base64
import logging
from pathlib import Path

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def send_requests(
    input_dir: str,
    output_dir: str = "./inference_results",
    endpoint: str = "http://localhost:8000/predict",
) -> None:
    """
    Send all images in a directory to the Ray Serve endpoint and save
    the returned segmentation masks as PNG files.

    ---------
    Arguments
    ---------
    input_dir : str
        Path to the directory containing input images.
    output_dir : str
        Path to the directory where predicted masks will be saved
        (default: ./inference_results).
    endpoint : str
        URL of the Ray Serve prediction endpoint
        (default: http://localhost:8000/predict).
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.is_dir():
        logger.error("Input directory does not exist: %s", input_dir)
        return

    # Gather image files
    image_files = sorted(
        [
            f
            for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )

    if not image_files:
        logger.error("No image files found in %s", input_dir)
        return

    logger.info("Found %d image(s) in %s", len(image_files), input_dir)

    successful = 0
    failed = 0

    for img_file in image_files:
        logger.info("Sending: %s", img_file.name)

        # Read and encode image as base64
        with open(img_file, "rb") as f:
            img_b64 = base64.b64encode(f.read()).decode("utf-8")

        # Send POST request
        try:
            response = requests.post(
                endpoint,
                json={"image": img_b64},
                timeout=120,
            )
        except requests.exceptions.RequestException as e:
            logger.error("Request failed for %s: %s", img_file.name, str(e))
            failed += 1
            continue

        if response.status_code != 200:
            logger.error(
                "Server returned %d for %s: %s",
                response.status_code,
                img_file.name,
                response.text,
            )
            failed += 1
            continue

        # Parse response and save mask
        result = response.json()
        mask_array = np.array(result["mask"], dtype=np.uint8)

        # Scale binary mask to 0/255 for visibility when saved as image
        mask_image = Image.fromarray(mask_array * 255, mode="L")

        mask_filename = f"{img_file.stem}_pred_mask.png"
        mask_image.save(output_path / mask_filename)

        successful += 1
        logger.info("Saved: %s", mask_filename)

    logger.info(
        "Done. %d/%d succeeded, %d failed. Results saved to %s",
        successful,
        len(image_files),
        failed,
        str(output_path.resolve()),
    )
    return
