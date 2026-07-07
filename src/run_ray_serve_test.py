"""
Entrypoint script to send images to the deployed Ray Serve model
and save inference results.

Usage:
    python run_send_request.py --input-dir ./downloaded_images/images \
                               --output-dir ./inference_results \
                               --endpoint http://localhost:8000/predict
"""

import argparse
import logging

from utils.test_ray_serve import send_requests


def main():
    """Parse arguments and send inference requests."""
    parser = argparse.ArgumentParser(
        description="Send images to the Ray Serve model and save predictions"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing input images",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./inference_results",
        help="Directory to save predicted masks (default: ./inference_results)",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default="http://localhost:8000/predict",
        help="Ray Serve prediction endpoint URL (default: http://localhost:8000/predict)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    send_requests(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        endpoint=args.endpoint,
    )
    return


if __name__ == "__main__":
    main()
