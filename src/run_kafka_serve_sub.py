"""
Entrypoint script to test the Kafka inference service.

Publishes images to the image topic, waits for predictions on the
prediction topic, and saves them locally.

Usage:
    python run_kafka_serve_test.py \
        --input-dir ./downloaded_images/images \
        --output-dir ./kafka_inference_results \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --pred-topic masks-output
"""

import argparse
import logging

from utils.test_kafka_serve import test_kafka_serve


def main():
    """Parse arguments and run the Kafka serve test."""
    parser = argparse.ArgumentParser(
        description="Test the Kafka inference service by publishing images and consuming predictions"
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Directory containing input images to publish",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./kafka_inference_results",
        help="Directory to save predicted masks (default: ./kafka_inference_results)",
    )
    parser.add_argument(
        "--bootstrap-servers",
        type=str,
        default="localhost:9092",
        help="Kafka bootstrap servers (default: localhost:9092)",
    )
    parser.add_argument(
        "--image-topic",
        type=str,
        default="images-input",
        help="Kafka topic for input images (default: images-input)",
    )
    parser.add_argument(
        "--pred-topic",
        type=str,
        default="masks-output",
        help="Kafka topic for predictions (default: masks-output)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Max time in seconds to wait for predictions (default: 120.0)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    test_kafka_serve(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        bootstrap_servers=args.bootstrap_servers,
        image_topic=args.image_topic,
        pred_topic=args.pred_topic,
        timeout=args.timeout,
    )
    return


if __name__ == "__main__":
    main()
