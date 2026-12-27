"""
Entrypoint script to start the Confluent Kafka inference service.

Usage:
    python run_confluent_kafka_serve.py \
        --checkpoint /path/to/checkpoint.pt \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --pred-topic masks-output \
        --group-id segformer-inference
"""

import argparse
import logging

from deploy_kafka.kafka_serve import run_kafka_inference


def main():
    """Parse arguments and start the Kafka inference service."""
    parser = argparse.ArgumentParser(
        description="Start the Confluent Kafka inference service for SegFormer"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the model checkpoint file (.pt or .pth)",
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
        help="Kafka topic to consume images from (default: images-input)",
    )
    parser.add_argument(
        "--pred-topic",
        type=str,
        default="masks-output",
        help="Kafka topic to produce predictions to (default: masks-output)",
    )
    parser.add_argument(
        "--group-id",
        type=str,
        default="segformer-inference",
        help="Consumer group ID (default: segformer-inference)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to load model on (default: auto-detect)",
    )
    parser.add_argument(
        "--poll-timeout",
        type=float,
        default=1.0,
        help="Timeout in seconds for polling messages (default: 1.0)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    run_kafka_inference(
        checkpoint_path=args.checkpoint,
        bootstrap_servers=args.bootstrap_servers,
        image_topic=args.image_topic,
        pred_topic=args.pred_topic,
        group_id=args.group_id,
        device=args.device,
        poll_timeout=args.poll_timeout,
    )
    return


if __name__ == "__main__":
    main()
