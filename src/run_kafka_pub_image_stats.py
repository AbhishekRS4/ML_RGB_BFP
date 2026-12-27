"""
Entrypoint script to start the Confluent Kafka image stats service.

Usage:
    python run_kafka_image_stats.py \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --stats-topic images-stats
"""

import argparse
import logging

from deploy_kafka.kafka_image_stats import run_kafka_image_stats


def main():
    """Parse arguments and start the Kafka image stats service."""
    parser = argparse.ArgumentParser(
        description="Start the Confluent Kafka image stats service for SegFormer inputs"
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
        "--stats-topic",
        type=str,
        default="images-stats",
        help="Kafka topic to produce image stats to (default: images-stats)",
    )
    parser.add_argument(
        "--group-id",
        type=str,
        default="segformer-image-stats",
        help="Consumer group ID (default: segformer-image-stats)",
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

    run_kafka_image_stats(
        bootstrap_servers=args.bootstrap_servers,
        image_topic=args.image_topic,
        stats_topic=args.stats_topic,
        group_id=args.group_id,
        poll_timeout=args.poll_timeout,
    )
    return


if __name__ == "__main__":
    main()
