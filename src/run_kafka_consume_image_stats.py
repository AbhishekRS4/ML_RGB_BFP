"""
Entrypoint script to consume image stats from the Confluent Kafka stats
topic and log them.

Usage:
    python run_kafka_consume_image_stats.py \
        --bootstrap-servers localhost:9092 \
        --stats-topic images-stats
"""

import argparse
import logging

from deploy_kafka.kafka_image_stats import consume_image_stats


def main():
    """Parse arguments and start the Kafka image stats consumer."""
    parser = argparse.ArgumentParser(
        description="Consume image stats messages from a Kafka topic and log them"
    )
    parser.add_argument(
        "--bootstrap-servers",
        type=str,
        default="localhost:9092",
        help="Kafka bootstrap servers (default: localhost:9092)",
    )
    parser.add_argument(
        "--stats-topic",
        type=str,
        default="images-stats",
        help="Kafka topic to consume image stats from (default: images-stats)",
    )
    parser.add_argument(
        "--group-id",
        type=str,
        default="segformer-image-stats-printer",
        help="Consumer group ID (default: segformer-image-stats-printer)",
    )
    parser.add_argument(
        "--poll-timeout",
        type=float,
        default=1.0,
        help="Timeout in seconds for polling messages (default: 1.0)",
    )
    parser.add_argument(
        "--max-messages",
        type=int,
        default=0,
        help="Stop after receiving this many stats messages; run until "
        "interrupted if non-positive (default: 0)",
    )
    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    consume_image_stats(
        bootstrap_servers=args.bootstrap_servers,
        stats_topic=args.stats_topic,
        group_id=args.group_id,
        poll_timeout=args.poll_timeout,
        max_messages=args.max_messages,
    )
    return


if __name__ == "__main__":
    main()
