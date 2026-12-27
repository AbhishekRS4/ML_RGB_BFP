"""
Confluent Kafka-based image statistics service.

This module consumes image messages from a Kafka topic, computes basic
image statistics (dimensions, per-channel mean/std, brightness, etc.),
and publishes the stats as JSON to a separate stats topic.

The stats service uses its own consumer group so it can consume the same
image topic as the inference service without stealing its messages.

Message format:
    - Input topic: each message value is a raw image encoded as bytes
      (PNG/JPEG). An optional "image_id" header can be included for tracking.
    - Stats topic: each message value is a JSON-encoded dict with keys
      "image_id", "format", "width", "height", "size_bytes",
      "mean_channels", "std_channels", "min_pixel", "max_pixel",
      "brightness", and "aspect_ratio".

Usage (via entrypoint):
    python run_kafka_image_stats.py \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --stats-topic images-stats

    python run_kafka_consume_image_stats.py \
        --bootstrap-servers localhost:9092 \
        --stats-topic images-stats
"""

import io
import json
import logging

import numpy as np
from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
from PIL import Image

logger = logging.getLogger(__name__)


def compute_image_stats(image_bytes: bytes) -> dict:
    """
    Decode raw image bytes and compute basic image statistics.

    ---------
    Arguments
    ---------
    image_bytes : bytes
        Raw image data (PNG, JPEG, etc.).

    -------
    Returns
    -------
    dict with keys:
        "format" : str
            Source image format (e.g. "PNG", "JPEG").
        "width" : int
            Image width in pixels.
        "height" : int
            Image height in pixels.
        "size_bytes" : int
            Size of the raw message payload in bytes.
        "mean_channels" : list
            Per-channel mean pixel value, in [0, 255], as float.
        "std_channels" : list
            Per-channel pixel standard deviation, in [0, 255], as float.
        "min_pixel" : int
            Minimum pixel value across all channels.
        "max_pixel" : int
            Maximum pixel value across all channels.
        "brightness" : float
            Mean grayscale intensity in [0, 255].
        "aspect_ratio" : float
            Width divided by height.
    """
    image = Image.open(io.BytesIO(image_bytes))
    image_format = image.format
    width, height = image.size

    # Analyze pixel data in RGB space
    rgb_image = image.convert("RGB")
    pixels = np.asarray(rgb_image, dtype=np.float32)  # shape (H, W, 3)

    mean_channels = [round(float(v), 4) for v in pixels.reshape(-1, 3).mean(axis=0)]
    std_channels = [round(float(v), 4) for v in pixels.reshape(-1, 3).std(axis=0)]
    brightness = round(float(pixels.mean()), 4)

    return {
        "format": image_format,
        "width": int(width),
        "height": int(height),
        "size_bytes": len(image_bytes),
        "mean_channels": mean_channels,
        "std_channels": std_channels,
        "min_pixel": int(pixels.min()),
        "max_pixel": int(pixels.max()),
        "brightness": brightness,
        "aspect_ratio": round(width / height, 6),
    }


def delivery_report(err, msg):
    """
    Callback for Kafka producer to report delivery status.

    ---------
    Arguments
    ---------
    err : KafkaError or None
        Error if delivery failed, None on success.
    msg : Message
        The delivered message.
    """
    if err is not None:
        logger.error("Message delivery failed: %s", err)
    else:
        logger.debug(
            "Message delivered to %s [%d] @ offset %d",
            msg.topic(),
            msg.partition(),
            msg.offset(),
        )
    return


def run_kafka_image_stats(
    bootstrap_servers: str,
    image_topic: str,
    stats_topic: str,
    group_id: str = "segformer-image-stats",
    poll_timeout: float = 1.0,
) -> None:
    """
    Consume images from a Kafka topic, compute image statistics, and
    publish them as JSON to a separate stats topic.

    ---------
    Arguments
    ---------
    bootstrap_servers : str
        Kafka bootstrap servers (comma-separated).
    image_topic : str
        Kafka topic to consume image messages from.
    stats_topic : str
        Kafka topic to publish image statistics to.
    group_id : str
        Consumer group ID (default: "segformer-image-stats"). Uses its
        own group so the inference consumer group is unaffected.
    poll_timeout : float
        Timeout in seconds for polling messages (default: 1.0).
    """
    # Configure Kafka consumer
    consumer_config = {
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
    }
    consumer = Consumer(consumer_config)
    consumer.subscribe([image_topic])

    # Configure Kafka producer
    producer_config = {
        "bootstrap.servers": bootstrap_servers,
    }
    producer = Producer(producer_config)

    logger.info(
        "Kafka image stats service started. Consuming from '%s', producing to '%s'",
        image_topic,
        stats_topic,
    )

    processed_count = 0

    try:
        while True:
            msg = consumer.poll(timeout=poll_timeout)

            if msg is None:
                continue

            if msg.error():
                if msg.error().code() in (
                    KafkaError._PARTITION_EOF,
                    KafkaError.UNKNOWN_TOPIC_OR_PART,
                ):
                    logger.debug(
                        "Reached end of partition or topic not ready: %s [%d] @ offset %d",
                        msg.topic(),
                        msg.partition(),
                        msg.offset(),
                    )
                    continue
                else:
                    raise KafkaException(msg.error())

            # Extract image ID from headers if present
            image_id = None
            headers = msg.headers()
            if headers:
                for key, value in headers:
                    if key == "image_id" and value is not None:
                        image_id = value.decode("utf-8")
                        break

            if image_id is None:
                image_id = f"msg_offset_{msg.offset()}"

            # Process the image
            image_bytes = msg.value()
            if image_bytes is None or len(image_bytes) == 0:
                logger.warning("Empty message received, skipping (id: %s)", image_id)
                continue

            try:
                stats = compute_image_stats(image_bytes)
                stats["image_id"] = image_id

                # Produce stats to the stats topic
                output_value = json.dumps(stats).encode("utf-8")
                producer.produce(
                    topic=stats_topic,
                    value=output_value,
                    headers=[("image_id", image_id.encode("utf-8"))],
                    callback=delivery_report,
                )
                producer.poll(0)

                processed_count += 1
                logger.info(
                    "Published stats for %s (%dx%d, brightness=%.2f)",
                    image_id,
                    stats["width"],
                    stats["height"],
                    stats["brightness"],
                )

            except Exception as e:
                logger.error(
                    "Failed to compute stats for message (id: %s): %s",
                    image_id,
                    str(e),
                )
                continue

    except KeyboardInterrupt:
        logger.info("Shutting down Kafka image stats service...")
    finally:
        # Flush remaining messages
        producer.flush()
        consumer.close()
        logger.info(
            "Kafka image stats service stopped. Total processed: %d", processed_count
        )

    return


def consume_image_stats(
    bootstrap_servers: str,
    stats_topic: str,
    group_id: str = "segformer-image-stats-printer",
    poll_timeout: float = 1.0,
    max_messages: int = 0,
) -> int:
    """
    Consume image stats messages from a Kafka topic and log them.

    Runs until interrupted with Ctrl-C, or until "max_messages" stats
    messages have been received if a positive limit is given.

    ---------
    Arguments
    ---------
    bootstrap_servers : str
        Kafka bootstrap servers (comma-separated).
    stats_topic : str
        Kafka topic to consume image stats messages from.
    group_id : str
        Consumer group ID (default: "segformer-image-stats-printer").
    poll_timeout : float
        Timeout in seconds for polling messages (default: 1.0).
    max_messages : int
        Stop after receiving this many stats messages. Non-positive
        values mean run until interrupted (default: 0).

    -------
    Returns
    -------
    int
        Number of stats messages received and logged.
    """
    # Configure Kafka consumer
    consumer_config = {
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
    }
    consumer = Consumer(consumer_config)
    consumer.subscribe([stats_topic])

    logger.info("Kafka image stats consumer started. Listening on '%s'", stats_topic)

    received = 0

    try:
        while True:
            msg = consumer.poll(timeout=poll_timeout)

            if msg is None:
                continue

            if msg.error():
                if msg.error().code() in (
                    KafkaError._PARTITION_EOF,
                    KafkaError.UNKNOWN_TOPIC_OR_PART,
                ):
                    logger.debug(
                        "Reached end of partition or topic not ready: %s [%d] @ offset %d",
                        msg.topic(),
                        msg.partition(),
                        msg.offset(),
                    )
                    continue
                else:
                    raise KafkaException(msg.error())

            value = msg.value()
            if value is None or len(value) == 0:
                logger.warning(
                    "Empty message received, skipping (topic offset %d)", msg.offset()
                )
                continue

            try:
                stats = json.loads(value.decode("utf-8"))

                image_id = stats.get("image_id", f"msg_offset_{msg.offset()}")
                logger.info(
                    "Image stats for %s: format=%s, size=%dx%d, aspect_ratio=%s, "
                    "payload_bytes=%s",
                    image_id,
                    stats.get("format"),
                    stats.get("width"),
                    stats.get("height"),
                    stats.get("aspect_ratio"),
                    stats.get("size_bytes"),
                )
                logger.info(
                    "Image stats detail for %s: mean_rgb=%s, std_rgb=%s, "
                    "pixel_range=[%s, %s], brightness=%s",
                    image_id,
                    stats.get("mean_channels"),
                    stats.get("std_channels"),
                    stats.get("min_pixel"),
                    stats.get("max_pixel"),
                    stats.get("brightness"),
                )

                received += 1
                if max_messages > 0 and received >= max_messages:
                    logger.info(
                        "Reached message limit (%d). Stopping consumer.", max_messages
                    )
                    break

            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                logger.error(
                    "Failed to parse stats message at topic offset %d: %s",
                    msg.offset(),
                    str(e),
                )
                continue

    except KeyboardInterrupt:
        logger.info("Shutting down Kafka image stats consumer...")
    finally:
        consumer.close()
        logger.info("Kafka image stats consumer stopped. Total received: %d", received)

    return received
