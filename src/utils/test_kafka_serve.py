"""
Test script for the Confluent Kafka inference service.

Publishes images from a directory to the image topic, then consumes
predicted masks from the prediction topic and saves them locally.

Usage (via entrypoint):
    python run_test_kafka_serve.py \
        --input-dir ./downloaded_images/images \
        --output-dir ./kafka_inference_results \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --pred-topic masks-output
"""

import json
import logging
import time
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def publish_images(
    input_dir: str,
    bootstrap_servers: str,
    image_topic: str,
) -> int:
    """
    Publish all images in a directory to a Kafka topic.

    Each image is sent as raw bytes with an "image_id" header set to
    the filename (without extension).

    ---------
    Arguments
    ---------
    input_dir : str
        Path to the directory containing input images.
    bootstrap_servers : str
        Kafka bootstrap servers (comma-separated).
    image_topic : str
        Kafka topic to publish images to.

    -------
    Returns
    -------
    int
        Number of images published.
    """
    input_path = Path(input_dir)

    if not input_path.is_dir():
        logger.error("Input directory does not exist: %s", input_dir)
        return 0

    image_files = sorted(
        [
            f
            for f in input_path.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )

    if not image_files:
        logger.error("No image files found in %s", input_dir)
        return 0

    producer_config = {
        "bootstrap.servers": bootstrap_servers,
    }
    producer = Producer(producer_config)

    published = 0

    for img_file in image_files:
        with open(img_file, "rb") as f:
            image_bytes = f.read()

        image_id = img_file.stem

        producer.produce(
            topic=image_topic,
            value=image_bytes,
            headers=[("image_id", image_id.encode("utf-8"))],
        )
        producer.poll(0)
        published += 1
        logger.info("Published: %s", img_file.name)

    producer.flush()
    logger.info("Published %d images to topic '%s'", published, image_topic)
    return published


def consume_predictions(
    output_dir: str,
    bootstrap_servers: str,
    pred_topic: str,
    expected_count: int,
    group_id: str = "segformer-test-consumer",
    timeout: float = 60.0,
    poll_interval: float = 1.0,
) -> int:
    """
    Consume predicted masks from the prediction topic and save them as
    PNG images.

    ---------
    Arguments
    ---------
    output_dir : str
        Directory to save predicted mask images.
    bootstrap_servers : str
        Kafka bootstrap servers (comma-separated).
    pred_topic : str
        Kafka topic to consume predictions from.
    expected_count : int
        Number of predictions to wait for before stopping.
    group_id : str
        Consumer group ID (default: "segformer-test-consumer").
    timeout : float
        Maximum time in seconds to wait for all predictions
        (default: 60.0).
    poll_interval : float
        Timeout in seconds for each poll call (default: 1.0).

    -------
    Returns
    -------
    int
        Number of predictions received and saved.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    consumer_config = {
        "bootstrap.servers": bootstrap_servers,
        "group.id": group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": True,
    }
    consumer = Consumer(consumer_config)
    consumer.subscribe([pred_topic])

    received = 0
    start_time = time.time()

    try:
        while received < expected_count:
            elapsed = time.time() - start_time
            if elapsed > timeout:
                logger.warning(
                    "Timeout reached (%.1fs). Received %d/%d predictions.",
                    timeout,
                    received,
                    expected_count,
                )
                break

            msg = consumer.poll(timeout=poll_interval)

            if msg is None:
                continue

            if msg.error():
                if msg.error().code() in (
                    KafkaError._PARTITION_EOF,
                    KafkaError.UNKNOWN_TOPIC_OR_PART,
                ):
                    continue
                raise KafkaException(msg.error())

            # Parse prediction result
            result = json.loads(msg.value().decode("utf-8"))
            mask_array = np.array(result["mask"], dtype=np.uint8)
            image_id = result.get("image_id", f"pred_{received:04d}")

            # Scale binary mask to 0/255 for visibility
            mask_image = Image.fromarray(mask_array * 255, mode="L")
            mask_filename = f"{image_id}_pred_mask.png"
            mask_image.save(output_path / mask_filename)

            received += 1
            logger.info("Received %d/%d: %s", received, expected_count, mask_filename)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    finally:
        consumer.close()

    logger.info(
        "Done. Received %d predictions. Saved to %s",
        received,
        str(output_path.resolve()),
    )
    return received


def test_kafka_serve(
    input_dir: str,
    output_dir: str = "./kafka_inference_results",
    bootstrap_servers: str = "localhost:9092",
    image_topic: str = "images-input",
    pred_topic: str = "masks-output",
    timeout: float = 120.0,
) -> None:
    """
    End-to-end test of the Kafka inference pipeline.

    Publishes images to the image topic, then waits for predictions on
    the prediction topic and saves them.

    ---------
    Arguments
    ---------
    input_dir : str
        Path to the directory containing input images.
    output_dir : str
        Directory to save predicted masks (default: ./kafka_inference_results).
    bootstrap_servers : str
        Kafka bootstrap servers (default: localhost:9092).
    image_topic : str
        Kafka topic for input images (default: images-input).
    pred_topic : str
        Kafka topic for predictions (default: masks-output).
    timeout : float
        Maximum time in seconds to wait for predictions (default: 120.0).
    """
    logger.info("=== Starting Kafka Serve Test ===")

    # Step 1: Publish images
    logger.info("Step 1: Publishing images to '%s'...", image_topic)
    num_published = publish_images(input_dir, bootstrap_servers, image_topic)

    if num_published == 0:
        logger.error("No images published. Aborting test.")
        return

    # Step 2: Consume predictions
    logger.info("Step 2: Waiting for predictions on '%s'...", pred_topic)
    num_received = consume_predictions(
        output_dir=output_dir,
        bootstrap_servers=bootstrap_servers,
        pred_topic=pred_topic,
        expected_count=num_published,
        timeout=timeout,
    )

    # Summary
    logger.info("=== Test Complete ===")
    logger.info("Published: %d | Received: %d", num_published, num_received)
    if num_received == num_published:
        logger.info("All predictions received successfully.")
    else:
        logger.warning("Missing %d predictions.", num_published - num_received)
    return
