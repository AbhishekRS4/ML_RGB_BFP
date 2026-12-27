"""
Confluent Kafka-based inference service for the SegFormer segmentation model.

This module consumes image messages from a Kafka topic, runs inference using
the SegFormer model, and publishes predicted segmentation masks to an
output Kafka topic.

Message format:
    - Input topic: each message value is a raw image encoded as bytes
      (PNG/JPEG). An optional "image_id" header can be included for tracking.
    - Output topic: each message value is a JSON-encoded dict with keys
      "mask" (2D list of class indices), "shape" [H, W], and "image_id".

Usage (via entrypoint):
    python run_kafka_inference.py \
        --checkpoint /path/to/checkpoint.pt \
        --bootstrap-servers localhost:9092 \
        --image-topic images-input \
        --pred-topic masks-output \
        --group-id segformer-inference
"""

import io
import json
import logging
from typing import Optional

import numpy as np
import torch
from confluent_kafka import Consumer, Producer, KafkaError, KafkaException
from PIL import Image
from torchvision import transforms

from models.seg_former import SegFormerFinetune

logger = logging.getLogger(__name__)

# Preprocessing matching training normalization (scale to [0, 1] via ToTensor).
DEFAULT_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]
)


def load_model(
    checkpoint_path: str,
    device: torch.device,
) -> torch.nn.Module:
    """
    Load a trained SegFormer model from a checkpoint file.

    ---------
    Arguments
    ---------
    checkpoint_path : str
        Path to the model checkpoint (.pt or .pth).
    device : torch.device
        Device to load the model onto.

    -------
    Returns
    -------
    model : torch.nn.Module
        The loaded model in eval mode.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    model_config = checkpoint["model_config"]
    pretrained_model_name = model_config["pretrained_model_name"]
    num_classes = model_config["num_classes"]
    freeze_encoder = model_config.get("freeze_encoder", False)

    model = SegFormerFinetune(
        pretrained_model_name=pretrained_model_name,
        num_classes=num_classes,
        freeze_encoder=freeze_encoder,
    )

    # Handle state dicts from compiled or DDP-wrapped models
    state_dict = checkpoint["model_state_dict"]

    compiled_prefix = "_orig_mod."
    if any(k.startswith(compiled_prefix) for k in state_dict.keys()):
        state_dict = {k.removeprefix(compiled_prefix): v for k, v in state_dict.items()}

    ddp_prefix = "module."
    if any(k.startswith(ddp_prefix) for k in state_dict.keys()):
        state_dict = {k.removeprefix(ddp_prefix): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    """
    Decode raw image bytes and apply preprocessing transforms.

    ---------
    Arguments
    ---------
    image_bytes : bytes
        Raw image data (PNG, JPEG, etc.).

    -------
    Returns
    -------
    torch.Tensor
        Preprocessed tensor of shape (1, 3, H, W).
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = DEFAULT_TRANSFORM(image)
    return tensor.unsqueeze(0)


def run_inference(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    device: torch.device,
) -> dict:
    """
    Run model inference on a preprocessed input tensor.

    ---------
    Arguments
    ---------
    model : torch.nn.Module
        The loaded SegFormer model.
    input_tensor : torch.Tensor
        Preprocessed image tensor of shape (1, 3, H, W).
    device : torch.device
        Device the model is on.

    -------
    Returns
    -------
    dict with keys:
        "mask" : list
            2D list of predicted class indices.
        "shape" : list
            [height, width] of the output mask.
    """
    input_tensor = input_tensor.to(device, dtype=torch.float)

    with torch.no_grad():
        output = model(pixel_values=input_tensor)
        logits = output["logits"]
        predictions = logits.argmax(dim=1).squeeze(0)

    mask = predictions.cpu().numpy().astype(np.uint8).tolist()
    shape = [predictions.shape[0], predictions.shape[1]]

    return {"mask": mask, "shape": shape}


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


def run_kafka_inference(
    checkpoint_path: str,
    bootstrap_servers: str,
    image_topic: str,
    pred_topic: str,
    group_id: str = "segformer-inference",
    device: Optional[str] = None,
    poll_timeout: float = 1.0,
) -> None:
    """
    Consume images from a Kafka topic, run SegFormer inference, and produce
    predicted masks to an output topic.

    ---------
    Arguments
    ---------
    checkpoint_path : str
        Path to the model checkpoint file.
    bootstrap_servers : str
        Kafka bootstrap servers (comma-separated).
    image_topic : str
        Kafka topic to consume image messages from.
    pred_topic : str
        Kafka topic to produce prediction results to.
    group_id : str
        Consumer group ID (default: "segformer-inference").
    device : str, optional
        Device to run inference on ("cuda" or "cpu").
        Auto-detected if not provided.
    poll_timeout : float
        Timeout in seconds for polling messages (default: 1.0).
    """
    # Set up device
    if device is None:
        infer_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        infer_device = torch.device(device)

    # Load model
    logger.info("Loading model from checkpoint: %s", checkpoint_path)
    model = load_model(checkpoint_path, infer_device)
    logger.info("Model loaded on device: %s", infer_device)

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
        "Kafka inference service started. Consuming from '%s', producing to '%s'",
        image_topic,
        pred_topic,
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
                input_tensor = preprocess_image(image_bytes)
                result = run_inference(model, input_tensor, infer_device)
                result["image_id"] = image_id

                # Produce result to output topic
                output_value = json.dumps(result).encode("utf-8")
                producer.produce(
                    topic=pred_topic,
                    value=output_value,
                    headers=[("image_id", image_id.encode("utf-8"))],
                    callback=delivery_report,
                )
                producer.poll(0)

                processed_count += 1
                if processed_count % 10 == 0:
                    logger.info("Processed %d images", processed_count)

            except Exception as e:
                logger.error("Failed to process message (id: %s): %s", image_id, str(e))
                continue

    except KeyboardInterrupt:
        logger.info("Shutting down Kafka inference service...")
    finally:
        # Flush remaining messages
        producer.flush()
        consumer.close()
        logger.info(
            "Kafka inference service stopped. Total processed: %d", processed_count
        )

    return
