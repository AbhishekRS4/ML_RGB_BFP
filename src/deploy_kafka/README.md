# Kafka pub/sub serving architecture

This package implements SegFormer building-footprint inference and image
statistics on top of Confluent Kafka. Images flow through Kafka topics as raw
bytes, and each downstream service consumes from and produces to its own topic
using a dedicated consumer group. The design keeps the heavy inference path
separate from the lightweight stats path so both can observe the same image
stream independently.

## Topology

```mermaid
flowchart TD
    subgraph PROD["Image producers"]
        SUBTEST["run_kafka_serve_sub<br/>(test publisher)"]
    end

    subgraph BROKER["Kafka broker (docker-compose.kafka.yml / scripts)"]
        T1[("images-input<br/>(raw image bytes)")]
        T2[("masks-output<br/>(JSON predictions)")]
        T3[("images-stats<br/>(JSON image stats)")]
    end

    subgraph SERVICES["Long-running services"]
        INFER["run_kafka_serve_pub<br/>group: segformer-inference<br/>SegFormer checkpoint inference"]
        STATS["run_kafka_image_stats_pub<br/>group: segformer-image-stats<br/>per-image statistics"]
    end

    subgraph CONS["Stats consumers"]
        STATSUB["run_kafka_image_stats_sub<br/>group: segformer-image-stats-printer<br/>logs stats messages"]
        PREDSUB["run_kafka_serve_sub<br/>group: segformer-test-consumer<br/>saves predicted masks as PNG"]
    end

    SUBTEST -- "publish raw image bytes<br/>header: image_id" --> T1
    T1 -- "consumer group<br/>segformer-inference" --> INFER
    T1 -- "consumer group<br/>segformer-image-stats" --> STATS
    INFER -- "publish JSON mask +<br/>shape and image_id" --> T2
    STATS -- "publish JSON stats<br/>with image_id" --> T3
    T2 -- "consumer group<br/>segformer-test-consumer" --> PREDSUB
    T3 -- "consumer group<br/>segformer-image-stats-printer" --> STATSUB
```

The same topology in plain text, for environments without Mermaid support:

```
                 publish images (raw bytes + image_id header)
   run_kafka_serve_sub ─────────────────────────────────► images-input topic
                                                                 │
                          consumer group                        │ consumer group
                     segformer-inference                        │ segformer-image-stats
                                 │                              │
                                 ▼                              ▼
                   run_kafka_serve_pub               run_kafka_image_stats_pub
                   (SegFormer inference)              (image stats computation)
                                 │                              │
                   publish JSON mask                publish JSON stats
                   + shape + image_id               + image_id
                                 ▼                              ▼
                        masks-output topic                 images-stats topic
                                 │                              │
                                 │ consume + save PNG           │ consume + log
                                 ▼                              ▼
                    run_kafka_serve_sub           run_kafka_image_stats_sub
                    (mask consumer)               (stats logging consumer)
```

## Topics and message formats

| Topic | Producer | Consumers | Value format |
| ----- | -------- | --------- | ------------ |
| `images-input` | `run_kafka_serve_sub` (test publisher) | inference service (`segformer-inference` group), stats service (`segformer-image-stats` group) | Raw image bytes (PNG/JPEG) with an optional `image_id` header |
| `masks-output` | Inference service | mask consumer (`segformer-test-consumer` group) | JSON dict: `mask` (2D list of class indices), `shape` [H, W], `image_id` |
| `images-stats` | Stats service | stats consumer (`segformer-image-stats-printer` group) | JSON dict: `image_id`, `format`, `width`, `height`, `size_bytes`, `mean_channels`, `std_channels`, `min_pixel`, `max_pixel`, `brightness`, `aspect_ratio` |

Every message carries the image identifier in a Kafka header (`image_id`) so
downstream consumers can correlate predictions and stats with the original
image without decoding the payload. When the header is absent, consumers fall
back to `msg_offset_<offset>`.

## Components

| Script (under `src/`) | Module (this package) | Role |
| --------------------- | --------------------- | ---- |
| `run_kafka_serve_pub.py` | `kafka_serve.py` (`run_kafka_inference`) | Loads the SegFormer checkpoint, consumes images from `images-input`, and publishes predicted segmentation masks to `masks-output` |
| `run_kafka_serve_sub.py` | `utils/test_kafka_serve.py` (`test_kafka_serve`) | End-to-end test: publishes a directory of images to `images-input`, then consumes predictions from `masks-output` and saves them as PNG masks |
| `run_kafka_image_stats_pub.py` | `kafka_image_stats.py` (`run_kafka_image_stats`) | Consumes the same images from `images-input`, computes per-image statistics, and publishes them to `images-stats` |
| `kafka_image_stats.py` (`consume_image_stats`) | used by `run_kafka_image_stats_sub.py` | Consumes stats messages from `images-stats` and logs them; optional `--max-messages` limit for scripted runs |

## Design decisions

- **Independent consumer groups per role.** Kafka delivers every message to
  each consumer group, so the inference service (`segformer-inference`) and
  the stats service (`segformer-image-stats`) each receive the full image
  stream from `images-input` without competing for messages. Starting or
  stopping the stats service never affects inference offsets.
- **Stats pipeline is stateless and cheap.** The stats service only decodes
  each image and computes summary statistics with NumPy; it loads no model
  checkpoint and can run on CPU alongside GPU inference.
- **One topic per output kind.** Predictions (`masks-output`) and statistics
  (`images-stats`) are separate topics, so consumers subscribe only to the
  data they need and retention policies can differ per stream.
- **JSON payloads with headers for correlation.** Prediction and stats values
  are JSON-encoded dicts, which keeps messages inspectable with any Kafka
  client, while the `image_id` header enables cheap correlation and
  deduplication.
- **Graceful shutdown.** All services flush their producer, close their
  consumer, and log a processed/received count on `KeyboardInterrupt`.

## Running the pipeline

From the repository root, start the broker first, then run each component in
a separate terminal. All commands assume the working directory is `src/` so
module imports resolve.

```bash
# 1. Start the Kafka broker
bash scripts/start_kafka_broker.sh

# 2. (Terminal 1) Inference service: consume images, publish masks
cd src
python run_kafka_serve_pub.py \
    --checkpoint /path/to/checkpoint.pt \
    --bootstrap-servers localhost:9092 \
    --image-topic images-input \
    --pred-topic masks-output

# 3. (Terminal 2) Stats service: consume images, publish stats
cd src
python run_kafka_image_stats_pub.py \
    --bootstrap-servers localhost:9092 \
    --image-topic images-input \
    --stats-topic images-stats

# 4. (Terminal 3) Optional: consume stats and log them
cd src
python run_kafka_image_stats_sub.py \
    --bootstrap-servers localhost:9092 \
    --stats-topic images-stats

# 5. Publish test images and collect predicted masks
cd src
python run_kafka_serve_sub.py \
    --input-dir ./downloaded_images/images \
    --output-dir ./kafka_inference_results \
    --bootstrap-servers localhost:9092

# 6. Stop the broker when done
bash scripts/stop_kafka_broker.sh
```

## Relationship to Ray serving

The sibling package `src/deploy_ray/` serves the same SegFormer model through
Ray Serve over HTTP. Kafka serving trades request/response semantics for a
durable, replayable message stream: images and predictions are persisted in
Kafka for the configured retention period, which supports stateful stream
processing and later re-consumption of historical messages. Ray Serve remains
the better fit for low-latency synchronous requests, while Kafka fits
asynchronous batch-style streaming of images.
