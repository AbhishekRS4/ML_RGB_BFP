"""
Entrypoint script to serve the SegFormer model using Ray Serve.

Usage:
    python run_ray_serve.py --checkpoint /path/to/checkpoint.pt --port 8000
"""

import argparse
import logging
import time

import ray
from ray import serve

from deploy_ray.ray_serve import build_app

logger = logging.getLogger("ray.serve")


def main():
    """Parse arguments and start the Ray Serve deployment."""
    parser = argparse.ArgumentParser(
        description="Serve SegFormer model using Ray Serve"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the model checkpoint file (.pt or .pth)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to serve on (default: 8000)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cuda", "cpu"],
        help="Device to load model on (default: auto-detect)",
    )
    parser.add_argument(
        "--num-replicas",
        type=int,
        default=1,
        help="Number of model replicas (default: 1)",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=1,
        help="Number of GPUs per replica. Set to 0 for CPU only (default: 1)",
    )
    args = parser.parse_args()

    # Initialize Ray
    if not ray.is_initialized():
        ray.init()

    # Configure and start Ray Serve
    serve.start(http_options={"host": args.host, "port": args.port})

    # Deploy the model
    app = build_app(
        checkpoint_path=args.checkpoint,
        device=args.device,
        num_gpus=args.num_gpus,
    )
    serve.run(app, route_prefix="/predict")

    logger.info("SegFormer model serving at http://%s:%d/predict", args.host, args.port)
    logger.info(
        "Send POST requests with JSON body: {'image': '<base64_encoded_image>'}"
    )
    logger.info("Press Ctrl+C to shut down.")

    # Keep the server running
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down Ray Serve...")
        serve.shutdown()
        ray.shutdown()
    return


if __name__ == "__main__":
    main()
