"""
Ray Serve deployment for the SegFormer semantic segmentation model.

This module defines the Ray Serve deployment class and application builder.
Use the entrypoint script `src/run_ray_serve.py` to start the server.
"""

import base64
import io
import logging
from typing import Optional

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from ray import serve
from starlette.requests import Request
from starlette.responses import JSONResponse

from models.seg_former import SegFormerFinetune

logger = logging.getLogger("ray.serve")

# Default preprocessing transform matching training normalization.
# Training normalizes to [0, 1] by dividing by 255 (no ImageNet mean/std).
# transforms.ToTensor() already converts a PIL Image from [0, 255] to [0, 1].
DEFAULT_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ]
)


@serve.deployment(
    num_replicas=1,
)
class SegFormerServeDeployment:
    """Ray Serve deployment wrapping the SegFormer segmentation model."""

    def __init__(
        self,
        checkpoint_path: str,
        device: Optional[str] = None,
    ):
        """
        Load the SegFormer model from a checkpoint for serving.

        Parameters
        ----------
        checkpoint_path : str
            Path to the model checkpoint file (.pt or .pth).
        device : str, optional
            Device to load the model on ("cuda" or "cpu").
            Auto-detected if not provided.
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        logger.info(f"Loading model from checkpoint: {checkpoint_path}")
        self.model = self._load_model(checkpoint_path)
        logger.info(f"Model loaded on device: {self.device}")

        self.transform = DEFAULT_TRANSFORM

    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """
        Load model weights from checkpoint, handling compiled and DDP prefixes.

        Parameters
        ----------
        checkpoint_path : str
            Path to the saved checkpoint.

        Returns
        -------
        torch.nn.Module
            The loaded model in eval mode.
        """
        checkpoint = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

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
            state_dict = {
                k.removeprefix(compiled_prefix): v for k, v in state_dict.items()
            }

        ddp_prefix = "module."
        if any(k.startswith(ddp_prefix) for k in state_dict.keys()):
            state_dict = {k.removeprefix(ddp_prefix): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()
        return model

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """
        Apply preprocessing transforms to a PIL image.

        Parameters
        ----------
        image : PIL.Image.Image
            Input RGB image.

        Returns
        -------
        torch.Tensor
            Preprocessed tensor of shape (1, 3, H, W).
        """
        tensor = self.transform(image)
        return tensor.unsqueeze(0).to(self.device, dtype=torch.float)

    async def __call__(self, request: Request) -> JSONResponse:
        """
        Handle incoming prediction requests.

        Expects a JSON payload with:
            - "image": base64-encoded image string

        Returns a JSON response with:
            - "mask": 2D list of predicted class indices (H x W)
            - "shape": [height, width] of the output mask
        """
        body = await request.json()

        # Validate request
        if "image" not in body:
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Request must include 'image' field with base64-encoded image."
                },
            )

        try:
            # Decode base64 image
            image_bytes = base64.b64decode(body["image"])
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            return JSONResponse(
                status_code=400,
                content={"error": f"Failed to decode image: {str(e)}"},
            )

        # Run inference
        input_tensor = self._preprocess(image)

        with torch.no_grad():
            output = self.model(pixel_values=input_tensor)
            logits = output["logits"]
            predictions = logits.argmax(dim=1).squeeze(0)

        # Convert to numpy for JSON serialization
        mask = predictions.cpu().numpy().astype(np.uint8).tolist()

        return JSONResponse(
            content={
                "mask": mask,
                "shape": [predictions.shape[0], predictions.shape[1]],
            }
        )


def build_app(
    checkpoint_path: str,
    device: Optional[str] = None,
    num_gpus: int = 1,
) -> serve.Application:
    """
    Build the Ray Serve application.

    Parameters
    ----------
    checkpoint_path : str
        Path to the model checkpoint.
    device : str, optional
        Device string ("cuda" or "cpu").
    num_gpus : int
        Number of GPUs to request per replica (default: 1).
        Set to 0 to run on CPU only.

    Returns
    -------
    serve.Application
        Bound Ray Serve application ready for deployment.
    """
    return SegFormerServeDeployment.options(
        ray_actor_options={"num_gpus": num_gpus},
    ).bind(
        checkpoint_path=checkpoint_path,
        device=device,
    )
