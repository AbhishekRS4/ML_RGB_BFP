import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers import SegformerForSemanticSegmentation


class SegFormerFinetune(nn.Module):
    def __init__(
        self,
        pretrained_model_name: str = "nvidia/segformer-b5-finetuned-ade-640-640",
        num_classes: int = 2,
        freeze_encoder: bool = False,
    ):
        """
        A wrapper module for finetuning a pretrained SegFormer model from
        HuggingFace for semantic segmentation tasks.

        ---------
        Arguments
        ---------
        pretrained_model_name: str
            the HuggingFace model identifier for the pretrained SegFormer
            checkpoint (default: "nvidia/segformer-b5-finetuned-ade-640-640")
        num_classes: int
            the number of semantic classes in the target dataset (default: 2)
        freeze_encoder: bool
            if True, freezes the SegFormer encoder weights so only the
            decode head is finetuned (default: False)
        """
        super().__init__()
        self.num_classes = num_classes
        self.pretrained_model_name = pretrained_model_name

        # Load pretrained SegFormer and update the decode head for the
        # target number of classes
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model_name,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

        # Optionally freeze the encoder to only finetune the decode head
        if freeze_encoder:
            self._freeze_encoder()

    def _freeze_encoder(self) -> None:
        """Freeze all parameters in the SegFormer encoder."""
        for param in self.model.segformer.parameters():
            param.requires_grad = False
        return

    def unfreeze_encoder(self) -> None:
        """Unfreeze all parameters in the SegFormer encoder."""
        for param in self.model.segformer.parameters():
            param.requires_grad = True
        return

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor = None,
    ) -> dict:
        """
        ---------
        Arguments
        ---------
        pixel_values: torch.Tensor
            input RGB tensor of shape (batch_size, 3, H, W), normalized to
            the range expected by the pretrained model
        labels: torch.Tensor, optional
            ground truth segmentation mask of shape (batch_size, H, W) with
            integer class labels; if provided, the model computes the
            cross-entropy loss internally

        ------
        Return
        ------
        dict with keys:
            "loss": torch.Tensor or None
                the computed loss if labels are provided, else None
            "logits": torch.Tensor
                raw logits of shape (batch_size, num_classes, H, W),
                upsampled to match the input spatial resolution
        """
        outputs = self.model(
            pixel_values=pixel_values,
            labels=labels,
        )

        # The model outputs logits at 1/4 resolution; upsample to input size
        logits = outputs.logits
        upsampled_logits = F.interpolate(
            logits,
            size=pixel_values.shape[2:],
            mode="bilinear",
            align_corners=False,
        )

        result = {
            "loss": outputs.loss,
            "logits": upsampled_logits,
        }
        return result

    def predict(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Run inference and return the predicted segmentation mask.

        ---------
        Arguments
        ---------
        pixel_values: torch.Tensor
            input RGB tensor of shape (batch_size, 3, H, W)

        ------
        Return
        ------
        predictions: torch.Tensor
            predicted class indices of shape (batch_size, H, W)
        """
        self.eval()
        with torch.no_grad():
            result = self.forward(pixel_values)
        predictions = result["logits"].argmax(dim=1)
        return predictions

    def get_trainable_params(self) -> list:
        """Return a list of parameters that have requires_grad=True."""
        return [p for p in self.parameters() if p.requires_grad]

    def get_param_count(self) -> dict:
        """
        Return a dictionary with total and trainable parameter counts.

        ------
        Return
        ------
        dict with keys:
            "total": int
            "trainable": int
        """
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}
