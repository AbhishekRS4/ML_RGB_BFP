import logging
import torch
import numpy as np

import ray

from pathlib import Path
from typing import List

from data_handler.ray_hf_dataset import (
    DATASET_PATH,
    ray_preprocess,
    process_batch,
    get_ray_datasets_4_testing,
)
from metrics.compute_metrics import SemSegMetricsCalculator, get_confusion_matrix_figure
from models.seg_former import SegFormerFinetune


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    model_compile: bool = False,
) -> torch.nn.Module:
    """
    Load a trained SegFormer model from a checkpoint file. Handles state dicts
    saved from both compiled (torch.compile) and non-compiled models, as well
    as distributed (DDP-wrapped) models.

    ---------
    Arguments
    ---------
    checkpoint_path: str
        full path to the model checkpoint (.pt or .pth file)
    device: torch.device
        torch device to load the model onto
    model_compile: bool
        whether to compile the loaded model with torch.compile (default: False)

    -------
    Returns
    -------
    model: torch.nn.Module
        the loaded model in eval mode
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

    # Handle state dicts saved from compiled or DDP-wrapped models.
    # torch.compile prefixes keys with "_orig_mod." and DDP prefixes with "module."
    state_dict = checkpoint["model_state_dict"]

    compiled_prefix = "_orig_mod."
    if any(k.startswith(compiled_prefix) for k in state_dict.keys()):
        state_dict = {k.removeprefix(compiled_prefix): v for k, v in state_dict.items()}

    ddp_prefix = "module."
    if any(k.startswith(ddp_prefix) for k in state_dict.keys()):
        state_dict = {k.removeprefix(ddp_prefix): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.to(device)

    if model_compile:
        model = torch.compile(model, mode="reduce-overhead")

    model.eval()
    return model


def evaluate_model(
    checkpoint_path: str,
    batch_size: int = 8,
    num_classes: int = 2,
    class_names: List[str] = None,
    loss_fn: str = "cross_entropy",
    dataset_path: str = DATASET_PATH,
    output_log_file: str = "ray_torch_eval.log",
) -> None:
    """
    Evaluate the SegFormer model on validation and test datasets using
    Ray Data for streaming the HuggingFace parquet dataset.

    Computes loss, accuracy, F1, precision, recall, Dice score, and mIoU
    for each split.

    ---------
    Arguments
    ---------
    checkpoint_path: str
        full path to the model checkpoint (.pt or .pth file)
    batch_size: int
        batch size for evaluation (default: 8)
    num_classes: int
        number of semantic classes (default: 2)
    class_names: List[str]
        list of class name strings (default: None, uses ["background", "building"])
    loss_fn: str
        loss function for computing eval loss: "cross_entropy" or "focal"
        (default: "cross_entropy")
    dataset_path: str
        HuggingFace dataset path using hf:// protocol
    output_log_file: str
        file path for the evaluation output log (default: ray_torch_eval.log)
    """
    logging.basicConfig(
        filename=output_log_file,
        filemode="a",
        datefmt="%Y-%m-%d %H:%M:%S",
        format="%(asctime)s,%(msecs)03d %(name)s %(levelname)s %(message)s",
        level=logging.INFO,
    )

    # Also log to console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
    )
    logging.getLogger().addHandler(console_handler)

    if class_names is None:
        class_names = ["background", "building"]

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        logging.warning("CUDA device not found, using CPU for evaluation.")
        device = torch.device("cpu")

    # Setup loss function
    if loss_fn == "cross_entropy":
        from torch.nn import CrossEntropyLoss

        criterion = CrossEntropyLoss()
    elif loss_fn == "focal":
        from loss_func.focal_loss import FocalLoss

        criterion = FocalLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_fn}")

    criterion = criterion.to(device)

    # Load model from checkpoint
    logging.info(f"Loading model from checkpoint: {checkpoint_path}")
    model = load_model_from_checkpoint(checkpoint_path, device)

    param_count = model.get_param_count()
    logging.info(
        f"Model loaded - total params: {param_count['total']:,}, "
        f"trainable params: {param_count['trainable']:,}"
    )

    # Initialize Ray if not already running
    if not ray.is_initialized():
        ray.init(
            runtime_env={
                "working_dir": str(Path(__file__).resolve().parent.parent),
            }
        )

    # Create Ray Datasets for validation and test
    logging.info(f"Loading validation and test datasets from: {dataset_path}")
    val_ds, test_ds = get_ray_datasets_4_testing(dataset_path)

    # Preprocess datasets
    val_ds = val_ds.map_batches(
        ray_preprocess,
        batch_format="numpy",
        batch_size=batch_size,
        num_cpus=1,
        compute=ray.data.TaskPoolStrategy(size=4),
    )
    test_ds = test_ds.map_batches(
        ray_preprocess,
        batch_format="numpy",
        batch_size=batch_size,
        num_cpus=1,
        compute=ray.data.TaskPoolStrategy(size=4),
    )

    results = {}

    # Evaluate on both validation and test splits
    for split_name, dataset in [("validation", val_ds), ("test", test_ds)]:
        logging.info(f"Evaluating on {split_name} set...")

        metrics_calculator = SemSegMetricsCalculator(
            device=device,
            num_classes=num_classes,
        )
        metrics_calculator.reset_metrics()

        running_loss = 0.0
        num_batches = 0

        with torch.no_grad():
            for batch in dataset.iter_batches(
                batch_size=batch_size,
                batch_format="numpy",
                drop_last=False,
            ):
                images_tensor, masks_tensor = process_batch(batch, is_train=False)
                images_tensor = images_tensor.to(device, dtype=torch.float)
                masks_tensor = masks_tensor.to(device, dtype=torch.long)

                output = model(pixel_values=images_tensor)
                logits = output["logits"]
                loss = criterion(logits, masks_tensor)

                pred_labels = logits.argmax(dim=1)
                metrics_calculator.update_metrics(masks_tensor, pred_labels)

                running_loss += loss.item()
                num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)

        (
            acc,
            f1,
            prec,
            rec,
            conf_mat,
            dice,
            miou,
        ) = metrics_calculator.compute_metrics()

        split_results = {
            "loss": avg_loss,
            "accuracy": float(acc),
            "f1": float(f1),
            "precision": float(prec),
            "recall": float(rec),
            "dice": float(dice),
            "mean_iou": float(miou),
        }
        results[split_name] = split_results

        logging.info(
            f"{split_name.capitalize()} Results:\n"
            f"  loss:      {avg_loss:.4f}\n"
            f"  accuracy:  {float(acc):.4f}\n"
            f"  f1:        {float(f1):.4f}\n"
            f"  precision: {float(prec):.4f}\n"
            f"  recall:    {float(rec):.4f}\n"
            f"  dice:      {float(dice):.4f}\n"
            f"  mIoU:      {float(miou):.4f}"
        )

        # Log confusion matrix
        conf_mat_np = conf_mat.cpu().numpy()
        logging.info(
            f"  Confusion matrix (row-normalized):\n"
            f"  {np.array2string(conf_mat_np, precision=4, suppress_small=True)}"
        )

    # Summary comparison
    logging.info("=" * 60)
    logging.info("Evaluation Summary")
    logging.info("=" * 60)
    logging.info(f"{'Metric':<12} {'Validation':>12} {'Test':>12}")
    logging.info("-" * 40)
    for metric in ["loss", "accuracy", "f1", "precision", "recall", "dice", "mean_iou"]:
        val_val = results["validation"][metric]
        test_val = results["test"][metric]
        logging.info(f"{metric:<12} {val_val:>12.4f} {test_val:>12.4f}")

    logging.info("=" * 60)
    logging.info("Evaluation complete!")

    return results
