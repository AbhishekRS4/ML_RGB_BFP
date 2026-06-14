import os
import time
import torch
import logging
import mlflow

import ray
import ray.train
from ray.train.torch import TorchTrainer
from ray.train import ScalingConfig, RunConfig

from pathlib import Path
from typing import Dict
from torch import GradScaler
from torch.optim import AdamW
from torch.nn import CrossEntropyLoss
from torch.optim.lr_scheduler import PolynomialLR

from data_handler.ray_hf_dataset import (
    DATASET_PATH,
    ray_preprocess,
    process_batch,
    get_ray_datasets_4_training,
)
from loss_func.focal_loss import FocalLoss
from metrics.compute_metrics import SemSegMetricsCalculator
from models.seg_former import SegFormerFinetune


os.environ["NCCL_SOCKET_IFNAME"] = "lo"
os.environ["NCCL_P2P_DISABLE"] = "1"


def train_loop_per_worker(config: Dict):
    """
    Training loop that runs on each Ray Train worker for SegFormer
    finetuning on the building segmentation task.

    Uses Ray Data for streaming the HuggingFace parquet dataset.

    ---------
    Arguments
    ---------
    config: Dict
        configuration dictionary with training hyperparameters
    """
    # Extract config
    pretrained_model_name = config["pretrained_model_name"]
    num_classes = config["num_classes"]
    class_names = config["class_names"]
    freeze_encoder = config["freeze_encoder"]
    learning_rate = config["learning_rate"]
    weight_decay = config["weight_decay"]
    num_epochs = config["num_epochs"]
    batch_size = config["batch_size"]
    loss_fn = config.get("loss_fn", "cross_entropy")
    model_compile = config.get("model_compile", False)
    exp_name = config.get("exp_name", "bfp_segformer_ray_train")
    path_ckpt_models = Path(config.get("path_ckpt_models", "tmp_models"))
    out_log_file = config.get("out_log_file")

    # Determine if this is the rank-0 worker (only rank-0 should log to file)
    is_rank_zero = ray.train.get_context().get_world_rank() == 0
    device = ray.train.torch.get_device()

    # Create checkpoint directory in the worker's environment
    if is_rank_zero and not path_ckpt_models.is_dir():
        path_ckpt_models.mkdir(parents=True, exist_ok=True)

    # Setup logging
    logger = logging.getLogger("ray_seg_trainer")
    logger.setLevel(logging.INFO if is_rank_zero else logging.WARNING)
    logger.handlers.clear()

    if is_rank_zero and out_log_file:
        log_path = Path(out_log_file).resolve()
        file_handler = logging.FileHandler(str(log_path), mode="a")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s,%(msecs)03d %(name)s %(levelname)s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(file_handler)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(console_handler)

    # Setup MLflow only on rank-0 worker
    if is_rank_zero:
        mlflow_tracking_uri = config.get("mlflow_tracking_uri", None)
        if not mlflow_tracking_uri:
            mlflow_tracking_uri = f"file://{path_ckpt_models.parent / 'mlruns'}"
        mlflow.set_tracking_uri(mlflow_tracking_uri)

        mlflow.set_experiment(exp_name)
        mlflow.start_run()

        # Log parameters
        mlflow.log_param("optimization.optimizer_name", "adamw")
        mlflow.log_param("optimization.num_epochs", num_epochs)
        mlflow.log_param("optimization.learning_rate", learning_rate)
        mlflow.log_param("optimization.weight_decay", weight_decay)
        mlflow.log_param("optimization.batch_size", batch_size)
        mlflow.log_param("optimization.loss_fn", loss_fn)

        mlflow.log_param("dataset.dataset_path", DATASET_PATH)
        mlflow.log_param("dataset.num_classes", num_classes)
        mlflow.log_param("dataset.class_names", class_names)

        mlflow.log_param("model.pretrained_model_name", pretrained_model_name)
        mlflow.log_param("model.freeze_encoder", freeze_encoder)
        mlflow.log_param("model.model_compile", model_compile)

    # Build model
    model = SegFormerFinetune(
        pretrained_model_name=pretrained_model_name,
        num_classes=num_classes,
        freeze_encoder=freeze_encoder,
    )

    if is_rank_zero:
        param_count = model.get_param_count()
        logger.info(
            f"Model loaded: {pretrained_model_name}, "
            f"total params: {param_count['total']:,}, "
            f"trainable params: {param_count['trainable']:,}"
        )

    # Optionally compile the model
    if model_compile:
        model = torch.compile(model, mode="reduce-overhead")

    # Prepare model for distributed training
    model = ray.train.torch.prepare_model(model)

    # Setup optimizer and scheduler
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
    )
    lr_scheduler = PolynomialLR(optimizer, num_epochs + 1, power=0.95)

    # Setup AMP scaler
    amp_scaler = GradScaler(device="cuda")

    # Setup loss function
    if loss_fn == "cross_entropy":
        criterion = CrossEntropyLoss()
    elif loss_fn == "focal":
        criterion = FocalLoss()
    else:
        raise ValueError(f"Unknown loss function: {loss_fn}")

    # Metrics calculators (torchmetrics handles distributed sync)
    train_metrics = SemSegMetricsCalculator(
        device=device,
        num_classes=num_classes,
    )
    val_metrics = SemSegMetricsCalculator(
        device=device,
        num_classes=num_classes,
    )

    # Get the Ray Data shards for this worker
    train_data_shard = ray.train.get_dataset_shard("train")
    val_data_shard = ray.train.get_dataset_shard("validation")

    best_val_miou = 0.0

    if is_rank_zero:
        logger.info(
            f"Training started - pretrained: {pretrained_model_name}, "
            f"num_classes: {num_classes}, freeze_encoder: {freeze_encoder}, "
            f"epochs: {num_epochs}"
        )

    for epoch in range(1, num_epochs + 1):
        train_metrics.reset_metrics()
        val_metrics.reset_metrics()

        time_start = time.time()

        # ---- Training ----
        model.train()
        running_train_loss = 0.0
        num_train_batches = 0

        train_batch_iter = train_data_shard.iter_batches(
            batch_size=batch_size,
            batch_format="numpy",
            prefetch_batches=1,
            local_shuffle_buffer_size=batch_size * 8,
            drop_last=True,
        )

        for batch in train_batch_iter:
            images_tensor, masks_tensor = process_batch(batch, is_train=True)
            images_tensor = images_tensor.to(device, dtype=torch.float)
            masks_tensor = masks_tensor.to(device, dtype=torch.long)

            optimizer.zero_grad()

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                output = model(pixel_values=images_tensor)
                logits = output["logits"]
                loss = criterion(logits, masks_tensor)

            amp_scaler.scale(loss).backward()
            amp_scaler.step(optimizer)
            amp_scaler.update()

            pred_labels = logits.argmax(dim=1)
            train_metrics.update_metrics(masks_tensor, pred_labels)

            running_train_loss += loss.item()
            num_train_batches += 1

        train_loss = running_train_loss / max(num_train_batches, 1)

        (
            train_acc,
            train_f1,
            train_prec,
            train_rec,
            _,
            train_dice,
            train_miou,
        ) = train_metrics.compute_metrics()

        # ---- Validation ----
        model.eval()
        running_val_loss = 0.0
        num_val_batches = 0

        val_batch_iter = val_data_shard.iter_batches(
            batch_size=batch_size,
            batch_format="numpy",
            drop_last=True,
        )

        with torch.no_grad():
            for batch in val_batch_iter:
                images_tensor, masks_tensor = process_batch(batch, is_train=False)
                images_tensor = images_tensor.to(device, dtype=torch.float)
                masks_tensor = masks_tensor.to(device, dtype=torch.long)

                output = model(pixel_values=images_tensor)
                logits = output["logits"]
                loss = criterion(logits, masks_tensor)

                pred_labels = logits.argmax(dim=1)
                val_metrics.update_metrics(masks_tensor, pred_labels)

                running_val_loss += loss.item()
                num_val_batches += 1

        val_loss = running_val_loss / max(num_val_batches, 1)

        (
            val_acc,
            val_f1,
            val_prec,
            val_rec,
            _,
            val_dice,
            val_miou,
        ) = val_metrics.compute_metrics()

        lr_scheduler.step()
        time_end = time.time()

        # Log epoch metrics (only from rank-0)
        if is_rank_zero:
            logger.info(
                f"Epoch: {epoch}/{num_epochs}, time: {time_end - time_start:.4f} sec."
            )
            logger.info(
                f"  Train - loss: {train_loss:.4f}, acc: {float(train_acc):.4f}, "
                f"f1: {float(train_f1):.4f}, dice: {float(train_dice):.4f}, "
                f"mIoU: {float(train_miou):.4f}, num_batches: {num_train_batches}"
            )
            logger.info(
                f"  Val   - loss: {val_loss:.4f}, acc: {float(val_acc):.4f}, "
                f"f1: {float(val_f1):.4f}, dice: {float(val_dice):.4f}, "
                f"mIoU: {float(val_miou):.4f}, num_batches: {num_val_batches}"
            )
            logger.info(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Log metrics to MLflow (only from rank-0)
        if is_rank_zero:
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": float(train_acc),
                    "train_f1": float(train_f1),
                    "train_precision": float(train_prec),
                    "train_recall": float(train_rec),
                    "train_dice": float(train_dice),
                    "train_mean_iou": float(train_miou),
                    "val_loss": val_loss,
                    "val_accuracy": float(val_acc),
                    "val_f1": float(val_f1),
                    "val_precision": float(val_prec),
                    "val_recall": float(val_rec),
                    "val_dice": float(val_dice),
                    "val_mean_iou": float(val_miou),
                    "learning_rate": optimizer.param_groups[0]["lr"],
                    "epoch_time_sec": time_end - time_start,
                },
                step=epoch,
            )

        # Report metrics to Ray Train (MUST be called by ALL workers)
        metrics = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": float(train_acc),
            "train_f1": float(train_f1),
            "train_dice": float(train_dice),
            "train_mean_iou": float(train_miou),
            "val_loss": val_loss,
            "val_accuracy": float(val_acc),
            "val_f1": float(val_f1),
            "val_dice": float(val_dice),
            "val_mean_iou": float(val_miou),
            "epoch_time_sec": time_end - time_start,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }

        if is_rank_zero:
            # Save checkpoint if validation mIoU improved
            if float(val_miou) >= best_val_miou:
                best_val_miou = float(val_miou)
                checkpoint_data = {
                    "model_state_dict": (
                        model.module.state_dict()
                        if hasattr(model, "module")
                        else model.state_dict()
                    ),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "best_val_miou": best_val_miou,
                    "model_config": {
                        "pretrained_model_name": pretrained_model_name,
                        "num_classes": num_classes,
                        "freeze_encoder": freeze_encoder,
                    },
                }
                file_model_name = path_ckpt_models / f"segformer_epoch_{epoch}.pt"
                torch.save(checkpoint_data, file_model_name)
                mlflow.log_artifact(
                    local_path=str(file_model_name),
                    artifact_path="model_artifacts",
                )
                logger.info(
                    f"  Checkpoint saved: {file_model_name} "
                    f"(val mIoU: {best_val_miou:.4f})"
                )
                file_model_name.unlink()

        # ray.train.report must be called by all workers (collective operation)
        ray.train.report(metrics=metrics)

    if is_rank_zero:
        logger.info(f"Training complete! Best validation mIoU: {best_val_miou:.4f}")
        mlflow.end_run()

    return


def train_pipeline_ray(
    pretrained_model_name: str = "nvidia/segformer-b5-finetuned-ade-640-640",
    num_classes: int = 2,
    class_names: list = None,
    freeze_encoder: bool = False,
    num_epochs: int = 50,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    batch_size: int = 8,
    loss_fn: str = "focal",
    num_workers: int = 1,
    use_gpu: bool = True,
    num_cpu_workers: int = 4,
    model_compile: bool = False,
    dataset_path: str = DATASET_PATH,
    exp_name: str = "bfp_segformer_ray_train",
    mlflow_tracking_uri: str = None,
    run_name: str = "bfp_segformer_ray_train",
    out_log_file: str = "ray_torch_trainer.log",
    ray_memory_usage_threshold: str = "0.85",
    ray_memory_monitor_refresh_ms: str = "0",
) -> None:
    """
    Main training pipeline using Ray TorchTrainer for finetuning SegFormer
    on the HOT building segmentation dataset.

    ---------
    Arguments
    ---------
    pretrained_model_name: str
        HuggingFace model identifier for pretrained SegFormer
        (default: "nvidia/segformer-b5-finetuned-ade-640-640")
    num_classes: int
        number of semantic classes (default: 2, background + building)
    class_names: list
        list of class name strings (default: None, uses ["background", "building"])
    freeze_encoder: bool
        whether to freeze the encoder and only train decode head
        (default: False)
    num_epochs: int
        number of training epochs (default: 50)
    learning_rate: float
        learning rate (default: 2e-5)
    weight_decay: float
        weight decay (default: 0.01)
    batch_size: int
        batch size per worker (default: 8)
    loss_fn: str
        loss function to use: "cross_entropy" or "focal" (default: "focal")
    num_workers: int
        number of Ray Train workers (default: 1)
    use_gpu: bool
        whether to use GPU (default: True)
    num_cpu_workers: int
        number of CPUs per worker (default: 4)
    model_compile: bool
        whether to torch.compile the model (default: False)
    dataset_path: str
        HuggingFace dataset path
    exp_name: str
        MLflow experiment name (default: "bfp_segformer_ray_train")
    mlflow_tracking_uri: str
        MLflow tracking URI (default: None, uses local file store)
    run_name: str
        name for the Ray Train run
    out_log_file: str
        path to the output log file

    -------
    Returns
    -------
    None
    """
    dir_ckpt_models = "tmp_models"
    path_ckpt_models = Path(dir_ckpt_models).resolve()

    if not path_ckpt_models.is_dir():
        path_ckpt_models.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = ["background", "building"]

    # Initialize Ray if not already running
    config_env = {
        "runtime_env": {
            "env_vars": {
                "RAY_memory_usage_threshold": ray_memory_usage_threshold,
                "RAY_memory_monitor_refresh_ms": ray_memory_monitor_refresh_ms,
            }
        }
    }

    if not ray.is_initialized():
        runtime_env = {
            "working_dir": str(Path(__file__).resolve().parent.parent),
            "env_vars": config_env["runtime_env"]["env_vars"],
        }
        ray.init(
            runtime_env=runtime_env,
            object_store_memory=5 * 1024**3,
            log_to_driver=False,
        )

    # Create Ray Datasets from HuggingFace parquet files
    logging.info(f"Loading datasets from: {dataset_path}")
    train_ds, val_ds = get_ray_datasets_4_training(dataset_path)

    # Apply preprocessing via map_batches
    train_ds = train_ds.map_batches(
        ray_preprocess,
        batch_format="numpy",
        batch_size=batch_size,
        num_cpus=1,
        compute=ray.data.TaskPoolStrategy(size=2),
    )
    val_ds = val_ds.map_batches(
        ray_preprocess,
        batch_format="numpy",
        batch_size=batch_size,
        num_cpus=1,
        compute=ray.data.TaskPoolStrategy(size=2),
    )

    logging.info(f"Train dataset schema: {train_ds.schema()}")

    # Training config passed to each worker
    train_config = {
        "pretrained_model_name": pretrained_model_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "freeze_encoder": freeze_encoder,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "loss_fn": loss_fn,
        "model_compile": model_compile,
        "exp_name": exp_name,
        "mlflow_tracking_uri": mlflow_tracking_uri,
        "path_ckpt_models": str(path_ckpt_models),
        "out_log_file": str(Path(out_log_file).resolve()),
    }

    # Scaling config for distributed training
    scaling_config = ScalingConfig(
        num_workers=num_workers,
        use_gpu=use_gpu,
        resources_per_worker={"CPU": num_cpu_workers, "GPU": 1 if use_gpu else 0},
    )

    # Run config
    run_config = RunConfig(
        name=run_name,
    )

    # Create the TorchTrainer
    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config=train_config,
        scaling_config=scaling_config,
        run_config=run_config,
        datasets={
            "train": train_ds.randomize_block_order(),
            "validation": val_ds,
        },
    )

    # Run training
    logging.info(f"Starting Ray TorchTrainer with {num_workers} worker(s)...")
    logging.info(
        f"Model: {pretrained_model_name}, Classes: {num_classes}, "
        f"Epochs: {num_epochs}"
    )
    result = trainer.fit()

    logging.info("Training complete!")
    logging.info(f"Best checkpoint: {result.best_checkpoints}")
    logging.info(f"Last metrics:\n{result.metrics_dataframe.tail(1).to_string()}")

    return
