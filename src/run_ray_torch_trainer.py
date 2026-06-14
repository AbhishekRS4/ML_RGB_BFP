import logging
import argparse

from trainer.train_ray_torch import train_pipeline_ray


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SegFormer for building footprint segmentation using Ray TorchTrainer",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--pretrained-model-name",
        default="nvidia/segformer-b4-finetuned-ade-512-512",
        choices=[
            "nvidia/segformer-b3-finetuned-ade-512-512",
            "nvidia/segformer-b4-finetuned-ade-512-512",
            "nvidia/segformer-b5-finetuned-ade-640-640",
        ],
        type=str,
        help="HuggingFace model identifier for the pretrained SegFormer checkpoint",
    )
    parser.add_argument(
        "--num-classes",
        default=2,
        type=int,
        help="number of semantic classes (background + building)",
    )
    parser.add_argument(
        "--class-names",
        nargs="*",
        type=str,
        default=["background", "building"],
        help="list of class names corresponding to the semantic classes",
    )
    parser.add_argument(
        "--freeze-encoder",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="whether to freeze the encoder and only train the decode head",
    )
    parser.add_argument(
        "--learning-rate",
        default=5e-5,
        type=float,
        help="learning rate to use for training",
    )
    parser.add_argument(
        "--weight-decay",
        default=0.01,
        type=float,
        help="weight decay to use for training",
    )
    parser.add_argument(
        "--batch-size",
        default=16,
        type=int,
        help="batch size per worker to use for training",
    )
    parser.add_argument(
        "--loss-fn",
        default="focal",
        type=str,
        choices=["cross_entropy", "focal"],
        help="loss function to be used for training",
    )
    parser.add_argument(
        "--num-epochs",
        default=50,
        type=int,
        help="number of epochs to train the model",
    )
    parser.add_argument(
        "--dataset-path",
        default="hf://datasets/hotosm/vhr-building-segmentation/data",
        type=str,
        help="HuggingFace dataset path containing parquet files",
    )
    parser.add_argument(
        "--num-workers",
        default=1,
        type=int,
        help="number of Ray Train workers (for distributed training)",
    )
    parser.add_argument(
        "--use-gpu",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="whether to use GPU for training",
    )
    parser.add_argument(
        "--num-cpu-workers",
        default=4,
        type=int,
        help="number of CPU workers per Ray Train worker",
    )
    parser.add_argument(
        "--model-compile",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="whether to compile the model using torch.compile",
    )
    parser.add_argument(
        "--run-name",
        default="bfp_segformer_ray_train",
        type=str,
        help="name for the Ray Train run",
    )
    parser.add_argument(
        "--exp-name",
        default="bfp_segformer_ray_train",
        type=str,
        help="MLflow experiment name",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=None,
        type=str,
        help="MLflow tracking URI (default: None, uses local file store)",
    )
    parser.add_argument(
        "--output-log-file",
        default="ray_torch_trainer.log",
        type=str,
        help="full path to the log file where training logs are recorded",
    )
    parser.add_argument(
        "--ray-memory-usage-threshold",
        default="0.85",
        type=str,
        help="RAY_memory_usage_threshold env var value for Ray runtime",
    )
    parser.add_argument(
        "--ray-memory-monitor-refresh-ms",
        default="0",
        type=str,
        help="RAY_memory_monitor_refresh_ms env var value for Ray runtime",
    )

    ARGS, _ = parser.parse_known_args()
    return ARGS


def setup_logging(output_log_file: str) -> None:
    """
    Configure logging to write to both a file and the console.

    ---------
    Arguments
    ---------
    output_log_file: str
        path to the output log file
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


def main() -> None:
    ARGS = parse_arguments()

    setup_logging(ARGS.output_log_file)

    train_pipeline_ray(
        pretrained_model_name=ARGS.pretrained_model_name,
        num_classes=ARGS.num_classes,
        class_names=ARGS.class_names,
        freeze_encoder=ARGS.freeze_encoder,
        num_epochs=ARGS.num_epochs,
        learning_rate=ARGS.learning_rate,
        weight_decay=ARGS.weight_decay,
        batch_size=ARGS.batch_size,
        loss_fn=ARGS.loss_fn,
        num_workers=ARGS.num_workers,
        use_gpu=ARGS.use_gpu,
        num_cpu_workers=ARGS.num_cpu_workers,
        model_compile=ARGS.model_compile,
        dataset_path=ARGS.dataset_path,
        exp_name=ARGS.exp_name,
        mlflow_tracking_uri=ARGS.mlflow_tracking_uri,
        run_name=ARGS.run_name,
        out_log_file=ARGS.output_log_file,
        ray_memory_usage_threshold=ARGS.ray_memory_usage_threshold,
        ray_memory_monitor_refresh_ms=ARGS.ray_memory_monitor_refresh_ms,
    )
    return


if __name__ == "__main__":
    main()
