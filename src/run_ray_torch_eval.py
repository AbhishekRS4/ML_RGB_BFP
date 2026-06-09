import argparse

from inference.eval_ray_torch import evaluate_model


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained SegFormer model on validation and test sets using Ray Data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--checkpoint-path",
        required=True,
        type=str,
        help="full path to the model checkpoint file (.pt or .pth)",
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
        "--batch-size",
        default=8,
        type=int,
        help="batch size for evaluation",
    )
    parser.add_argument(
        "--loss-fn",
        default="cross_entropy",
        type=str,
        choices=["cross_entropy", "focal"],
        help="loss function to compute evaluation loss",
    )
    parser.add_argument(
        "--dataset-path",
        default="hf://datasets/hotosm/vhr-building-segmentation/data",
        type=str,
        help="HuggingFace dataset path containing parquet files",
    )
    parser.add_argument(
        "--output-log-file",
        default="ray_torch_eval.log",
        type=str,
        help="file path for the evaluation output log",
    )

    ARGS, _ = parser.parse_known_args()
    return ARGS


def main() -> None:
    ARGS = parse_arguments()

    evaluate_model(
        checkpoint_path=ARGS.checkpoint_path,
        batch_size=ARGS.batch_size,
        num_classes=ARGS.num_classes,
        class_names=ARGS.class_names,
        loss_fn=ARGS.loss_fn,
        dataset_path=ARGS.dataset_path,
        output_log_file=ARGS.output_log_file,
    )
    return


if __name__ == "__main__":
    main()
