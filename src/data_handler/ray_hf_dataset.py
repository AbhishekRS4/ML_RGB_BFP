import io
import torch
import numpy as np

import ray
from PIL import Image
from typing import Dict, Tuple
from huggingface_hub import HfFileSystem


DATASET_PATH = "hf://datasets/hotosm/vhr-building-segmentation/data"


def ray_preprocess(
    batch: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """
    Preprocess a batch of raw parquet images and masks for Ray Data map_batches.
    Converts nested object arrays into proper numpy arrays.

    The image is converted to shape (3, H, W) float32, and the mask is
    converted to shape (H, W) int64 with binary class labels
    (0 = background, 1 = building).

    ---------
    Arguments
    ---------
    batch: Dict[str, np.ndarray]
        a batch dict from Ray Data with 'image' and 'mask' keys as read
        from parquet

    -------
    Returns
    -------
    batch: Dict[str, np.ndarray]
        the batch with 'image' as float32 arrays of shape (3, H, W) and
        'mask' as int64 arrays of shape (H, W)
    """
    images = []
    for img in batch["image"]:
        if isinstance(img, dict) and "bytes" in img:
            # HuggingFace image format stored as encoded bytes in parquet
            img_array = np.array(
                Image.open(io.BytesIO(img["bytes"])).convert("RGB")
            ).astype(np.float32)
        elif isinstance(img, np.ndarray) and img.dtype == object:
            img_array = np.stack(
                [np.stack([np.array(pixel) for pixel in row]) for row in img]
            ).astype(np.float32)
        elif isinstance(img, np.ndarray):
            img_array = img.astype(np.float32)
        else:
            img_array = np.array(img, dtype=np.float32)

        # Convert to (C, H, W) if needed
        if img_array.ndim == 3 and img_array.shape[-1] in (3, 4):
            # Take only RGB channels if RGBA
            img_array = img_array[:, :, :3]
            img_array = np.transpose(img_array, (2, 0, 1))
        elif img_array.ndim == 2:
            # Grayscale -> replicate to 3 channels
            img_array = np.stack([img_array] * 3, axis=0)

        images.append(img_array)

    masks = []
    for msk in batch["mask"]:
        if isinstance(msk, dict) and "bytes" in msk:
            mask_array = np.array(
                Image.open(io.BytesIO(msk["bytes"])).convert("L")
            ).astype(np.int64)
        elif isinstance(msk, np.ndarray) and msk.dtype == object:
            mask_array = np.stack(
                [np.stack([np.array(pixel) for pixel in row]) for row in msk]
            ).astype(np.int64)
        elif isinstance(msk, np.ndarray):
            mask_array = msk.astype(np.int64)
        else:
            mask_array = np.array(msk, dtype=np.int64)

        # Ensure mask is 2D (H, W)
        if mask_array.ndim == 3:
            mask_array = mask_array[:, :, 0]

        # Binarize mask: any nonzero value is building (class 1)
        mask_array = (mask_array > 0).astype(np.int64)

        masks.append(mask_array)

    batch["image"] = np.stack(images)
    batch["mask"] = np.stack(masks)
    return batch


def process_batch(
    batch: Dict[str, np.ndarray],
    is_train: bool = True,
    image_size: int = 256,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Convert a preprocessed Ray Data batch into PyTorch tensors.
    Applies normalization and optional training augmentations.

    Images are normalized to [0, 1] range. Training augmentations include
    random horizontal and vertical flips applied consistently to both
    image and mask.

    ---------
    Arguments
    ---------
    batch: Dict[str, np.ndarray]
        a batch dict with 'image' (float32 arrays of shape (3, H, W))
        and 'mask' (int64 arrays of shape (H, W)), as produced by
        ray_preprocess
    is_train: bool
        whether to apply training augmentations (default: True)
    image_size: int
        the expected spatial dimension of the image (default: 256)

    -------
    Returns
    -------
    (images_tensor, masks_tensor): Tuple[torch.Tensor, torch.Tensor]
        images_tensor of shape (batch_size, 3, H, W) normalized to [0, 1]
        masks_tensor of shape (batch_size, H, W) with binary class labels
    """
    images = batch["image"]
    masks = batch["mask"]

    processed_images = []
    processed_masks = []

    for img_array, msk_array in zip(images, masks):
        img_tensor = torch.from_numpy(img_array.astype(np.float32))
        msk_tensor = torch.from_numpy(msk_array.astype(np.int64))

        # Apply consistent augmentations to image and mask
        if is_train:
            # Random horizontal flip
            if torch.rand(1).item() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[-1])
                msk_tensor = torch.flip(msk_tensor, dims=[-1])

            # Random vertical flip
            if torch.rand(1).item() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[-2])
                msk_tensor = torch.flip(msk_tensor, dims=[-2])

        processed_images.append(img_tensor)
        processed_masks.append(msk_tensor)

    images_tensor = torch.stack(processed_images)
    masks_tensor = torch.stack(processed_masks)

    # Normalize images to [0, 1]
    images_tensor = images_tensor / 255.0

    return images_tensor, masks_tensor


def get_ray_datasets_4_training(
    dataset_path: str = DATASET_PATH,
) -> Tuple[ray.data.Dataset, ray.data.Dataset]:
    """
    Create Ray Datasets for training and validation from the HuggingFace
    hotosm/vhr-building-segmentation dataset in streaming mode via parquet.

    ---------
    Arguments
    ---------
    dataset_path: str
        the HuggingFace dataset path using hf:// protocol
        (default: "hf://datasets/hotosm/vhr-building-segmentation/data")

    -------
    Returns
    -------
    (train_ds, val_ds): Tuple[ray.data.Dataset, ray.data.Dataset]
        Ray datasets for training and validation splits
    """
    hf_fs = HfFileSystem()

    # List all parquet files in the dataset
    all_files = [f["name"] for f in hf_fs.ls(dataset_path)]

    train_files = [f for f in all_files if "train" in f and f.endswith(".parquet")]
    val_files = [f for f in all_files if "validation" in f and f.endswith(".parquet")]

    # Read parquet files as Ray Datasets using HfFileSystem
    train_ds = ray.data.read_parquet(train_files, filesystem=hf_fs)
    val_ds = ray.data.read_parquet(val_files, filesystem=hf_fs)

    return train_ds, val_ds


def get_ray_datasets_4_testing(
    dataset_path: str = DATASET_PATH,
) -> Tuple[ray.data.Dataset, ray.data.Dataset]:
    """
    Create Ray Datasets for validation and test splits from the HuggingFace
    hotosm/vhr-building-segmentation dataset in streaming mode via parquet.

    ---------
    Arguments
    ---------
    dataset_path: str
        the HuggingFace dataset path using hf:// protocol
        (default: "hf://datasets/hotosm/vhr-building-segmentation/data")

    -------
    Returns
    -------
    (val_ds, test_ds): Tuple[ray.data.Dataset, ray.data.Dataset]
        Ray datasets for validation and test splits
    """
    hf_fs = HfFileSystem()

    # List all parquet files in the dataset
    all_files = [f["name"] for f in hf_fs.ls(dataset_path)]

    val_files = [f for f in all_files if "validation" in f and f.endswith(".parquet")]
    test_files = [f for f in all_files if "test" in f and f.endswith(".parquet")]

    # Read parquet files as Ray Datasets using HfFileSystem
    val_ds = ray.data.read_parquet(val_files, filesystem=hf_fs)
    test_ds = ray.data.read_parquet(test_files, filesystem=hf_fs)

    return val_ds, test_ds
