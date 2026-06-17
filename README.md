# A repo with Ray Torch distributed ML experiments on RGB Building Footprint dataset

## Info
* This project repo contains code for Ray Torch DDP training for building footprint streaming dataset from huggingface. The model can be effectively trained without the need to download the dataset to the disk. The Ray Torch DDP training pipelines are certainly helpful when dealing with extremely large scale dataset.
* This training pipeline works directly on the dataset hosted on HugginFace Hub so there is no need for explicit downloading of the dataset on the disk for running the training pipeline.


## Instructions
* Run the following script for DDP training on huggingface streaming dataset - [src/run_ray_torch_trainer.py](src/run_ray_torch_trainer.py)
* Run the following script for evaluation on huggingface streaming dataset - [src/run_ray_torch_eval.py](src/run_ray_torch_eval.py)


## Model Performance

| Model                                     | Val Dice  | Val mIOU  | Test Dice | Test mIOU |
| ----------------------------------------- | --------- | --------- | --------- | --------- |
| nvidia/segformer-b4-finetuned-ade-512-512 |  0.9409   |  0.7671   |  0.9157   |  0.7382   |
| nvidia/segformer-b5-finetuned-ade-512-512 |  0.9459   |  0.7765   |  0.9131   |  0.7289   |


## Notes
* The model training and eval with Ray Torch is much straight-forward and efficient for streaming datasets.