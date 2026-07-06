# A repo with Ray Torch distributed ML experiments on RGB Building Footprint dataset

## Info
* This project repo contains code for Ray Torch DDP training for building footprint streaming dataset from huggingface. The model can be effectively trained without the need to download the dataset to the disk. The Ray Torch DDP training pipelines are certainly helpful when dealing with extremely large scale dataset.
* This training pipeline works directly on the dataset hosted on HugginFace Hub so there is no need for explicit downloading of the dataset on the disk for running the training pipeline.
* The Ray model serving can be effectively used to scale up model serving. The code also contains a model Ray model serving pipeline and a docker image to test the Ray serving pipeline.


## Instructions
* Run the following script for DDP training on huggingface streaming dataset - [src/run_ray_torch_trainer.py](src/run_ray_torch_trainer.py)
* Run the following script for evaluation on huggingface streaming dataset - [src/run_ray_torch_eval.py](src/run_ray_torch_eval.py)
* Run the following script to download sample test images from HF for testing Ray model serving - [src/run_dataset_downloader.py](src/run_dataset_downloader.py)
* Run the following script for running Ray model serving - [src/run_ray_serve.py](src/run_ray_serve.py)
* Run the following script for testing Ray model serving - [src/run_test_server.py](src/run_test_server.py)


## Model Performance

| Model                                     | Val Dice  | Val mIOU  | Test Dice | Test mIOU |
| ----------------------------------------- | --------- | --------- | --------- | --------- |
| nvidia/segformer-b4-finetuned-ade-512-512 |  0.9409   |  0.7671   |  0.9157   |  0.7382   |
| nvidia/segformer-b5-finetuned-ade-512-512 |  0.9459   |  0.7765   |  0.9131   |  0.7289   |


## Notes
* The model training and eval with Ray Torch is much straight-forward and efficient for streaming datasets.

## Deployment and serving
* To build the docker image with ray serve deployment app, use the bash script [scripts/build_docker_image.sh](scripts/build_docker_image.sh)
* To run the docker image with ray serve deployment app, use the bash script [scripts/run_docker_image.sh](scripts/run_docker_image.sh)
