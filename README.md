# A repo with Ray Torch distributed ML experiments on RGB Building Footprint dataset

## Info
* This project repo contains code for Ray Torch DDP training for building footprint streaming dataset from huggingface. The model can be effectively trained without the need to download the dataset to the disk. The Ray Torch DDP training pipelines are certainly helpful when dealing with extremely large scale dataset.
* This training pipeline works directly on the dataset hosted on HugginFace Hub so there is no need for explicit downloading of the dataset on the disk for running the training pipeline.
* The Ray model serving can be effectively used to scale up model serving. The code also contains a model Ray model serving pipeline and a docker image to test the Ray serving pipeline.


## Instructions for DDP training
* Run the following script for DDP training on huggingface streaming dataset - [src/run_ray_torch_trainer.py](src/run_ray_torch_trainer.py)
* Run the following script for evaluation on huggingface streaming dataset - [src/run_ray_torch_eval.py](src/run_ray_torch_eval.py)

## Instructions for Ray model serving
* Run the following script to download sample test images from HF for testing Ray model serving - [src/run_dataset_downloader.py](src/run_dataset_downloader.py)
* Run the following script for running Ray model serving - [src/run_ray_serve.py](src/run_ray_serve.py)
* Run the following script for testing Ray model serving - [src/run_ray_serve_test.py](src/run_ray_serve_test.py)
* To build the docker image with ray serve deployment app, use the bash script [scripts/build_ray_docker_image.sh](scripts/build_ray_docker_image.sh)
* To run the docker image with ray serve deployment app, use the bash script [scripts/run_ray_docker_image.sh](scripts/run_ray_docker_image.sh)

## Instructions for Kafka model serving
* Since the images are of low quality and are less in size (< 1 MB), Kafka is also used to experiment
with the message streaming
* Run the following script to download sample test images from HF for testing Kafka model serving - [src/run_dataset_downloader.py](src/run_dataset_downloader.py)
* To start the Kafka broker, use the bash script [scripts/start_kafka_broker.sh](scripts/start_kafka_broker.sh)
* Run the following script for running Kafka model serving which consumes images and publishes predictions - [src/run_kafka_serve_pub.py](src/run_kafka_serve_pub.py)
* Run the following script for testing Kafka model serving which publishes images and consumes the predictions - [src/run_kafka_serve_sub.py](src/run_kafka_serve_sub.py)
* Run the following script for computing image stats from the image topic and publishing them to a separate Kafka topic - [src/run_kafka_image_stats_pub.py](src/run_kafka_image_stats_pub.py)
* Run the following script for consuming image stats from the stats topic and logging them - [src/run_kafka_image_stats_sub.py](src/run_kafka_image_stats_sub.py)
* To stop the Kafka broker, use the bash script [scripts/stop_kafka_broker.sh](scripts/stop_kafka_broker.sh)

## Model Performance

| Model                                     | Val Dice  | Val mIOU  | Test Dice | Test mIOU |
| ----------------------------------------- | --------- | --------- | --------- | --------- |
| nvidia/segformer-b4-finetuned-ade-512-512 |  0.9409   |  0.7671   |  0.9157   |  0.7382   |
| nvidia/segformer-b5-finetuned-ade-512-512 |  0.9459   |  0.7765   |  0.9131   |  0.7289   |

## Notes
* The model training and eval with Ray Torch is straight-forward and efficient for streaming datasets.
* The model serving with Ray is straight-forward and a scalable approach. This is particularly useful for scaling distributed serving. It is stateless regarding message history.
* The model serving with Kafka is straight-forward and suitable approach for image streaming. This is particularly useful for real-time streams with persistent storage of historical messages (state management).
