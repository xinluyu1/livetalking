# PaiiGen Real-Time Virtual Being Demo

This is the codebase for our real-time virtual Being (VB) demo. It consists of three key components:

1. Real-time VB service (backend, based on ```GaussianTalker``` model)
2. OpenAI relay service (in ```./live_talking/openai-relay-service```)
3. Real-time VB demo (in ```./live_talking/demo```)

A high-level overview of the architecture is illustracted below.

![Architecture of Real-Time VB Demo](./flowchart_vb_demo.png "flowchart")

The documentation for this service API can be found below:

[API Doc](https://docs.google.com/document/d/1B_12FT6c2YiL9mIu9oaeRGg18YfLZSO58wnWXqDfS0E/edit?tab=t.0#heading=h.uymj4s6fmr1v)

## 1. Preparation

For the real-time VB service, we first need to prepare: 1) Data folder that is consistent with training data; 2) Model folder which structure is consistent with [GaussianTalker](http://124.196.65.21:8081/paii/paii_3gstalker). 

### 1.1 Data Preparation

The data from the folder are used to render the VB outputs. The structure of the data folder is shown below:

```bash
├── (your dataset dir)
│   ├── (dataset name)
│       ├── ori_imgs
│           ├── 0.jpg
│           ├── 0.lms
│           ├── 1.jgp
│           ├── 1.lms
│           ├── ...
│       ├── parsing # segmentation outputs
│           ├── 0.png
│           ├── 1.png
│           ├── 2.png
│           ├── 3.png
│           ├── ...
│       ├── torso_imgs # torso images
│           ├── 0.png
│           ├── 1.png
│           ├── 2.png
│           ├── 3.png
│           ├── ...
│       ├── au.csv # from openface
│       ├── bc.jpg 
│       ├── track_params_basic.pt
│       ├── transforms_train.json
│       ├── transforms_val.json
|       ├── sil_feat.npy
```

#### Note:

a) ```track_params_basic.pt```: Processed from the original ```track_params.pt``` to significantly reduce the file size. It includes additional key ```mean_facial_mesh``` computed using the ```vertices``` data. We can run the following command to generate this pt file:

```python
cd live_talking
python3 gstk/simplify_param_pt.py \
  --input_dir <your_dataset_dir> \
  --output_dir <output_dir> # can set this to <your_dataset_dir>
```

b) ```sil_feat.npy```: The silence audio feature specific to the VB. The shape of this feature should be ```(1, 29, 16)```


### 1.2 Model Preparation

The structure of the model folder is given below. The ```GS model folder``` has the same structure as that of GaussianTalker model training outputs.

```bash
├── (model dir)
│   ├── (GS model name)
|       ├── cfg_args
│       ├── point_cloud
│           ├── iteration_10000 # can use other checkpoints with different iteration number
|               ├── deformation.pth
|               ├── deformation_accum.pth
|               ├── deformation_table.pth
|               ├── point_cloud.ply
|               ├── *.png
|   ├── deepspeech-0_1_0-b90017e8.pb # DeepSpeech model checkpoint
```


## 2. Launch the Real-Time VB Service (Backend)

Docker images are already built to enable the real-time VB service. Specifically, we need to start two micro-services sequentially. They are: 

1. ```SRS service```: It receives the streaming media outputs from backend VB service, and make it available to be pulled by the client side;
2. ```Backend VB service```: It receives the streaming audio from the client side (real-time VB demo). Then it renders the streaming media outputs and push them to SRS.

### 2.1 SRS Service

The docker image for SRS service is at ```/NAS5/speech/docker_images/srs_5.tar```. Please load the docker image prior to creating a container.

Please run the following command to start the service:

```bash
docker run -it -d -p 1935:1935 -p 1985:1985 -p 8080:8080 -p 8000:8000/udp -p 10080:10080/udp ossrs/srs:5
```

Here, TCP port ```1985``` is used for HTTP API for signaling (SDP for WebRTC); UDP port ```8000``` is the used for data transport. TCP port ```8080``` is used for SRS console (useful for service monitoring).

Suppose the SRS service is launched at Colovore 232, then we can open URL ```http://172.20.2.232:8080``` and check if the SRS service is launched properly.

### 2.2 Backend VB Service

The docker image for the backend VB service is located at ```/NAS5/speech/docker_images/paii_livetalking_v1.5.tar```. 

If the container is not created yet, run the command below:

```bash
sudo docker run -it -d --gpus all --network=host --name paii_livetalk -v <your_src_dir>:/data <image_id>
```

In the above command, 

- ```<your_src_dir>```: This is the mounted data directory that can access the repo. For example, if the path to the repo is ```/data/user/src/paii/live_talking```, then we can set ```<your_src_dir>``` to be ```/data/user/src/paii/```
- ```<image_id>```: This is the id of the backend VB docker image

After that, access the container and launch the VB service by running the start script in ```live_talking/start.sh```.

```bash
sudo docker exec -it <container_id> bash
cd /data/live_talking
nohup bash start.sh &
```

In ```start.sh```, it assumes that both the SRS service and the backend VB service are deployed at the same server. 

For the VB service, parameters are specified in ```./live_talking/gstk/inference_config.yaml```, e.g. paths to ```data folder``` and ```model folder```.

#### Important Note:
 The submodules required by GaussianTalker, i.e. ```simple-knn```, ```custom-bg-depth-diff-gaussian-rasterization``` depends on CUDA environment. Therefore, these precompiled packages may result in errors when running on a different server. In that case, we should reinstall them:

```bash
cd /data/live_talking/gstk
pip install -e submodules/custom-bg-depth-diff-gaussian-rasterization
pip install -e submodules/simple-knn
```

### 2.3 Manually installing the VB Service dependencies

Tested on Ubuntu 20.04, Python3.8.10, Pytorch 1.13.1 and CUDA 11.7

```bash
conda create -n gsstream python=3.8
conda activate gsstream
conda install pytorch==1.13.1 torchvision==0.14.1 cudatoolkit=11.7 -c pytorch
pip install -r requirements.txt
# If we need to train GaussianTalker model, please follow the installation instruction in http://124.196.65.21:8081/paii/paii_3gstalker
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
pip install tensorflow-gpu==2.8.0
pip install protobuf==3.20.1
```


## 3. Launch OpenAI Relay Service (For the Demo)

To run the real-time VB demo, we also need to launch the OpenAI relay service at the server, e.g. at Colovore 232. The scripts used are provided by OpenAI.

Note: 

1. The service is managed by Node.js ```pm2```. Make sure pm2 is installed on the server.
2. We need to create an ```.env``` file and place it under ```./live_talking/openai-relay-service```.

The ```.env``` file contains the following info:

```bash
OPENAI_API_KEY=<Your_OpenAI_Key>
PORT=3000
HOST=0.0.0.0
```

After that, we can run the following commands to launch the service.

```bash
cd ./live_talking/openai-relay-service
nohup bash start_relay.sh &
```

To verify if the service (default name is ```demo_relay_local```) is started properly, we can use the command below:

```bash
pm2 list
```

---
