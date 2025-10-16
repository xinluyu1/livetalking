#!/bin/bash

export CUDA_VISIBLE_DEVICES=0

# the port used for backend VB service
server_port=8082
# SRS port used for HTTP API (push and pull streaming media outputs)
srs_port=1985
# config yaml file for 3D Gaussian Splatting model
gstk_config_fn='./gstk2/inference_config2b.yaml'
# model name
model='gstk'
# SRS URL that the media outputs are pushed to. If the SRS service is deployed at the other server, than change "localhost" --> IP address of that server.
srs_push_url="http://localhost:${srs_port}/rtc/v1/whip/?app=live&stream=livestream"
# Assume WebRTC protocol
transport="rtcpush"

python3 app2b_ar.py \
  --listenport $server_port \
  --transport $transport \
  --model $model \
  --gstk_config_fn $gstk_config_fn \
  --push_url $srs_push_url || exit 1

echo "Done! $(date)"
