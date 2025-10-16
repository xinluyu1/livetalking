#!/bin/bash

set -e

# v1.5
imageid="9f26ed8e7ac0" 
name="livtalk_zyx5"
data_dir="/nswap/user/zhuyixing276/src/paii"
sudo docker run -it -d --gpus all \
  --network=host \
  -v "${data_dir}:/data" \
  --name $name \
  $imageid || exit 1
