#!/bin/sh
# Run on the NVIDIA worker host from a checkout of Forge Scheduler.
set -eu
cd "$(dirname "$0")/.."
device=${1:?Usage: gpu-worker.sh GPU_INDEX LOCAL_IMAGE}
image=${2:?Specify a trusted, prebuilt CUDA image with Python}
nvidia-smi -i "$device" --query-gpu=name,memory.free --format=csv
python3 -c 'import torch,sys; assert torch.cuda.device_count()>int(sys.argv[1])>=0' "$device"
docker run --rm --pull=never --network=none --gpus "device=$device" --entrypoint python "$image" \
    -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
exec python3 forge.py worker "$(hostname)-$device" --gpu "$device" --docker --image "$image"
