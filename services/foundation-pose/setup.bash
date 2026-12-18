#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# 使用已有的上游代码和 RefinePose 权重，不下载第二份模型。
root="${FOUNDATIONPOSE_ROOT:-$PWD/../../deps/FoundationPose}"
weights="$root/weights/2023-10-28-18-33-37"
for file in "$root/learning/training/predict_pose_refine.py" "$weights/config.yml" "$weights/model_best.pth"; do
    if [[ ! -r "$file" ]]; then
        echo "缺少 $file，请将 FOUNDATIONPOSE_ROOT 指向已有的 FoundationPose 目录。" >&2
        exit 1
    fi
done

if [[ ! -d .venv ]]; then
    uv venv --python 3.12 .venv
fi
# 显式指定解释器，避免在其他项目已激活的环境中安装。
uv pip install --python .venv/bin/python torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python \
    setuptools wheel ninja numpy==2.2.6 scipy pillow trimesh==5.1.1 \
    opencv-python==4.11.0.86 open3d==0.19.0 kornia==0.8.2 warp-lang==1.12.1 \
    omegaconf h5py imageio joblib psutil pandas matplotlib transformations ruamel.yaml \
    fastapi==0.162.7 uvicorn==0.35.0 pydantic==2.14.3 requests
uv pip install --python .venv/bin/python --no-build-isolation \
    git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47 \
    git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae

echo "环境安装完成。启动服务时请保持相同的 FOUNDATIONPOSE_ROOT。"
