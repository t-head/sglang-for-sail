# SGLang Diffusion 单卡运行指南 · 890P / 810E

选择一个模型，按该章的顺序执行即可。每章都从宿主机开始，终端 A 运行服务，终端 B 发送请求。换模型前在 A 按 Ctrl+C 停服，输入 `exit` 退出容器，释放 8091 端口。

1. [文生视频 · Wan2.2-T2V-A14B-Diffusers](#t2v)
2. [图生视频 · Wan2.2-I2V-A14B-Diffusers](#i2v)
3. [文生音视频 · MiniMax-H3](#h3)
4. [文生图 · Qwen-Image](#qwen)

截至 2026-12-16，已核对镜像、包版本和权重索引。单卡在线推理尚未实测，表中空白表示暂无数据。示例使用低采样步数，适合检查服务和文件能否正常工作。

<a id="t2v"></a>

## 1. Wan2.2-T2V-A14B-Diffusers · 文生视频

### 1.1 模型与环境

| 项目 | 配置 |
| --- | --- |
| 模型名称 | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` |
| 宿主机权重路径 | `/ppusw/datasets/checkpoints/LLM/wan/v2.2/Wan2.2-T2V-A14B-Diffusers` |
| 容器内权重路径 | `/models/Wan2.2-T2V-A14B-Diffusers` |
| 权重文件精度 | 两个 DiT 和 VAE 为 FP32，文本编码器为 BF16 |
| [SGLang 默认推理精度](../../python/sglang/multimodal_gen/configs/pipeline_configs/wan.py) | DiT 为 BF16，文本编码器和 VAE 为 FP32 |
| 硬件 | 单张 890P（144 GiB）或 810E（96 GiB） |
| Docker 镜像 | `sglang-ppu:release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7` |
| 镜像内环境 | Python 3.12、SGLang 1.0.0、Torch 2.13.0、Triton 3.7.1、FlashAttention 3.0.0、Transformers 5.19.0 |

只需输入文字。两台参考机上均已找到模型索引。

### 1.2 终端 A · 启动 Docker 容器

在宿主机的 `sglang-for-sail` 仓库根目录执行。两台参考机均有缓存镜像，命令按上表的名称和标签查找完整地址。没有缓存时，先用仓库提供的完整地址执行 `docker pull`。用 `ppu-smi` 确认已分配的空闲卡号。

```bash
set -euo pipefail
test "$(git branch --show-current)" = feat/support-sgl-diff
MODEL=/ppusw/datasets/checkpoints/LLM/wan/v2.2/Wan2.2-T2V-A14B-Diffusers
test -r "$MODEL/model_index.json"
TAG=release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7
IMAGE=$(docker image ls --format '{{.Repository}}:{{.Tag}}' | awk -F/ -v name="sglang-ppu:$TAG" '$NF == name && !found {print; found=1}')
echo "${IMAGE:?未找到指定镜像，请先拉取}"
WORK="$PWD/AI/sglang-diffusion-ppu/t2v"
mkdir -p "$WORK"
RUN=$(mktemp -d "$WORK/run.XXXXXXXX")
git rev-parse HEAD > "$RUN/revision.txt"
git archive HEAD python | tar -x -C "$RUN"
docker image inspect "$IMAGE" --format '{{.Id}}' > "$RUN/image.txt"
ppu-smi
free -h
read -rp '物理卡号 ' CARD
[[ "$CARD" =~ ^[0-9]+$ ]]
test -c "/dev/alixpu_ppu$CARD"
echo "本次输出目录 $RUN"
docker run --rm -it --name sgl-t2v --shm-size=16g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device="/dev/alixpu_ppu$CARD" \
  -p 127.0.0.1:8091:8091 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 \
  -e SGLANG_DIFFUSION_NORM_BACKEND=triton -e PYTHONUNBUFFERED=1 \
  -v "$MODEL:/models/Wan2.2-T2V-A14B-Diffusers:ro" -v "$RUN:/out" -w /out \
  --entrypoint /bin/bash "$IMAGE" /opt/fly-tiger/entrypoint.sh /bin/bash
```

### 1.3 终端 A · 在容器内安装依赖

镜像已提供 PPU 版 Torch、Triton、FA3、PyAV 和 FFmpeg。下面用虚拟环境补齐 diffusion 依赖，并让 `sglang` 加载分支中已提交的源码。安装需要访问 Python 包源。

```bash
set -eo pipefail
python -m venv --system-site-packages /workspace/step5/AI/sglang-diffusion-ppu/venv
source /workspace/step5/AI/sglang-diffusion-ppu/venv/bin/activate
python -m pip check > before.txt || true
python -m pip list --format=freeze | grep -Ei \
  '^(sglang|sglang-kernel|torch|torchvision|torchaudio|torchao|triton|flash[-_]attn([-_]3)?|transformers|numpy|av)==' > constraints.txt
python -m pip install -c constraints.txt diffusers==0.37.0 accelerate \
  addict==2.4.0 cache-dit==1.5.1 cloudpickle==3.1.2 imageio==2.36.0 \
  imageio-ffmpeg==0.5.1 'moviepy>=2' opencv-python-headless==4.10.0.84 \
  remote-pdb==2.1.0 scikit-image==0.25.2 ftfy 2>&1 | tee install.log
python -m pip check > after.txt || true
diff -u before.txt after.txt || true
python -m pip freeze > versions.txt
export PYTHONPATH="/out/python${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
command -v ffmpeg ffprobe curl
python - <<'PY'
import sglang, torch, flash_attn_interface
from sglang.srt.utils import is_sail
from sglang.kernels.ops.diffusion import fused_norm_scale_shift
assert sglang.__file__.startswith("/out/python/")
assert "triton" in fused_norm_scale_shift.__module__
assert torch.cuda.device_count() == 1 and is_sail()
print(sglang.__file__, torch.cuda.get_device_name(0))
PY
set +e
```

确认输出包含 `/out/python/sglang/` 和卡名。如果 `pip check` 新增冲突，先查看 `install.log` 与 `after.txt`。

### 1.4 终端 A · 启动 SGLang 文生视频服务

保持当前容器和虚拟环境，前台运行以下命令。

```bash
sglang serve --model-path /models/Wan2.2-T2V-A14B-Diffusers \
  --host 0.0.0.0 --port 8091 --num-gpus 1 \
  --attention-backend fa --performance-mode memory 2>&1 | tee /out/t2v.log
```

### 1.5 终端 B · 文生视频示例

日出时，一艘小船驶过平静的湖面。等待模型加载完成，在同一宿主机另开终端，进入正在运行的容器。

```bash
docker exec -it -w /out sgl-t2v /bin/bash
```

在容器中检查服务，确认模型列表中显示 `Wan2.2-T2V-A14B-Diffusers`。

```bash
set -euo pipefail
API=http://127.0.0.1:8091/v1
curl -fsS http://127.0.0.1:8091/health
curl -fsS "$API/models"
```

先创建视频任务。返回的 `id` 用于查询进度。

```bash
SECONDS=0
curl -fsS -w 'POST HTTP %{http_code}\n' "$API/videos" \
  -F 'prompt=A small boat glides across a calm lake at sunrise.' \
  -F size=832x480 -F num_frames=17 -F fps=16 \
  -F num_inference_steps=4 -F seed=42 -o job.json
id=$(python -c 'import json; print(json.load(open("job.json"))["id"])')
echo "$id"
```

在同一终端轮询任务，完成后下载 `t2v.mp4` 并检查视频。等待超过 4 小时会停止轮询，服务端任务可能仍在运行。

```bash
while true; do
  curl -fsS --max-time 60 "$API/videos/$id" -o status.json
  state=$(python -c 'import json; print(json.load(open("status.json"))["status"])')
  case "$state" in
    completed) break ;;
    failed|cancelled|canceled) cat status.json; exit 1 ;;
  esac
  if (( SECONDS >= 14400 )); then cat status.json; exit 1; fi
  sleep 5
done
curl -fsSL -w 'GET HTTP %{http_code}\n' "$API/videos/$id/content" -o "t2v.mp4"
ffprobe -v error -count_frames -show_entries \
  stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,channels,sample_rate,duration "t2v.mp4"
ffmpeg -v error -xerror -i t2v.mp4 -map 0:v:0 -f null -
echo "请求至解码完成共 ${SECONDS} 秒"
```

**验收**　确认 `t2v.mp4` 能完整解码，目标为 832×480、17 帧、16 fps。

### 1.6 测试数据

宿主机目录为 `AI/sglang-diffusion-ppu/t2v/run.*/`，包含 `t2v.log` 和 `t2v.mp4`。耗时从提交到解码完成，包含轮询和下载时间。峰值显存可在宿主机用 `ppu-smi` 采样。

| 机型 | 卡数 | 采样步数 | HTTP 状态 | 耗时（秒） | 峰值显存（GiB） | 产物检查 |
| --- | --- | --- | --- | --- | --- | --- |
| 890P | 1 | 4 | | | | |
| 810E | 1 | 4 | | | | |

**历史八卡离线数据（2026-12-13）**　890P 跑通 1280×720、81 帧、24 fps、40 步，保存了 MP4。当时使用临时适配脚本和性能采集工具，Ulysses、Ring、CFG 并行度均为 2。这组数据仅供离线参考。

| 去噪总耗时 | 平均每步 | 解码耗时 | 日志记录的显存峰值 |
| --- | --- | --- | --- |
| 248.75 秒 | 6.22 秒 | 32.35 秒 | 69,156 MB |

<a id="i2v"></a>

## 2. Wan2.2-I2V-A14B-Diffusers · 图生视频

### 2.1 模型与环境

| 项目 | 配置 |
| --- | --- |
| 模型名称 | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` |
| 宿主机权重路径 | `/ppusw/datasets/checkpoints/LLM/wan/v2.2/Wan2.2-I2V-A14B-Diffusers` |
| 容器内权重路径 | `/models/Wan2.2-I2V-A14B-Diffusers` |
| 权重文件精度 | 两个 DiT 和 VAE 为 FP32，文本编码器为 BF16 |
| [SGLang 默认推理精度](../../python/sglang/multimodal_gen/configs/pipeline_configs/wan.py) | DiT 为 BF16，文本编码器和 VAE 为 FP32 |
| 硬件 | 单张 890P（144 GiB）或 810E（96 GiB） |
| Docker 镜像 | `sglang-ppu:release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7` |
| 镜像内环境 | Python 3.12、SGLang 1.0.0、Torch 2.13.0、Triton 3.7.1、FlashAttention 3.0.0、Transformers 5.19.0 |

使用权重目录里的 `examples/i2v_input.JPG` 作为首帧。请选择带 `-Diffusers` 后缀的目录，原始 Wan 格式缺少本例需要的索引。

### 2.2 终端 A · 启动 Docker 容器

在宿主机的 `sglang-for-sail` 仓库根目录执行。两台参考机均有缓存镜像，命令按上表的名称和标签查找完整地址。没有缓存时，先用仓库提供的完整地址执行 `docker pull`。用 `ppu-smi` 确认已分配的空闲卡号。

**权重准备**　810E 参考机已有该模型。890P 参考机缺少上述目录，可直接把下方 `MODEL` 改为已有副本的路径。若需同步，先执行下面的可选步骤，输入有完整权重的 SSH 主机名。两端需安装 rsync，且源机使用上表路径。

```bash
set -euo pipefail
read -rp '源主机名 ' WEIGHT_HOST
SRC=/ppusw/datasets/checkpoints/LLM/wan/v2.2/Wan2.2-I2V-A14B-Diffusers
COPY="$PWD/AI/sglang-diffusion-ppu/i2v/weights/Wan2.2-I2V-A14B-Diffusers"
mkdir -p "$COPY"
df -h "$COPY"
rsync -aL --partial --info=progress2 "$WEIGHT_HOST:$SRC/" "$COPY/"
ssh "$WEIGHT_HOST" "cd '$SRC' && find -L . -name '*.safetensors' -type f -exec sha256sum {} +" > "$COPY/weights.sha256"
(cd "$COPY" && sha256sum -c weights.sha256)
```

以下命令优先使用上一步的本地副本。

```bash
set -euo pipefail
test "$(git branch --show-current)" = feat/support-sgl-diff
MODEL=/ppusw/datasets/checkpoints/LLM/wan/v2.2/Wan2.2-I2V-A14B-Diffusers
if [[ -d "$PWD/AI/sglang-diffusion-ppu/i2v/weights/Wan2.2-I2V-A14B-Diffusers" ]]; then
  MODEL="$PWD/AI/sglang-diffusion-ppu/i2v/weights/Wan2.2-I2V-A14B-Diffusers"
fi
test -r "$MODEL/model_index.json"
grep -q WanImageToVideoPipeline "$MODEL/model_index.json"
test -r "$MODEL/examples/i2v_input.JPG"
TAG=release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7
IMAGE=$(docker image ls --format '{{.Repository}}:{{.Tag}}' | awk -F/ -v name="sglang-ppu:$TAG" '$NF == name && !found {print; found=1}')
echo "${IMAGE:?未找到指定镜像，请先拉取}"
WORK="$PWD/AI/sglang-diffusion-ppu/i2v"
mkdir -p "$WORK"
RUN=$(mktemp -d "$WORK/run.XXXXXXXX")
git rev-parse HEAD > "$RUN/revision.txt"
git archive HEAD python | tar -x -C "$RUN"
docker image inspect "$IMAGE" --format '{{.Id}}' > "$RUN/image.txt"
ppu-smi
free -h
read -rp '物理卡号 ' CARD
[[ "$CARD" =~ ^[0-9]+$ ]]
test -c "/dev/alixpu_ppu$CARD"
echo "本次输出目录 $RUN"
docker run --rm -it --name sgl-i2v --shm-size=16g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device="/dev/alixpu_ppu$CARD" \
  -p 127.0.0.1:8091:8091 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 \
  -e SGLANG_DIFFUSION_NORM_BACKEND=triton -e PYTHONUNBUFFERED=1 \
  -v "$MODEL:/models/Wan2.2-I2V-A14B-Diffusers:ro" -v "$RUN:/out" -w /out \
  --entrypoint /bin/bash "$IMAGE" /opt/fly-tiger/entrypoint.sh /bin/bash
```

### 2.3 终端 A · 在容器内安装依赖

镜像已提供 PPU 版 Torch、Triton、FA3、PyAV 和 FFmpeg。下面用虚拟环境补齐 diffusion 依赖，并让 `sglang` 加载分支中已提交的源码。安装需要访问 Python 包源。

```bash
set -eo pipefail
python -m venv --system-site-packages /workspace/step5/AI/sglang-diffusion-ppu/venv
source /workspace/step5/AI/sglang-diffusion-ppu/venv/bin/activate
python -m pip check > before.txt || true
python -m pip list --format=freeze | grep -Ei \
  '^(sglang|sglang-kernel|torch|torchvision|torchaudio|torchao|triton|flash[-_]attn([-_]3)?|transformers|numpy|av)==' > constraints.txt
python -m pip install -c constraints.txt diffusers==0.37.0 accelerate \
  addict==2.4.0 cache-dit==1.5.1 cloudpickle==3.1.2 imageio==2.36.0 \
  imageio-ffmpeg==0.5.1 'moviepy>=2' opencv-python-headless==4.10.0.84 \
  remote-pdb==2.1.0 scikit-image==0.25.2 ftfy 2>&1 | tee install.log
python -m pip check > after.txt || true
diff -u before.txt after.txt || true
python -m pip freeze > versions.txt
export PYTHONPATH="/out/python${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
command -v ffmpeg ffprobe curl
python - <<'PY'
import sglang, torch, flash_attn_interface
from sglang.srt.utils import is_sail
from sglang.kernels.ops.diffusion import fused_norm_scale_shift
assert sglang.__file__.startswith("/out/python/")
assert "triton" in fused_norm_scale_shift.__module__
assert torch.cuda.device_count() == 1 and is_sail()
print(sglang.__file__, torch.cuda.get_device_name(0))
PY
set +e
```

确认输出包含 `/out/python/sglang/` 和卡名。如果 `pip check` 新增冲突，先查看 `install.log` 与 `after.txt`。

### 2.4 终端 A · 启动 SGLang 图生视频服务

保持当前容器和虚拟环境，前台运行以下命令。

```bash
sglang serve --model-path /models/Wan2.2-I2V-A14B-Diffusers \
  --host 0.0.0.0 --port 8091 --num-gpus 1 \
  --attention-backend fa --performance-mode memory 2>&1 | tee /out/i2v.log
```

### 2.5 终端 B · 图生视频示例

以戴墨镜的白猫为首帧，让海浪轻轻摇动冲浪板。等待模型加载完成，在同一宿主机另开终端，进入正在运行的容器。

```bash
docker exec -it -w /out sgl-i2v /bin/bash
```

在容器中检查服务，确认模型列表中显示 `Wan2.2-I2V-A14B-Diffusers`。

```bash
set -euo pipefail
API=http://127.0.0.1:8091/v1
curl -fsS http://127.0.0.1:8091/health
curl -fsS "$API/models"
```

先创建视频任务。返回的 `id` 用于查询进度。

```bash
SECONDS=0
curl -fsS -w 'POST HTTP %{http_code}\n' "$API/videos" \
  -F 'input_reference=@/models/Wan2.2-I2V-A14B-Diffusers/examples/i2v_input.JPG;type=image/jpeg' \
  -F 'prompt=A white cat wearing sunglasses sits on a surfboard. Gentle waves rock the board.' \
  -F size=832x480 -F num_frames=17 -F fps=16 \
  -F num_inference_steps=4 -F seed=42 -o job.json
id=$(python -c 'import json; print(json.load(open("job.json"))["id"])')
echo "$id"
```

在同一终端轮询任务，完成后下载 `i2v.mp4` 并检查视频。等待超过 4 小时会停止轮询，服务端任务可能仍在运行。

```bash
while true; do
  curl -fsS --max-time 60 "$API/videos/$id" -o status.json
  state=$(python -c 'import json; print(json.load(open("status.json"))["status"])')
  case "$state" in
    completed) break ;;
    failed|cancelled|canceled) cat status.json; exit 1 ;;
  esac
  if (( SECONDS >= 14400 )); then cat status.json; exit 1; fi
  sleep 5
done
curl -fsSL -w 'GET HTTP %{http_code}\n' "$API/videos/$id/content" -o "i2v.mp4"
ffprobe -v error -count_frames -show_entries \
  stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,channels,sample_rate,duration "i2v.mp4"
ffmpeg -v error -xerror -i i2v.mp4 -map 0:v:0 -f null -
echo "请求至解码完成共 ${SECONDS} 秒"
```

**验收**　确认 `i2v.mp4` 能完整解码，目标为 832×480、17 帧、16 fps。比较首帧与输入图的构图。若按输入比例调整了画布，记录实际尺寸。

### 2.6 测试数据

宿主机目录为 `AI/sglang-diffusion-ppu/i2v/run.*/`，包含 `i2v.log` 和 `i2v.mp4`。耗时从提交到解码完成，包含轮询和下载时间。峰值显存可在宿主机用 `ppu-smi` 采样。

| 机型 | 卡数 | 采样步数 | HTTP 状态 | 耗时（秒） | 峰值显存（GiB） | 产物检查 |
| --- | --- | --- | --- | --- | --- | --- |
| 890P | 1 | 4 | | | | |
| 810E | 1 | 4 | | | | |

<a id="h3"></a>

## 3. MiniMax-H3 · 文生音视频

### 3.1 模型与环境

| 项目 | 配置 |
| --- | --- |
| 模型名称 | `MiniMaxAI/MiniMax-H3` |
| 宿主机权重路径 | `/ppusw/datasets/checkpoints/LLM/MiniMax/H3/MiniMax-H3` |
| 容器内权重路径 | `/models/MiniMax-H3` |
| 权重文件精度 | FL2VA 分区含 BF16 和 FP32 |
| [SGLang 默认推理精度](../../python/sglang/multimodal_gen/configs/pipeline_configs/minimax_h3.py) | DiT 和文本编码器为 BF16，视频和音频 VAE 为 FP32，视频解码为 FP16 |
| 硬件 | 单张 890P（144 GiB）或 810E（96 GiB） |
| Docker 镜像 | `sglang-ppu:release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7` |
| 镜像内环境 | Python 3.12、SGLang 1.0.0、Torch 2.13.0、Triton 3.7.1、FlashAttention 3.0.0、Transformers 5.19.0 |

挂载包含 `FL2VA/` 的上级目录。两台参考机均有该分区索引。单个分区约 135 GiB，建议预留至少 200 GiB 可用主机内存。

### 3.2 终端 A · 启动 Docker 容器

在宿主机的 `sglang-for-sail` 仓库根目录执行。两台参考机均有缓存镜像，命令按上表的名称和标签查找完整地址。没有缓存时，先用仓库提供的完整地址执行 `docker pull`。用 `ppu-smi` 确认已分配的空闲卡号。

```bash
set -euo pipefail
test "$(git branch --show-current)" = feat/support-sgl-diff
MODEL=/ppusw/datasets/checkpoints/LLM/MiniMax/H3/MiniMax-H3
test -r "$MODEL/FL2VA/model_index.json"
TAG=release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7
IMAGE=$(docker image ls --format '{{.Repository}}:{{.Tag}}' | awk -F/ -v name="sglang-ppu:$TAG" '$NF == name && !found {print; found=1}')
echo "${IMAGE:?未找到指定镜像，请先拉取}"
WORK="$PWD/AI/sglang-diffusion-ppu/h3"
mkdir -p "$WORK"
RUN=$(mktemp -d "$WORK/run.XXXXXXXX")
git rev-parse HEAD > "$RUN/revision.txt"
git archive HEAD python | tar -x -C "$RUN"
docker image inspect "$IMAGE" --format '{{.Id}}' > "$RUN/image.txt"
ppu-smi
free -h
read -rp '物理卡号 ' CARD
[[ "$CARD" =~ ^[0-9]+$ ]]
test -c "/dev/alixpu_ppu$CARD"
echo "本次输出目录 $RUN"
docker run --rm -it --name sgl-h3 --shm-size=16g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device="/dev/alixpu_ppu$CARD" \
  -p 127.0.0.1:8091:8091 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 \
  -e SGLANG_DIFFUSION_NORM_BACKEND=triton -e PYTHONUNBUFFERED=1 \
  -v "$MODEL:/models/MiniMax-H3:ro" -v "$RUN:/out" -w /out \
  --entrypoint /bin/bash "$IMAGE" /opt/fly-tiger/entrypoint.sh /bin/bash
```

### 3.3 终端 A · 在容器内安装依赖

镜像已提供 PPU 版 Torch、Triton、FA3、PyAV 和 FFmpeg。下面用虚拟环境补齐 diffusion 依赖，并让 `sglang` 加载分支中已提交的源码。安装需要访问 Python 包源。

```bash
set -eo pipefail
python -m venv --system-site-packages /workspace/step5/AI/sglang-diffusion-ppu/venv
source /workspace/step5/AI/sglang-diffusion-ppu/venv/bin/activate
python -m pip check > before.txt || true
python -m pip list --format=freeze | grep -Ei \
  '^(sglang|sglang-kernel|torch|torchvision|torchaudio|torchao|triton|flash[-_]attn([-_]3)?|transformers|numpy|av)==' > constraints.txt
python -m pip install -c constraints.txt diffusers==0.37.0 accelerate \
  addict==2.4.0 cache-dit==1.5.1 cloudpickle==3.1.2 imageio==2.36.0 \
  imageio-ffmpeg==0.5.1 'moviepy>=2' opencv-python-headless==4.10.0.84 \
  remote-pdb==2.1.0 scikit-image==0.25.2 ftfy 2>&1 | tee install.log
python -m pip check > after.txt || true
diff -u before.txt after.txt || true
python -m pip freeze > versions.txt
export PYTHONPATH="/out/python${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
command -v ffmpeg ffprobe curl
python - <<'PY'
import sglang, torch, flash_attn_interface
from sglang.srt.utils import is_sail
from sglang.kernels.ops.diffusion import fused_norm_scale_shift
assert sglang.__file__.startswith("/out/python/")
assert "triton" in fused_norm_scale_shift.__module__
assert torch.cuda.device_count() == 1 and is_sail()
print(sglang.__file__, torch.cuda.get_device_name(0))
PY
set +e
```

确认输出包含 `/out/python/sglang/` 和卡名。如果 `pip check` 新增冲突，先查看 `install.log` 与 `after.txt`。

### 3.4 终端 A · 启动 SGLang 文生音视频服务

保持当前容器和虚拟环境，前台运行以下命令。选择 FL2VA 分区，按层卸载文本编码器和 VAE。

```bash
sglang serve --model-path /models/MiniMax-H3 \
  --pipeline-class-name MiniMaxH3Pipeline --model-variant fl2va \
  --layerwise-offload-components text_encoder vae \
  --layerwise-resident-layers video_vae=36 \
  --host 0.0.0.0 --port 8091 --num-gpus 1 \
  --attention-backend fa --performance-mode memory 2>&1 | tee /out/h3.log
```

若显存不足，确认卡上没有其他任务，再把卸载列表改为 `dit text_encoder vae`，去掉 `--layerwise-resident-layers video_vae=36` 后重启。

### 3.5 终端 B · 文生音视频示例

三只猫吹着小铜管乐器列队走进来。生成约 5 秒的带声音视频。等待模型加载完成，在同一宿主机另开终端，进入正在运行的容器。

```bash
docker exec -it -w /out sgl-h3 /bin/bash
```

在容器中检查服务，确认模型列表中显示 `MiniMax-H3`。

```bash
set -euo pipefail
API=http://127.0.0.1:8091/v1
curl -fsS http://127.0.0.1:8091/health
curl -fsS "$API/models"
```

先创建视频任务。返回的 `id` 用于查询进度。

```bash
SECONDS=0
curl -fsS -w 'POST HTTP %{http_code}\n' "$API/videos" \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "Three cats march in playing tiny brass instruments.",
  "seconds": 5,
  "task": "t2va",
  "conditions": [],
  "target": {
    "short_edge": 768,
    "aspect_ratio": "16:9",
    "duration_seconds": 5
  },
  "num_inference_steps": 2,
  "flow_shift": 12,
  "audio_flow_shift": 3,
  "seed": 42
}' -o job.json
id=$(python -c 'import json; print(json.load(open("job.json"))["id"])')
echo "$id"
```

在同一终端轮询任务，完成后下载 `h3.mp4` 并检查视频和音频。等待超过 4 小时会停止轮询，服务端任务可能仍在运行。

```bash
while true; do
  curl -fsS --max-time 60 "$API/videos/$id" -o status.json
  state=$(python -c 'import json; print(json.load(open("status.json"))["status"])')
  case "$state" in
    completed) break ;;
    failed|cancelled|canceled) cat status.json; exit 1 ;;
  esac
  if (( SECONDS >= 14400 )); then cat status.json; exit 1; fi
  sleep 5
done
curl -fsSL -w 'GET HTTP %{http_code}\n' "$API/videos/$id/content" -o "h3.mp4"
ffprobe -v error -count_frames -show_entries \
  stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,channels,sample_rate,duration "h3.mp4"
ffmpeg -v error -xerror -i h3.mp4 -map 0:v:0 -map 0:a:0 -f null -
echo "请求至解码完成共 ${SECONDS} 秒"
```

**验收**　确认 `h3.mp4` 时长约 5 秒，视频为 24 fps，音频为 32 kHz 双声道 AAC，两条流都能解码。示例仅跑 2 步，画质评估可按 [H3 示例](../../docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx) 改为 50 步。

### 3.6 测试数据

宿主机目录为 `AI/sglang-diffusion-ppu/h3/run.*/`，包含 `h3.log` 和 `h3.mp4`。耗时从提交到解码完成，包含轮询和下载时间。峰值显存可在宿主机用 `ppu-smi` 采样。

| 机型 | 卡数 | 采样步数 | HTTP 状态 | 耗时（秒） | 峰值显存（GiB） | 产物检查 |
| --- | --- | --- | --- | --- | --- | --- |
| 890P | 1 | 2 | | | | |
| 810E | 1 | 2 | | | | |

<a id="qwen"></a>

## 4. Qwen-Image · 文生图

### 4.1 模型与环境

| 项目 | 配置 |
| --- | --- |
| 模型名称 | `Qwen/Qwen-Image` |
| 宿主机权重路径 | `/ppusw/datasets/checkpoints/LLM/qwen/v1.0/Qwen-Image` |
| 容器内权重路径 | `/models/Qwen-Image` |
| 权重文件精度 | DiT、文本编码器和 VAE 均为 BF16 |
| [SGLang 默认推理精度](../../python/sglang/multimodal_gen/configs/pipeline_configs/qwen_image.py) | DiT、文本编码器和 VAE 均为 BF16 |
| 硬件 | 单张 890P（144 GiB）或 810E（96 GiB） |
| Docker 镜像 | `sglang-ppu:release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7` |
| 镜像内环境 | Python 3.12、SGLang 1.0.0、Torch 2.13.0、Triton 3.7.1、FlashAttention 3.0.0、Transformers 5.19.0 |

使用完整的 Qwen-Image 权重，包含文本编码器、分词器、DiT 和 VAE。

### 4.2 终端 A · 启动 Docker 容器

在宿主机的 `sglang-for-sail` 仓库根目录执行。两台参考机均有缓存镜像，命令按上表的名称和标签查找完整地址。没有缓存时，先用仓库提供的完整地址执行 `docker pull`。用 `ppu-smi` 确认已分配的空闲卡号。

**权重准备**　810E 参考机已有该模型。890P 参考机缺少上述目录，可直接把下方 `MODEL` 改为已有副本的路径。若需同步，先执行下面的可选步骤，输入有完整权重的 SSH 主机名。两端需安装 rsync，且源机使用上表路径。

```bash
set -euo pipefail
read -rp '源主机名 ' WEIGHT_HOST
SRC=/ppusw/datasets/checkpoints/LLM/qwen/v1.0/Qwen-Image
COPY="$PWD/AI/sglang-diffusion-ppu/qwen/weights/Qwen-Image"
mkdir -p "$COPY"
df -h "$COPY"
rsync -aL --partial --info=progress2 "$WEIGHT_HOST:$SRC/" "$COPY/"
ssh "$WEIGHT_HOST" "cd '$SRC' && find -L . -name '*.safetensors' -type f -exec sha256sum {} +" > "$COPY/weights.sha256"
(cd "$COPY" && sha256sum -c weights.sha256)
```

以下命令优先使用上一步的本地副本。

```bash
set -euo pipefail
test "$(git branch --show-current)" = feat/support-sgl-diff
MODEL=/ppusw/datasets/checkpoints/LLM/qwen/v1.0/Qwen-Image
if [[ -d "$PWD/AI/sglang-diffusion-ppu/qwen/weights/Qwen-Image" ]]; then
  MODEL="$PWD/AI/sglang-diffusion-ppu/qwen/weights/Qwen-Image"
fi
test -r "$MODEL/model_index.json"
TAG=release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7
IMAGE=$(docker image ls --format '{{.Repository}}:{{.Tag}}' | awk -F/ -v name="sglang-ppu:$TAG" '$NF == name && !found {print; found=1}')
echo "${IMAGE:?未找到指定镜像，请先拉取}"
WORK="$PWD/AI/sglang-diffusion-ppu/qwen"
mkdir -p "$WORK"
RUN=$(mktemp -d "$WORK/run.XXXXXXXX")
git rev-parse HEAD > "$RUN/revision.txt"
git archive HEAD python | tar -x -C "$RUN"
docker image inspect "$IMAGE" --format '{{.Id}}' > "$RUN/image.txt"
ppu-smi
free -h
read -rp '物理卡号 ' CARD
[[ "$CARD" =~ ^[0-9]+$ ]]
test -c "/dev/alixpu_ppu$CARD"
echo "本次输出目录 $RUN"
docker run --rm -it --name sgl-qwen --shm-size=16g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device="/dev/alixpu_ppu$CARD" \
  -p 127.0.0.1:8091:8091 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 \
  -e SGLANG_DIFFUSION_NORM_BACKEND=triton -e PYTHONUNBUFFERED=1 \
  -v "$MODEL:/models/Qwen-Image:ro" -v "$RUN:/out" -w /out \
  --entrypoint /bin/bash "$IMAGE" /opt/fly-tiger/entrypoint.sh /bin/bash
```

### 4.3 终端 A · 在容器内安装依赖

镜像已提供 PPU 版 Torch、Triton、FA3、PyAV 和 FFmpeg。下面用虚拟环境补齐 diffusion 依赖，并让 `sglang` 加载分支中已提交的源码。安装需要访问 Python 包源。

```bash
set -eo pipefail
python -m venv --system-site-packages /workspace/step5/AI/sglang-diffusion-ppu/venv
source /workspace/step5/AI/sglang-diffusion-ppu/venv/bin/activate
python -m pip check > before.txt || true
python -m pip list --format=freeze | grep -Ei \
  '^(sglang|sglang-kernel|torch|torchvision|torchaudio|torchao|triton|flash[-_]attn([-_]3)?|transformers|numpy|av)==' > constraints.txt
python -m pip install -c constraints.txt diffusers==0.37.0 accelerate \
  addict==2.4.0 cache-dit==1.5.1 cloudpickle==3.1.2 imageio==2.36.0 \
  imageio-ffmpeg==0.5.1 'moviepy>=2' opencv-python-headless==4.10.0.84 \
  remote-pdb==2.1.0 scikit-image==0.25.2 ftfy 2>&1 | tee install.log
python -m pip check > after.txt || true
diff -u before.txt after.txt || true
python -m pip freeze > versions.txt
export PYTHONPATH="/out/python${PYTHONPATH:+:$PYTHONPATH}" HF_HUB_OFFLINE=1
command -v ffmpeg ffprobe curl
python - <<'PY'
import sglang, torch, flash_attn_interface
from sglang.srt.utils import is_sail
from sglang.kernels.ops.diffusion import fused_norm_scale_shift
assert sglang.__file__.startswith("/out/python/")
assert "triton" in fused_norm_scale_shift.__module__
assert torch.cuda.device_count() == 1 and is_sail()
print(sglang.__file__, torch.cuda.get_device_name(0))
PY
set +e
```

确认输出包含 `/out/python/sglang/` 和卡名。如果 `pip check` 新增冲突，先查看 `install.log` 与 `after.txt`。

### 4.4 终端 A · 启动 SGLang 文生图服务

保持当前容器和虚拟环境，前台运行以下命令。

```bash
sglang serve --model-path /models/Qwen-Image \
  --host 0.0.0.0 --port 8091 --num-gpus 1 \
  --attention-backend fa --performance-mode memory 2>&1 | tee /out/qwen.log
```

### 4.5 终端 B · 文生图示例

生成一张 512×512 的图片，画面是一把放在木桌上的蓝色陶瓷茶壶。等待模型加载完成，在同一宿主机另开终端，进入正在运行的容器。

```bash
docker exec -it -w /out sgl-qwen /bin/bash
```

在容器中检查服务，确认模型列表中显示 `Qwen-Image`。

```bash
set -euo pipefail
API=http://127.0.0.1:8091/v1
curl -fsS http://127.0.0.1:8091/health
curl -fsS "$API/models"
```

发送请求，把返回的 Base64 图片解码为 PNG。

```bash
SECONDS=0
curl -fsS -w 'POST HTTP %{http_code}\n' "$API/images/generations" \
  -H 'Content-Type: application/json' \
  -d '{
  "prompt": "A blue ceramic teapot on a wooden table.",
  "size": "512x512",
  "num_inference_steps": 4,
  "seed": 42,
  "response_format": "b64_json"
}' -o qwen.json
python - <<'PY'
import base64, io, json
from PIL import Image
raw = base64.b64decode(json.load(open("qwen.json"))["data"][0]["b64_json"])
im = Image.open(io.BytesIO(raw))
im.load()
assert im.size == (512, 512), im.size
im.save("qwen.png")
print(im.size, im.mode)
PY
echo "请求至解码完成共 ${SECONDS} 秒"
```

**验收**　确认 `qwen.png` 能打开，尺寸为 512×512。

### 4.6 测试数据

宿主机目录为 `AI/sglang-diffusion-ppu/qwen/run.*/`，包含 `qwen.log` 和 `qwen.png`。耗时从提交到解码完成，包含传输时间。峰值显存可在宿主机用 `ppu-smi` 采样。

| 机型 | 卡数 | 采样步数 | HTTP 状态 | 耗时（秒） | 峰值显存（GiB） | 产物检查 |
| --- | --- | --- | --- | --- | --- | --- |
| 890P | 1 | 4 | | | | |
| 810E | 1 | 4 | | | | |
