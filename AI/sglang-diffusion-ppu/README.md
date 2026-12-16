# 在 890P 和 810E 上运行 SGLang Diffusion

每次选一个模型，终端 A 启动单卡服务，终端 B 提交请求并解码产物。两端都在同一台 Linux 宿主机上操作。换模型时在 A 按 Ctrl+C，再输入 `exit`，从第 1 节重新开始。服务只映射到宿主机回环地址的 8091 端口。

**验证范围（2026-12-16）** 两台参考机均缓存 SGLang PPU 发布镜像。已检查镜像软件包、FA3 接口和下表索引文件。此前 890P 八卡 Wan T2V 离线测试用临时适配脚本保存了 1280×720、81 帧、40 步的 MP4。本分支已集成适配逻辑。下列单卡 HTTP 用例均待实测，低步数只验收流程、格式和解码。

| CASE | 模型与任务 | 磁盘精度（沿用参考文档） | 890P · 144 GiB | 810E · 96 GiB |
| --- | --- | --- | --- | --- |
| t2v | Wan-AI/Wan2.2-T2V-A14B-Diffusers 文生视频 | 两个 DiT 和 VAE FP32，文本编码器 BF16 | 有索引 | 有索引 |
| i2v | Wan-AI/Wan2.2-I2V-A14B-Diffusers 图生视频 | 同上 | 需完整副本 | 有索引和首帧 |
| h3 | MiniMaxAI/MiniMax-H3 文生音视频 | FL2VA 混合 BF16/FP32 | 有分区索引 | 有分区索引 |
| qwen | Qwen/Qwen-Image 文生图 | DiT、文本编码器、VAE 均 BF16 | 需完整副本 | 有索引 |

运行时采用各原生 pipeline 的默认组件精度，不启用额外量化。H3 的 FL2VA 分区约 135 GiB，建议至少预留 200 GiB 可用主机内存。两种卡均先使用节省显存的配置，H3 按层卸载文本编码器和 VAE。

## 1. 终端 A · 准备代码、权重和容器

在 `feat/support-sgl-diff` 仓库根目录运行 Bash。需要 Docker、Git、可访问的 Python 包源和已分配的空闲卡。`IMAGE` 填本机 SGLang PPU 镜像完整名称，标签为 `release-v1.0.0-20261202-cuda13.0.0-sdk2.2.1-41672c7`。缺权重时指定有完整副本的 SSH 主机 `WEIGHT_HOST`，两端需要 rsync 且权重根目录相同。也可设置 `WEIGHT_ROOT` 指向已有挂载。

```bash
set -euo pipefail
read -rp '模型 (t2v/i2v/h3/qwen) ' CASE
case "$CASE" in
  t2v) REL=wan/v2.2/Wan2.2-T2V-A14B-Diffusers ;;
  i2v) REL=wan/v2.2/Wan2.2-I2V-A14B-Diffusers ;;
  h3)  REL=MiniMax/H3/MiniMax-H3 ;;
  qwen) REL=qwen/v1.0/Qwen-Image ;;
  *) exit 2 ;;
esac
test "$(git branch --show-current)" = feat/support-sgl-diff
WORK="$PWD/AI/sglang-diffusion-ppu/$CASE"
mkdir -p "$WORK"
RUN=$(mktemp -d "$WORK/run.XXXXXXXX")
git rev-parse HEAD | tee "$RUN/revision.txt"
git archive HEAD python | tar -x -C "$RUN"
MODEL="${WEIGHT_ROOT:-/ppusw/datasets/checkpoints/LLM}/$REL"
INDEX=model_index.json
if [[ "$CASE" == h3 ]]; then INDEX=FL2VA/model_index.json; fi
if [[ ! -r "$MODEL/$INDEX" ]]; then
  : "${WEIGHT_HOST:?请指定完整权重所在的 SSH 主机}"
  SRC=$MODEL
  MODEL="$WORK/weights/${REL##*/}"
  mkdir -p "$MODEL"
  df -h "$WORK"
  rsync -aL --partial --info=progress2 "$WEIGHT_HOST:$SRC/" "$MODEL/"
  ssh "$WEIGHT_HOST" "cd '$SRC' && find -L . -name '*.safetensors' -type f -exec sha256sum {} +" > "$RUN/weights.sha256"
  (cd "$MODEL" && sha256sum -c "$RUN/weights.sha256")
fi
test -r "$MODEL/$INDEX"
if [[ "$CASE" == i2v ]]; then
  grep -q WanImageToVideoPipeline "$MODEL/$INDEX"
  test -r "$MODEL/examples/i2v_input.JPG"
fi
if [[ -z "${IMAGE:-}" ]]; then
  docker image ls --format '{{.Repository}}:{{.Tag}}' | grep '41672c7' || true
  read -rp '完整 SGLang PPU 镜像名 ' IMAGE
fi
docker image inspect "$IMAGE" >/dev/null || docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{.Id}}' > "$RUN/image.txt"
ppu-smi
free -h
read -rp '已分配的空闲物理卡号 ' CARD
[[ "$CARD" =~ ^[0-9]+$ ]]
test -c "/dev/alixpu_ppu$CARD"
echo "本次输出目录 $RUN"
docker run --rm -it --name sgl-diff --shm-size=16g \
  --device=/dev/alixpu --device=/dev/alixpu_ctl --device="/dev/alixpu_ppu$CARD" \
  -p 127.0.0.1:8091:8091 -e CUDA_VISIBLE_DEVICES=0 -e OMP_NUM_THREADS=4 \
  -e CASE="$CASE" -e MODEL="/models/${REL##*/}" \
  -e SGLANG_DIFFUSION_NORM_BACKEND=triton -e PYTHONUNBUFFERED=1 \
  -v "$MODEL:/models/${REL##*/}:ro" -v "$RUN:/out" -w /out \
  --entrypoint /bin/bash "$IMAGE" /opt/fly-tiger/entrypoint.sh /bin/bash
```

保留原始模型目录名以便识别配置。I2V 必须包含 Diffusers 索引和两个 DiT，原始 Wan 格式目录不可直接替换。H3 挂载包含 `FL2VA/` 的父目录。每次启动导出已提交的 Python 源码，未提交修改不会进入容器。

## 2. 终端 A · 容器内安装和自检

目标镜像自带 Python 3.12、SGLang 1.0.0、Torch 2.13.0、Triton 3.7.1、FlashAttention 3.0.0、Transformers 5.19.0、PyAV 19.0.2 和 FFmpeg。用虚拟环境复用 PPU 二进制包，按 [diffusion 依赖表](../../python/pyproject.toml) 补齐这四个模型使用的通用依赖。保留已有 PyAV，跳过其他模型的专用加速库。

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
import inspect, torch, sglang, flash_attn_interface as fa3
from sglang.srt.utils import is_sail
from sglang.kernels.ops.diffusion import fused_norm_scale_shift
from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
print(sglang.__file__, fused_norm_scale_shift.__module__)
assert sglang.__file__.startswith("/out/python/")
assert "triton" in fused_norm_scale_shift.__module__
assert torch.cuda.device_count() == 1 and is_sail()
print(torch.cuda.get_device_name(0))
for fn in (fa3.flash_attn_func, fa3.flash_attn_varlen_func):
    assert {"s_aux", "return_attn_probs"} <= set(inspect.signature(fn).parameters)
q = torch.randn((1, 16, 2, 128), device="cuda", dtype=torch.bfloat16)
out = torch.empty_like(q)
flash_attn.flash_attn_varlen_func(q, q, q, None, None, out=out)
qt = q.transpose(1, 2)
ref = torch.nn.functional.scaled_dot_product_attention(qt, qt, qt)
torch.testing.assert_close(out, ref.transpose(1, 2), atol=0.03, rtol=0.03)
cu = torch.tensor([0, 16], device="cuda", dtype=torch.int32)
packed, lse = flash_attn.flash_attn_varlen_func(
    q[0], q[0], q[0], cu, cu, max_seqlen_q=16, max_seqlen_k=16,
    return_softmax_lse=True,
)
torch.testing.assert_close(packed, out[0], atol=0.03, rtol=0.03)
assert torch.isfinite(lse).all()
PY
set +e
```

自检失败或出现新增依赖冲突时先排查 `install.log`、`constraints.txt` 和 `after.txt`。保持原有 PPU 版 Torch、FA3 与 Triton。源码优先级由 `PYTHONPATH` 控制。容器删除后虚拟环境也会删除。

## 3. 终端 A · 启动服务

```bash
args=()
if [[ "$CASE" == h3 ]]; then
  args+=(--pipeline-class-name MiniMaxH3Pipeline --model-variant fl2va
         --layerwise-offload-components text_encoder vae
         --layerwise-resident-layers video_vae=36)
fi
python -m sglang.cli.main serve --model-path "$MODEL" \
  --host 0.0.0.0 --port 8091 --num-gpus 1 --attention-backend fa \
  --performance-mode memory "${args[@]}" 2>&1 | tee "$CASE.log"
```

若 H3 显存不足，检查卡上其他进程和主机可用内存，将卸载列表改为 `dit text_encoder vae` 并去掉 `--layerwise-resident-layers video_vae=36` 后重启。记录调整后的参数。首次启动还包含权重加载及内核编译时间。

## 4. 终端 B · 发送请求并验收

等待服务就绪，在宿主机运行以下命令。

```bash
docker exec -it -w /out sgl-diff /bin/bash
```

在 B 的容器内执行。核对 `/v1/models` 输出与 `$MODEL` 一致。视频采用创建任务、轮询状态、下载内容三个步骤。图片直接返回 Base64。

```bash
set -euo pipefail
API=http://127.0.0.1:8091/v1
curl -fsS http://127.0.0.1:8091/health
curl -fsS "$API/models"
echo "$MODEL"
SECONDS=0
case "$CASE" in
  t2v|i2v)
    refs=()
    prompt='A small boat glides across a calm lake at sunrise.'
    if [[ "$CASE" == i2v ]]; then
      refs=(-F "input_reference=@$MODEL/examples/i2v_input.JPG;type=image/jpeg")
      prompt='A white cat wearing sunglasses sits on a surfboard. Gentle waves rock the board.'
    fi
    curl -fsS -w 'POST HTTP %{http_code}\n' "$API/videos" "${refs[@]}" \
      -F "prompt=$prompt" -F size=832x480 -F num_frames=17 -F fps=16 \
      -F num_inference_steps=4 -F seed=42 -o job.json ;;
  h3)
    curl -fsS -w 'POST HTTP %{http_code}\n' "$API/videos" \
      -H 'Content-Type: application/json' \
      -d '{"prompt":"Three cats march in playing tiny brass instruments.","seconds":5,"task":"t2va","conditions":[],"target":{"short_edge":768,"aspect_ratio":"16:9","duration_seconds":5.0},"num_inference_steps":2,"flow_shift":12.0,"audio_flow_shift":3.0,"seed":42}' \
      -o job.json ;;
  qwen)
    curl -fsS -w 'POST HTTP %{http_code}\n' "$API/images/generations" \
      -H 'Content-Type: application/json' \
      -d '{"prompt":"A blue ceramic teapot on a wooden table.","size":"512x512","num_inference_steps":4,"seed":42,"response_format":"b64_json"}' \
      -o qwen.json ;;
esac
if [[ "$CASE" == qwen ]]; then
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
else
  id=$(python -c 'import json; print(json.load(open("job.json"))["id"])')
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
  curl -fsSL -w 'GET HTTP %{http_code}\n' "$API/videos/$id/content" -o "$CASE.mp4"
  ffprobe -v error -count_frames -show_entries \
    stream=codec_type,codec_name,width,height,nb_read_frames,avg_frame_rate,channels,sample_rate,duration "$CASE.mp4"
  streams=(-map 0:v:0)
  if [[ "$CASE" == h3 ]]; then streams+=(-map 0:a:0); fi
  ffmpeg -v error -xerror -i "$CASE.mp4" "${streams[@]}" -f null -
fi
echo "请求至解码完成共 ${SECONDS} 秒"
```

| 用例 | 验收条件 |
| --- | --- |
| T2V | `t2v.mp4` 可完整解码，832×480、17 帧、16 fps |
| I2V | `i2v.mp4` 可完整解码，检查首帧与输入构图、实际尺寸、帧数和帧率。若按输入宽高比调整画布，记录实际值 |
| H3 | `h3.mp4` 约 5 秒，检查对齐后的画布、24 fps 视频和 32 kHz 双声道 AAC 音频，两条流都能解码 |
| Qwen | `qwen.png` 可完整解码且为 512×512 |

H3 使用 FL2VA 分区的 `t2va` 任务，2 步用于冒烟。画质复测可按 [H3 示例](../../docs/cookbook/diffusion/MiniMax/MiniMax-H3.mdx) 改为 50 步。视频只收到任务 ID 时尚未完成。请求失败时查看 `job.json`、`status.json` 和服务日志。超时退出不会取消服务端任务。

## 5. 记录与源码

每个 `run.*` 目录保存代码版本、镜像 ID、依赖、日志及请求产物。另开终端用 `ppu-smi` 采样记录显存峰值。复测时按模型和机型记录日期、卡号、HTTP 状态、耗时、峰值、产物检查和异常。服务无异常、HTTP 成功且对应媒体通过验收后再更新结论。

| 机型 | T2V | I2V | H3 | Qwen-Image |
| --- | --- | --- | --- | --- |
| 890P | 待测 | 待测 | 待测 | 待测 |
| 810E | 待测 | 待测 | 待测 | 待测 |

- [Triton 归一化](../../docs/ppu/cutedsl2triton_norm_kernel.md) 通过 `SGLANG_DIFFUSION_NORM_BACKEND=triton` 选择。
- [Diffusion FA3](../../python/sglang/multimodal_gen/runtime/layers/attention/backends/flash_attn.py) 在 PPU 上适配定长和变长输入、预分配输出和 Ring 所需的 LSE。[Wan](../../python/sglang/multimodal_gen/runtime/models/dits/wanvideo.py) 在 PPU 上分开执行 RMSNorm 和 RoPE。无需加载历史脚本或替换全局内核。
- [视频接口](../../python/sglang/multimodal_gen/runtime/entrypoints/openai/video_api.py) 和 [图片接口](../../python/sglang/multimodal_gen/runtime/entrypoints/openai/image_api.py) 给出请求字段和响应处理逻辑。
