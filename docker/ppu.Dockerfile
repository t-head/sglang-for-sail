# syntax=docker/dockerfile:1.7
# CUDA-Free (hggcrt3 / SAIL native) PPU Docker image for SGLang.
#
# Modes (controlled via SGLANG_INSTALL_MODE):
#   - source (default for nightly): builds sglang & sglang-kernel from the repo
#     checkout using hgcc + sailify while fetching the remaining PPU artifacts.
#   - packages (default for production): installs prebuilt sglang & sglang-kernel
#     from PPU_ARTIFACTS (or explicit SGLANG_VER_OR_URL / SGL_KERNEL_VER_OR_URL).
#
# Examples:
#   docker buildx build -f docker/ppu.Dockerfile --target runtime \
#     --build-arg SGLANG_INSTALL_MODE=source -t sglang-ppu-nightly:local .
#   docker buildx build -f docker/ppu.Dockerfile --target runtime \
#     --build-arg SGLANG_INSTALL_MODE=packages -t sglang-ppu:local .
#   docker buildx build -f docker/ppu.Dockerfile --target framework \
#     -t sglang-ppu-dev:local .

ARG PPU_BASE_IMAGE=download.t-head.cn/docker_release/pytorch:sdk2.2.1-2.13.0-ubuntu24.04-hggcrt3-py312-20261123
ARG UBUNTU_MIRROR=https://mirrors.ustc.edu.cn
ARG PPU_SDK_BUILD=2.2.1-184ee6
ARG BASE_PYTHON_VERSION=3.12.3
ARG NUMPY_VERSION=1.26.0
ARG PCCL_VERSION=comm.2v3_release-202612051802
ARG PCCL_BUILD=2.3.0-2ba7c2
ARG PCCL_URL=https://art-pub.eng.t-head.cn/artifactory/apackage/daily/comm.2v3_release/comm.2v3_release-202612051802/COMM/comm_release/pccl_hggcrt13_ubuntu2404.tar.gz
ARG PCCL_SHA256=e244ef1ebd5135ca57d75aa38b94b2cb8d754cf2a0db6bcd03838a2be98ce40f
ARG SAILSHMEM_URL=https://art-pub.eng.t-head.cn/artifactory/apackage/daily/comm.2v3_release/comm.2v3_release-202612051802/COMM/comm_internal/sailSHMEM_hggcrt13_ubuntu2404.tar.gz
ARG SAILSHMEM_SHA256=86cb248115c3a5e3f7848c1e715a1fa134ff443100430f6da4469951823ad830
ARG PPU_PIP_INDEX=https://download.t-head.cn/artifactory/api/pypi/pypi_index/simple
ARG PIP_GENERIC_INDEX=https://mirrors.aliyun.com/pypi/simple/
ARG BUILD_TYPE=runtime_common,tracing
ARG TRANSFORMERS_VERSION=5.19.0
ARG DEEPSEEK_RECIPE_VERSION=0.2.0
ARG FFMPEG_VERSION=7.1.3
ARG FFMPEG_SHA256=e0b04c4b43d7e6d67cb6710334fb513adf13ac860532f30e1d0ac4c231f232fb
ARG SGLANG_INSTALL_MODE=packages
ARG SGLANG_VER_OR_URL=
ARG SGL_KERNEL_VER_OR_URL=
ARG PYTORCH_SAIL_ARCH=ppu_10;ppu_15
ARG SGLANG_BUILD_RUST_EXTS=none
ARG MAX_JOBS=8
ARG SGL_KERNEL_COMPILE_THREADS=8

# Space-separated PPU CUDA-Free artifact manifest: name|version|sha256|url.
# In source mode, the sglang and sglang-kernel entries are skipped and built
# from the checked-out repository instead.
ARG PPU_ARTIFACTS="\
torch|2.13.0+4a5cc93.ppu2.2.1|29a4a63c4423cb67ed8011a50121a969f6a235a60284a1a1338a44b8126f6c26|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torch/2.13.0/2.13.0%2B4a5cc93.ppu2.2.1/torch-2.13.0-oe-hggcrt3-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
triton|3.7.1+308dd16.ppu2.2.1|0fbfbb2aa35b20c6326b4e0092a48324c27c264c4cb16a1134f5b685618e9743|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/triton/3.7.1/3.7.1%2B308dd16.ppu2.2.1/triton-3.7.1-oe-hggcrt3-ubuntu2404-py312.tar.gz \
torchvision|0.28.0+e6e55d4.ppu2.2.1|7ac4a290f6364fb22ba28071b2ee9a3f560a323199c3ffffc967f87af1447f4e|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torchvision/0.28.0/0.28.0%2Be6e55d4.ppu2.2.1/torchvision-0.28.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
torchaudio|2.11.0+34c52a6.ppu2.2.1|1a20f15e2a8e24b0c8b2d6eebc84b0565d76c9c6f5cfe0081a940484cc90829b|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torchaudio/2.11.0/2.11.0%2B34c52a6.ppu2.2.1/torchaudio-2.11.0-ce-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
torchcodec|0.15.0+dc0f10d.ppu2.2.1|02423d96462e8851c40101c44ec61d7dd0703dcbc857d114c38a08e3cc18f43f|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torchcodec/0.15.0/0.15.0%2Bdc0f10d.ppu2.2.1/torchcodec-0.15.0-ce-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
sglang|1.0.0+09a088c.ppu2.2.1|2c6afcfbdad00bc0d3a02984761f25028630504d5ec91068e6a020a7b594c718|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/sglang/1.0.0/1.0.0%2B09a088c.ppu2.2.1/sglang-1.0.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
sglang-kernel|0.4.11+09a088c.ppu2.2.1|8c1534775557683bc54a30f6090c1576b2c9c9e2f70e8ce70c4a3c40e57c921e|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/sglang-kernel/0.4.11/0.4.11%2B09a088c.ppu2.2.1/sglang-kernel-0.4.11-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
deep_gemm|1.1.0+v1.0.0.ppu2.2.1|5402dcd7ec8ffd8188309518593178dc5d540e50c20f5e7a7e72cf60805c6520|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/deep_gemm/1.1.0/1.1.0%2Bv1.0.0.ppu2.2.1/deep_gemm-1.1.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
deep_ep|2.3.0+48ea9fc.ppu2.2.1|3c05ff77af24640aab042b7d8d8a6eb7f433dc647c31fdd08bb909364ea769e3|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/deep_ep/2.3.0/2.3.0%2B48ea9fc.ppu2.2.1/deep_ep-2.3.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-sailSHMEM-comm.2v3_release-202612051802-pccl-comm.2v3_release-202612051802.tar.gz \
deep_select|1.0.0+106957b.ppu2.2.1|e3cb87c1f6751c4b7934b2bd5a1b7ed92920269b668e648314d24de4c63c4a4f|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/deep_select/1.0.0/1.0.0%2B106957b.ppu2.2.1/deep_select-1.0.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
flash_attn|2.8.2+v1.0.0.ppu2.2.1|559c718ae3e21b7bc397e1f644e2d9d84edb3eb70775f4812fa75caf65da0c5e|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/flash_attn/2.8.2/2.8.2%2Bv1.0.0.ppu2.2.1/flash_attn-2.8.2-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
flash_attn_3|3.0.0+v1.0.0.ppu2.2.1|d564fed2fcd5197b3b2f5e079376be3b9cb73a0912328893c65c7505dcc32497|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/flash_attn_3/3.0.0/2.8.2%2Bv1.0.0.ppu2.2.1/flash_attn_3-3.0.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
flash_mla|2.1.0+v1.1.1.ppu2.2.1|999448065446142d0cd2cb10c487d7c89a4859c8640371f8215367bfc764cd68|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/flash_mla/2.1.0/2.1.0%2Bv1.1.1.ppu2.2.1/flash_mla-2.1.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
flashinfer_python|0.6.18+v0.1.0.ppu2.2.1|a72ab5e8cd620a4fc3e69d3be00e83e62dd24d301a2df73c222bae71f9887948|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/flashinfer-python/0.6.18/0.6.18%2Bv0.1.0.ppu2.2.1/flashinfer-python-0.6.18-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
pla|1.1.0+v0.1.0.ppu2.2.1|abaf1fdca79d91302596c571ea5ecc69805803b1ee1a74b4445370c746254333|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/pla/1.1.0/1.1.0%2Bv0.1.0.ppu2.2.1/pla-1.1.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
tilelang|0.1.12+593339d.ppu2.2.1|e7e46bebfece4ad95dade7b757e37343fe073706da7b8f608045aae0e570236c|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/tilelang/0.1.12/0.1.12%2B593339d.ppu2.2.1/tilelang-0.1.12-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
msa_for_sail|0.1.1.dev4+4a8fde1.ppu2.2.1|ac59ad1b00874762c8b6de514ef1bd756bcf4c41559fc7bf1f529683fadefc57|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/msa_for_sail/0.1.1.dev4/0.1.1.dev4%2B4a8fde1.ppu2.2.1/msa_for_sail-0.1.1.dev4-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-v2.2.3.tar.gz \
mooncake_transfer_engine_non_cuda|0.3.12.post1+8478541.ppu2.2.1|f144ae954e5b1e0e0fc9e6ea083a7636b9191d126efaf6a6d1a4b8cde9822eaf|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/mooncake-transfer-engine-non-cuda/0.3.12.post1/0.3.12.post1%2B8478541.ppu2.2.1/mooncake-transfer-engine-non-cuda-0.3.12.post1-oe-hggcrt3-ubuntu2404-py312.tar.gz \
fast_hadamard_transform|1.0.4.post1+f71d8ec.ppu2.2.1|9fbc15dd117bf6ffe12aa6f3083f27e6b173dc554fc20bdefacb4d3b9a60ab79|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/fast_hadamard_transform/1.0.4.post1/1.0.4.post1%2Bf71d8ec.ppu2.2.1/fast_hadamard_transform-1.0.4.post1-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
nvidia_dali_ppu|1.53.0+41851aa.ppu2.2.1|dafde9b1c9c578e6fc99b54f9255f43ec4989514a71a207929754a42b9c1099d|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/nvidia-dali-ppu/1.53.0/1.53.0%2B41851aa.ppu2.2.1/nvidia-dali-ppu-1.53.0-oe-hggcrt3-ubuntu2404-py312.tar.gz \
torch_memory_saver|0.0.9+0f3d6ed.ppu2.2.1|2473e04e2365fe2399f1bd9f3ea1128c557704f9d9c17e5cb29176132eefb51a|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torch_memory_saver/0.0.9/0.0.9%2B0f3d6ed.ppu2.2.1/torch_memory_saver-0.0.9-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-comm.2v3_release-202612051802.tar.gz \
cpm_kernels|1.0.11+10b0600.ppu2.2.1|62df265aad3e20476dd484fe5e4a8ba58dddc3f394eaccbf7d9da3e3d08c30ee|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/cpm_kernels/1.0.11/1.0.11%2B10b0600.ppu2.2.1/cpm_kernels-1.0.11-oe-hggcrt3-ubuntu2404-py312.tar.gz \
cuda_bindings|13.0.0+ppu2.2.1|1b2fa0531f91d0d933384719da05f1c64fb82e2bdef0675d884ba97e4a4d0569|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/cuda-bindings/13.0.0/13.0.0%2Bppu2.2.1/cuda-bindings-13.0.0-oe-hggcrt3-ubuntu2404-py312.tar.gz \
cuda_python|13.0.0+ppu2.2.1|ac52118972d5d8b7c852330345ee44280873d6cdc42106440bc67cf32d5306a7|https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/cuda-python/13.0.0/13.0.0%2Bppu2.2.1/cuda-python-13.0.0-oe-hggcrt3-ubuntu2404-py312.tar.gz \
sailify|1.0.0+ppu2.2.1|a9ad401a0319b7c95d112b3e69682427955fd7cfacec76255d3b4447e84c92a1|https://download.t-head.cn/artifactory/pypi_tmp/2026-11-03-0938/sailify-1.0.0-py3-none-any.whl"

# ==============================================================================
# STAGE 0: Base environment (PPU SDK verification + PCCL + sailSHMEM + tools)
# ==============================================================================
FROM ${PPU_BASE_IMAGE} AS base

ARG UBUNTU_MIRROR
ARG PCCL_URL
ARG PCCL_SHA256
ARG PCCL_VERSION
ARG PCCL_BUILD
ARG SAILSHMEM_URL
ARG SAILSHMEM_SHA256
ARG PPU_PIP_INDEX
ARG PPU_SDK_BUILD
ARG BASE_PYTHON_VERSION
ARG NUMPY_VERSION

USER root
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_INDEX_URL=${PPU_PIP_INDEX} \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN <<'EOF'
set -eux
grep -qx "version: ${PPU_SDK_BUILD}" "${PPU_SDK}/release.yaml"
grep -q 'hggcrt_version:v3' "${PPU_SDK}/VERSION.txt"
hgcc --version
clang --version
asys --version
ppu-smi --version
python3 -c "import sys; assert sys.version.split()[0] == '${BASE_PYTHON_VERSION}', sys.version"
ldconfig -p | grep "${PPU_SDK}/lib" > /dev/null
EOF

RUN if [ -n "$UBUNTU_MIRROR" ]; then \
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do \
            if [ -f "$f" ]; then \
                sed -i -e "s|http://.*archive.ubuntu.com|$UBUNTU_MIRROR|g" \
                       -e "s|http://.*security.ubuntu.com|$UBUNTU_MIRROR|g" "$f"; \
            fi; \
        done; \
    fi

RUN --mount=type=cache,target=/var/cache/apt,id=ppu-base-apt \
    apt-get update && apt-get install -y --no-install-recommends \
        nasm zlib1g-dev patchelf ccache numactl libnuma1 libnuma-dev \
        libgl1 libglib2.0-0t64 librdmacm1 libibumad3 ibverbs-providers rdma-core \
        libjpeg-turbo8 libwebp7 \
        locales \
    && rm -rf /var/lib/apt/lists/*

ENV PCCL_PATH=/usr/local/pccl
RUN --mount=type=tmpfs,target=/tmp <<'EOF'
set -eux
wget --no-check-certificate -q "${PCCL_URL}" -O /tmp/pccl.tar.gz
echo "${PCCL_SHA256}  /tmp/pccl.tar.gz" | sha256sum -c -
mkdir -p /tmp/pccl
tar --extract --use-compress-program=pigz --file=/tmp/pccl.tar.gz --directory=/tmp/pccl
test -d /tmp/pccl/pccl
rm -rf /usr/local/pccl
mv /tmp/pccl/pccl /usr/local/
printf '%s\n' "${PCCL_PATH}/lib" > /etc/ld.so.conf.d/pccl.conf
ldconfig
test -d "${PCCL_PATH}/lib"
ls "${PCCL_PATH}/lib"/libpccl.so*
grep -qx "version: ${PCCL_BUILD}" "${PCCL_PATH}/release.yaml"
ldconfig -p | grep libpccl.so.2 > /dev/null
EOF

ENV CUDA_HOME=/usr/local/PPU_SDK \
    CUDA_PATH=/usr/local/PPU_SDK \
    PATH="${PCCL_PATH}/bin:${PATH}" \
    LD_LIBRARY_PATH="${PCCL_PATH}/lib:${LD_LIBRARY_PATH}"

ENV SAILSHMEM_PATH=/usr/local/sailSHMEM
RUN --mount=type=tmpfs,target=/tmp <<'EOF'
set -eux
wget --no-check-certificate -q "${SAILSHMEM_URL}" -O /tmp/sailshmem.tar.gz
echo "${SAILSHMEM_SHA256}  /tmp/sailshmem.tar.gz" | sha256sum -c -
mkdir -p /tmp/sailshmem
tar --extract --use-compress-program=pigz --file=/tmp/sailshmem.tar.gz --directory=/tmp/sailshmem
test -d /tmp/sailshmem/sailSHMEM
rm -rf /usr/local/sailSHMEM
mv /tmp/sailshmem/sailSHMEM /usr/local/
printf '%s\n' "${SAILSHMEM_PATH}/lib" > /etc/ld.so.conf.d/sailshmem.conf
ldconfig
test -f "${SAILSHMEM_PATH}/lib/libsailshmem_host.so"
ldconfig -p | grep libsailshmem_host > /dev/null
EOF

ENV PATH="${SAILSHMEM_PATH}/bin:${PATH}" \
    LD_LIBRARY_PATH="${SAILSHMEM_PATH}/lib:${LD_LIBRARY_PATH}"

RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir \
        "setuptools>=75" "setuptools-rust>=1.11" "setuptools-scm>=8" \
        wheel build packaging ninja pybind11 cython scikit-build-core uv

RUN locale-gen en_US.UTF-8
ENV LANG=en_US.UTF-8 \
    LANGUAGE=en_US:en \
    LC_ALL=en_US.UTF-8

RUN python3 -m pip install --no-cache-dir "numpy==${NUMPY_VERSION}" \
    && python3 - <<'PY'
import importlib.metadata as md, json, os
from pathlib import Path
baseline = {}
for n in ("torch", "triton", "torchvision", "numpy"):
    try:
        baseline[n] = md.version(n)
    except md.PackageNotFoundError:
        baseline[n] = None
assert baseline["numpy"] == os.environ["NUMPY_VERSION"], baseline
Path("/base-baseline.json").write_text(json.dumps(baseline, indent=1))
print("base baseline before artifact install:", baseline)
PY

# ==============================================================================
# STAGE 1: Build FFmpeg 7 shared libraries (required by torchcodec 0.15.0)
# ==============================================================================
FROM base AS ffmpeg_builder

ARG MAX_JOBS
ARG FFMPEG_VERSION
ARG FFMPEG_SHA256

WORKDIR /build/ffmpeg
RUN --mount=type=tmpfs,target=/tmp <<'EOF'
set -eux
curl --fail --location --retry 3 --connect-timeout 30 \
    "https://codeload.github.com/FFmpeg/FFmpeg/tar.gz/refs/tags/n${FFMPEG_VERSION}" \
    -o /tmp/ffmpeg.tar.gz
echo "${FFMPEG_SHA256}  /tmp/ffmpeg.tar.gz" | sha256sum -c -
tar -xzf /tmp/ffmpeg.tar.gz --strip-components=1
./configure --prefix=/opt/ffmpeg7 \
    --enable-shared --disable-static --disable-programs \
    --disable-doc --disable-debug --disable-autodetect --enable-zlib
make -j"${MAX_JOBS}"
make install
EOF

# ==============================================================================
# STAGE 2: Fetch PPU CUDA-Free artifacts & optionally build sglang/sgl-kernel
# ==============================================================================
FROM base AS ppu_wheels_builder

ARG PPU_ARTIFACTS
ARG PPU_PIP_INDEX
ARG SGLANG_INSTALL_MODE
ARG SGLANG_VER_OR_URL
ARG SGL_KERNEL_VER_OR_URL
ARG PYTORCH_SAIL_ARCH
ARG SGLANG_BUILD_RUST_EXTS
ARG MAX_JOBS
ARG SGL_KERNEL_COMPILE_THREADS

WORKDIR /build

RUN case "${SGLANG_INSTALL_MODE}" in \
        packages|source) ;; \
        *) echo "SGLANG_INSTALL_MODE must be packages or source" >&2; exit 1 ;; \
    esac

# Fetch and verify all prebuilt PPU CUDA-Free artifacts.
# In source mode, sglang and sglang-kernel are skipped here and compiled in the
# next layers so this layer stays cached across source code changes.
RUN --mount=type=tmpfs,target=/tmp <<'EOF'
set -eux
mkdir -p /wheels /tmp/dl

extract_artifact() {
    local name="$1" url="$2" sha="${3:-}"
    local base fname tmpdir
    base="$(basename "${url%%\?*}")"
    fname="/tmp/dl/${name}_${base}"
    wget --no-check-certificate -q "${url}" -O "${fname}"
    if [ -n "${sha}" ]; then
        echo "${sha}  ${fname}" | sha256sum -c -
    fi
    if [[ "${fname}" == *.whl ]]; then
        cp "${fname}" /wheels/
    else
        tmpdir="/tmp/dl/extract_${name}"
        rm -rf "${tmpdir}"
        mkdir -p "${tmpdir}"
        tar --extract --use-compress-program=pigz --file="${fname}" --directory="${tmpdir}"
        mapfile -t whls < <(find "${tmpdir}" -type f -name '*.whl')
        test "${#whls[@]}" -ge 1
        cp "${whls[@]}" /wheels/
    fi
}

fetch_override() {
    local pkg="$1" spec="$2"
    if [[ "${spec}" == http://* || "${spec}" == https://* ]]; then
        extract_artifact "${pkg}_override" "${spec}"
    else
        python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
            --index-url "${PPU_PIP_INDEX}" --wheel-dir /wheels "${pkg}==${spec}"
    fi
}

for rec in ${PPU_ARTIFACTS}; do
    IFS='|' read -r name ver sha url <<< "${rec}"
    norm_name="$(printf '%s' "${name}" | tr '[:upper:]_.' '[:lower:]--')"
    if [ "${SGLANG_INSTALL_MODE}" = "source" ]; then
        if [ "${norm_name}" = "sglang" ] || [ "${norm_name}" = "sglang-kernel" ]; then
            echo "==> Skipping ${name} in source mode (will build from checkout)"
            continue
        fi
    else
        if [ "${norm_name}" = "sglang" ] && [ -n "${SGLANG_VER_OR_URL}" ]; then
            echo "==> Overriding sglang with ${SGLANG_VER_OR_URL}"
            fetch_override sglang "${SGLANG_VER_OR_URL}"
            continue
        fi
        if [ "${norm_name}" = "sglang-kernel" ] && [ -n "${SGL_KERNEL_VER_OR_URL}" ]; then
            echo "==> Overriding sglang-kernel with ${SGL_KERNEL_VER_OR_URL}"
            fetch_override sglang-kernel "${SGL_KERNEL_VER_OR_URL}"
            continue
        fi
    fi
    echo "==> Fetching ${name}==${ver}"
    extract_artifact "${name}" "${url}" "${sha}"
done

ls -lh /wheels
EOF

# Copy only the source files needed for building sglang and sglang-kernel.
# Placed after PPU_ARTIFACTS download so source changes do not bust artifact cache.
COPY README.md LICENSE /build/sglang/
COPY python /build/sglang/python

# In source mode, install the fetched CUDA-Free torch/triton/sailify wheels into
# the builder first so sglang-kernel compiles against the exact target Torch ABI
# and sailify version.
RUN <<'EOF'
if [ "${SGLANG_INSTALL_MODE}" = "source" ]; then
    set -eux
    python3 -m pip install --no-cache-dir --no-deps /wheels/torch-*.whl /wheels/sailify-*.whl
    python3 - <<'PY'
import torch
from torch.utils import cpp_extension
assert getattr(cpp_extension, "IS_PPU_EXTENSION", False) is True, "CUDA-Free PPU torch is required"
assert getattr(torch.version, "sail", None), "torch.version.sail must be present"
print("Builder Torch:", torch.__version__, "SAIL:", torch.version.sail)
PY
    cd /build/sglang/python
    cp pyproject_other.toml pyproject.toml
    cp ../README.md ../LICENSE .
    SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS}" \
        python3 -m build --wheel --no-isolation --outdir /wheels .
    cd /build/sglang/python/sglang/kernels/aot
    set +u
    source "${PPU_SDK}/envsetup.sh"
    set -u
    unset TORCH_CUDA_ARCH_LIST SGL_KERNEL_SKIP_SAILIFY SGL_KERNEL_SKIP_THIRD_PARTY
    export PPU_HOME="${PPU_SDK}" CUDA_HOME="${PPU_SDK}" CUDA_PATH="${PPU_SDK}"
    export PYTORCH_SAIL_ARCH="${PYTORCH_SAIL_ARCH}"
    export SGL_KERNEL_USE_SAILIFY=1
    export MAX_JOBS="${MAX_JOBS}" SGL_KERNEL_COMPILE_THREADS="${SGL_KERNEL_COMPILE_THREADS}"
    cp pyproject_sail.toml pyproject.toml
    python3 setup_sail.py bdist_wheel --dist-dir /wheels
    set -- /wheels/sglang-[0-9]*.whl
    test "$#" -eq 1 && test -f "$1"
    set -- /wheels/sglang_kernel-*.whl
    test "$#" -eq 1 && test -f "$1"
fi
EOF

# Normalize wheel filenames to match their .dist-info project name.
RUN python3 - <<'PY'
import glob, os, zipfile

for w in glob.glob("/wheels/*.whl"):
    dists = {
        n.split("/")[0]
        for n in zipfile.ZipFile(w).namelist()
        if n.endswith(".dist-info/METADATA")
    }
    if len(dists) != 1:
        continue
    dist_prefix = next(iter(dists)).split("-")[0]
    base = os.path.basename(w)
    if dist_prefix != base.split("-")[0]:
        os.rename(w, os.path.join("/wheels", dist_prefix + "-" + base.split("-", 1)[1]))
PY
RUN ls -lh /wheels

# ==============================================================================
# STAGE 3: Install PPU CUDA-Free wheels & SGLang runtime dependencies
# ==============================================================================
FROM base AS ppu_deps

ARG PPU_ARTIFACTS
ARG PPU_PIP_INDEX
ARG PIP_GENERIC_INDEX
ARG BUILD_TYPE
ARG TRANSFORMERS_VERSION
ARG DEEPSEEK_RECIPE_VERSION
ARG NUMPY_VERSION

COPY --from=ffmpeg_builder /opt/ffmpeg7/lib /opt/ffmpeg7/lib
ENV LD_LIBRARY_PATH="/opt/ffmpeg7/lib:${LD_LIBRARY_PATH}"

COPY --from=ppu_wheels_builder /wheels /tmp/wheels/ppu
WORKDIR /sgl-workspace

RUN python3 -m pip install --no-cache-dir --no-deps /tmp/wheels/ppu/*.whl

RUN python3 - <<'PY'
import os, re
from importlib.metadata import version
from pathlib import Path

names = ["torch", "torchvision", "torchaudio", "numpy"]
names += [r.split("|")[0] for r in os.environ["PPU_ARTIFACTS"].split() if r]
seen, pins = set(), []
for n in names:
    key = re.sub(r"[-_.]+", "-", n).lower()
    if key in seen:
        continue
    seen.add(key)
    pins.append(f"{key}=={version(n)}")
Path("/sgl-workspace/ppu_constraints.txt").write_text("\n".join(sorted(pins)) + "\n")
Path("/sgl-workspace/ppu_requirements.txt").write_text("\n".join(sorted(seen)) + "\n")
print(Path("/sgl-workspace/ppu_constraints.txt").read_text())
PY

RUN set -eux; \
    echo "pyarrow<26" >> /sgl-workspace/ppu_constraints.txt; \
    echo "transformers==${TRANSFORMERS_VERSION}" >> /sgl-workspace/ppu_constraints.txt; \
    echo "deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}" >> /sgl-workspace/ppu_constraints.txt; \
    set -- /tmp/wheels/ppu/sglang-[0-9]*.whl; \
    test "$#" -eq 1 && test -f "$1"; \
    UV_INDEX='' UV_EXTRA_INDEX_URL='' uv pip install --system --no-config \
        $(sed 's/==.*/ /' /sgl-workspace/ppu_constraints.txt | grep -v '^pyarrow' | sed 's/^/--only-binary /') \
        -c /sgl-workspace/ppu_constraints.txt \
        -r /sgl-workspace/ppu_requirements.txt \
        --index-url "${PPU_PIP_INDEX}" \
        --extra-index-url "${PIP_GENERIC_INDEX}" \
        --index-strategy unsafe-best-match \
        --find-links /tmp/wheels/ppu \
        "$1[${BUILD_TYPE}]" \
        ray sglang-router \
        "transformers==${TRANSFORMERS_VERSION}" \
        "deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}"; \
    rm -rf /tmp/wheels; \
    python3 -m pip list --format=freeze > /sgl-workspace/constraints.txt

# ==============================================================================
# STAGE 4: Build-time verification & entrypoint setup
# ==============================================================================
FROM ppu_deps AS sglang_install

ARG PPU_ARTIFACTS
ARG SGLANG_INSTALL_MODE
ARG SGLANG_VER_OR_URL
ARG SGL_KERNEL_VER_OR_URL
ARG TRANSFORMERS_VERSION
ARG DEEPSEEK_RECIPE_VERSION
ARG NUMPY_VERSION
ARG PYTORCH_SAIL_ARCH

# 1. Verify package versions, base torch/triton replacement, CUDA-Free flag, imports.
RUN python3 - <<'PY'
import json, os, re
from importlib.metadata import version
from pathlib import Path

mode = os.environ["SGLANG_INSTALL_MODE"]
sglang_override = bool(os.environ.get("SGLANG_VER_OR_URL"))
kernel_override = bool(os.environ.get("SGL_KERNEL_VER_OR_URL"))

for rec in [r for r in os.environ["PPU_ARTIFACTS"].split() if r]:
    name, target = rec.split("|")[0], rec.split("|")[1]
    norm = re.sub(r"[-_.]+", "-", name).lower()
    if norm == "sglang" and (mode == "source" or sglang_override):
        continue
    if norm == "sglang-kernel" and (mode == "source" or kernel_override):
        continue
    actual = version(name)
    assert actual == target, (name, actual, target)

assert version("transformers") == os.environ["TRANSFORMERS_VERSION"]
assert version("deepseek-recipe") == os.environ["DEEPSEEK_RECIPE_VERSION"]
assert version("numpy") == os.environ["NUMPY_VERSION"], version("numpy")

baseline = json.loads(Path("/base-baseline.json").read_text())
for n in ("torch", "triton"):
    target = next(r.split("|")[1] for r in os.environ["PPU_ARTIFACTS"].split()
                  if r.split("|")[0] == n)
    assert version(n) == target, (n, version(n), target)
    print(f"{n}: base {baseline.get(n)} -> installed {version(n)}")

import torch
from torch.utils import cpp_extension
assert getattr(cpp_extension, "IS_PPU_EXTENSION", False) is True, "cuda-free PPU torch required"
assert torch.__version__.split("+")[0] == "2.13.0", torch.__version__
print("torch:", torch.__version__, "cuda:", torch.version.cuda,
      "sail:", getattr(torch.version, "sail", None))

import deepseek_recipe, sglang, sglang_router
print("sglang:", sglang.__version__, "sglang-kernel:", version("sglang-kernel"),
      "sglang-router:", version("sglang-router"),
      "deepseek-recipe:", version("deepseek-recipe"))
from torchcodec.decoders import AudioDecoder, VideoDecoder
print("torchcodec decoders OK:", version("torchcodec"))
PY

# 2. Verify all NEEDED shared libraries resolve for PPU artifact extensions.
RUN python3 - <<'PY'
import os, re, subprocess, sysconfig
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
env = dict(os.environ)
extra = [str(site / "torch" / "lib"), "/opt/ffmpeg7/lib",
         os.environ.get("PPU_SDK", "/usr/local/PPU_SDK") + "/lib",
         os.environ.get("PCCL_PATH", "/usr/local/pccl") + "/lib",
         os.environ.get("SAILSHMEM_PATH", "/usr/local/sailSHMEM") + "/lib"]
env["LD_LIBRARY_PATH"] = ":".join(extra + [env.get("LD_LIBRARY_PATH", "")])
names = [r.split("|")[0] for r in os.environ["PPU_ARTIFACTS"].split() if r]
norm = lambda s: re.sub(r"[-_.]+", "_", s).lower()
targets = {norm(n) for n in names} | {"sgl_kernel"}
missing = {}
checked = 0
for so in site.rglob("*.so"):
    top = norm(so.relative_to(site).parts[0])
    if not any(top == t or top.startswith(t + "_") or t.startswith(top + "_") for t in targets):
        continue
    out = subprocess.run(["ldd", str(so)], capture_output=True, text=True,
                         env=dict(env, LD_LIBRARY_PATH=str(so.parent) + ":" + env["LD_LIBRARY_PATH"])).stdout
    checked += 1
    for line in out.splitlines():
        if "not found" in line:
            missing.setdefault(line.split("=>")[0].strip(), set()).add(so.name)
assert not missing, {k: sorted(v) for k, v in missing.items()}
print("shared objects checked:", checked, "- all NEEDED libraries resolved")
PY

# 3. Verify embedded PPU device code in sglang-kernel shared objects.
RUN python3 - <<'PY'
import re, subprocess, sysconfig
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
codes = set()
for so in list(site.rglob("sglang_kernel*/**/*.so")) + list(site.rglob("sgl_kernel*/**/*.so")):
    text = subprocess.run(["strings", "-a", str(so)], capture_output=True, text=True).stdout
    codes |= set(re.findall(r"ppu00[0-9]+", text))
assert codes, "no PPU device code found in sglang kernel"
assert codes <= {"ppu001", "ppu0015"}, codes
print("sglang kernel device codes:", sorted(codes))
PY

RUN mkdir -p /sgl-workspace/sglang /root/.cache/huggingface /root/.cache/sglang \
    && python3 -m pip freeze > /sgl-workspace/installed-packages.txt

RUN <<'EOF'
set -eux
mkdir -p /opt/t-head
cat > /opt/t-head/entrypoint.sh <<'SH'
#!/bin/bash
echo "================================="
echo "PPU SDK Version:    ${PPU_VERSION}"
echo "Python Version:     $(python3 --version)"
echo "================================="
test -f "${PPU_SDK}/envsetup.sh" && source "${PPU_SDK}/envsetup.sh"
test -f "${PCCL_PATH}/envsetup.sh" && source "${PCCL_PATH}/envsetup.sh"
export CUDA_HOME="${PPU_SDK}"
export CUDA_PATH="${PPU_SDK}"
export UMD_PLATFORM_TYPE=1
export HGGC_DRIVER_CANDIDATE=UMD
test -e /dev/alixpu_ctl || echo '[WARNING] /dev/alixpu_ctl not exist in container, ppu-smi cannot work well, add --device=/dev/alixpu_ctl to fix'
test -e /dev/alixpu || echo '[WARNING] /dev/alixpu not exist in container, PPU cannot work well, add --device=/dev/alixpu to fix'
test -n "$(find /dev -type c \( -name 'alixpu_ppu*' -o -name 'alixpu-cap*' \) -print -quit)" || echo '[WARNING] Not found any PPU or MIG device in container'
if which ppu-smi > /dev/null 2>&1; then ppu-smi -q | grep --color=never -e Version -e '^PPU'; fi
if [[ "$#" -eq 0 ]]; then
    exec "/bin/bash"
else
    exec "$@"
fi
SH
chmod 755 /opt/t-head/entrypoint.sh
EOF

ENV SGLANG_RUST_BUILD_MODE=never

# ==============================================================================
# Development Target (optional: --target framework)
# ==============================================================================
FROM sglang_install AS framework

WORKDIR /sgl-workspace

RUN --mount=type=cache,target=/var/cache/apt,id=ppu-framework-apt \
    apt-get update && apt-get install -y --no-install-recommends \
        gdb ninja-build vim tmux htop zsh tree silversearcher-ag less \
        infiniband-diags perftest \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

RUN --mount=type=cache,target=/root/.cache/pip \
    python3 -m pip install -c /sgl-workspace/constraints.txt \
        pre-commit pytest black isort icdiff py-spy pandas matplotlib tabulate

COPY docker/configs/opt/.vimrc /root/.vimrc
COPY docker/configs/opt/.tmux.conf /root/.tmux.conf

WORKDIR /sgl-workspace/sglang
ENTRYPOINT ["bash", "/opt/t-head/entrypoint.sh"]
CMD ["/bin/bash"]

# ==============================================================================
# Default Runtime Target (keep build provenance at the end to preserve cache)
# ==============================================================================
FROM sglang_install AS runtime

ARG PCCL_VERSION
ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang-ppu:release-v1.0.0

ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang-ppu:release-v1.0.0}

LABEL org.opencontainers.image.source="https://github.com/t-head/sglang-for-sail" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.sdk.kind="cuda_free" \
      ai.sglang.runtime="hggcrt3" \
      ai.sglang.pccl.batch="${PCCL_VERSION}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

WORKDIR /sgl-workspace/sglang
ENTRYPOINT ["bash", "/opt/t-head/entrypoint.sh"]
CMD ["/bin/bash"]
