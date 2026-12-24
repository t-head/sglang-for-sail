# syntax=docker/dockerfile:1.7
# SAIL (hggcrt3 native) PPU Docker image for SGLang.
#
# Built on top of the pre-assembled SAIL SGLang base image hosted on
# download.t-head.cn, which already bundles PPU SDK 2.2.1, PCCL 2.3.0,
# sailSHMEM, FFmpeg 7, SAIL PyTorch/Triton, FlashAttn/FlashMLA/FlashInfer,
# DeepGEMM/DeepEP/DeepSelect, PLA, TileLang, MSA, Mooncake, TorchCodec,
# sailify, sglang-router, ray, and build tooling (hgcc, ninja, ccache, uv).
#
# This Dockerfile only rebuilds or replaces sglang and sglang-kernel (plus any
# newly added pure-Python runtime dependencies), while pinning all preinstalled
# PPU packages so they are never overwritten.
#
# Modes (controlled via SGLANG_INSTALL_MODE):
#   - source (default for nightly): builds sglang & SAIL sglang-kernel
#     from the repository checkout using hgcc + sailify.
#   - packages (default for production): installs prebuilt sglang and/or
#     sglang-kernel wheels from SGLANG_VER_OR_URL / SGL_KERNEL_VER_OR_URL.
#
# Examples:
#   docker buildx build -f docker/ppu.Dockerfile --target runtime \
#     --build-arg SGLANG_INSTALL_MODE=source -t sglang-sail-nightly:local .
#   docker buildx build -f docker/ppu.Dockerfile --target runtime \
#     --build-arg SGLANG_INSTALL_MODE=packages \
#     --build-arg SGLANG_VER_OR_URL=https://.../sglang-1.0.0-py3-none-any.whl \
#     --build-arg SGL_KERNEL_VER_OR_URL=https://.../sglang_kernel-0.4.11-cp310-abi3-linux_x86_64.whl \
#     -t sglang-sail:local .
#   docker buildx build -f docker/ppu.Dockerfile --target framework \
#     -t sglang-sail-dev:local .

ARG PPU_BASE_IMAGE=download.t-head.cn/docker_release/sglang:1.0.0-pytorch2.13.0-ubuntu24.04-hggcrt3-py312-sdk2.2.1-202612150024
ARG PPU_SDK_BUILD=2.2.1-184ee6
ARG PCCL_VERSION=comm.2v3_release-202612051802
ARG PIP_GENERIC_INDEX=https://pypi.org/simple/
ARG BUILD_TYPE=runtime_common,tracing
ARG TRANSFORMERS_VERSION=5.19.0
ARG DEEPSEEK_RECIPE_VERSION=0.2.0
ARG SGLANG_INSTALL_MODE=source
ARG SGLANG_VER_OR_URL=
ARG SGL_KERNEL_VER_OR_URL=
ARG PYTORCH_SAIL_ARCH=ppu_10;ppu_15
ARG SGLANG_BUILD_RUST_EXTS=none
ARG MAX_JOBS=8
ARG SGL_KERNEL_COMPILE_THREADS=8

# ==============================================================================
# STAGE 0: Validate preinstalled SAIL base image & snapshot PPU package pins
# ==============================================================================
FROM ${PPU_BASE_IMAGE} AS base

ARG PPU_SDK_BUILD

USER root
SHELL ["/bin/bash", "-eo", "pipefail", "-c"]

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_BREAK_SYSTEM_PACKAGES=1

# Verify that the base image provides the expected SAIL PPU toolchain,
# communication libraries, FFmpeg 7, and PPU-native Torch/sailify, and freeze
# all non-sglang PPU package versions so later dependency resolution cannot
# downgrade or replace them.
RUN <<'EOF'
set -eux
grep -qx "version: ${PPU_SDK_BUILD}" "${PPU_SDK}/release.yaml"
grep -q 'hggcrt_version:v3' "${PPU_SDK}/VERSION.txt"
hgcc --version
test -d "${PCCL_PATH}/lib"
test -f "${SAILSHMEM_PATH}/lib/libsailshmem_host.so"
test -d /opt/ffmpeg7/lib
test -f /opt/t-head/entrypoint.sh

python3 - <<'PY'
import re
from importlib.metadata import version
from pathlib import Path
import torch
from torch.utils import cpp_extension

assert getattr(cpp_extension, "IS_PPU_EXTENSION", False) is True, (
    "SAIL native PPU PyTorch (IS_PPU_EXTENSION=True) is required"
)
assert getattr(torch.version, "sail", None), "torch.version.sail must be present"
print("Base Torch:", torch.__version__, "SAIL:", torch.version.sail)

# Collect all PPU packages pinned by the base image except sglang / sglang-kernel,
# which will be rebuilt or overridden in subsequent stages.
base_pins_src = Path("/sgl-workspace/ppu_constraints.txt")
assert base_pins_src.is_file(), f"Missing {base_pins_src} in base image"
skip = {"sglang", "sglang-kernel"}
pins = []
reqs = []
for raw in base_pins_src.read_text().splitlines():
    line = raw.strip()
    if not line or line.startswith("#") or "==" not in line:
        continue
    name = re.sub(r"[-_.]+", "-", line.split("==", 1)[0]).lower()
    if name in skip or name in ("transformers", "deepseek-recipe"):
        continue
    actual = version(name)
    pins.append(f"{name}=={actual}")
    reqs.append(name)

for required in ("torch", "triton", "sailify", "deep-gemm", "deep-ep", "flash-attn", "flash-mla", "flashinfer-python"):
    assert required in reqs, f"Expected preinstalled package missing from base image: {required}"

Path("/sgl-workspace/base-ppu-pins.txt").write_text("\n".join(sorted(set(pins))) + "\n")
Path("/sgl-workspace/base-ppu-reqs.txt").write_text("\n".join(sorted(set(reqs))) + "\n")
print(f"Snapshotted {len(set(pins))} preinstalled PPU package pins from base image.")
PY
EOF

# ==============================================================================
# STAGE 1: Build (source mode) or fetch (packages mode) sglang & sglang-kernel
# ==============================================================================
FROM base AS sglang_builder

ARG SGLANG_INSTALL_MODE
ARG SGLANG_VER_OR_URL
ARG SGL_KERNEL_VER_OR_URL
ARG PYTORCH_SAIL_ARCH
ARG SGLANG_BUILD_RUST_EXTS
ARG MAX_JOBS
ARG SGL_KERNEL_COMPILE_THREADS
ARG PIP_GENERIC_INDEX

WORKDIR /build

RUN case "${SGLANG_INSTALL_MODE}" in \
        packages|source) ;; \
        *) echo "SGLANG_INSTALL_MODE must be packages or source" >&2; exit 1 ;; \
    esac

# Copy only the source tree required to build sglang and sglang-kernel.
COPY README.md LICENSE /build/sglang/
COPY python /build/sglang/python

RUN --mount=type=tmpfs,target=/tmp <<'EOF'
set -eux
mkdir -p /out/wheels

fetch_override() {
    local pkg="$1" spec="$2"
    if [[ "${spec}" == http://* || "${spec}" == https://* ]]; then
        local base fname tmpdir
        base="$(basename "${spec%%\?*}")"
        fname="/tmp/${pkg}_${base}"
        wget --no-check-certificate -q "${spec}" -O "${fname}"
        if [[ "${fname}" == *.whl ]]; then
            cp "${fname}" /out/wheels/
        else
            tmpdir="/tmp/extract_${pkg}"
            rm -rf "${tmpdir}"
            mkdir -p "${tmpdir}"
            tar --extract --use-compress-program=pigz --file="${fname}" --directory="${tmpdir}"
            mapfile -t whls < <(find "${tmpdir}" -type f -name '*.whl')
            test "${#whls[@]}" -ge 1
            cp "${whls[@]}" /out/wheels/
        fi
    else
        python3 -m pip wheel --no-cache-dir --no-deps --no-build-isolation \
            --index-url "${PIP_GENERIC_INDEX}" --wheel-dir /out/wheels "${pkg}==${spec}"
    fi
}

if [ "${SGLANG_INSTALL_MODE}" = "source" ]; then
    # 1. Build sglang Python wheel from the checked-out repository.
    cd /build/sglang/python
    cp pyproject_other.toml pyproject.toml
    cp ../README.md ../LICENSE .
    SGLANG_BUILD_RUST_EXTS="${SGLANG_BUILD_RUST_EXTS}" \
        python3 -m build --wheel --no-isolation --outdir /out/wheels .

    # 2. Build SAIL sglang-kernel wheel via hgcc + sailify.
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
    python3 setup_sail.py bdist_wheel --dist-dir /out/wheels

    set -- /out/wheels/sglang-[0-9]*.whl
    test "$#" -eq 1 && test -f "$1"
    set -- /out/wheels/sglang_kernel-*.whl
    test "$#" -eq 1 && test -f "$1"
else
    if [ -n "${SGLANG_VER_OR_URL}" ]; then
        echo "==> Fetching sglang override: ${SGLANG_VER_OR_URL}"
        fetch_override sglang "${SGLANG_VER_OR_URL}"
    fi
    if [ -n "${SGL_KERNEL_VER_OR_URL}" ]; then
        echo "==> Fetching sglang-kernel override: ${SGL_KERNEL_VER_OR_URL}"
        fetch_override sglang-kernel "${SGL_KERNEL_VER_OR_URL}"
    fi
fi

ls -lh /out/wheels
EOF

# ==============================================================================
# STAGE 2: Install rebuilt/overridden wheels & verify SAIL runtime
# ==============================================================================
FROM base AS sglang_install

ARG BUILD_TYPE
ARG PIP_GENERIC_INDEX
ARG TRANSFORMERS_VERSION
ARG DEEPSEEK_RECIPE_VERSION

COPY --from=sglang_builder /out/wheels /tmp/new_wheels
WORKDIR /sgl-workspace

# Install new sglang / sglang-kernel wheels (if produced) and reconcile any new
# pure-Python dependencies while strictly pinning all preinstalled PPU packages.
RUN <<'EOF'
set -eux

shopt -s nullglob
new_whls=(/tmp/new_wheels/*.whl)
if [ "${#new_whls[@]}" -gt 0 ]; then
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall "${new_whls[@]}"
fi

# Refresh ppu_constraints.txt / ppu_requirements.txt using the snapshotted
# preinstalled PPU packages plus the currently installed sglang & sglang-kernel.
python3 - <<'PY'
from importlib.metadata import version
from pathlib import Path

pins = list(Path("/sgl-workspace/base-ppu-pins.txt").read_text().splitlines())
reqs = list(Path("/sgl-workspace/base-ppu-reqs.txt").read_text().splitlines())
for pkg in ("sglang", "sglang-kernel"):
    pins.append(f"{pkg}=={version(pkg)}")
    reqs.append(pkg)

Path("/sgl-workspace/ppu_constraints.txt").write_text("\n".join(sorted(set(pins))) + "\n")
Path("/sgl-workspace/ppu_requirements.txt").write_text("\n".join(sorted(set(reqs))) + "\n")
print(Path("/sgl-workspace/ppu_constraints.txt").read_text())
PY

echo "pyarrow<26" >> /sgl-workspace/ppu_constraints.txt
echo "transformers==${TRANSFORMERS_VERSION}" >> /sgl-workspace/ppu_constraints.txt
echo "deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}" >> /sgl-workspace/ppu_constraints.txt

# Build a combined local find-links view containing the base image's prebuilt
# PPU wheels (excluding replaced sglang/sglang-kernel wheels) plus /tmp/new_wheels
# so uv can satisfy all local-version pins offline without touching private repos.
mkdir -p /tmp/uv_find_links
if [ -d /wheels ]; then
    for w in /wheels/*.whl; do
        bn="$(basename "$w")"
        if [ "${#new_whls[@]}" -gt 0 ]; then
            case "${bn}" in
                sglang-[0-9]*.whl)
                    compgen -G "/tmp/new_wheels/sglang-[0-9]*.whl" > /dev/null && continue
                    ;;
                sglang_kernel-*.whl|sglang-kernel-*.whl)
                    compgen -G "/tmp/new_wheels/sglang_kernel-*.whl" > /dev/null && continue
                    compgen -G "/tmp/new_wheels/sglang-kernel-*.whl" > /dev/null && continue
                    ;;
            esac
        fi
        ln -sf "$w" "/tmp/uv_find_links/${bn}"
    done
fi
for w in "${new_whls[@]}"; do
    ln -sf "$w" "/tmp/uv_find_links/$(basename "$w")"
done

sglang_whls=(/tmp/uv_find_links/sglang-[0-9]*.whl)
test "${#sglang_whls[@]}" -eq 1 && test -e "${sglang_whls[0]}"

UV_INDEX='' UV_EXTRA_INDEX_URL='' uv pip install --system --no-config \
    $(sed 's/==.*/ /' /sgl-workspace/ppu_constraints.txt | grep -v '^pyarrow' | sed 's/^/--only-binary /') \
    -c /sgl-workspace/ppu_constraints.txt \
    -r /sgl-workspace/ppu_requirements.txt \
    --index-url "${PIP_GENERIC_INDEX}" \
    --index-strategy unsafe-best-match \
    --find-links /tmp/uv_find_links \
    "${sglang_whls[0]}[${BUILD_TYPE}]" \
    ray sglang-router \
    "transformers==${TRANSFORMERS_VERSION}" \
    "deepseek-recipe==${DEEPSEEK_RECIPE_VERSION}"

rm -rf /tmp/new_wheels /tmp/uv_find_links
python3 -m pip list --format=freeze > /sgl-workspace/constraints.txt
python3 -m pip freeze > /sgl-workspace/installed-packages.txt
EOF

# Restore execute bits on preinstalled ELF binaries whose upstream wheels were
# packed with 0600 permissions (e.g. triton/backends/ppu/bin/llvm-irformatter
# and torch/bin/torch_shm_manager in the 202612150024 SAIL base image).
RUN python3 - <<'PY'
import os, stat, sysconfig
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
roots = [site / "triton", site / "torch" / "bin", site / "mooncake"]
fixed = []
for root in roots:
    if not root.is_dir():
        continue
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        name = p.name
        if name.endswith((".so", ".a", ".o", ".pyc", ".co")) or ".so." in name:
            continue
        st = p.stat()
        if st.st_mode & 0o111:
            continue
        with p.open("rb") as f:
            if f.read(4) != b"\x7fELF":
                continue
        new_mode = stat.S_IMODE(st.st_mode) | ((stat.S_IMODE(st.st_mode) & 0o444) >> 2)
        os.chmod(p, new_mode)
        fixed.append(str(p.relative_to(site)))
print(f"Restored execute bits on {len(fixed)} ELF binaries:", fixed)
PY

# 1. Verify no preinstalled PPU package was overwritten, SAIL Torch intact,
#    and core runtime imports work.
RUN python3 - <<'PY'
import os
from importlib.metadata import version
from pathlib import Path

for raw in Path("/sgl-workspace/base-ppu-pins.txt").read_text().splitlines():
    line = raw.strip()
    if not line:
        continue
    name, expected = line.split("==", 1)
    actual = version(name)
    assert actual == expected, f"Base PPU package drifted: {name} {expected} -> {actual}"

assert version("transformers") == os.environ["TRANSFORMERS_VERSION"]
assert version("deepseek-recipe") == os.environ["DEEPSEEK_RECIPE_VERSION"]

import torch
from torch.utils import cpp_extension
assert getattr(cpp_extension, "IS_PPU_EXTENSION", False) is True, "SAIL native PPU torch required"
assert torch.__version__.split("+")[0] == "2.13.0", torch.__version__
print("torch:", torch.__version__, "cuda:", torch.version.cuda,
      "sail:", getattr(torch.version, "sail", None))

import deepseek_recipe, sgl_kernel, sglang, sglang_router
print("sglang:", sglang.__version__,
      "sglang-kernel:", version("sglang-kernel"),
      "sglang-router:", version("sglang-router"),
      "deepseek-recipe:", version("deepseek-recipe"))
from torchcodec.decoders import AudioDecoder, VideoDecoder
print("torchcodec decoders OK:", version("torchcodec"))
PY

# 2. Verify all NEEDED shared libraries resolve for sgl_kernel and PPU packages.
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
names = Path("/sgl-workspace/ppu_requirements.txt").read_text().split()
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

# 4. Verify Triton PPU and PyTorch helper binaries are executable.
RUN python3 - <<'PY'
import os, shutil, subprocess, sysconfig
from pathlib import Path

site = Path(sysconfig.get_paths()["purelib"])
irfmt = site / "triton" / "backends" / "ppu" / "bin" / "llvm-irformatter"
shm_mgr = site / "torch" / "bin" / "torch_shm_manager"
ppu_llc = shutil.which("ppu-llc")

assert irfmt.is_file() and os.access(irfmt, os.X_OK), f"not executable: {irfmt}"
assert shm_mgr.is_file() and os.access(shm_mgr, os.X_OK), f"not executable: {shm_mgr}"
assert ppu_llc and os.access(ppu_llc, os.X_OK), f"ppu-llc not executable: {ppu_llc}"

res = subprocess.run([str(irfmt), "--version"], check=True, capture_output=True, text=True)
print("llvm-irformatter OK:", res.stdout.strip().splitlines()[0])
PY

RUN mkdir -p /sgl-workspace/sglang /root/.cache/huggingface /root/.cache/sglang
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
ARG SGLANG_IMAGE_TAG=local/sglang-sail:release-v1.0.0

ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT:-unknown} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL:-} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG:-local/sglang-sail:release-v1.0.0}

LABEL org.opencontainers.image.source="https://github.com/t-head/sglang-for-sail" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.sdk.kind="sail" \
      ai.sglang.runtime="hggcrt3" \
      ai.sglang.pccl.batch="${PCCL_VERSION}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

WORKDIR /sgl-workspace/sglang
ENTRYPOINT ["bash", "/opt/t-head/entrypoint.sh"]
CMD ["/bin/bash"]
