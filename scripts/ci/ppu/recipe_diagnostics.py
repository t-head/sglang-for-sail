# SPDX-License-Identifier: Apache-2.0
"""Describe failures with allowlisted public evidence only."""

import json
import os
import re
import stat
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SERVICE_ROLES = ("prefill", "decode", "router")
SERVICE_REASONS = {"server_exit", "readiness_timeout", "spawn_error", "health_check_error"}
ERROR_RULES = {
    "cuda_oom": (r"CUDA out of memory|torch\.OutOfMemoryError", "CUDA device memory exhausted"),
    "host_oom": (r"OOMKilled|MemoryError", "Host memory exhausted or OOM kill reported"),
    "python_import": (r"ModuleNotFoundError|ImportError|undefined symbol", "Python import or library symbol resolution failed"),
    "invalid_server_args": (r"unrecognized arguments|argument .+: invalid choice", "Server arguments rejected"),
    "assertion": (r"AssertionError", "Python assertion failed"),
    "jit_compile": (r"CompilationError|CompileError|ninja: build stopped|Error building extension", "JIT or extension compilation failed"),
    "communication": (r"NCCL error|ncclSystemError|ncclRemoteError|ibv_[a-z_]+.*failed", "NCCL or RDMA error reported"),
    "address_in_use": (r"Address already in use", "Service address already in use"),
}
EXCEPTION_TYPES = {
    "RuntimeError", "AssertionError", "ValueError", "TypeError", "ModuleNotFoundError",
    "ImportError", "MemoryError", "OSError", "TimeoutError", "KeyError",
    "CompilationError", "CompileError", "torch.OutOfMemoryError",
}
FRAME_ROOTS = {
    "sglang": "python/sglang/",
    "sglang_router": "sgl-model-gateway/bindings/python/src/sglang_router/",
}


def _public_frame(filename, line):
    for package, prefix in FRAME_ROOTS.items():
        marker = f"/{package}/"
        if marker not in filename:
            continue
        relative = prefix + filename.rsplit(marker, 1)[1]
        if (
            re.fullmatch(re.escape(prefix) + r"[A-Za-z0-9_/]+\.py", relative)
            and 0 < line <= 100000
            and (REPO_ROOT / relative).is_file()
            and not (REPO_ROOT / relative).is_symlink()
        ):
            return {"file": relative, "line": line}
    return None


def service_failure(log_path, role, reason, exit_code, readiness):
    codes, exceptions, frames = [], [], []
    omitted = False
    truncated = False
    try:
        fd = os.open(log_path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    except OSError:
        fd = None
    if fd is not None:
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(stream.fileno())
            if stat.S_ISREG(info.st_mode):
                limit = 262144
                text = stream.read(limit)
                if info.st_size > limit:
                    truncated = info.st_size > 2 * limit
                    stream.seek(max(limit, info.st_size - limit))
                    text += b"\n" + stream.read(limit)
                text = text.decode("utf-8", errors="replace")
                omitted = bool(text.strip())
                codes = [code for code, (pattern, _) in ERROR_RULES.items() if re.search(pattern, text, re.I)]
                exceptions = sorted({
                    match for match in re.findall(r"\b([A-Za-z][A-Za-z0-9_.]*(?:Error))\b", text)
                    if match in EXCEPTION_TYPES
                })
                for filename, line in re.findall(r'File "([^"\r\n]+)", line ([0-9]{1,6})', text):
                    frame = _public_frame(filename, int(line))
                    if frame is not None and frame not in frames:
                        frames.append(frame)
                truncated |= len(frames) > 8
    record = {
        "role": role, "reason": reason, "exit_code": exit_code,
        "readiness": readiness, "error_codes": codes,
        "error_summary": "; ".join(ERROR_RULES[code][1] for code in codes)
        or "No allowlisted error matched; private logs are required",
        "exception_types": exceptions, "frames": frames[-8:],
        "details_omitted": omitted, "truncated": truncated,
    }
    validate_service_failure(record)
    return record


def validate_service_failure(record):
    if type(record) is not dict or set(record) != {
        "role", "reason", "exit_code", "readiness", "error_codes", "error_summary",
        "exception_types", "frames", "details_omitted", "truncated",
    }:
        raise ValueError("invalid service diagnostic fields")
    if record["role"] not in SERVICE_ROLES or record["reason"] not in SERVICE_REASONS:
        raise ValueError("invalid service diagnostic identity")
    code = record["exit_code"]
    if code is not None and (type(code) is not int or not -128 <= code <= 255):
        raise ValueError("invalid service exit code")
    if record["reason"] == "server_exit" and code is None:
        raise ValueError("missing service exit code")
    readiness = record["readiness"]
    if (
        type(readiness) is not dict or set(readiness) != set(SERVICE_ROLES)
        or any(value not in ("not_started", "waiting", "ready") for value in readiness.values())
    ):
        raise ValueError("invalid service readiness")
    for key, allowed in (("error_codes", ERROR_RULES), ("exception_types", EXCEPTION_TYPES)):
        values = record[key]
        if type(values) is not list or any(type(value) is not str or value not in allowed for value in values) or len(values) != len(set(values)):
            raise ValueError("invalid service error classification")
    expected = "; ".join(ERROR_RULES[code][1] for code in record["error_codes"]) or "No allowlisted error matched; private logs are required"
    if record["error_summary"] != expected:
        raise ValueError("unapproved service error text")
    frames = record["frames"]
    if type(frames) is not list or len(frames) > 8:
        raise ValueError("invalid service frames")
    for frame in frames:
        if (
            type(frame) is not dict or set(frame) != {"file", "line"}
            or type(frame["file"]) is not str or type(frame["line"]) is not int
            or _public_frame("/" + frame["file"], frame["line"]) != frame
        ):
            raise ValueError("unapproved service frame")
    if any(type(record[key]) is not bool for key in ("details_omitted", "truncated")) or len(json.dumps(record).encode("utf-8")) > 4096:
        raise ValueError("invalid service diagnostic bounds")


PHASES = {
    "runner_preflight",
    "cluster_submit",
    "cluster_worker",
    "wheel_verification",
    "image_resolution",
    "runtime_dependencies",
    "eval_environment",
    "platform_check",
    "recipe_validation",
    "model_cache_check",
    "server_startup",
    "chat_probe",
    "gsm8k_eval",
    "cache_flush",
    "micro_e2e",
    "cleanup",
    "private_retention",
}


def _read_phase(path):
    if path.is_file() and not path.is_symlink() and path.stat().st_size < 64:
        phase = path.read_text(encoding="ascii", errors="replace").strip()
        if phase in PHASES:
            return phase
    return None


def failure_reason(source):
    launcher = _read_phase(source / "recipe-phase.txt")
    if launcher in {"cleanup", "image_resolution"}:
        return launcher
    return _read_phase(source / "worker-phase.txt") or launcher or "unknown"
