# SPDX-License-Identifier: Apache-2.0
"""Read-only inventory for the isolated three-run experiment."""

import hashlib
import re
import sys
from pathlib import Path

label, root = sys.argv[1], Path(sys.argv[2])
if label == "published":
    keys = (root / "CURRENT").read_text().splitlines()
else:
    keys = [p.name for p in (root / "cache").glob("kernel.*")]
rows = []
for key in sorted(keys):
    directory = root / "cache" / key
    hashes = [
        hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("kernel.cu", "kernel.cubin")
    ]
    if key.startswith("kernel.tf32_hc_prenorm_gemm."):
        source = (directory / "kernel.cu").read_text()
        shape_k = re.search(r"\bSHAPE_K\s*=\s*(\d+)", source)
        if shape_k:
            print("DG_PRENORM_KEY", label, shape_k.group(1), key)
    row = " ".join([key, *hashes])
    rows.append(row)
    if label != "published":
        print("DG_KEY", label, row)
digest = hashlib.sha256("\n".join(rows).encode()).hexdigest()
print(f"DG_INVENTORY {label} keys={len(rows)} sha256={digest}")
