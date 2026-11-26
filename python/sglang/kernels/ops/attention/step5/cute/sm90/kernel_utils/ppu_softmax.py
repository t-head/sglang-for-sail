# Copyright (c) 2025, Tri Dao.
# Copyright (c) 2026 StepFun Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
"""Exact PPU output rescaling with tied accumulator registers."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32
from cutlass._mlir.dialects import llvm
from cutlass._mlir.extras import types as T
from cutlass.cutlass_dsl import dsl_user_op

from . import cute_utils as utils
from .softmax import Softmax


@dsl_user_op
def _rescale_in_place(acc, scales, needs_scale, *, loc=None, ip=None):
    # Tied asm operands preserve the MMA accumulator register allocation across
    # the uniform skip branch. No arithmetic or normalization is approximated.
    nr, nc = cute.size(acc, mode=[0]), cute.size(acc, mode=[1])
    n = nr * nc
    vals = [acc[r, c].ir_value(loc=loc, ip=ip) for r in range(nr) for c in range(nc)]
    svals = [scales[r].ir_value(loc=loc, ip=ip) for r in range(nr)]
    body = [
        "{ .reg .pred skip_scale;",
        f"setp.eq.u32 skip_scale, ${n + nr}, 0;",
        "@skip_scale bra.uni SCALE_DONE;",
    ]
    body += [
        f"mul.rn.f32 ${r * nc + c}, ${r * nc + c}, ${n + r};"
        for r in range(nr)
        for c in range(nc)
    ]
    body += ["SCALE_DONE: }"]
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * n),
        svals + [cutlass.Int32(needs_scale).ir_value(loc=loc, ip=ip)] + vals,
        "\n".join(body),
        ",".join(["=f"] * n + ["f"] * nr + ["r"] + [str(i) for i in range(n)]),
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    for r in range(nr):
        for c in range(nc):
            acc[r, c] = Float32(
                llvm.extractvalue(T.f32(), result, [r * nc + c], loc=loc, ip=ip)
            )


class PpuSoftmax(Softmax):
    @staticmethod
    def create(scale_log2: Float32, num_rows: cutlass.Constexpr[int]):
        row_max = cute.make_rmem_tensor(num_rows, Float32)
        row_sum = cute.make_rmem_tensor(num_rows, Float32)
        return PpuSoftmax(scale_log2, num_rows, row_max, row_sum)

    @cute.jit
    def rescale_O(self, acc_O: cute.Tensor, row_scale: cute.Tensor) -> None:
        """Rescale accumulator rows while preserving their MMA registers."""
        acc_O_mn = utils.make_acc_tensor_mn_view_from_mma(acc_O)
        if cutlass.const_expr(cute.size(row_scale) != cute.size(acc_O_mn, mode=[0])):
            raise ValueError("row_scale rows must match acc_O rows")
        needs_scale = row_scale[0] != Float32(1.0)
        for r in cutlass.range(1, cute.size(row_scale), unroll_full=True):
            needs_scale = needs_scale or (row_scale[r] != Float32(1.0))
        _rescale_in_place(
            acc_O_mn, row_scale, cutlass.Int32(cute.arch.vote_any_sync(needs_scale))
        )
