"""Transport Ver 2 adds the QSA attention mode to the tv1 REGISTER body.

Mooncake and NIXL keep all other tv1 messages and export blobs unchanged.
"""

from typing import Optional

import msgspec

from sglang.srt.disaggregation.common.header import MsgType
from sglang.srt.disaggregation.common.messages import WireError, WireRegister
from sglang.srt.disaggregation.common.negotiation import WireVersion


class WireRegisterV2(WireRegister):
    qsa_attention_mode: Optional[str] = None


def with_tv2_bodies(tv1_bodies):
    bodies = {
        (kind, 2): body for (kind, version), body in tv1_bodies.items() if version == 1
    }
    bodies[MsgType.REGISTER, 2] = WireRegisterV2
    return {**tv1_bodies, **bodies}


def registration_body(
    body: WireRegister, version: WireVersion, mode: Optional[str]
) -> WireRegister:
    if version.transport_ver == 1:
        # Old decoders reject trailing fields and only support sparse QSA.
        if mode not in (None, "sparse"):
            raise WireError("Dense QSA requires Transport Ver 2")
        return body
    return WireRegisterV2(**msgspec.structs.asdict(body), qsa_attention_mode=mode)
