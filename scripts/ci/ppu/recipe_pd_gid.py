# SPDX-License-Identifier: Apache-2.0
"""Choose a common RoCE v2 address family with node-local Mooncake settings."""

import ipaddress
from collections import defaultdict


def _allowed(spec, device, port):
    if not spec:
        return True
    exclude = spec.startswith("^")
    spec = spec.removeprefix("^")
    exact = spec.startswith("=")
    for item in spec.removeprefix("=").split(","):
        name, _, number = item.strip().partition(":")
        if number and number != str(port):
            continue
        if name and (device == name if exact else device.startswith(name)):
            return not exclude
    return exclude


def candidates(root, env):
    """One Mooncake process shares a single port and GID index across its NICs."""
    groups = defaultdict(list)
    for device in sorted(root.iterdir()):
        for entry in (device / "ports").glob("*"):
            if not entry.name.isdigit() or not 0 < int(entry.name) < 256:
                continue
            port = int(entry.name)
            if not all(
                _allowed(env.get(f"PPU_CI_PD_{key}", env.get(key)), device.name, port)
                for key in ("NCCL_IB_HCA", "PCCL_IB_HCA")
            ):
                continue
            state = entry / "state"
            if not state.is_file() or state.read_text().split()[-1:] != ["ACTIVE"]:
                continue
            types = entry / "gid_attrs/types"
            if not types.is_dir():
                types = entry / "gid_attr/types"
            for slot in (entry / "gids").glob("*"):
                if not slot.name.isdigit() or int(slot.name) >= 256:
                    continue
                try:
                    gid = ipaddress.IPv6Address(slot.read_text().strip())
                    if gid.is_unspecified:
                        continue
                    kind = (types / slot.name).read_text().strip().lower()
                except (OSError, ValueError):
                    # Some drivers return EINVAL on reads of unused sysfs slots.
                    continue
                if kind != "roce v2":
                    continue
                address = gid.ipv4_mapped or gid
                if (
                    address.is_unspecified
                    or address.is_link_local
                    or address.is_loopback
                    or address.is_multicast
                ):
                    continue
                groups[(f"ipv{address.version}", port, int(slot.name))].append(
                    device.name
                )
    return [
        dict(family=family, port=port, index=index, devices=devices)
        for (family, port, index), devices in sorted(groups.items())
    ]


def gid_plans(offers):
    """Select each node's best local slot, maximizing the narrowest rail count."""

    def score(option):
        devices = option["devices"]
        return (
            len(devices),
            sum("bond" in device for device in devices),
            option["index"],
            -option["port"],
        )

    plans = []
    for family in ("ipv6", "ipv4"):
        choices = [
            max(
                (item for item in node if item["family"] == family and item["devices"]),
                key=score,
                default=None,
            )
            for node in offers
        ]
        if choices and all(choices):
            plans.append(choices)
    if not plans:
        raise ValueError("no common RoCE v2 address family for PD workers")

    def capacity(plan):
        counts = [len(item["devices"]) for item in plan]
        return min(counts), sum(counts)

    return sorted(plans, key=capacity, reverse=True)
