"""Finds the RDMA NICs nearest to an accelerator in Linux sysfs."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable


_PCI_DEVICES = Path("/sys/bus/pci/devices")
_RDMA_DEVICES = Path("/sys/class/infiniband")


class _Nic(NamedTuple):
    name: str
    pci_path: Path
    gigabits_per_second: float


class _Closeness(NamedTuple):
    """Compares by shared PCIe path first; the NUMA node breaks ties."""

    shared_pci_path_length: int
    same_numa_node: bool


def select_nearest_nics(
    accelerator_pci_address: str, *, is_allowed: Callable[[str], bool]
) -> list[str]:
    """Return the RDMA NICs that the process driving this accelerator should use.

    Only the fastest active NICs whose name ``is_allowed`` count. The nearest ones have the
    longest PCIe path in common with the accelerator. On a tie, those on its NUMA node win.

    Accelerators with the same nearest NICs split them evenly in PCI order:

        node 0: GPU 0, GPU 1, mlx5_0 ... mlx5_4    GPU 0 -> mlx5_0, mlx5_1
                                                   GPU 1 -> mlx5_2, mlx5_3    mlx5_4 is unused
        node 1: GPU 2, GPU 3, mlx5_5               GPU 2 -> mlx5_5
                                                   GPU 3 -> mlx5_5

    Accelerators that are closer to their NICs choose first. The others take NICs that are
    still unused, or share the least used ones if there are too few:

        GPU 0 and mlx5_0 on one PCIe switch        GPU 0 -> mlx5_0
        GPU 1 and mlx5_1 elsewhere on the node     GPU 1 -> mlx5_1

    The split counts accelerators that ``CUDA_VISIBLE_DEVICES`` hides, so each process
    computes the same one. Returns an empty list if there is no NIC to choose from.
    """
    nics = [nic for nic in _active_nics() if is_allowed(nic.name)]
    if not nics:
        return []
    fastest = max(nic.gigabits_per_second for nic in nics)
    nics = [nic for nic in nics if nic.gigabits_per_second == fastest]

    # Group the accelerators that have the same nearest NICs.
    accelerator = (_PCI_DEVICES / accelerator_pci_address).resolve(strict=True)
    groups: defaultdict[tuple[_Nic, ...], list[tuple[_Closeness, Path]]]
    groups = defaultdict(list)
    for peer in _accelerators_like(accelerator):
        closeness, nearest = _nearest(peer, nics)
        groups[nearest].append((closeness, peer))

    closest_group_first = sorted(
        groups.items(),
        key=lambda group: max(closeness for closeness, _ in group[1]),
        reverse=True,
    )

    nics_of: dict[Path, list[_Nic]] = {}
    num_users: Counter[_Nic] = Counter()
    for nearest, members in closest_group_first:
        unused = [nic for nic in nearest if num_users[nic] == 0]
        nics_each = len(unused) // len(members)
        least_used_first = sorted(nearest, key=lambda nic: num_users[nic])

        for i, (_, member) in enumerate(members):
            if nics_each:
                nics_of[member] = unused[i * nics_each : (i + 1) * nics_each]
            else:
                nics_of[member] = [least_used_first[i % len(nearest)]]
            num_users.update(nics_of[member])

    return [nic.name for nic in nics_of[accelerator]]


def _active_nics() -> list[_Nic]:
    """Physical PCI NICs whose port 1 is active, in PCI order.

    PCI order keeps the two ports of a dual-port NIC next to each other.
    """
    nics = []
    for port in _RDMA_DEVICES.glob("*/ports/1"):
        device = (port.parents[1] / "device").resolve()
        # Skip software RDMA devices and parts of a NIC, which are not PCI devices themselves.
        is_pci_device = (_PCI_DEVICES / device.name).exists()
        if not is_pci_device or _is_virtual_function(device):
            continue
        if "ACTIVE" not in (port / "state").read_text():
            continue

        # e.g. "400 Gb/sec (4X NDR)"
        rate = float((port / "rate").read_text().split()[0])
        nics.append(_Nic(port.parents[1].name, device, rate))
    return sorted(nics, key=lambda nic: nic.pci_path)


def _nearest(
    accelerator: Path, nics: list[_Nic]
) -> tuple[_Closeness, tuple[_Nic, ...]]:
    def closeness(nic: _Nic) -> _Closeness:
        shared_path = os.path.commonpath([accelerator, nic.pci_path])
        return _Closeness(
            shared_pci_path_length=len(Path(shared_path).parts),
            same_numa_node=_numa_node(accelerator) == _numa_node(nic.pci_path),
        )

    best = max(closeness(nic) for nic in nics)
    return best, tuple(nic for nic in nics if closeness(nic) == best)


def _numa_node(pci_path: Path) -> str:
    return (pci_path / "numa_node").read_text().strip()


def _accelerators_like(accelerator: Path) -> list[Path]:
    """The accelerator and all physical PCI devices of its vendor and class, in PCI order."""

    def kind(pci_path: Path) -> tuple[str, str]:
        return (pci_path / "vendor").read_text(), (pci_path / "class").read_text()

    devices = [device.resolve() for device in _PCI_DEVICES.iterdir()]
    return sorted(
        device
        for device in devices
        if device == accelerator
        or (kind(device) == kind(accelerator) and not _is_virtual_function(device))
    )


def _is_virtual_function(pci_path: Path) -> bool:
    """Whether this is an SR-IOV virtual function, which shares the hardware of a physical one."""
    return (pci_path / "physfn").exists()
