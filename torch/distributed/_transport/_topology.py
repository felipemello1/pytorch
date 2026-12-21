"""Finds the RDMA NICs nearest to an accelerator in Linux sysfs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Container


_PCI_DEVICES = Path("/sys/bus/pci/devices")
_RDMA_DEVICES = Path("/sys/class/infiniband")


class _Nic(NamedTuple):
    pci_path: Path
    name: str
    gigabits_per_second: float


def select_nearest_nics(
    accelerator_pci_address: str, *, allowed: Container[str] | None = None
) -> list[str]:
    """Return the RDMA NICs that the process driving this accelerator should use.

    Only the fastest active NICs count, limited to the names in ``allowed`` if given. The
    nearest ones share the longest PCIe path with the accelerator, then its NUMA node.
    Accelerators with the same nearest NICs split them in PCI order:

        node 0: GPU 0, GPU 1, mlx5_0 ... mlx5_4    GPU 0 -> mlx5_0, mlx5_1
                                                   GPU 1 -> mlx5_2, mlx5_3    mlx5_4 is unused
        node 1: GPU 2, GPU 3, mlx5_5               GPU 2 -> mlx5_5
                                                   GPU 3 -> mlx5_5

    The split counts accelerators that ``CUDA_VISIBLE_DEVICES`` hides, so each process
    computes the same one. Returns an empty list if there is no NIC to choose from.
    """
    nics = [nic for nic in _active_nics() if allowed is None or nic.name in allowed]
    if not nics:
        return []
    fastest = max(nic.gigabits_per_second for nic in nics)
    nics = [nic for nic in nics if nic.gigabits_per_second == fastest]

    accelerator = (_PCI_DEVICES / accelerator_pci_address).resolve(strict=True)
    nearest = _nearest(accelerator, nics)
    sharing = [
        peer
        for peer in _accelerators_like(accelerator)
        if _nearest(peer, nics) == nearest
    ]

    position = sharing.index(accelerator)
    nics_each = len(nearest) // len(sharing)
    if nics_each == 0:
        return [nearest[position % len(nearest)].name]
    first = position * nics_each
    return [nic.name for nic in nearest[first : first + nics_each]]


def _active_nics() -> list[_Nic]:
    """Physical NICs whose port 1 is active, in PCI order: a dual-port NIC's ports are adjacent."""
    nics = []
    for port in _RDMA_DEVICES.glob("*/ports/1"):
        device = port.parents[1] / "device"
        # An SR-IOV virtual function shares the port of its physical NIC.
        is_virtual = (device / "physfn").exists()
        if is_virtual or "ACTIVE" not in (port / "state").read_text():
            continue

        # e.g. "400 Gb/sec (4X NDR)"
        rate = float((port / "rate").read_text().split()[0])
        nics.append(_Nic(device.resolve(), port.parents[1].name, rate))
    return sorted(nics)


def _nearest(accelerator: Path, nics: list[_Nic]) -> list[_Nic]:
    def closeness(nic: _Nic) -> tuple[int, bool]:
        shared_path = os.path.commonpath([accelerator, nic.pci_path])
        same_numa_node = _numa_node(accelerator) == _numa_node(nic.pci_path)
        return len(Path(shared_path).parts), same_numa_node

    best = max(closeness(nic) for nic in nics)
    return [nic for nic in nics if closeness(nic) == best]


def _numa_node(pci_path: Path) -> str:
    return (pci_path / "numa_node").read_text().strip()


def _accelerators_like(accelerator: Path) -> list[Path]:
    """All PCI devices of the accelerator's vendor and class, in PCI order."""

    def kind(pci_path: Path) -> tuple[str, str]:
        return (pci_path / "vendor").read_text(), (pci_path / "class").read_text()

    return sorted(
        device.resolve()
        for device in _PCI_DEVICES.iterdir()
        if kind(device) == kind(accelerator)
    )
