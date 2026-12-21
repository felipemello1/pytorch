# Owner(s): ["oncall: distributed"]

import tempfile
from pathlib import Path
from unittest.mock import patch

from torch.distributed._transport import _topology
from torch.distributed._transport._topology import select_nearest_nics
from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    TestCase,
)


GPU_VENDOR_AND_CLASS = ("0x10de", "0x030200")
NIC_VENDOR_AND_CLASS = ("0x15b3", "0x020000")


class TestSelectNearestNics(TestCase):
    """Builds a fake sysfs, so it needs neither accelerators nor NICs."""

    hw_classification = HardwareClassification.GENERIC

    def setUp(self):
        super().setUp()
        self.sysfs = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.pci_devices = self.sysfs / "bus/pci/devices"
        self.rdma_devices = self.sysfs / "class/infiniband"
        self.enterContext(patch.object(_topology, "_PCI_DEVICES", self.pci_devices))
        self.enterContext(patch.object(_topology, "_RDMA_DEVICES", self.rdma_devices))
        self.pci_devices.mkdir(parents=True)
        self.gpu_addresses: list[str] = []

    def _add_pci_device(self, path, *, vendor_and_class, numa_node) -> Path:
        """Add `path`, e.g. "pci0000:00/0000:01:00.0", and its /sys/bus/pci/devices link."""
        device = self.sysfs / "devices" / path
        device.mkdir(parents=True)
        vendor, pci_class = vendor_and_class
        (device / "vendor").write_text(f"{vendor}\n")
        (device / "class").write_text(f"{pci_class}\n")
        (device / "numa_node").write_text(f"{numa_node}\n")
        (self.pci_devices / device.name).symlink_to(device)
        return device

    def _add_gpu(self, path, *, numa_node=0) -> Path:
        device = self._add_pci_device(
            path, vendor_and_class=GPU_VENDOR_AND_CLASS, numa_node=numa_node
        )
        self.gpu_addresses.append(device.name)
        return device

    def _add_nic(self, name, path, *, numa_node=0, state="4: ACTIVE", rate=400) -> Path:
        device = self._add_pci_device(
            path, vendor_and_class=NIC_VENDOR_AND_CLASS, numa_node=numa_node
        )
        self._add_rdma_device(name, device, state=state, rate=rate)
        return device

    def _add_rdma_device(self, name, device, *, state="4: ACTIVE", rate=400) -> None:
        port = self.rdma_devices / name / "ports/1"
        port.mkdir(parents=True)
        (port / "state").write_text(f"{state}\n")
        (port / "rate").write_text(f"{rate} Gb/sec (4X NDR)\n")
        if device is not None:
            (self.rdma_devices / name / "device").symlink_to(device)

    def _select_for_each_gpu(self, *, allowed=None) -> list[list[str]]:
        return [
            select_nearest_nics(
                gpu, is_allowed=lambda nic: allowed is None or nic in allowed
            )
            for gpu in self.gpu_addresses
        ]

    def _add_host_with_one_pci_root_per_device(self, *, numa_nodes=(0, 1)) -> None:
        """GPUs 0-1 and mlx5_0 ... mlx5_4 on the first node, GPUs 2-3 and mlx5_5 on the second."""
        for i in range(4):
            self._add_gpu(f"pci000{i}:00/000{i}:01:00.0", numa_node=numa_nodes[i // 2])
        for i in range(6):
            self._add_nic(
                f"mlx5_{i}",
                f"pci001{i}:00/001{i}:01:00.0",
                numa_node=numa_nodes[i // 5],
            )

    def test_gpus_split_the_nics_of_their_numa_node(self):
        self._add_host_with_one_pci_root_per_device()
        self.assertEqual(
            self._select_for_each_gpu(),
            [["mlx5_0", "mlx5_1"], ["mlx5_2", "mlx5_3"], ["mlx5_5"], ["mlx5_5"]],
        )

    def test_unknown_numa_nodes_split_all_nics(self):
        # Some virtual machines report -1 for every device.
        self._add_host_with_one_pci_root_per_device(numa_nodes=(-1, -1))
        self.assertEqual(
            self._select_for_each_gpu(),
            [["mlx5_0"], ["mlx5_1"], ["mlx5_2"], ["mlx5_3"]],
        )

    def test_allowed_limits_the_choice(self):
        self._add_host_with_one_pci_root_per_device()
        self.assertEqual(
            self._select_for_each_gpu(allowed={"mlx5_1", "mlx5_4", "mlx5_5"}),
            [["mlx5_1"], ["mlx5_4"], ["mlx5_5"], ["mlx5_5"]],
        )
        # The only allowed NIC is used from the other NUMA node too.
        self.assertEqual(
            self._select_for_each_gpu(allowed={"mlx5_5"}), [["mlx5_5"]] * 4
        )
        self.assertEqual(self._select_for_each_gpu(allowed={"eth0"}), [[]] * 4)

    def test_shared_pcie_switch_beats_numa_node(self):
        for i in range(2):
            switch = f"pci0000:00/0000:00:0{i}.0"
            self._add_gpu(f"{switch}/0000:1{i}:00.0", numa_node=0)
            # Names in the opposite order of the switches.
            self._add_nic(f"mlx5_{1 - i}", f"{switch}/0000:2{i}:00.0", numa_node=1)
        self._add_nic("mlx5_2", "pci0001:00/0001:01:00.0", numa_node=0)
        self.assertEqual(self._select_for_each_gpu(), [["mlx5_1"], ["mlx5_0"]])

    def _add_gpus_with_only_gpu_0_on_a_switch_with_a_nic(self, *, num_gpus, num_nics):
        self._add_gpu("pci0000:00/0000:00:01.0/0000:01:00.0")
        self._add_nic("mlx5_0", "pci0000:00/0000:00:01.0/0000:02:00.0")
        for i in range(1, num_gpus):
            self._add_gpu(f"pci000{i}:00/000{i}:01:00.0")
        for i in range(1, num_nics):
            self._add_nic(f"mlx5_{i}", f"pci001{i}:00/001{i}:01:00.0")

    def test_closer_gpus_choose_first(self):
        self._add_gpus_with_only_gpu_0_on_a_switch_with_a_nic(num_gpus=4, num_nics=4)
        self.assertEqual(
            self._select_for_each_gpu(),
            [["mlx5_0"], ["mlx5_1"], ["mlx5_2"], ["mlx5_3"]],
        )
        # GPU 0 is as far from the allowed NICs as the other GPUs.
        self.assertEqual(
            self._select_for_each_gpu(allowed={"mlx5_1", "mlx5_2"}),
            [["mlx5_1"], ["mlx5_2"], ["mlx5_1"], ["mlx5_2"]],
        )

    def test_too_few_unused_nics_are_shared_evenly(self):
        self._add_gpus_with_only_gpu_0_on_a_switch_with_a_nic(num_gpus=4, num_nics=2)
        self.assertEqual(
            self._select_for_each_gpu(),
            [["mlx5_0"], ["mlx5_1"], ["mlx5_0"], ["mlx5_1"]],
        )

    def test_virtual_gpus_do_not_take_a_share(self):
        physical = self._add_gpu("pci0000:00/0000:01:00.0")
        virtual = self._add_gpu("pci0000:00/0000:01:00.4")
        (virtual / "physfn").symlink_to(physical)
        for i in range(2):
            self._add_nic(f"mlx5_{i}", f"pci001{i}:00/001{i}:01:00.0")
        self.assertEqual(self._select_for_each_gpu()[0], ["mlx5_0", "mlx5_1"])
        # A process that drives the virtual GPU still gets a NIC.
        self.assertEqual(self._select_for_each_gpu()[1], ["mlx5_1"])

    def test_ignores_rdma_devices_that_are_not_pci_nics(self):
        self._add_gpu("pci0000:00/0000:01:00.0")
        nic = self._add_nic("mlx5_0", "pci0001:00/0001:01:00.0")
        subfunction = nic / "mlx5_core.sf.2"
        subfunction.mkdir()
        self._add_rdma_device("mlx5_1", subfunction)
        # Software RDMA has no PCI device at all.
        self._add_rdma_device("rxe0", None)
        self.assertEqual(self._select_for_each_gpu(), [["mlx5_0"]])
        self.assertEqual(self._select_for_each_gpu(allowed={"rxe0"}), [[]])

    def test_ignores_slow_inactive_and_virtual_nics(self):
        self._add_gpu("pci0000:00/0000:01:00.0")
        self._add_nic("mlx5_0", "pci0001:00/0001:01:00.0", rate=200)
        self._add_nic("mlx5_1", "pci0002:00/0002:01:00.0", state="1: DOWN")
        physical = self._add_nic("mlx5_2", "pci0003:00/0003:01:00.0")
        virtual = self._add_nic("mlx5_3", "pci0003:00/0003:01:00.1")
        (virtual / "physfn").symlink_to(physical)
        self.assertEqual(self._select_for_each_gpu(), [["mlx5_2"]])

    def test_host_without_rdma_nics(self):
        self._add_gpu("pci0000:00/0000:01:00.0")
        self.assertEqual(self._select_for_each_gpu(), [[]])


if __name__ == "__main__":
    run_tests()
