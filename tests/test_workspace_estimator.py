"""CPU unit tests for estimate_workspace_bytes."""

import sys
import types
import unittest

_STUB_C = types.ModuleType("mok._C")
if "mok._C" not in sys.modules:
    sys.modules["mok._C"] = _STUB_C

from mok import functional  # noqa: E402


class WorkspaceEstimatorTests(unittest.TestCase):
    def test_ep1_allocates_no_symmetric_memory(self):
        cfg = functional.MoKConfig()
        est = functional.estimate_workspace_bytes(
            cfg, ep_size=1, num_local_tokens=512, hidden_size=256, topk=2,
        )
        expected_total = (
            2 * (512 * 256 * 2)
            + 2 * (512 * 2 * 256 * 2)
            + 2 * (512 * 2 * 4)
            + (1 * 512 * 2 * 4)
            + 4
            + 4
        )
        self.assertEqual(est["symmetric_bytes"], 0)
        self.assertEqual(est["local_bytes"], expected_total)
        self.assertEqual(est["total_bytes"], expected_total)
        self.assertEqual(est["schedule_capacity"], 512 * 2 * 2)

    def test_ep8_places_buffers_in_symmetric_memory_except_barrier_target(self):
        cfg = functional.MoKConfig(schedule_capacity_multiplier=0.5)
        est = functional.estimate_workspace_bytes(
            cfg, ep_size=8, num_local_tokens=512, hidden_size=256, topk=4,
        )
        self.assertEqual(est["local_bytes"], 4)
        self.assertEqual(est["total_bytes"], est["symmetric_bytes"] + 4)
        self.assertEqual(est["schedule_capacity"], 512 * 4 * 4)

    def test_rejects_invalid_shapes_and_ep_size(self):
        cfg = functional.MoKConfig()
        with self.assertRaises(ValueError):
            functional.estimate_workspace_bytes(cfg, ep_size=3, num_local_tokens=512, hidden_size=256, topk=2)
        with self.assertRaises(ValueError):
            functional.estimate_workspace_bytes(cfg, ep_size=1, num_local_tokens=256, hidden_size=256, topk=2)
        with self.assertRaises(ValueError):
            functional.estimate_workspace_bytes(cfg, ep_size=1, num_local_tokens=512, hidden_size=300, topk=2)
        with self.assertRaises(ValueError):
            functional.estimate_workspace_bytes(cfg, ep_size=1, num_local_tokens=512, hidden_size=256, topk=0)


if __name__ == "__main__":
    unittest.main()
