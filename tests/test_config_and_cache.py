"""CPU unit tests for MoKConfig validation and workspace cache cleanup."""

import sys
import types
import unittest
from unittest.mock import patch

import torch

_STUB_C = types.ModuleType("mok._C")
if "mok._C" not in sys.modules:
    sys.modules["mok._C"] = _STUB_C

from mok import functional  # noqa: E402


class MoKConfigAndCacheTests(unittest.TestCase):
    def test_valid_default_config_constructs(self):
        cfg = functional.MoKConfig()
        self.assertEqual(cfg.fwd_num_comm_sms, 40)

    def test_invalid_integer_fields_and_bool_rejected(self):
        for field in (
            "fwd_num_comm_sms",
            "bwd_num_comm_sms",
            "minibatch_size",
            "macrobatch_size",
            "all_gather_top_experts_chunk_bytes",
        ):
            for bad in (0, -1, True):
                with self.subTest(field=field, bad=bad):
                    with self.assertRaises(ValueError):
                        functional.MoKConfig(**{field: bad})

    def test_unaligned_chunk_bytes_and_bad_multiplier_rejected(self):
        with self.assertRaises(ValueError):
            functional.MoKConfig(all_gather_top_experts_chunk_bytes=24)
        for bad in (0, -0.5, float("nan"), float("inf"), True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    functional.MoKConfig(schedule_capacity_multiplier=bad)

    def test_clear_workspace_cache_clears_even_when_barrier_raises(self):
        fake_ws = types.SimpleNamespace(
            barrier_buffer=torch.zeros(1, dtype=torch.int32),
            barrier_buffer_ptrs=[1],
            barrier_buffer_multicast_ptr=1,
            barrier_target=torch.zeros(1, dtype=torch.int32),
            device=torch.device("cpu"),
        )
        functional._WORKSPACE_CACHE[("g", 0, 512, 256, 1, 2)] = fake_ws
        with patch.object(functional, "barrier_all", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                functional.clear_workspace_cache()
        self.assertEqual(functional._WORKSPACE_CACHE, {})


if __name__ == "__main__":
    unittest.main()
