"""Test the nightly GPU selector without CUDA or a runner."""
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/ci"))
import wait_for_gpus as selector

INVENTORY = [f"{i}, GPU-{i}" for i in range(8)]


class NightlyGpuTests(unittest.TestCase):
    def test_busy_first_four(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = Path(tmp) / "env"
            busy = [f"GPU-{i}" for i in range(4)]
            with patch.dict(os.environ, {"GITHUB_ENV": str(env)}, clear=True), \
                    patch.object(selector, "query", side_effect=[INVENTORY, busy]):
                selector.main()
            self.assertEqual(env.read_text().splitlines(), [
                "VVM_TEST_GPUS=GPU-4,GPU-5,GPU-6,GPU-7",
                "CUDA_VISIBLE_DEVICES=GPU-4,GPU-5,GPU-6,GPU-7"])

    def test_restricted_pool(self):
        pool = selector.candidates(INVENTORY, "6,4,7,5", "4,5,6,7")
        self.assertEqual(pool, ["GPU-6", "GPU-4", "GPU-7", "GPU-5"])
        with patch.object(selector, "query", return_value=["GPU-7"]):
            with self.assertRaises(TimeoutError):
                selector.wait_for_gpus(pool, 0)

    def test_wait_for_release(self):
        pool = selector.candidates(INVENTORY, None, "4,5,6,7")
        with patch.object(selector, "query", side_effect=[["GPU-7"], []]), \
                patch.object(selector.time, "sleep") as sleep:
            self.assertEqual(selector.wait_for_gpus(pool, 120), "GPU-4,GPU-5,GPU-6,GPU-7")
            sleep.assert_called_once_with(30)

    def test_unknown_usage_is_not_idle(self):
        pool = selector.candidates(INVENTORY, None, None)
        with patch.object(selector, "query", return_value=["[N/A]"]):
            with self.assertRaises(ValueError):
                selector.wait_for_gpus(pool, 0)

    def test_invalid_devices(self):
        for spec in ("0,1,2", "0,1,2,GPU-2", "0,1,2,4", "0,1,2,99"):
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                selector.candidates(INVENTORY, spec, "0,1,2,3")


if __name__ == "__main__":
    unittest.main()
