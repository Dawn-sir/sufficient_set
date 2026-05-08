from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from sufficient_core_rex.core.types import Block, MutantBatch, MutantRecord, PreprocessResult
from sufficient_core_rex.mutants import MutantBuilder
from sufficient_core_rex.preprocessing import apply_block_mask
from sufficient_core_rex.runtime_mmrotate import MMRotateTensorBatchRunner


try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class DummyInstances:
    bboxes = np.asarray([[1.0, 2.0, 3.0, 4.0, 0.0]], dtype=np.float32)
    scores = np.asarray([0.9], dtype=np.float32)
    labels = np.asarray([1], dtype=np.int64)


class DummySample:
    pred_instances = DummyInstances()

    def __init__(self) -> None:
        self.metainfo = {"ori_shape": (4, 4), "img_shape": (4, 4)}

    def set_metainfo(self, metainfo) -> None:
        self.metainfo = dict(metainfo)


class DummyPreprocessor:
    def __init__(self) -> None:
        self.base_data_sample = DummySample()

    def clone_data_sample(self):
        sample = DummySample()
        sample.set_metainfo(self.base_data_sample.metainfo)
        return sample


@unittest.skipIf(torch is None, "torch is not installed")
class SufficientTorchPathTests(unittest.TestCase):
    def _blocks(self) -> list[Block]:
        return [
            Block("left", 0, 0, 0, 2, 4),
            Block("right", 0, 2, 0, 4, 4),
        ]

    def test_torch_apply_block_mask_matches_numpy(self) -> None:
        base = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
        blocks = self._blocks()
        numpy_result = apply_block_mask(PreprocessResult(base, (4, 4)), [blocks[0]], baseline_value=-1.0)
        torch_result = apply_block_mask(PreprocessResult(torch.from_numpy(base), (4, 4)), [blocks[0]], baseline_value=-1.0)

        np.testing.assert_allclose(torch_result.numpy(), numpy_result)

    def test_mutant_builder_torch_batch_matches_numpy_backend(self) -> None:
        base = np.arange(3 * 4 * 4, dtype=np.float32).reshape(3, 4, 4)
        blocks = self._blocks()
        combinations = [(), ("left",), ("right",), ("left", "right")]

        numpy_batch = MutantBuilder().build_mutants(PreprocessResult(base, (4, 4)), blocks, combinations, baseline_value=0.0)
        torch_batch = MutantBuilder().build_mutants(
            PreprocessResult(torch.from_numpy(base), (4, 4)),
            blocks,
            combinations,
            baseline_value=0.0,
        )

        self.assertTrue(torch.is_tensor(torch_batch.tensor_batch))
        np.testing.assert_allclose(torch_batch.tensor_batch.numpy(), numpy_batch.tensor_batch)
        self.assertEqual([record.active_blocks for record in torch_batch.records], [record.active_blocks for record in numpy_batch.records])

    def test_runner_accepts_torch_tensor_without_numpy_roundtrip(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))
                self.seen_inputs = []

            def _run_forward(self, data, mode):
                self.seen_inputs.append(data["inputs"])
                return [DummySample() for _ in range(data["inputs"].shape[0])]

        model = Model()
        runner = MMRotateTensorBatchRunner(model, DummyPreprocessor(), chunk_size=4)
        records = [MutantRecord(f"m{i}", 0, (), ()) for i in range(3)]
        batch = MutantBatch(torch.zeros((3, 3, 4, 4), dtype=torch.float32), records)

        result = runner.run_batch(batch)

        self.assertEqual(set(result), {"m0", "m1", "m2"})
        self.assertTrue(all(torch.is_tensor(seen) for seen in model.seen_inputs))
        self.assertEqual(runner.stats["tensor_backend"], "torch_cpu")

    def test_runner_halves_batch_after_oom(self) -> None:
        class Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(()))
                self.batch_sizes = []

            def _run_forward(self, data, mode):
                batch_size = int(data["inputs"].shape[0])
                self.batch_sizes.append(batch_size)
                if batch_size > 2:
                    raise torch.cuda.OutOfMemoryError("simulated oom")
                return [DummySample() for _ in range(batch_size)]

        model = Model()
        runner = MMRotateTensorBatchRunner(model, DummyPreprocessor(), chunk_size=4, auto_batch=True)
        records = [MutantRecord(f"m{i}", 0, (), ()) for i in range(5)]
        batch = MutantBatch(torch.zeros((5, 3, 4, 4), dtype=torch.float32), records)

        result = runner.run_batch(batch)

        self.assertEqual(len(result), 5)
        self.assertEqual(model.batch_sizes, [4, 2, 2, 1])
        self.assertEqual(runner.stats["oom_retries"], 1)


if __name__ == "__main__":
    unittest.main()
