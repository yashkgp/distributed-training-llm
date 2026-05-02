"""Tests for data loading utilities."""

import pytest
import torch


class TestMicroBatchSplitting:
    def test_split_even(self):
        from hybrid_parallelism.data import split_batch_for_pipeline

        batch = {
            "input_ids": torch.randint(0, 1000, (16, 128)),
            "labels": torch.randint(0, 1000, (16, 128)),
        }
        micro_batches = split_batch_for_pipeline(batch, num_micro_batches=4)

        assert len(micro_batches) == 4
        for mb in micro_batches:
            assert mb["input_ids"].shape == (4, 128)
            assert mb["labels"].shape == (4, 128)

    def test_all_data_preserved(self):
        from hybrid_parallelism.data import split_batch_for_pipeline

        input_ids = torch.arange(8).unsqueeze(1).expand(8, 4)
        batch = {"input_ids": input_ids, "labels": input_ids.clone()}
        micro_batches = split_batch_for_pipeline(batch, num_micro_batches=4)

        reconstructed = torch.cat([mb["input_ids"] for mb in micro_batches], dim=0)
        assert torch.equal(reconstructed, input_ids)

    def test_single_micro_batch(self):
        from hybrid_parallelism.data import split_batch_for_pipeline

        batch = {"input_ids": torch.randint(0, 100, (4, 32))}
        micro_batches = split_batch_for_pipeline(batch, num_micro_batches=1)

        assert len(micro_batches) == 1
        assert torch.equal(micro_batches[0]["input_ids"], batch["input_ids"])
