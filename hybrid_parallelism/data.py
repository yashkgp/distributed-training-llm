"""
Distributed data loading for hybrid parallel training.

This module provides data loading utilities that properly shard data
across data parallel ranks while keeping the same data within
pipeline and tensor parallel groups.

Data Sharding Strategy:
    - DP groups: Different batches (each DP replica sees different data)
    - PP groups: Same batch (all pipeline stages process same micro-batch)
    - TP groups: Same batch (all tensor parallel ranks see same tokens)

For a configuration with DP=2, PP=2, TP=2:
    - DP group 0 (ranks 0-3): batch 0, 2, 4, ...
    - DP group 1 (ranks 4-7): batch 1, 3, 5, ...
    - Within each DP group, all ranks see the same batch
"""

from typing import Optional, Iterator, Dict, Any
import torch
from torch.utils.data import Dataset, DataLoader, DistributedSampler

from .parallel_state import ParallelState
from .config import HybridParallelConfig


class DistributedDataLoader:
    """
    Data loader for hybrid parallel training.

    Shards data across data parallel groups while ensuring each
    DP group processes different batches.

    Args:
        dataset: PyTorch dataset to load from.
        config: Hybrid parallel configuration.
        shuffle: Whether to shuffle data each epoch.
        drop_last: Drop incomplete batch at end of epoch.
    """

    def __init__(
        self,
        dataset: Dataset,
        config: HybridParallelConfig,
        shuffle: bool = True,
        drop_last: bool = True,
    ):
        self.dataset = dataset
        self.config = config
        self.shuffle = shuffle
        self.drop_last = drop_last

        # Get parallel info
        dp_size = config.parallel.data_parallel_size
        dp_rank = ParallelState.get_data_parallel_rank()

        # Compute batch size for this DP rank
        global_batch = config.training.global_batch_size
        self.batch_per_dp = global_batch // dp_size

        # Validate batch sizes
        assert global_batch % dp_size == 0, \
            f"global_batch_size ({global_batch}) must be divisible by dp_size ({dp_size})"

        # Create distributed sampler for DP sharding
        # Each DP rank gets 1/dp_size of the data
        self.sampler = DistributedSampler(
            dataset,
            num_replicas=dp_size,
            rank=dp_rank,
            shuffle=shuffle,
            drop_last=drop_last,
        )

        # Create data loader
        self.loader = DataLoader(
            dataset,
            batch_size=self.batch_per_dp,
            sampler=self.sampler,
            num_workers=4,
            pin_memory=True,
            drop_last=drop_last,
        )

    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate over batches."""
        return iter(self.loader)

    def __len__(self) -> int:
        """Number of batches per epoch."""
        return len(self.loader)

    def set_epoch(self, epoch: int):
        """Set epoch for proper shuffling with distributed sampler."""
        self.sampler.set_epoch(epoch)


class DummyDataset(Dataset):
    """
    Dummy dataset for testing and benchmarking.

    Generates random token sequences without actual data loading overhead.

    Args:
        num_samples: Number of samples in dataset.
        seq_length: Sequence length.
        vocab_size: Vocabulary size for random tokens.
    """

    def __init__(
        self,
        num_samples: int = 10000,
        seq_length: int = 2048,
        vocab_size: int = 50257,
    ):
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate a random sample."""
        # Random token sequence
        input_ids = torch.randint(0, self.vocab_size, (self.seq_length,))

        # Labels are same as input (for causal LM, shifted during loss computation)
        labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


class TextDataset(Dataset):
    """
    Simple text dataset for language modeling.

    Loads text from a file and tokenizes it into sequences.

    Args:
        file_path: Path to text file.
        tokenizer: Tokenizer to use.
        seq_length: Sequence length for chunking.
    """

    def __init__(
        self,
        file_path: str,
        tokenizer: Any,  # HuggingFace tokenizer
        seq_length: int = 2048,
    ):
        self.seq_length = seq_length
        self.tokenizer = tokenizer

        # Load and tokenize text
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()

        # Tokenize entire text
        self.tokens = tokenizer.encode(text, add_special_tokens=False)

        # Compute number of full sequences
        self.num_samples = len(self.tokens) // seq_length

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a sequence from the tokenized text."""
        start = idx * self.seq_length
        end = start + self.seq_length

        input_ids = torch.tensor(self.tokens[start:end], dtype=torch.long)
        labels = input_ids.clone()

        return {
            "input_ids": input_ids,
            "labels": labels,
        }


def create_dataloader(
    config: HybridParallelConfig,
    dataset: Optional[Dataset] = None,
    split: str = "train",
) -> DistributedDataLoader:
    """
    Factory function to create a distributed data loader.

    Args:
        config: Hybrid parallel configuration.
        dataset: Optional dataset. If None, uses dummy dataset.
        split: Dataset split ('train' or 'eval').

    Returns:
        Configured DistributedDataLoader.
    """
    if dataset is None:
        # Use dummy dataset for testing/benchmarking
        dataset = DummyDataset(
            num_samples=config.training.max_steps * config.training.global_batch_size,
            seq_length=config.model.max_seq_length,
            vocab_size=config.model.vocab_size,
        )

    shuffle = (split == "train")

    return DistributedDataLoader(
        dataset=dataset,
        config=config,
        shuffle=shuffle,
        drop_last=True,
    )


def split_batch_for_pipeline(
    batch: Dict[str, torch.Tensor],
    num_micro_batches: int,
) -> list:
    """
    Split a batch into micro-batches for pipeline parallelism.

    Args:
        batch: Batch dictionary with 'input_ids', 'labels', etc.
        num_micro_batches: Number of micro-batches to split into.

    Returns:
        List of micro-batch dictionaries.
    """
    micro_batches = []

    batch_size = batch["input_ids"].size(0)
    assert batch_size % num_micro_batches == 0, \
        f"batch_size ({batch_size}) must be divisible by num_micro_batches ({num_micro_batches})"

    micro_batch_size = batch_size // num_micro_batches

    for i in range(num_micro_batches):
        start = i * micro_batch_size
        end = start + micro_batch_size

        micro_batch = {
            key: value[start:end] for key, value in batch.items()
        }
        micro_batches.append(micro_batch)

    return micro_batches


def collate_fn(batch: list) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.

    Stacks samples into batched tensors.

    Args:
        batch: List of sample dictionaries.

    Returns:
        Batched dictionary.
    """
    return {
        key: torch.stack([sample[key] for sample in batch])
        for key in batch[0].keys()
    }
