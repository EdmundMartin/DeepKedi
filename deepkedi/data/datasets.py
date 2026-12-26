"""Fast PyTorch Datasets for memmap pretraining and assistant-masked SFT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from deepkedi.tokenizer import DeepKediTokenizer, Message, ToolDefinition


class MemmapLMDataset(Dataset):
    """Zero-copy memory-mapped binary shard dataset for causal LM pretraining."""

    def __init__(
        self,
        bin_path: str | Path,
        seq_len: int,
        dtype: str = "uint16",
        stride: int | None = None,
    ) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.np_dtype = np.dtype(dtype)
        self.data = np.memmap(self.bin_path, dtype=self.np_dtype, mode="r")
        # Each sample uses seq_len tokens; labels are computed via internal 1-token shift in model
        self.n_samples = max(0, (len(self.data) - seq_len) // self.stride)

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = np.asarray(self.data[start : start + self.seq_len], dtype=np.int64)
        tokens = torch.from_numpy(chunk)
        return tokens, tokens.clone()


class ShardedMemmapDataset(Dataset):
    """Zero-copy multi-shard binary dataset spanning arbitrarily many ``train_XXX.bin`` files."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        seq_len: int,
        dtype: str = "uint16",
    ) -> None:
        self.seq_len = seq_len
        self.np_dtype = np.dtype(dtype)
        self.shards: list[np.memmap] = []
        self.cum_samples: list[int] = [0]
        for p in shard_paths:
            mm = np.memmap(Path(p), dtype=self.np_dtype, mode="r")
            n = max(0, (len(mm) - seq_len) // seq_len)
            if n > 0:
                self.shards.append(mm)
                self.cum_samples.append(self.cum_samples[-1] + n)
        self.total_samples = self.cum_samples[-1]

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Binary search shard index
        lo, hi = 0, len(self.shards) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.cum_samples[mid] <= idx:
                lo = mid
            else:
                hi = mid - 1
        local_idx = idx - self.cum_samples[lo]
        start = local_idx * self.seq_len
        chunk = np.asarray(self.shards[lo][start : start + self.seq_len], dtype=np.int64)
        tokens = torch.from_numpy(chunk)
        return tokens, tokens.clone()


class SFTConversationDataset(Dataset):
    """Multi-turn SFT dataset with exact assistant-only loss masking."""

    def __init__(
        self,
        examples: Sequence[dict[str, Any]],
        tokenizer: DeepKediTokenizer,
        max_length: int = 512,
        train_on_thinking: bool = True,
    ) -> None:
        self.pad_id = tokenizer.pad_id
        self.encoded: list[dict[str, list[int]]] = []
        for ex in examples:
            if "raw_text" in ex and ex["raw_text"]:
                ids = [tokenizer.bos_id] + tokenizer.encode(str(ex["raw_text"]), add_special_tokens=False)[: max_length - 2] + [tokenizer.eos_id]
                if len(ids) >= 4:
                    self.encoded.append({"input_ids": ids, "labels": list(ids), "loss_mask": [1] * len(ids)})
                continue
            msgs: list[Message | dict[str, Any]] = ex["messages"]
            tools: Sequence[ToolDefinition | dict[str, Any]] | None = ex.get("tools")
            enc = tokenizer.encode_sft_example(
                msgs,
                tools=tools,
                max_length=max_length,
                train_on_thinking=train_on_thinking,
            )
            # Keep only examples with at least 2 supervised tokens
            if sum(enc["loss_mask"]) >= 2:
                self.encoded.append(enc)
        if not self.encoded:
            raise ValueError(
                f"No SFT examples retained >= 2 supervised assistant tokens within max_length={max_length}. "
                "Increase max_length or check conversation formatting."
            )

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.encoded[idx]


class PackedSFTDataset(Dataset):
    """Packs multiple variable-length SFT conversations into dense ``pack_length`` blocks.

    Eliminates padding waste (~2x faster local ROCm SFT) while preserving exact
    assistant-only loss masking (non-assistant tokens keep label ``-100``).
    """

    def __init__(
        self,
        examples: Sequence[dict[str, Any]],
        tokenizer: DeepKediTokenizer,
        pack_length: int = 1024,
        train_on_thinking: bool = True,
    ) -> None:
        self.pad_id = tokenizer.pad_id
        self.pack_length = pack_length
        self.blocks: list[dict[str, list[int]]] = []

        cur_ids: list[int] = []
        cur_labels: list[int] = []
        total_raw = 0
        total_sup_tokens = 0

        for ex in examples:
            if "raw_text" in ex and ex["raw_text"]:
                ids = [tokenizer.bos_id] + tokenizer.encode(str(ex["raw_text"]), add_special_tokens=False)[: pack_length - 2] + [tokenizer.eos_id]
                if len(ids) < 4:
                    continue
                labels = list(ids)
                sup = len(ids)
            else:
                msgs: list[Message | dict[str, Any]] = ex["messages"]
                tools: Sequence[ToolDefinition | dict[str, Any]] | None = ex.get("tools")
                enc = tokenizer.encode_sft_example(
                    msgs,
                    tools=tools,
                    max_length=pack_length,
                    train_on_thinking=train_on_thinking,
                )
                sup = sum(enc["loss_mask"])
                if sup < 2:
                    continue
                ids = enc["input_ids"]
                labels = enc["labels"]
            total_raw += 1
            total_sup_tokens += sup

            if cur_ids and len(cur_ids) + len(ids) > pack_length:
                self.blocks.append({"input_ids": cur_ids, "labels": cur_labels})
                cur_ids = []
                cur_labels = []
            cur_ids.extend(ids)
            cur_labels.extend(labels)
            if len(cur_ids) >= pack_length:
                self.blocks.append(
                    {"input_ids": cur_ids[:pack_length], "labels": cur_labels[:pack_length]}
                )
                cur_ids = []
                cur_labels = []

        if cur_ids and any(lb != -100 for lb in cur_labels):
            self.blocks.append({"input_ids": cur_ids, "labels": cur_labels})

        if not self.blocks:
            raise ValueError(
                f"No packed SFT blocks retained >= 2 supervised tokens within pack_length={pack_length}."
            )
        self.num_conversations = total_raw
        self.num_supervised_tokens = total_sup_tokens

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.blocks[idx]


def collate_sft_batch(
    batch: Sequence[dict[str, list[int]]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length SFT examples cleanly with ``pad_id`` inputs and ``-100`` labels."""
    max_len = max(len(item["input_ids"]) for item in batch)
    bsz = len(batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        n = len(item["input_ids"])
        input_ids[i, :n] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[i, :n] = torch.tensor(item["labels"], dtype=torch.long)
    return input_ids, labels
