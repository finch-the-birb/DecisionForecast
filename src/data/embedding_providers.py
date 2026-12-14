"""Plug-in frozen text embedding providers (FinBERT, generic HuggingFace, and precomputed tables)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from torch import nn

from src.stage1.contracts import EmbeddingProviderProtocol
from src.stage1.registry import register_embedding_provider

EmbeddingDType = Literal["float32", "float16"]
PoolingMode = Literal["mean", "cls"]


def _resolve_np_dtype(dtype: EmbeddingDType) -> np.dtype[np.floating[Any]]:
    if dtype == "float16":
        return np.dtype(np.float16)
    if dtype == "float32":
        return np.dtype(np.float32)
    raise ValueError(f"dtype must be 'float32' or 'float16', got {dtype!r}")


def _resolve_torch_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device for embedding provider, but CUDA is unavailable.")
    return resolved


def _extract_token_hidden_states(raw_output: Any) -> torch.Tensor:
    if isinstance(raw_output, torch.Tensor):
        return raw_output
    if hasattr(raw_output, "last_hidden_state") and isinstance(
        raw_output.last_hidden_state, torch.Tensor
    ):
        return raw_output.last_hidden_state
    if isinstance(raw_output, Mapping) and isinstance(
        raw_output.get("last_hidden_state"), torch.Tensor
    ):
        return raw_output["last_hidden_state"]
    if (
        isinstance(raw_output, tuple)
        and len(raw_output) > 0
        and isinstance(raw_output[0], torch.Tensor)
    ):
        return raw_output[0]
    raise TypeError(
        "Encoder output must be a 3D Tensor [B, S, D], tuple(Tensor, ...), or expose "
        f"'last_hidden_state'; got {type(raw_output).__name__}."
    )


def _offline_whitespace_tokenize(
    texts: Sequence[str],
    max_length: int,
) -> dict[str, torch.Tensor]:
    token_lists: list[list[int]] = []
    for text in texts:
        words = text.strip().split()
        ids = [101] + [((sum(ord(c) for c in w) % 30000) + 1000) for w in words]
        ids = ids[: max(1, max_length)]
        token_lists.append(ids)
    seq_len = max((len(ids) for ids in token_lists), default=1)
    input_ids = torch.zeros((len(texts), seq_len), dtype=torch.long)
    attention_mask = torch.zeros((len(texts), seq_len), dtype=torch.long)
    for row_idx, ids in enumerate(token_lists):
        n_tok = len(ids)
        input_ids[row_idx, :n_tok] = torch.tensor(ids, dtype=torch.long)
        attention_mask[row_idx, :n_tok] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_embedding_cache_metadata(provider: EmbeddingProviderProtocol) -> dict[str, str | int]:
    """Build Stage 1 fold-cache metadata identifying the active embedding provider and width."""
    name = str(provider.provider_name).strip()
    dim = int(provider.raw_dim)
    if not name:
        raise ValueError("provider.provider_name must be a non-empty string.")
    if dim < 1:
        raise ValueError(f"provider.raw_dim must be >= 1, got {dim}.")
    return {
        "embedding_provider": name,
        "raw_dim": dim,
    }


@register_embedding_provider("finbert")
class FinBERTEmbeddingProvider:
    """Lazy-loaded ``ProsusAI/finbert`` (768D) provider with attention-masked layer-11 pooling.

    Grounds 768D 12-layer FinBERT extraction on FNSPID headlines in
    [data/fnspid.pdf | pp. 3-5 | Sec. 3]. Never downloads weights during ``__init__``
    or when encoding empty/whitespace-only inputs; accepts an injectable ``encode_fn``
    for deterministic offline testing.
    """

    provider_name: str = "finbert"
    model_name: str = "ProsusAI/finbert"
    raw_dim: int = 768

    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        raw_dim: int = 768,
        *,
        layer_index: int = 11,
        batch_size: int = 32,
        max_length: int = 256,
        dtype: EmbeddingDType = "float32",
        device: str | torch.device | None = None,
        provider_name: str = "finbert",
        encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None,
    ) -> None:
        if int(raw_dim) < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
        if int(layer_index) < 0:
            raise ValueError(f"layer_index must be >= 0, got {layer_index}")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if int(max_length) < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        if not str(provider_name).strip():
            raise ValueError("provider_name must be a non-empty string.")

        self.provider_name = str(provider_name).strip()
        self.model_name = str(model_name)
        self.raw_dim = int(raw_dim)
        self.layer_index = int(layer_index)
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.dtype: EmbeddingDType = dtype
        self._out_dtype = _resolve_np_dtype(dtype)
        self._device = _resolve_torch_device(device)
        self._encode_fn = encode_fn
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._tokenizer is None or self._model is None:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name, output_hidden_states=True)
            model.to(self._device)
            model.eval()
            self._model = model
        return self._tokenizer, self._model

    def _encode_non_empty(self, active_texts: list[str]) -> np.ndarray:
        if self._encode_fn is not None:
            arr = np.asarray(self._encode_fn(active_texts), dtype=np.float32)
            if arr.shape != (len(active_texts), self.raw_dim):
                raise ValueError(
                    f"encode_fn returned shape {arr.shape}, expected "
                    f"({len(active_texts)}, {self.raw_dim})."
                )
            return arr

        tokenizer, model = self._ensure_loaded()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(active_texts), self.batch_size):
                batch_texts = active_texts[start : start + self.batch_size]
                encoded = tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded_dev = {k: v.to(self._device) for k, v in encoded.items()}
                outputs = model(**encoded_dev, output_hidden_states=True)
                hidden_states = getattr(outputs, "hidden_states", None)
                if hidden_states is not None and len(hidden_states) > self.layer_index:
                    layer_h = hidden_states[self.layer_index].to(dtype=torch.float32)  # [B, S, D]
                else:
                    layer_h = _extract_token_hidden_states(outputs).to(dtype=torch.float32)
                if layer_h.ndim != 3 or layer_h.shape[-1] != self.raw_dim:
                    raise ValueError(
                        f"Expected FinBERT hidden state [B, S, {self.raw_dim}], "
                        f"got {tuple(layer_h.shape)}."
                    )
                attn_mask = encoded_dev["attention_mask"].unsqueeze(-1).to(
                    dtype=torch.float32
                )  # [B, S, 1]
                denom = attn_mask.sum(dim=1).clamp_min(1.0)  # [B, 1]
                pooled = (layer_h * attn_mask).sum(dim=1) / denom  # [B, D]
                chunks.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))
        return np.concatenate(chunks, axis=0)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode ``M`` strings into ``[M, raw_dim]`` with exact zeros for empty/whitespace rows."""
        n_texts = len(texts)
        out = np.zeros((n_texts, self.raw_dim), dtype=self._out_dtype)
        if n_texts == 0:
            return out

        non_empty_idx = [i for i, t in enumerate(texts) if str(t).strip()]
        if not non_empty_idx:
            return out

        active_texts = [str(texts[i]) for i in non_empty_idx]
        active_vecs = self._encode_non_empty(active_texts)
        out[non_empty_idx] = active_vecs.astype(self._out_dtype, copy=False)
        assert out.shape == (n_texts, self.raw_dim)
        return out


@register_embedding_provider("hf_transformer")
class HFTransformerEmbeddingProvider:
    """Generic HuggingFace encoder supporting masked ``mean`` or ``cls`` pooling and L2 norm.

    Accepts optional injectable ``tokenizer`` and ``encoder`` (``nn.Module``) so token-level
    pooling is deterministically testable offline on CPU without network downloads.
    """

    provider_name: str
    model_name: str
    raw_dim: int

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        raw_dim: int = 384,
        pooling_mode: PoolingMode = "mean",
        max_length: int = 512,
        normalize_l2: bool = False,
        *,
        batch_size: int = 32,
        dtype: EmbeddingDType = "float32",
        device: str | torch.device | None = None,
        provider_name: str = "hf_transformer",
        tokenizer: Callable[..., Mapping[str, Any]] | None = None,
        encoder: nn.Module | None = None,
    ) -> None:
        if int(raw_dim) < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")
        if pooling_mode not in ("mean", "cls"):
            raise ValueError(f"pooling_mode must be 'mean' or 'cls', got {pooling_mode!r}")
        if int(max_length) < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}")
        if int(batch_size) < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if not str(provider_name).strip():
            raise ValueError("provider_name must be a non-empty string.")

        self.provider_name = str(provider_name).strip()
        self.model_name = str(model_name)
        self.raw_dim = int(raw_dim)
        self.pooling_mode: PoolingMode = pooling_mode
        self.max_length = int(max_length)
        self.normalize_l2 = bool(normalize_l2)
        self.batch_size = int(batch_size)
        self.dtype: EmbeddingDType = dtype
        self._out_dtype = _resolve_np_dtype(dtype)
        self._device = _resolve_torch_device(device)
        self._tokenizer: Callable[..., Mapping[str, Any]] | None = tokenizer
        self._encoder: nn.Module | None = encoder
        if self._encoder is not None:
            self._encoder.to(self._device)
            self._encoder.eval()

    def _ensure_loaded(self) -> tuple[Callable[..., Mapping[str, Any]], nn.Module]:
        if self._encoder is None:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]

            if self._tokenizer is None:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name)
            model.to(self._device)
            model.eval()
            self._encoder = model
        elif self._tokenizer is None:
            self._tokenizer = lambda batch, **kwargs: _offline_whitespace_tokenize(
                batch, max_length=self.max_length
            )
        assert self._tokenizer is not None and self._encoder is not None
        return self._tokenizer, self._encoder

    def _tokenize_batch(
        self,
        tokenizer: Callable[..., Mapping[str, Any]],
        batch_texts: list[str],
    ) -> dict[str, torch.Tensor]:
        try:
            raw_enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
        except TypeError:
            raw_enc = tokenizer(batch_texts)
        return {str(k): torch.as_tensor(v, device=self._device) for k, v in raw_enc.items()}

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode ``M`` strings into ``[M, raw_dim]`` with masked ``mean`` or ``cls`` pooling."""
        n_texts = len(texts)
        out = np.zeros((n_texts, self.raw_dim), dtype=self._out_dtype)
        if n_texts == 0:
            return out

        non_empty_idx = [i for i, t in enumerate(texts) if str(t).strip()]
        if not non_empty_idx:
            return out

        tokenizer, encoder = self._ensure_loaded()
        active_texts = [str(texts[i]) for i in non_empty_idx]
        chunks: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(active_texts), self.batch_size):
                batch_texts = active_texts[start : start + self.batch_size]
                encoded_dev = self._tokenize_batch(tokenizer, batch_texts)
                try:
                    raw_out = encoder(**encoded_dev)
                except TypeError:
                    if "input_ids" not in encoded_dev:
                        raise
                    raw_out = encoder(encoded_dev["input_ids"])
                hidden = _extract_token_hidden_states(raw_out).to(dtype=torch.float32)  # [B, S, D]
                if hidden.ndim != 3 or hidden.shape[-1] != self.raw_dim:
                    raise ValueError(
                        f"Expected encoder hidden states [B, S, {self.raw_dim}], "
                        f"got {tuple(hidden.shape)}."
                    )
                bsz, seq_len, _ = hidden.shape
                if self.pooling_mode == "cls":
                    if seq_len < 1:
                        raise ValueError("Cannot apply 'cls' pooling on empty token sequence (S=0).")
                    pooled = hidden[:, 0, :]  # [B, D]
                else:
                    attn_mask = encoded_dev.get("attention_mask")
                    if attn_mask is None:
                        mask = hidden.new_ones((bsz, seq_len, 1))
                    else:
                        if attn_mask.shape != (bsz, seq_len):
                            raise ValueError(
                                f"Expected attention_mask {(bsz, seq_len)}, "
                                f"got {tuple(attn_mask.shape)}."
                            )
                        mask = attn_mask.unsqueeze(-1).to(
                            device=hidden.device, dtype=torch.float32
                        )  # [B, S, 1]
                    denom = mask.sum(dim=1).clamp_min(1.0)  # [B, 1]
                    pooled = (hidden * mask).sum(dim=1) / denom  # [B, D]

                if self.normalize_l2:
                    norms = torch.linalg.vector_norm(
                        pooled, ord=2, dim=-1, keepdim=True
                    ).clamp_min(1e-12)
                    pooled = pooled / norms

                assert pooled.shape == (bsz, self.raw_dim)
                chunks.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))

        active_vecs = np.concatenate(chunks, axis=0)
        out[non_empty_idx] = active_vecs.astype(self._out_dtype, copy=False)
        assert out.shape == (n_texts, self.raw_dim)
        return out


@register_embedding_provider("precomputed")
class PrecomputedEmbeddingProvider:
    """Lookup-based embedding provider backed by ``.npy``, ``.npz``, ``.parquet``, or dict."""

    provider_name: str
    raw_dim: int

    def __init__(
        self,
        source: str | Path | Mapping[str, np.ndarray],
        *,
        raw_dim: int | None = None,
        strict: bool = False,
        keys: Sequence[str] | None = None,
        key_column: str = "text",
        vector_column: str = "embedding",
        dtype: EmbeddingDType = "float32",
        provider_name: str = "precomputed",
    ) -> None:
        if not str(provider_name).strip():
            raise ValueError("provider_name must be a non-empty string.")
        if raw_dim is not None and int(raw_dim) < 1:
            raise ValueError(f"raw_dim must be >= 1, got {raw_dim}")

        self.provider_name = str(provider_name).strip()
        self.strict = bool(strict)
        self.dtype: EmbeddingDType = dtype
        self._out_dtype = _resolve_np_dtype(dtype)

        table, inferred_dim = self._load_source(
            source,
            expected_dim=int(raw_dim) if raw_dim is not None else None,
            explicit_keys=keys,
            key_column=key_column,
            vector_column=vector_column,
        )
        self._table: dict[str, np.ndarray] = table
        self.raw_dim = inferred_dim

    def _finalize_pairs(
        self,
        keys_seq: Sequence[str],
        vectors_arr: np.ndarray,
        expected_dim: int | None,
    ) -> tuple[dict[str, np.ndarray], int]:
        mat = np.asarray(vectors_arr, dtype=np.float32)
        if mat.ndim != 2:
            raise ValueError(f"Precomputed vectors must be 2D [N, D], got shape {mat.shape}.")
        n_rows, vec_dim = int(mat.shape[0]), int(mat.shape[1])
        if vec_dim < 1:
            raise ValueError(f"Precomputed vector width must be >= 1, got {vec_dim}.")
        if expected_dim is not None and vec_dim != expected_dim:
            raise ValueError(
                f"Precomputed vector width {vec_dim} does not match expected raw_dim={expected_dim}."
            )
        if len(keys_seq) != n_rows:
            raise ValueError(
                f"Precomputed keys length ({len(keys_seq)}) != vectors rows ({n_rows})."
            )
        table = {
            str(k): np.ascontiguousarray(mat[i], dtype=self._out_dtype)
            for i, k in enumerate(keys_seq)
        }
        return table, vec_dim

    def _load_mapping(
        self,
        mapping: Mapping[str, Any],
        expected_dim: int | None,
    ) -> tuple[dict[str, np.ndarray], int]:
        if "keys" in mapping and "vectors" in mapping and not isinstance(
            mapping["vectors"], Mapping
        ):
            raw_keys = [str(k) for k in np.asarray(mapping["keys"]).tolist()]
            return self._finalize_pairs(raw_keys, np.asarray(mapping["vectors"]), expected_dim)

        if len(mapping) == 0:
            if expected_dim is None:
                raise ValueError(
                    "raw_dim must be specified when initializing PrecomputedEmbeddingProvider "
                    "from an empty mapping."
                )
            return {}, expected_dim

        table: dict[str, np.ndarray] = {}
        inferred_dim = expected_dim
        for raw_key, raw_vec in mapping.items():
            vec = np.asarray(raw_vec, dtype=np.float32)
            if vec.ndim != 1 or vec.shape[0] < 1:
                raise ValueError(
                    f"Mapping entry {raw_key!r} must be a non-empty 1D vector, got {vec.shape}."
                )
            if inferred_dim is None:
                inferred_dim = int(vec.shape[0])
            elif int(vec.shape[0]) != inferred_dim:
                raise ValueError(
                    f"Inconsistent vector dimension for key {raw_key!r}: "
                    f"got {vec.shape[0]}, expected {inferred_dim}."
                )
            table[str(raw_key)] = np.ascontiguousarray(vec, dtype=self._out_dtype)
        assert inferred_dim is not None
        return table, inferred_dim

    def _load_source(
        self,
        source: str | Path | Mapping[str, np.ndarray],
        *,
        expected_dim: int | None,
        explicit_keys: Sequence[str] | None,
        key_column: str,
        vector_column: str,
    ) -> tuple[dict[str, np.ndarray], int]:
        if isinstance(source, Mapping):
            return self._load_mapping(source, expected_dim)

        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Precomputed embedding source not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".npz":
            with np.load(path, allow_pickle=True) as data:
                if "vectors" not in data:
                    raise ValueError(f"Expected 'vectors' array inside {path}.")
                vectors = np.asarray(data["vectors"], dtype=np.float32)
                if "keys" in data:
                    npz_keys = [str(k) for k in data["keys"].tolist()]
                elif explicit_keys is not None:
                    npz_keys = [str(k) for k in explicit_keys]
                else:
                    raise ValueError(
                        f"Expected 'keys' array inside {path} or explicit keys=... argument."
                    )
            return self._finalize_pairs(npz_keys, vectors, expected_dim)

        if suffix == ".npy":
            loaded = np.load(path, allow_pickle=True)
            if loaded.ndim == 0 and isinstance(loaded.item(), Mapping):
                return self._load_mapping(loaded.item(), expected_dim)
            mat = np.asarray(loaded, dtype=np.float32)
            if mat.ndim != 2:
                raise ValueError(
                    f"Expected 2D [N, D] matrix or dict inside {path}, got shape {mat.shape}."
                )
            npy_keys = (
                [str(k) for k in explicit_keys]
                if explicit_keys is not None
                else [str(i) for i in range(int(mat.shape[0]))]
            )
            return self._finalize_pairs(npy_keys, mat, expected_dim)

        if suffix == ".parquet":
            df = pd.read_parquet(path)
            resolved_key_col: str | None = None
            for candidate_key in (key_column, "key", "text"):
                if candidate_key in df.columns:
                    resolved_key_col = candidate_key
                    break
            if resolved_key_col is not None:
                pq_keys = [str(k) for k in df[resolved_key_col].tolist()]
            elif explicit_keys is not None:
                pq_keys = [str(k) for k in explicit_keys]
            else:
                pq_keys = [str(k) for k in df.index.tolist()]

            resolved_vec_col: str | None = None
            for candidate_vec in (vector_column, "embedding", "vector", "vectors"):
                if candidate_vec in df.columns:
                    resolved_vec_col = candidate_vec
                    break

            if resolved_vec_col is not None:
                col_items = df[resolved_vec_col].tolist()
                if len(col_items) == 0:
                    if expected_dim is None:
                        raise ValueError(
                            f"Empty parquet {path} requires explicit raw_dim=... argument."
                        )
                    return {}, expected_dim
                mat = np.stack([np.asarray(v, dtype=np.float32) for v in col_items], axis=0)
            else:
                feat_cols = [c for c in df.columns if c != resolved_key_col]
                if not feat_cols:
                    raise ValueError(
                        f"Parquet {path} contains neither vector column {vector_column!r} "
                        "nor numeric embedding columns."
                    )
                mat = df[feat_cols].to_numpy(dtype=np.float32)
            return self._finalize_pairs(pq_keys, mat, expected_dim)

        raise ValueError(
            f"Unsupported precomputed embedding file extension {suffix!r} for {path}; "
            "expected '.npy', '.npz', or '.parquet'."
        )

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Lookup ``M`` strings into ``[M, raw_dim]``, falling back to zero or raising in strict mode."""
        n_texts = len(texts)
        out = np.zeros((n_texts, self.raw_dim), dtype=self._out_dtype)
        for idx, raw_text in enumerate(texts):
            key = str(raw_text)
            vec = self._table.get(key)
            if vec is not None:
                out[idx] = vec
                continue
            if not key.strip():
                continue
            if self.strict:
                raise KeyError(f"Missing precomputed embedding for key: {key!r}")
        assert out.shape == (n_texts, self.raw_dim)
        return out
