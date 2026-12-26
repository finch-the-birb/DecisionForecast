"""Plug-in frozen text embedding providers (FinBERT, generic HuggingFace, and precomputed tables)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from torch import nn

from src.data.news_binding import resolve_article_text
from src.stage1.contracts import EmbeddingProviderProtocol
from src.stage1.registry import register_embedding_provider

EmbeddingDType = Literal["float32", "float16"]
PoolingMode = Literal["mean", "cls"]
_EMPTY_TOKENS = frozenset({"", "nan", "none", "null", "nat"})
FINBERT_PINNED_REVISION: str = "4556d13015211d73dccd3fdd39d39f32513d4572"


def encoder_slug(model_name: str) -> str:
    return str(model_name).replace("/", "__").replace(" ", "_")

def article_cache_key(url: object, title: object, date: object) -> str:
    u = str(url or "").strip()
    return hashlib.sha1((u if (u and u.lower() not in _EMPTY_TOKENS) else f"{title or ''}{date or ''}").encode("utf-8", errors="ignore")).hexdigest()


def _np_dtype(dtype: EmbeddingDType) -> np.dtype[np.floating[Any]]:
    if dtype not in ("float16", "float32"):
        raise ValueError(f"dtype must be 'float32' or 'float16', got {dtype!r}")
    return np.dtype(np.float16 if dtype == "float16" else np.float32)

def _torch_device(device: str | torch.device | None) -> torch.device:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    return dev


def _extract_hidden(raw_output: Any) -> torch.Tensor:
    if isinstance(raw_output, torch.Tensor):
        return raw_output
    if isinstance(lhs := getattr(raw_output, "last_hidden_state", None), torch.Tensor):
        return lhs
    if isinstance(raw_output, Mapping) and isinstance(raw_output.get("last_hidden_state"), torch.Tensor):
        return raw_output["last_hidden_state"]
    if isinstance(raw_output, tuple) and raw_output and isinstance(raw_output[0], torch.Tensor):
        return raw_output[0]
    raise TypeError(f"Unsupported encoder output type {type(raw_output).__name__}.")


def _offline_tokenize(texts: Sequence[str], max_length: int) -> dict[str, torch.Tensor]:
    toks = [([101] + [((sum(ord(c) for c in w) % 30000) + 1000) for w in t.strip().split()])[: max(1, max_length)] for t in texts]
    seq_len = max((len(ids) for ids in toks), default=1)
    ids_t, mask_t = torch.zeros((len(texts), seq_len), dtype=torch.long), torch.zeros((len(texts), seq_len), dtype=torch.long)
    for r, ids in enumerate(toks):
        ids_t[r, : len(ids)], mask_t[r, : len(ids)] = torch.tensor(ids, dtype=torch.long), 1
    return {"input_ids": ids_t, "attention_mask": mask_t}


def build_embedding_cache_metadata(provider: EmbeddingProviderProtocol) -> dict[str, str | int]:
    name, dim = str(provider.provider_name).strip(), int(provider.raw_dim)
    if not name or dim < 1:
        raise ValueError(f"Invalid provider metadata: name={name!r}, raw_dim={dim}")
    return {"embedding_provider": name, "raw_dim": dim}


@register_embedding_provider("finbert")
class FinBERTEmbeddingProvider:
    provider_name: str = "finbert"
    model_name: str = "ProsusAI/finbert"
    raw_dim: int = 768

    def __init__(self, model_name: str = "ProsusAI/finbert", raw_dim: int = 768, *, layer_index: int = 11, batch_size: int = 32, max_length: int = 256, dtype: EmbeddingDType = "float32", device: str | torch.device | None = None, provider_name: str = "finbert", revision: str | None = None, encode_fn: Callable[[Sequence[str]], np.ndarray] | None = None) -> None:
        if int(raw_dim) < 1 or int(layer_index) < 0 or int(batch_size) < 1 or int(max_length) < 1 or not str(provider_name).strip():
            raise ValueError("Invalid FinBERTEmbeddingProvider configuration.")
        self.provider_name, self.model_name, self.raw_dim = str(provider_name).strip(), str(model_name), int(raw_dim)
        self.revision: str | None = FINBERT_PINNED_REVISION if (revision is None and self.model_name == "ProsusAI/finbert") else revision
        self.layer_index, self.batch_size, self.max_length, self.dtype = int(layer_index), int(batch_size), int(max_length), dtype
        self._out_dtype, self._device, self._encode_fn = _np_dtype(dtype), _torch_device(device), encode_fn
        self._tokenizer: Any = None
        self._model: Any = None

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.raw_dim), dtype=self._out_dtype)
        if not (idx := [i for i, t in enumerate(texts) if str(t).strip()]):
            return out
        active = [str(texts[i]) for i in idx]
        if self._encode_fn is not None:
            vecs = np.asarray(self._encode_fn(active), dtype=np.float32)
            if vecs.shape != (len(active), self.raw_dim):
                raise ValueError(f"encode_fn shape {vecs.shape} != ({len(active)}, {self.raw_dim}).")
        else:
            if self._tokenizer is None or self._model is None:
                from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]
                hf_kw: dict[str, Any] = {"revision": self.revision} if self.revision is not None else {}
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **hf_kw)
                self._model = AutoModel.from_pretrained(self.model_name, output_hidden_states=True, **hf_kw).to(self._device).eval()
            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for s in range(0, len(active), self.batch_size):
                    enc = {k: v.to(self._device) for k, v in self._tokenizer(active[s : s + self.batch_size], padding=True, truncation=True, max_length=self.max_length, return_tensors="pt").items()}
                    res = self._model(**enc, output_hidden_states=True)
                    hs = getattr(res, "hidden_states", None)
                    h = (hs[self.layer_index] if hs is not None and len(hs) > self.layer_index else _extract_hidden(res)).to(torch.float32)
                    if h.ndim != 3 or h.shape[-1] != self.raw_dim:
                        raise ValueError(f"Expected [B, S, {self.raw_dim}], got {tuple(h.shape)}.")
                    m = enc["attention_mask"].unsqueeze(-1).to(torch.float32)
                    chunks.append(((h * m).sum(1) / m.sum(1).clamp_min(1.0)).detach().cpu().numpy().astype(np.float32, copy=False))
            vecs = np.concatenate(chunks, axis=0)
        out[idx] = vecs.astype(self._out_dtype, copy=False)
        return out


@register_embedding_provider("hf_transformer")
class HFTransformerEmbeddingProvider:
    provider_name: str
    model_name: str
    raw_dim: int

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", raw_dim: int = 384, pooling_mode: PoolingMode = "mean", max_length: int = 512, normalize_l2: bool = False, *, batch_size: int = 32, dtype: EmbeddingDType = "float32", device: str | torch.device | None = None, provider_name: str = "hf_transformer", tokenizer: Callable[..., Mapping[str, Any]] | None = None, encoder: nn.Module | None = None) -> None:
        if int(raw_dim) < 1 or int(max_length) < 1 or int(batch_size) < 1 or not str(provider_name).strip() or pooling_mode not in ("mean", "cls"):
            raise ValueError("Invalid HFTransformerEmbeddingProvider configuration.")
        self.provider_name, self.model_name, self.raw_dim = str(provider_name).strip(), str(model_name), int(raw_dim)
        self.pooling_mode, self.max_length, self.normalize_l2, self.batch_size = pooling_mode, int(max_length), bool(normalize_l2), int(batch_size)
        self.dtype, self._out_dtype, self._device = dtype, _np_dtype(dtype), _torch_device(device)
        self._tokenizer, self._encoder = tokenizer, encoder
        if self._encoder is not None:
            self._encoder.to(self._device).eval()

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.raw_dim), dtype=self._out_dtype)
        if not (idx := [i for i, t in enumerate(texts) if str(t).strip()]):
            return out
        if self._encoder is None:
            from transformers import AutoModel, AutoTokenizer  # type: ignore[import-untyped]
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name) if self._tokenizer is None else self._tokenizer
            self._encoder = AutoModel.from_pretrained(self.model_name).to(self._device).eval()
        elif self._tokenizer is None:
            self._tokenizer = lambda batch, **kw: _offline_tokenize(batch, max_length=self.max_length)
        assert self._tokenizer is not None and self._encoder is not None
        active, chunks = [str(texts[i]) for i in idx], []
        with torch.no_grad():
            for s in range(0, len(active), self.batch_size):
                batch = active[s : s + self.batch_size]
                try:
                    raw_enc = self._tokenizer(batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
                except TypeError:
                    raw_enc = self._tokenizer(batch)
                enc_d = {str(k): torch.as_tensor(v, device=self._device) for k, v in raw_enc.items()}
                try:
                    raw_out = self._encoder(**enc_d)
                except TypeError:
                    raw_out = self._encoder(enc_d["input_ids"])
                h = _extract_hidden(raw_out).to(torch.float32)
                if h.ndim != 3 or h.shape[-1] != self.raw_dim:
                    raise ValueError(f"Expected [B, S, {self.raw_dim}], got {tuple(h.shape)}.")
                bsz, seq_len, _ = h.shape
                if self.pooling_mode == "cls":
                    if seq_len < 1:
                        raise ValueError("Empty token sequence for 'cls' pooling.")
                    pooled = h[:, 0, :]
                else:
                    am = enc_d.get("attention_mask")
                    if am is not None and am.shape != (bsz, seq_len):
                        raise ValueError(f"Expected attention_mask {(bsz, seq_len)}, got {tuple(am.shape)}.")
                    m = h.new_ones((bsz, seq_len, 1)) if am is None else am.unsqueeze(-1).to(h.device, torch.float32)
                    pooled = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
                if self.normalize_l2:
                    pooled = pooled / torch.linalg.vector_norm(pooled, ord=2, dim=-1, keepdim=True).clamp_min(1e-12)
                chunks.append(pooled.detach().cpu().numpy().astype(np.float32, copy=False))
        out[idx] = np.concatenate(chunks, axis=0).astype(self._out_dtype, copy=False)
        return out


@register_embedding_provider("precomputed")
class PrecomputedEmbeddingProvider:

    provider_name: str
    raw_dim: int

    def __init__(self, source: str | Path | Mapping[str, np.ndarray], *, raw_dim: int | None = None, strict: bool = False, keys: Sequence[str] | None = None, key_column: str = "text", vector_column: str = "embedding", dtype: EmbeddingDType = "float32", provider_name: str = "precomputed") -> None:
        if not str(provider_name).strip() or (raw_dim is not None and int(raw_dim) < 1):
            raise ValueError("Invalid PrecomputedEmbeddingProvider configuration.")
        self.provider_name, self.strict, self.dtype, self._out_dtype = str(provider_name).strip(), bool(strict), dtype, _np_dtype(dtype)
        self._table, self.raw_dim = self._load(source, int(raw_dim) if raw_dim is not None else None, keys, key_column, vector_column)

    def _pair_table(self, ks: Sequence[str], vecs: np.ndarray, exp_dim: int | None) -> tuple[dict[str, np.ndarray], int]:
        mat = np.asarray(vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[1] < 1 or (exp_dim is not None and int(mat.shape[1]) != exp_dim) or len(ks) != int(mat.shape[0]):
            raise ValueError(f"Invalid precomputed matrix {mat.shape} or key count {len(ks)}.")
        return {str(k): np.ascontiguousarray(mat[i], dtype=self._out_dtype) for i, k in enumerate(ks)}, int(mat.shape[1])

    def _map_table(self, mp: Mapping[str, Any], exp_dim: int | None) -> tuple[dict[str, np.ndarray], int]:
        if "keys" in mp and "vectors" in mp and not isinstance(mp["vectors"], Mapping):
            return self._pair_table([str(k) for k in np.asarray(mp["keys"]).tolist()], np.asarray(mp["vectors"]), exp_dim)
        if not mp:
            if exp_dim is None:
                raise ValueError("raw_dim is required for an empty precomputed mapping.")
            return {}, exp_dim
        tbl: dict[str, np.ndarray] = {}
        dim = exp_dim
        for k, v in mp.items():
            vec = np.asarray(v, dtype=np.float32)
            if vec.ndim != 1 or vec.shape[0] < 1 or (dim is not None and int(vec.shape[0]) != dim):
                raise ValueError(f"Invalid vector for key {k!r}: {vec.shape}.")
            dim, tbl[str(k)] = int(vec.shape[0]), np.ascontiguousarray(vec, dtype=self._out_dtype)
        assert dim is not None
        return tbl, dim

    def _load(self, source: str | Path | Mapping[str, np.ndarray], exp_dim: int | None, keys: Sequence[str] | None, key_col: str, vec_col: str) -> tuple[dict[str, np.ndarray], int]:
        if isinstance(source, Mapping):
            return self._map_table(source, exp_dim)
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"Precomputed embedding source not found: {p}")
        suf = p.suffix.lower()
        if suf == ".npz":
            with np.load(p, allow_pickle=True) as d:
                if "vectors" not in d or ("keys" not in d and keys is None):
                    raise ValueError(f"Expected 'vectors' and 'keys' in {p}.")
                ks = [str(k) for k in (d["keys"].tolist() if "keys" in d else (keys or []))]
                return self._pair_table(ks, np.asarray(d["vectors"], dtype=np.float32), exp_dim)
        if suf == ".npy":
            arr = np.load(p, allow_pickle=True)
            if arr.ndim == 0 and isinstance(arr.item(), Mapping):
                return self._map_table(arr.item(), exp_dim)
            mat = np.asarray(arr, dtype=np.float32)
            return self._pair_table([str(k) for k in keys] if keys is not None else [str(i) for i in range(int(mat.shape[0]))], mat, exp_dim)
        if suf == ".parquet":
            df = pd.read_parquet(p)
            rk = next((c for c in (key_col, "key", "text") if c in df.columns), None)
            ks = [str(k) for k in (df[rk].tolist() if rk is not None else (keys if keys is not None else df.index.tolist()))]
            rv = next((c for c in (vec_col, "embedding", "vector", "vectors") if c in df.columns), None)
            if rv is not None:
                items = df[rv].tolist()
                if not items:
                    if exp_dim is None:
                        raise ValueError(f"Empty parquet {p} requires raw_dim=...")
                    return {}, exp_dim
                return self._pair_table(ks, np.stack([np.asarray(v, dtype=np.float32) for v in items], axis=0), exp_dim)
            f_cols = [c for c in df.columns if c != rk]
            if not f_cols:
                raise ValueError(f"Parquet {p} lacks embedding columns.")
            return self._pair_table(ks, df[f_cols].to_numpy(dtype=np.float32), exp_dim)
        raise ValueError(f"Unsupported precomputed file extension {suf!r}.")

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.raw_dim), dtype=self._out_dtype)
        for i, raw in enumerate(texts):
            k = str(raw)
            v = self._table.get(k)
            if v is not None:
                out[i] = v
            elif k.strip() and self.strict:
                raise KeyError(f"Missing precomputed embedding for key: {k!r}")
        return out
__all__ = ["FINBERT_PINNED_REVISION", "EmbeddingDType", "FinBERTEmbeddingProvider", "HFTransformerEmbeddingProvider", "PoolingMode", "PrecomputedEmbeddingProvider", "article_cache_key", "build_embedding_cache_metadata", "encoder_slug", "resolve_article_text"]
