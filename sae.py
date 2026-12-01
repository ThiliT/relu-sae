"""ReLU sparse autoencoder with an L1 sparsity penalty, trained on precomputed activations.

Contents: config, data loading, model, training loop, metrics, saving / loading, tests.

Input: one HDF5 activation file per model and dataset (``{model}_{dataset}.h5``) with
  acts/<key>      [N, T_tok, d] float16   block outputs; key = start | middle | end,
                                          or step/<pos> | channel/<pos> for two-tower models
  data/mi_split   [N] uint8               0 = MI-train, 1 = MI-test
  attrs           cls_position            present when token 0 is a [CLS] token
The SAE is trained on the tokens of the MI-train samples (one row per token).

Centring (Config.center, off by default so older runs reproduce): before the SAE sees a sample, a fixed affine map
removes the parts of the activations that dominate their variance but carry no token-level signal:
  "window"  each sample's own mean over its tokens (activity, orientation, day level: sample-level information)
  "token"   the MI-train mean of each token index (time-step position / time of day, or channel identity for
            the GTN channel tower)
  "both"    both of them (double centring): x_c[n,t] = x[n,t] - mean_t x[n] - mu[t] + mean_t mu[t]
The SAE is then trained on x_c, so its latents have to explain how the tokens of a sample differ from each other.
The map is stored in sae_final.pt / sae_best.pt ("centering") and applied by encode() to whole samples [n, T, d].

Pre-encoder bias (Config.pre_bias): f = ReLU((x - b_dec) @ W_enc + b_enc), with b_dec started at the data mean.
It only changes the training dynamics: sae_final.pt / sae_best.pt store the equivalent plain form
(b_enc <- b_enc - b_dec @ W_enc), so code that reads W_enc / b_enc directly keeps working.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- config
@dataclass
class Config:
    # data
    data_path: str = ""                 # HDF5 activation file; set by the notebook (locate_activations)
    acts_key: str = ""                  # array under acts/, e.g. end or step/middle; set by the notebook
    mi_split: Optional[int] = 0         # use samples with data/mi_split == this value; None = all samples
    drop_cls: bool = True               # drop the [CLS] token when the file has a cls_position attribute
    val_frac: float = 0.05              # fraction of the used samples held out for validation
    ram_limit_gb: float = 16.0          # read the data in chunks from disk when it is larger than this
    chunk_gb: float = 2.0               # size of each shuffled chunk when reading from disk
    scale_sample_rows: int = 100_000    # rows used to compute act_scale
    center: str = "none"                # "none" | "window" | "token" | "both": see the module docstring

    # model
    expansion: int = 16                 # d_sae = expansion * d_in
    dec_init_norm: float = 0.1          # initial L2 norm of each decoder row
    pre_bias: bool = False              # encode (x - b_dec); b_dec starts at the mean of the training rows

    # optimisation
    lr: float = 5e-5
    lr_decay_frac: float = 0.2          # linear decay to 0 over this final fraction of steps
    l1_coeff: float = 5.0
    l1_warmup_frac: float = 0.05        # linear ramp of l1_coeff from 0 over this first fraction
    batch_size: int = 4096
    total_steps: int = 50_000
    grad_clip: float = 1.0
    seed: int = 0
    device: str = "cuda:0"              # falls back to CPU if no GPU is available

    # logging and checkpoints
    log_every: int = 100
    eval_every: int = 5_000
    ckpt_every: int = 5_000
    dead_window: int = 1_000_000        # a feature is dead if it has not fired on this many inputs
    out_dir: str = "/kaggle/working/sae_out"
    resume_from: Optional[str] = None   # path to a ckpt.pt to continue training from
    max_hours: float = 11.5             # stop and save ckpt.pt after this wall time (session limit 12 h)


def get_device(cfg: Config) -> torch.device:
    if cfg.device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(cfg.device)
    return torch.device("cpu")


# ----------------------------------------------------------------------------- centring
CENTER_MODES = ("none", "window", "token", "both")


class Centering:
    """Fixed affine map applied to the token matrix [T, d] of each sample before the SAE:

        x_c[t] = x[t] - w * mean_t' x[t'] - k * token_mean[t] + w * k * mean_t token_mean[t]

    w = 1 for "window" / "both" (the sample's own mean over its tokens), k = 1 for "token" / "both" (the MI-train
    mean of token index t). token_mean is fitted on the SAE's training samples only. The map is linear in x, so the
    part it removes, x - x_c, is kept exactly and the full reconstruction is (x - x_c) + SAE(x_c)."""

    def __init__(self, mode: str, token_mean=None):
        if mode not in CENTER_MODES:
            raise ValueError(f"center must be one of {CENTER_MODES}, got {mode!r}")
        self.mode = mode
        self.window = mode in ("window", "both")
        self.token = mode in ("token", "both")
        if self.token and token_mean is None:
            raise ValueError(f"center={mode!r} needs token_mean")
        self.token_mean = None if token_mean is None else np.asarray(token_mean, dtype=np.float32)   # [T, d]
        self._offset_np = None
        if self.token:
            off = self.token_mean.astype(np.float64)
            if self.window:
                off = off - off.mean(0, keepdims=True)
            self._offset_np = off.astype(np.float32)                          # [T, d], subtracted after window
        self._offset_t: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}

    def __repr__(self) -> str:
        return f"Centering({self.mode!r}" + ("" if self.token_mean is None else f", T={len(self.token_mean)}") + ")"

    @property
    def active(self) -> bool:
        return self.mode != "none"

    def offset(self, like):
        """The fixed part of the map, [T, d], as numpy or as a tensor on the device / dtype of ``like``."""
        if self._offset_np is None:
            return None
        if not torch.is_tensor(like):
            return self._offset_np
        key = (str(like.device), like.dtype)
        if key not in self._offset_t:
            self._offset_t[key] = torch.from_numpy(self._offset_np).to(device=like.device, dtype=like.dtype)
        return self._offset_t[key]

    def apply(self, x):
        """x: [n, T, d] token matrices of whole samples (numpy or torch) -> centred x_c, same type and shape."""
        if x.ndim != 3:
            raise ValueError(f"centring needs whole samples [n, T, d], got shape {tuple(x.shape)}")
        if not self.active:
            return x
        if self.token and x.shape[1] != len(self._offset_np):
            raise ValueError(f"centring was fitted on {len(self._offset_np)} tokens per sample, got {x.shape[1]}")
        if torch.is_tensor(x):
            out = x - x.mean(1, keepdim=True) if self.window else x
        else:
            x = np.asarray(x, dtype=np.float32)
            out = x - x.mean(1, keepdims=True) if self.window else x
        if self.token:
            out = out - self.offset(x)[None]
        return out

    def state(self) -> Dict:
        return {"mode": self.mode,
                "token_mean": None if self.token_mean is None else torch.from_numpy(self.token_mean.copy())}

    @classmethod
    def from_state(cls, st) -> Optional["Centering"]:
        if not st or st.get("mode", "none") == "none":
            return None
        tm = st.get("token_mean")
        if torch.is_tensor(tm):
            tm = tm.cpu().numpy()
        return cls(st["mode"], tm)

    def allclose(self, other: Optional["Centering"], atol: float = 1e-4) -> bool:
        if other is None:
            return not self.active
        if self.mode != other.mode:
            return False
        if self.token_mean is None or other.token_mean is None:
            return self.token_mean is None and other.token_mean is None
        return bool(np.allclose(self.token_mean, other.token_mean, atol=atol))


# ----------------------------------------------------------------------------- data
class ActivationData:
    """Token rows [n, d_in] of the chosen samples, split into train / validation by sample.

    ``acts`` is an array-like [N, T, d] (an h5py dataset or a numpy array). Data that fits
    under ``cfg.ram_limit_gb`` is copied into memory as float32; larger data is read from
    disk block by block, in shuffled order, every epoch. Batches are returned unscaled;
    the trainer multiplies them by ``act_scale``.

    With ``cfg.center`` set, every row returned by ``read`` / the batch iterators is already centred
    (``self.centering``, fitted on the training samples); ``read_raw`` gives the uncentred token matrices.
    ``act_scale`` is computed on the rows the SAE sees (centred ones when centring is on).
    """

    def __init__(self, acts, cfg: Config, sample_idx: Optional[np.ndarray] = None,
                 keep_tokens: Optional[np.ndarray] = None):
        if acts.ndim == 2:
            acts = np.asarray(acts)[:, None, :]                  # [N, d] -> [N, 1, d]
        self.acts = acts
        N, T, D = acts.shape
        self.keep = keep_tokens                                  # bool [T] of token positions to use
        self.T = int(T if keep_tokens is None else keep_tokens.sum())
        self.d_in = int(D)
        # rows read per disk access: the HDF5 chunk size along samples, if any
        chunks = getattr(acts, "chunks", None)
        self.block = int(chunks[0]) if chunks else 256

        sample_idx = np.arange(N) if sample_idx is None else np.asarray(sample_idx)
        if len(sample_idx) < 2:
            raise ValueError("need at least 2 samples to split off a validation set")
        # split by sample with a fixed seed
        rng = np.random.default_rng(cfg.seed)
        perm = rng.permutation(sample_idx)
        n_val = min(len(perm) - 1, max(1, int(round(cfg.val_frac * len(perm)))))
        self.val_idx = np.sort(perm[:n_val])
        self.train_idx = np.sort(perm[n_val:])
        self.n_train, self.n_val = len(self.train_idx) * self.T, len(self.val_idx) * self.T

        # centring: fitted on the training samples before anything is read through it
        self.centering: Optional[Centering] = None
        self.val_raw_var: Optional[float] = None       # mean over validation rows of ||x - mean||^2, uncentred
        center = getattr(cfg, "center", "none") or "none"
        if center not in CENTER_MODES:
            raise ValueError(f"center must be one of {CENTER_MODES}, got {center!r}")
        if center != "none":
            if center in ("window", "both") and self.T < 2:
                raise ValueError("center='window'/'both' needs at least 2 tokens per sample")
            self.centering = self._fit_centering(center)
            self.val_raw_var = self._raw_variance(self.val_idx)

        self.chunk_rows = max(cfg.batch_size, int(cfg.chunk_gb * 1e9 / (4 * D)))
        self.in_ram = 4 * D * (self.n_train + self.n_val) <= cfg.ram_limit_gb * 1e9
        self.train_x = self.val_x = None
        if self.in_ram:
            self.train_x = self._load_all(self.train_idx)
            self.val_x = self._load_all(self.val_idx)
            pick = torch.from_numpy(rng.permutation(self.n_train)[: cfg.scale_sample_rows])
            sample = self.train_x[pick]
        else:
            # random blocks of training samples until enough rows are collected
            groups, got, parts = self._groups(self.train_idx), 0, []
            for i in rng.permutation(len(groups)):
                parts.append(self.read(groups[i]))
                got += len(parts[-1])
                if got >= cfg.scale_sample_rows:
                    break
            sample = torch.cat(parts)
        # scale inputs so mean L2 norm = sqrt(d_in)
        self.act_scale = float(math.sqrt(D) / sample.norm(dim=1).mean().clamp_min(1e-12))
        self.row_mean = sample.double().mean(0).float()             # unscaled; start of b_dec with pre_bias

    def __repr__(self) -> str:
        mode = "in RAM" if self.in_ram else "read from disk in chunks"
        cen = "" if self.centering is None else f", center={self.centering.mode}"
        return (f"ActivationData(train_samples={len(self.train_idx)}, val_samples={len(self.val_idx)}, "
                f"tokens/sample={self.T}, d_in={self.d_in}, train_rows={self.n_train:,}, "
                f"val_rows={self.n_val:,}, {mode}, act_scale={self.act_scale:.4g}{cen})")

    # -- reading
    def _groups(self, idx: np.ndarray) -> List[np.ndarray]:
        # split sorted sample indices into groups that share one disk block
        return np.split(idx, np.flatnonzero(np.diff(idx // self.block)) + 1)

    def _read_windows(self, sel: np.ndarray, centred: bool) -> torch.Tensor:
        # samples ``sel`` (sorted, one disk block) -> [len(sel), T, d_in] float32 on the CPU
        lo = int(sel[0]) // self.block * self.block
        x = np.asarray(self.acts[lo:lo + self.block])[sel - lo]       # read whole block, keep chosen samples
        x = torch.from_numpy(x.astype(np.float32, copy=False))
        if self.keep is not None:
            x = x[:, torch.from_numpy(self.keep)]
        if centred and self.centering is not None:
            x = self.centering.apply(x)
        return x

    def read_raw(self, idx: np.ndarray) -> torch.Tensor:
        """Uncentred token matrices [len(idx), T, d_in] (float32, CPU) of the samples ``idx`` (sorted)."""
        parts = [self._read_windows(sel, centred=False) for sel in self._groups(np.asarray(idx)) if len(sel)]
        return torch.cat(parts) if parts else torch.empty(0, self.T, self.d_in)

    def read(self, idx: np.ndarray) -> torch.Tensor:
        """Token rows [len(idx) * T, d_in] (float32, CPU) of the samples ``idx`` (sorted): the SAE's input,
        i.e. centred when centring is on."""
        parts = [self._read_windows(sel, centred=True).reshape(-1, self.d_in)
                 for sel in self._groups(np.asarray(idx)) if len(sel)]
        return torch.cat(parts) if parts else torch.empty(0, self.d_in)

    def _fit_centering(self, mode: str) -> Centering:
        token_mean = None
        if mode in ("token", "both"):
            s = torch.zeros(self.T, self.d_in, dtype=torch.float64)
            for sel in self._groups(self.train_idx):
                s += self._read_windows(sel, centred=False).double().sum(0)
            token_mean = (s / len(self.train_idx)).float().numpy()
        return Centering(mode, token_mean)

    def _raw_variance(self, idx: np.ndarray) -> float:
        n, s1, s2 = 0, torch.zeros(self.d_in, dtype=torch.float64), 0.0
        for sel in self._groups(idx):
            x = self._read_windows(sel, centred=False).reshape(-1, self.d_in).double()
            n += len(x)
            s1 += x.sum(0)
            s2 += float(x.pow(2).sum())
        return (s2 - float(s1.pow(2).sum()) / max(n, 1)) / max(n, 1)

    def _load_all(self, idx: np.ndarray) -> torch.Tensor:
        # fill a preallocated float32 tensor block by block
        out = torch.empty(len(idx) * self.T, self.d_in)
        pos = 0
        for sel in self._groups(idx):
            x = self.read(sel)
            out[pos:pos + len(x)] = x
            pos += len(x)
        return out

    def to(self, device: torch.device) -> "ActivationData":
        """Move in-RAM data to ``device`` when it uses under 30% of the GPU memory."""
        if self.in_ram and device.type == "cuda" and self.train_x.device != device:
            total = torch.cuda.get_device_properties(device).total_memory
            if (self.train_x.numel() + self.val_x.numel()) * 4 < 0.3 * total:
                self.train_x, self.val_x = self.train_x.to(device), self.val_x.to(device)
        return self

    # -- batches
    def train_batches(self, batch_size: int, seed: int) -> Iterator[torch.Tensor]:
        """Yield training batches forever, reshuffling the rows every epoch."""
        g = torch.Generator().manual_seed(seed)
        if self.in_ram:
            n = len(self.train_x)
            bs = min(batch_size, n)
            while True:
                perm = torch.randperm(n, generator=g).to(self.train_x.device)
                for s in range(0, n - bs + 1, bs):
                    yield self.train_x[perm[s:s + bs]]
        else:
            rng = np.random.default_rng(seed)
            groups = self._groups(self.train_idx)
            buf, n_buf = [], 0
            while True:
                # visit blocks in random order, collect about chunk_rows rows, shuffle them
                for i in rng.permutation(len(groups)):
                    buf.append(self.read(groups[i]))
                    n_buf += len(buf[-1])
                    if n_buf < self.chunk_rows:
                        continue
                    x = torch.cat(buf)
                    x = x[torch.randperm(len(x), generator=g)]
                    n_full = (len(x) // batch_size) * batch_size
                    for s in range(0, n_full, batch_size):
                        yield x[s:s + batch_size]
                    buf, n_buf = [x[n_full:]], len(x) - n_full

    def val_batches(self, batch_size: int) -> Iterator[torch.Tensor]:
        if self.in_ram:
            for s in range(0, len(self.val_x), batch_size):
                yield self.val_x[s:s + batch_size]
        else:
            for sel in self._groups(self.val_idx):
                x = self.read(sel)
                for s in range(0, len(x), batch_size):
                    yield x[s:s + batch_size]


def _select(f, cfg: Config):
    """(acts dataset, sample indices, kept token positions) of an open HDF5 file."""
    if not cfg.acts_key:
        raise ValueError("cfg.acts_key is not set (use locate_activations in the notebook)")
    key = "acts/" + cfg.acts_key
    if key not in f:
        raise KeyError(f"{key} not in {cfg.data_path}; available: {list_acts(f)}")
    acts = f[key]
    N, T, _ = acts.shape
    sample_idx = np.arange(N)
    if cfg.mi_split is not None:
        sample_idx = np.flatnonzero(np.asarray(f["data/mi_split"][:]) == cfg.mi_split)
    keep = None
    if cfg.drop_cls and "cls_position" in f.attrs:
        keep = np.ones(T, dtype=bool)
        keep[int(f.attrs["cls_position"])] = False
    return acts, sample_idx, keep


def _check_path(cfg: Config) -> None:
    if not cfg.data_path:
        raise ValueError("cfg.data_path is not set (use locate_activations in the notebook)")


def load_data(cfg: Config) -> ActivationData:
    import h5py
    _check_path(cfg)
    f = h5py.File(cfg.data_path, "r")          # stays open (read-only) so data.read() works later
    acts, sample_idx, keep = _select(f, cfg)
    return ActivationData(acts, cfg, sample_idx, keep)


def list_acts(f) -> List[str]:
    """Keys of all activation arrays in an HDF5 file (path or open file)."""
    import h5py
    if isinstance(f, (str, os.PathLike)):
        with h5py.File(f, "r") as fh:
            return list_acts(fh)
    keys = []
    f["acts"].visititems(lambda name, obj: keys.append(name) if isinstance(obj, h5py.Dataset) else None)
    return keys


def locate_activations(model: str, dataset: str, layer: int, tower: Optional[str] = None,
                       input_root: str = "/kaggle/input") -> Tuple[str, str]:
    """Find ``{model}_{dataset}.h5`` under ``input_root`` and the activation array of block
    ``layer`` (1-based; 0 = input of block 1). ``tower`` ("step" or "channel") is needed only
    for files with two towers. Returns (file path, acts key)."""
    import glob
    import h5py
    hits = sorted(glob.glob(os.path.join(input_root, "**", f"{model}_{dataset}.h5"), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {model}_{dataset}.h5 under {input_root}, found {hits}")
    path = hits[0]
    with h5py.File(path, "r") as f:
        if str(f.attrs.get("model")) != model or str(f.attrs.get("dataset")) != dataset:
            raise ValueError(f"{path} holds model={f.attrs.get('model')} dataset={f.attrs.get('dataset')}")
        blocks = {k: int(f["acts/" + k].attrs["block_number"]) for k in list_acts(f)}
    towers = sorted({k.split("/")[0] for k in blocks if "/" in k})
    if towers and tower not in towers:
        raise ValueError(f"this model has towers {towers}: set tower to one of them")
    if not towers and tower is not None:
        raise ValueError("this model has one tower: set tower=None")
    keys = [k for k, b in blocks.items() if b == layer and (tower is None or k.startswith(tower + "/"))]
    if len(keys) != 1:
        raise ValueError(f"no array for block {layer}" + (f" of the {tower} tower" if tower else "")
                         + f"; captured blocks: {blocks}")
    return path, keys[0]


def peek_shape(cfg: Config) -> Tuple[int, int, int]:
    """(samples used, tokens per sample, d_in) for the configured file and key, without loading it."""
    import h5py
    _check_path(cfg)
    with h5py.File(cfg.data_path, "r") as f:
        acts, sample_idx, keep = _select(f, cfg)
        T = acts.shape[1] if keep is None else int(keep.sum())
        return len(sample_idx), T, acts.shape[2]


# ----------------------------------------------------------------------------- model
class SparseAutoencoder(nn.Module):
    """f = ReLU(x @ W_enc + b_enc);  x_hat = f @ W_dec + b_dec.
    With pre_bias: f = ReLU((x - b_dec) @ W_enc + b_enc) (fold_pre_bias_ turns it into the plain form).
    ``centering`` (a Centering or None) is attached by load_sae; the module itself always works on centred rows."""

    def __init__(self, d_in: int, d_sae: int, dec_init_norm: float = 0.1, pre_bias: bool = False):
        super().__init__()
        self.d_in, self.d_sae = d_in, d_sae
        self.pre_bias = bool(pre_bias)
        self.centering: Optional[Centering] = None
        # decoder rows: random directions with L2 norm dec_init_norm; encoder = decoder transpose
        W_dec = torch.randn(d_sae, d_in)
        W_dec = W_dec * (dec_init_norm / W_dec.norm(dim=1, keepdim=True))
        self.W_enc = nn.Parameter(W_dec.T.clone())          # [d_in, d_sae]
        self.b_enc = nn.Parameter(torch.zeros(d_sae))       # [d_sae]
        self.W_dec = nn.Parameter(W_dec)                    # [d_sae, d_in]
        self.b_dec = nn.Parameter(torch.zeros(d_in))        # [d_in]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if self.pre_bias:
            x = x - self.b_dec
        return F.relu(x @ self.W_enc + self.b_enc)

    @torch.no_grad()
    def fold_pre_bias_(self) -> None:
        """(x - b_dec) @ W_enc + b_enc == x @ W_enc + (b_enc - b_dec @ W_enc): store the plain form."""
        if self.pre_bias:
            self.b_enc.sub_(self.b_dec @ self.W_enc)
            self.pre_bias = False

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.encode(x)
        return f, self.decode(f)

    @torch.no_grad()
    def normalize_decoder_(self) -> None:
        """Rescale decoder rows to unit norm without changing x_hat."""
        n = self.W_dec.norm(dim=1)
        n = torch.where(n > 0, n, torch.ones_like(n))
        self.W_enc.mul_(n[None, :])
        self.b_enc.mul_(n)
        self.W_dec.div_(n[:, None])


def losses(sae: SparseAutoencoder, x: torch.Tensor):
    """Return (f, x_hat, recon_loss, sparsity_loss)."""
    f, x_hat = sae(x)
    recon_loss = (x - x_hat).pow(2).sum(-1).mean()
    sparsity_loss = (f * sae.W_dec.norm(dim=1)).sum(-1).mean()
    return f, x_hat, recon_loss, sparsity_loss


# ----------------------------------------------------------------------------- schedules
def lr_at(step: int, cfg: Config) -> float:
    # constant, then linear decay to 0 over the last lr_decay_frac of steps
    decay_steps = cfg.lr_decay_frac * cfg.total_steps
    if decay_steps <= 0:
        return cfg.lr
    return cfg.lr * min(1.0, max(0.0, (cfg.total_steps - step) / decay_steps))


def l1_at(step: int, cfg: Config) -> float:
    # linear ramp from 0 to l1_coeff over the first l1_warmup_frac of steps
    warmup_steps = cfg.l1_warmup_frac * cfg.total_steps
    if warmup_steps <= 0:
        return cfg.l1_coeff
    return cfg.l1_coeff * min(1.0, step / warmup_steps)


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate(sae: SparseAutoencoder, data: ActivationData, act_scale: float,
             batch_size: int = 4096, return_freq: bool = False) -> Dict[str, float]:
    """recon_loss, sparsity_loss, l0 and var_explained on the full validation set (scaled inputs)."""
    device = sae.W_dec.device
    sse = l0 = sum_sq = sparsity = 0.0
    n = 0
    sum_x = torch.zeros(sae.d_in, dtype=torch.float64, device=device)
    fired = torch.zeros(sae.d_sae, dtype=torch.float64, device=device)
    dec_norm = sae.W_dec.norm(dim=1)
    for xb in data.val_batches(batch_size):
        x = xb.to(device) * act_scale
        f, x_hat = sae(x)
        active = f > 0
        sse += (x - x_hat).double().pow(2).sum().item()
        sparsity += (f * dec_norm).double().sum().item()
        l0 += active.sum().item()
        fired += active.sum(0).double()
        sum_x += x.double().sum(0)
        sum_sq += x.double().pow(2).sum().item()
        n += len(x)
    total_var = sum_sq - (sum_x.pow(2).sum().item() / n)      # sum over rows of ||x - mean||^2
    out = {"val_recon_loss": sse / n, "val_sparsity_loss": sparsity / n, "val_l0": l0 / n,
           "val_var_explained": 1.0 - sse / max(total_var, 1e-12), "val_rows": n}
    if getattr(data, "val_raw_var", None) is not None:
        # of the uncentred activations, counting the part removed by centring as kept exactly:
        # x - x_hat_full = x_c - x_c_hat, so only the denominator changes
        out["val_var_explained_full"] = 1.0 - (sse / n) / max(act_scale ** 2 * data.val_raw_var, 1e-12)
    if return_freq:
        out["feature_freq"] = (fired / n).cpu().numpy()       # firing frequency per feature
    return out


# ----------------------------------------------------------------------------- saving / loading
def _atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(path: Path, sae, opt, step: int, since_fired, act_scale: float, cfg: Config,
                    best: Optional[Dict] = None, centering: Optional[Centering] = None,
                    extra: Optional[Dict] = None) -> None:
    # ckpt.pt keeps the training form (pre_bias not folded) so that training can resume exactly
    _atomic_save({"sae": sae.state_dict(), "optimizer": opt.state_dict(), "step": step,
                  "since_fired": since_fired.cpu(), "act_scale": act_scale, "config": asdict(cfg),
                  "best": best, "pre_bias_folded": False,
                  "centering": centering.state() if centering is not None else None, **(extra or {})}, path)


def save_final(path: Path, sae: SparseAutoencoder, act_scale: float, cfg: Config,
               extra: Optional[Dict] = None, centering: Optional[Centering] = None) -> None:
    """sae_final.pt / sae_best.pt: the plain form (pre-encoder bias folded into b_enc) + the centring map."""
    if centering is None:
        centering = getattr(sae, "centering", None)
    if sae.pre_bias:
        sae = copy.deepcopy(sae)
        sae.fold_pre_bias_()
    _atomic_save({"sae": sae.state_dict(), "config": asdict(cfg), "d_in": sae.d_in,
                  "d_sae": sae.d_sae, "act_scale": act_scale, "pre_bias_folded": True,
                  "centering": centering.state() if centering is not None else None, **(extra or {})}, path)


def best_score(res: Dict, cfg: Config) -> float:
    """Validation objective that picks sae_best.pt (lower is better): recon + l1_coeff * sparsity at the
    full l1_coeff, so an early checkpoint trained with a weaker penalty is not preferred."""
    return res["val_recon_loss"] + cfg.l1_coeff * res["val_sparsity_loss"]


def _copy_previous_best(resume_from: str, out: Path) -> None:
    # sae_best.pt of the run being resumed (read-only input of a previous version) -> this run's out_dir
    prev = Path(resume_from).parent / "sae_best.pt"
    if prev.exists() and prev.resolve() != (out / "sae_best.pt").resolve():
        shutil.copy(prev, out / "sae_best.pt")


def load_sae(path: str, device: str = "cpu") -> Tuple[SparseAutoencoder, float]:
    """Load sae_final.pt / sae_best.pt (or ckpt.pt) and return (sae, act_scale), always in the plain form
    (pre-encoder bias folded). ``sae.centering`` is the centring map (None for SAEs trained without one)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    W_dec = ck["sae"]["W_dec"]
    pre = bool(ck.get("config", {}).get("pre_bias", False)) and not ck.get("pre_bias_folded", False)
    sae = SparseAutoencoder(W_dec.shape[1], W_dec.shape[0], pre_bias=pre).to(device)
    sae.load_state_dict(ck["sae"])
    sae.fold_pre_bias_()
    sae.centering = Centering.from_state(ck.get("centering"))
    sae.eval().requires_grad_(False)
    return sae, float(ck["act_scale"])


def center(sae: SparseAutoencoder, x_windows):
    """Whole samples [n, T, d] -> the SAE's input (centred when the SAE was trained with centring)."""
    c = getattr(sae, "centering", None)
    return x_windows if c is None else c.apply(x_windows)


@torch.no_grad()
def encode(sae: SparseAutoencoder, x_raw, act_scale: float) -> torch.Tensor:
    """Feature activations.
    x_raw [n, T, d]: raw token matrices of whole samples; the SAE's centring is applied first -> [n, T, d_sae].
    x_raw [m, d]:    rows that already are the SAE's input (ActivationData.read returns these) -> [m, d_sae]."""
    x = torch.as_tensor(x_raw, dtype=sae.W_enc.dtype, device=sae.W_enc.device)
    if x.ndim == 3:
        return sae.encode(center(sae, x) * act_scale)
    return sae.encode(x * act_scale)


@torch.no_grad()
def decode(sae: SparseAutoencoder, f, act_scale: float) -> torch.Tensor:
    """Reconstruction of the SAE's input, in the unscaled space (centred when the SAE uses centring)."""
    f = torch.as_tensor(f, dtype=sae.W_dec.dtype, device=sae.W_dec.device)
    return sae.decode(f) / act_scale


@torch.no_grad()
def reconstruct(sae: SparseAutoencoder, x_windows, act_scale: float) -> torch.Tensor:
    """Full reconstruction of raw whole samples [n, T, d]: the part centring removed + the SAE's reconstruction."""
    x = torch.as_tensor(x_windows, dtype=sae.W_enc.dtype, device=sae.W_enc.device)
    xc = center(sae, x)
    return (x - xc) + decode(sae, sae.encode(xc * act_scale), act_scale)


@torch.no_grad()
def near_duplicates(sae: SparseAutoencoder, alive=None, thr: float = 0.9) -> int:
    """Number of (alive) latents whose decoder direction has cosine > thr with another latent's."""
    W = F.normalize(sae.W_dec.detach(), dim=1)
    if alive is not None:
        W = W[torch.as_tensor(alive, device=W.device, dtype=torch.bool)]
    dup = 0
    for s in range(0, len(W), 2048):
        c = W[s:s + 2048] @ W.T
        c[torch.arange(len(c)), torch.arange(s, s + len(c))] = -1
        dup += int((c.max(1).values > thr).sum())
    return dup


# ----------------------------------------------------------------------------- training
def _copy_previous_log(resume_from: str, log_path: Path, step: int) -> None:
    # continue the log of the run being resumed, keeping lines up to the resumed step
    prev = Path(resume_from).parent / "log.jsonl"
    if not prev.exists() or prev.resolve() == log_path.resolve():
        return
    lines = [ln for ln in prev.read_text().splitlines() if ln.strip() and json.loads(ln)["step"] <= step]
    log_path.write_text("".join(ln + "\n" for ln in lines))


def train(cfg: Config, data: ActivationData, verbose: bool = True) -> Tuple[SparseAutoencoder, Dict]:
    """Train an SAE on ``data``; returns (sae with unit-norm decoder rows, final validation metrics)."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = get_device(cfg)
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path, ckpt_path = out / "log.jsonl", out / "ckpt.pt"
    # where the activations came from (set by online_acts for activations captured on the fly; None for HDF5 files):
    # stored in ckpt.pt / sae_best.pt / sae_final.pt so an SAE without an activation file stays traceable
    source = getattr(data, "source", None)
    src_extra = {"source": source} if source else {}

    d_in, d_sae = data.d_in, cfg.expansion * data.d_in
    sae = SparseAutoencoder(d_in, d_sae, cfg.dec_init_norm, pre_bias=cfg.pre_bias).to(device)
    sae.centering = data.centering
    if cfg.pre_bias:
        with torch.no_grad():                                 # b_dec starts at the mean of the (scaled) rows
            sae.b_dec.copy_((data.row_mean * data.act_scale).to(device))
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999), weight_decay=0.0)
    since_fired = torch.zeros(d_sae, dtype=torch.long, device=device)   # inputs since each feature fired
    step, act_scale = 0, data.act_scale
    best: Optional[Dict] = None     # best validation score so far: step, score, val_var_explained, val_l0

    if cfg.resume_from:
        ck = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        if ck["sae"]["W_dec"].shape != sae.W_dec.shape:
            raise ValueError(f"checkpoint shape {tuple(ck['sae']['W_dec'].shape)} != {tuple(sae.W_dec.shape)}")
        if bool(ck.get("config", {}).get("pre_bias", False)) != bool(cfg.pre_bias):
            raise ValueError("pre_bias of the checkpoint differs from cfg.pre_bias: resume with the same config")
        prev = Centering.from_state(ck.get("centering"))
        if data.centering is None and prev is not None or data.centering is not None and \
                not data.centering.allclose(prev):
            raise ValueError(f"centring of the checkpoint ({prev}) differs from the data's ({data.centering}): "
                             "resume with the same center, samples and seed")
        sae.load_state_dict(ck["sae"])
        opt.load_state_dict(ck["optimizer"])
        step, act_scale = int(ck["step"]), float(ck["act_scale"])
        since_fired = ck["since_fired"].to(device)
        best = ck.get("best")
        _copy_previous_log(cfg.resume_from, log_path, step)
        _copy_previous_best(cfg.resume_from, out)
        print(f"resumed from {cfg.resume_from} at step {step}")
    else:
        log_path.write_text("")

    def log(rec: Dict) -> None:
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")

    def run_eval(final: bool = False) -> Dict:
        nonlocal best
        res = evaluate(sae, data, act_scale, cfg.batch_size, return_freq=final)
        log({"step": step, **{k: v for k, v in res.items() if k != "feature_freq"}})
        note = ""
        # sae_best.pt: the best validation objective, counted once l1_coeff has reached its full value
        if step >= cfg.l1_warmup_frac * cfg.total_steps and (best is None or best_score(res, cfg) < best["score"]):
            best = {"step": step, "score": best_score(res, cfg), "val_var_explained": res["val_var_explained"],
                    "val_l0": res["val_l0"]}
            if "val_var_explained_full" in res:
                best["val_var_explained_full"] = res["val_var_explained_full"]
            unit = copy.deepcopy(sae)
            unit.normalize_decoder_()                         # same form as sae_final.pt; x_hat is unchanged
            save_final(out / "sae_best.pt", unit, act_scale, cfg, extra={"best": best, **src_extra})
            note = "  -> new best, saved sae_best.pt"
        if verbose:
            print(f"[eval] step {step}  val_recon_loss {res['val_recon_loss']:.4f}  "
                  f"val_l0 {res['val_l0']:.2f}  val_var_explained {res['val_var_explained']:.4f}"
                  + (f" (full {res['val_var_explained_full']:.4f})" if "val_var_explained_full" in res else "")
                  + note)
        return res

    data.to(device)
    batches = data.train_batches(cfg.batch_size, seed=cfg.seed + step)
    if verbose:
        epochs = (cfg.total_steps - step) * cfg.batch_size / max(1, data.n_train)
        print(f"{data}\nSAE d_in={d_in} d_sae={d_sae} on {device}, steps {step} -> {cfg.total_steps} "
              f"(about {epochs:.0f} epochs)")
    t0, step0 = time.time(), step
    sae.train()
    while step < cfg.total_steps:
        x = next(batches).to(device, non_blocking=True) * act_scale
        lr, l1_coeff = lr_at(step, cfg), l1_at(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        f, x_hat, recon_loss, sparsity_loss = losses(sae, x)
        loss = recon_loss + l1_coeff * sparsity_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), cfg.grad_clip)
        opt.step()
        step += 1

        with torch.no_grad():
            active = f > 0
            since_fired += len(x)
            since_fired[active.any(0)] = 0

            if step % cfg.log_every == 0 or step == cfg.total_steps:
                total_var = (x - x.mean(0)).pow(2).sum(-1).mean()
                rec = {"step": step, "loss": loss.item(), "recon_loss": recon_loss.item(),
                       "sparsity_loss": sparsity_loss.item(),
                       "l0": active.float().sum(-1).mean().item(),
                       "var_explained": 1.0 - (recon_loss / total_var.clamp_min(1e-12)).item(),
                       "dead_frac": (since_fired >= cfg.dead_window).float().mean().item(),
                       "lr": lr, "l1_coeff": l1_coeff}
                log(rec)
                if verbose:
                    rate = (step - step0) / max(time.time() - t0, 1e-9)
                    print(f"step {step:>7d}  loss {rec['loss']:.4f}  recon {rec['recon_loss']:.4f}  "
                          f"sparsity {rec['sparsity_loss']:.3f}  l0 {rec['l0']:.1f}  "
                          f"var_expl {rec['var_explained']:.4f}  dead {rec['dead_frac']:.3f}  "
                          f"lr {lr:.2e}  l1 {l1_coeff:.3g}  ({rate:.1f} it/s)")

        if step % cfg.eval_every == 0 and step < cfg.total_steps:
            run_eval()
        if step % cfg.ckpt_every == 0 and step < cfg.total_steps:
            save_checkpoint(ckpt_path, sae, opt, step, since_fired, act_scale, cfg, best, data.centering, src_extra)
        if time.time() - t0 > cfg.max_hours * 3600:
            break

    final = run_eval(final=True)
    save_checkpoint(ckpt_path, sae, opt, step, since_fired, act_scale, cfg, best, data.centering, src_extra)
    final["finished"] = step >= cfg.total_steps
    final["best"] = best
    if best is not None and verbose:
        print(f"best validation checkpoint: step {best['step']} (val_var_explained {best['val_var_explained']:.4f}, "
              f"val_l0 {best['val_l0']:.2f}) -> {out / 'sae_best.pt'}")
    if not final["finished"]:
        print(f"stopped at step {step} after max_hours={cfg.max_hours}; "
              f"set resume_from to {ckpt_path} (from this version's output) to continue")
        return sae, final

    # rescale decoder rows to unit norm and confirm reconstructions are unchanged
    sae.eval()
    with torch.no_grad():
        x = next(data.val_batches(cfg.batch_size)).to(device) * act_scale
        before = sae(x)[1]
        sae.normalize_decoder_()
        after = sae(x)[1]
    max_diff = (before - after).abs().max().item()
    assert torch.allclose(before, after, rtol=1e-4, atol=1e-4), f"rescaling changed x_hat by {max_diff}"
    final["rescale_max_abs_diff"] = max_diff
    final["near_duplicates"] = near_duplicates(sae, alive=torch.from_numpy(final["feature_freq"] > 0))
    save_final(out / "sae_final.pt", sae, act_scale, cfg, extra=src_extra)
    if verbose:
        print(f"saved {out / 'sae_final.pt'} (rescale max |diff| = {max_diff:.2e})")
    return sae, final


# ----------------------------------------------------------------------------- tests
def test_rescale_equivalence(d_in: int = 64, d_sae: int = 512, n: int = 1024, seed: int = 0) -> float:
    """x_hat is identical (to float64 rounding) before and after normalize_decoder_, with and without the
    pre-encoder bias, and after folding the pre-encoder bias into b_enc."""
    out = 0.0
    for pre_bias in (False, True):
        out = max(out, _rescale_check(d_in, d_sae, n, seed, pre_bias))
    return out


def _rescale_check(d_in: int, d_sae: int, n: int, seed: int, pre_bias: bool) -> float:
    torch.manual_seed(seed)
    sae = SparseAutoencoder(d_in, d_sae, pre_bias=pre_bias).double()
    with torch.no_grad():
        sae.W_dec.mul_(torch.rand(d_sae, 1, dtype=torch.float64) * 3 + 0.01)   # varied row norms
        sae.b_enc.normal_(0, 0.1)
        sae.b_dec.normal_(0, 0.1)
    x = torch.randn(n, d_in, dtype=torch.float64)
    with torch.no_grad():
        before = sae(x)[1]
        sae.normalize_decoder_()
        after = sae(x)[1]
        norms = sae.W_dec.norm(dim=1)
        f_before = sae.encode(x)
        sae.fold_pre_bias_()
        folded = sae(x)[1]
        f_folded = sae.encode(x)
    max_diff = (before - after).abs().max().item()
    assert torch.allclose(before, after, rtol=0, atol=1e-10), f"x_hat changed by {max_diff}"
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-12), "decoder rows are not unit norm"
    assert torch.allclose(after, folded, rtol=0, atol=1e-10) and torch.allclose(f_before, f_folded, rtol=0,
                                                                                  atol=1e-10), "folding changed f"
    print(f"rescale test passed (pre_bias={pre_bias}): max |x_hat before - after| = {max_diff:.2e}")
    return max_diff


def smoke_test(cfg: Config, steps: int = 200, n_rows: int = 65_536,
               shape: Optional[Tuple[int, int]] = None) -> None:
    """Train on random data shaped like the real activations (written to a temporary HDF5 file
    with the same layout); check that the loss decreases, then resume from the checkpoint
    while reading the file from disk in chunks. ``shape`` = (tokens per sample, d_in) for activations
    captured on the fly (no file to read the shape from; [CLS] already dropped)."""
    import h5py
    T, d_in, cls = 16, 64, None
    key = cfg.acts_key or "end"
    if shape is not None:
        T, d_in = int(shape[0]), int(shape[1])
    else:
        try:
            with h5py.File(cfg.data_path, "r") as f:
                _, T, d_in = f["acts/" + key].shape
                cls = f.attrs.get("cls_position")
        except (FileNotFoundError, OSError, KeyError, ValueError):
            print(f"activation file not found ({cfg.data_path!r}, acts/{key}), using T={T}, d_in={d_in}")
    n_samples = max(20, n_rows // T)
    tmp = Path(tempfile.mkdtemp(prefix="sae_smoke_"))
    path = tmp / "acts.h5"
    try:
        rng = np.random.default_rng(cfg.seed)
        x = rng.standard_normal((n_samples, T, d_in), dtype=np.float32) + rng.standard_normal(d_in).astype(np.float32)
        with h5py.File(path, "w") as f:
            f.create_dataset("acts/" + key, data=x.astype(np.float16),
                             chunks=(max(1, min(256, n_samples // 8)), T, d_in))
            f.create_dataset("data/mi_split", data=(rng.random(n_samples) < 0.3).astype(np.uint8))
            if cls is not None:
                f.attrs["cls_position"] = cls
        del x
        base = replace(cfg, data_path=str(path), acts_key=key, out_dir=str(tmp / "out"), total_steps=steps,
                       batch_size=min(cfg.batch_size, 1024), log_every=10, eval_every=steps // 2,
                       ckpt_every=steps // 2, resume_from=None)
        data = load_data(base)
        train(base, data, verbose=False)
        data.acts.file.close()
        log = [json.loads(ln) for ln in open(tmp / "out" / "log.jsonl")]
        loss = [r["loss"] for r in log if "loss" in r]
        print(f"smoke test: loss {loss[0]:.3f} -> {loss[-1]:.3f} over {steps} steps")
        assert all(math.isfinite(v) for v in loss), "non-finite loss"
        assert loss[-1] < loss[0], "loss did not decrease"

        # resume for a few more steps, reading the same file from disk in chunks
        resumed = replace(base, ram_limit_gb=0.0, chunk_gb=1e-3, total_steps=steps + 20,
                          resume_from=str(tmp / "out" / "ckpt.pt"), out_dir=str(tmp / "out2"))
        data = load_data(resumed)
        assert not data.in_ram
        _, final = train(resumed, data, verbose=False)
        xr = data.read(data.val_idx[:2])
        data.acts.file.close()
        log2 = [json.loads(ln) for ln in open(tmp / "out2" / "log.jsonl")]
        assert log2[-1]["step"] == steps + 20 and math.isfinite(final["val_recon_loss"])
        sae, scale = load_sae(str(tmp / "out2" / "sae_final.pt"))
        assert decode(sae, encode(sae, xr, scale), scale).shape == xr.shape
        # whole raw samples through encode() (centring applied inside) == the centred rows the SAE was trained on
        data = load_data(resumed)
        raw = data.read_raw(data.val_idx[:2])
        f3 = encode(sae, raw, scale)
        assert f3.shape == (2, data.T, sae.d_sae)
        assert torch.allclose(f3.reshape(-1, sae.d_sae), encode(sae, data.read(data.val_idx[:2]), scale), atol=1e-5)
        assert reconstruct(sae, raw, scale).shape == raw.shape
        data.acts.file.close()
        print(f"smoke test passed (train, checkpoint, resume, chunked reading from disk, load_sae, "
              f"center={cfg.center}, pre_bias={cfg.pre_bias})")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def synthetic_recovery_test(d: int = 64, n_dirs: int = 256, n_active: float = 5.0,
                            n_samples: int = 200_000, steps: int = 4_000, expansion: int = 8,
                            l1_coeff: float = 2.0, lr: float = 1e-3, batch_size: int = 1024,
                            device: str = "cuda:0", seed: int = 0, pre_bias: bool = False) -> int:
    """Data = sparse non-negative combinations of known unit directions; count how many
    directions have a decoder row with cosine similarity > 0.9."""
    g = torch.Generator().manual_seed(seed)
    dirs = F.normalize(torch.randn(n_dirs, d, generator=g), dim=1)
    active = torch.rand(n_samples, n_dirs, generator=g) < n_active / n_dirs
    coef = active * torch.rand(n_samples, n_dirs, generator=g)
    x = (coef @ dirs).numpy()
    cfg = Config(expansion=expansion, l1_coeff=l1_coeff, lr=lr, batch_size=batch_size,
                 total_steps=steps, log_every=max(1, steps // 10), eval_every=10 ** 9,
                 ckpt_every=10 ** 9, device=device, seed=seed, pre_bias=pre_bias,
                 out_dir=tempfile.mkdtemp(prefix="sae_synth_"))
    try:
        data = ActivationData(x, cfg)
        sae, final = train(cfg, data, verbose=False)
    finally:
        shutil.rmtree(cfg.out_dir, ignore_errors=True)
    cos = sae.W_dec.detach().cpu() @ dirs.T                    # decoder rows are unit norm
    best = cos.max(0).values
    n_found = int((best > 0.9).sum())
    print(f"synthetic recovery: {n_found}/{n_dirs} directions found (cos > 0.9), "
          f"median best cos {best.median():.3f}, val l0 {final['val_l0']:.2f}, "
          f"val var_explained {final['val_var_explained']:.4f}")
    return n_found


def test_centering(n: int = 60, T: int = 12, d: int = 8, seed: int = 0) -> None:
    """Double centring: every training sample has zero mean over its tokens, every token index has zero mean over
    the training samples; "token" and "window" remove exactly their own part; encode() on whole raw samples equals
    encode() on the centred rows; the map survives save_final / load_sae."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal((n, T, d)) + rng.standard_normal((n, 1, d)) * 3        # per-sample offset
         + rng.standard_normal((1, T, d)) * 2).astype(np.float32)                    # per-token offset
    for mode in ("window", "token", "both"):
        cfg = Config(center=mode, val_frac=0.2, device="cpu")
        data = ActivationData(x, cfg)
        xc = data.read(data.train_idx).reshape(len(data.train_idx), T, d).double()
        if mode in ("window", "both"):
            assert xc.mean(1).abs().max() < 1e-4, f"{mode}: sample means not removed"
        if mode in ("token", "both"):
            assert xc.mean(0).abs().max() < 1e-4, f"{mode}: token means not removed"
        raw = data.read_raw(data.train_idx[:3]).double()
        assert torch.allclose(torch.from_numpy(data.centering.apply(raw.float().numpy())).double(),
                              data.centering.apply(raw), atol=1e-5), "numpy and torch centring differ"
        sae = SparseAutoencoder(d, 4 * d, pre_bias=True)
        with torch.no_grad():
            sae.b_dec.normal_(0, 0.3)
            sae.b_enc.normal_(0, 0.1)
        sae.centering = data.centering
        tmp = Path(tempfile.mkdtemp(prefix="sae_center_"))
        try:
            save_final(tmp / "sae_final.pt", sae, data.act_scale, cfg)
            m, scale = load_sae(str(tmp / "sae_final.pt"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        assert not m.pre_bias and m.centering is not None and m.centering.allclose(data.centering)
        a = encode(m, data.read_raw(data.val_idx), scale).reshape(-1, 4 * d)
        b = encode(sae, data.read(data.val_idx), data.act_scale)
        assert torch.allclose(a, b, atol=1e-5), f"{mode}: encode on raw samples != encode on centred rows"
        full = reconstruct(m, data.read_raw(data.val_idx), scale)
        part = decode(m, encode(m, data.read(data.val_idx), scale), scale).reshape(full.shape)
        assert torch.allclose(full - part, data.read_raw(data.val_idx) - data.read(data.val_idx).reshape(full.shape),
                              atol=1e-4), f"{mode}: full reconstruction != removed part + SAE part"
    print("centring test passed (window, token, both; save / load; encode on raw samples)")
