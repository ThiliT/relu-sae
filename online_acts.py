"""
online_acts: SAE training data captured ON THE FLY from a frozen trained classifier. No activation file is written.

The UCI HAR / ECG5000 / PEMS-SF SAEs read {model}_{dataset}.h5 files written by the mi_capture notebooks. For FordA
there is no such file: the SAE notebook loads the trained model itself (eval mode, no gradients), hooks ONE block and
keeps that block's output for the MI-train samples in RAM as float16 [N, T, d] (Mode A: the "buffer" holds the whole
training set, which fits for every FordA site: at most 3601 x 500 x 512 x 2 B = 1.8 GB). sae.ActivationData takes the
array directly, so validation is split by SAMPLE and sae.train runs unchanged.

Everything before the hook is the capture pipeline itself (mi_io.Capture: locate, load_model, load_data, pass_a), so the
same checks gate the SAE:
    2 / 2a / 2b  the model is the trained one (predictions == predictions saved during training)
    5            model input == formula(x_raw, stored normalisation)
    6            counts, shapes, class index -> raw label map (FordA -1 / 1), MI split
and while capturing:
    1            logits with the hook == logits without it (same batches as pass A)
    4            the float16 cast is finite and in range
The checkpoint sha256, hook, block, token positions, class map and checks go into SiteSource (stored in ckpt.pt,
sae_best.pt and sae_final.pt as "source"), so an SAE without an activation file stays traceable.

splice_eval: the SAE inside the model, on MI-test (FordA: TEST), as a 2 x 2 design. With center="both" every token of the
block output splits EXACTLY into
    x[n, t] = m_n + off_t + x_c[n, t]      m_n = sample n's own mean over its tokens
                                           off_t = token_mean[t] - mean_t token_mean   (fixed, fitted on MI-train)
and the SAE only ever sees x_c. The passes (vanilla: [CLS] is passed through unchanged):

                                  latents on (deviations kept)        latents = 0 (deviations dropped)
    own sample mean m_n           spliced     = sae.reconstruct(x)    zero_latent = m_n + off_t + b_dec/s
    MI-train mean swapped in      mean_swapped = mbar + off_t + SAE   corner      = mbar + off_t + b_dec/s
                                                                                  = token_mean[t] + b_dec/s  (exact)
    plus: clean (no SAE), identity (m_n + off_t + x_c: must give the clean logits, a self-check), and
    per_position_mean (token_mean[t], the usual mean-ablation of the literature)

Per-sample cross-entropies of every pass are kept; a PAIRED bootstrap (the same resampled samples for every pass) gives
95% intervals for every CE, gap and ratio. A ratio is reported only when the lower end of its denominator's interval
is above 0; otherwise the conclusion is stated from the raw CEs (e.g. "the latents at this site are not needed").
"""
from __future__ import annotations

import datetime
import importlib
import json
import os
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F

__version__ = "1.0"

# ---------------------------------------------------------------------------------------------------------- FordA runs
# The trained runs (folder layout of the training notebooks' outputs) and the one middle block per model.
FORDA_RUNS = {
    "vanilla": dict(run_name="FordA-vanilla-transformer", variant="mi", seed=None, checkpoint="last_epoch"),
    "gtn": dict(),                                         # best_train_loss_model.pt of the FordA GTN run
    "tst-sup": dict(tag="L1_H8_D64_F256"),                 # supervised/a2_full_train/<tag> (TST "v1")
    "tst-ft": dict(tag="L3_H16_D128_F256"),                # pretrained/b3_finetune_full_train/<tag> (TST "v2")
}
# middle block = (L - 1) // 2 + 1 as for the other datasets; tst-sup has 1 block, so its output (block 1) is used:
# its input (block 0) is W x_t + b + pe_t of a 1-channel series, i.e. one input-dependent direction.
FORDA_SITES = {
    "vanilla": dict(layer=2, tower=None, n_layers=3, d_model=128, expansion=4),   # 512 latents
    "tst-ft": dict(layer=2, tower=None, n_layers=3, d_model=128, expansion=4),    # 512 latents
    "tst-sup": dict(layer=1, tower=None, n_layers=1, d_model=64, expansion=8),    # 512 latents
    "gtn": dict(layer=4, tower="step", n_layers=8, d_model=512, expansion=2),     # 1,024 latents
}
VANILLA_SEEDS = (0, 1, 2)
FP16_MAX = 65504.0


def log(*args):
    print(*args, flush=True)


def _json_clean(obj, mi_io=None):
    dump = mi_io._json if mi_io is not None else (
        lambda o: json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
    return json.loads(dump(obj))


def _locate(mi_io, model, dataset, run, search):
    """mi_io.locate_run, falling back to runs that are still inside .zip files (as the capture notebooks do)."""
    try:
        return mi_io.locate_run(model, dataset, run, search)
    except FileNotFoundError:
        extracted = mi_io.extract_zipped_runs(model, run, search)
        if extracted is None:
            raise
        return mi_io.locate_run(model, dataset, run, extracted)


def pick_vanilla_seed(mi_io, input_root, dataset="FordA", seeds=VANILLA_SEEDS, run_root=None, base_run=None):
    """The seed whose last_epoch checkpoint has the MEDIAN test accuracy of the attached seeds (ties: lower seed).
    The accuracy is read from reports/last_epoch_test_predictions.csv (saved during training). Returns (seed, rows)."""
    import pandas as pd
    base = dict(base_run or FORDA_RUNS["vanilla"])
    rows = []
    for s in seeds:
        run = dict(base, seed=int(s))
        try:
            paths = _locate(mi_io, "vanilla", dataset, run, run_root or input_root)
        except FileNotFoundError as err:
            log("  seed {}: not attached ({})".format(s, str(err)[:100]))
            continue
        df = pd.read_csv(paths["predictions"])
        acc = 100.0 * float((df["pred"].to_numpy() == df["true"].to_numpy()).mean())
        rows.append(dict(seed=int(s), test_acc=round(acc, 4), checkpoint=paths["checkpoint"]))
    if not rows:
        raise FileNotFoundError("no vanilla {} run found for seeds {} under {}".format(dataset, seeds,
                                                                                     run_root or input_root))
    order = sorted(rows, key=lambda r: (r["test_acc"], r["seed"]))
    pick = order[(len(order) - 1) // 2]
    log("vanilla seeds (last_epoch test accuracy from the saved predictions):")
    for r in order:
        log("  seed {}  {:.2f}%{}".format(r["seed"], r["test_acc"], "   <- median, used" if r is pick else ""))
    if len(rows) < len(seeds):
        log("  only {} of {} seeds attached: the median is taken over those".format(len(rows), len(seeds)))
    return pick["seed"], rows


def import_mi_io(dataset="FordA"):
    """The mi_io module on sys.path; it must know ``dataset`` (mi_io >= 1.1 for FordA)."""
    mi_io = importlib.import_module("mi_io")
    if dataset not in mi_io.DATASETS:
        raise ImportError("mi_io {} ({}) does not support {}: attach the updated mi_io.py (>= 1.1)".format(
            getattr(mi_io, "__version__", "?"), mi_io.__file__, dataset))
    return mi_io


# ---------------------------------------------------------------------------------------------------------- the site
class OnlineSite(object):
    """One trained model, frozen, with one hooked block. prepare() -> capture() -> (train the SAE) -> splice_eval()."""

    def __init__(self, mi_io, model, dataset, layer, tower=None, run=None, input_root="/kaggle/input", run_root=None,
                 data_dir=None, code_dir=None, expected="auto", expected_arch="auto", batch_size=None, device=None,
                 vanilla_seed=None):
        if dataset not in mi_io.DATASETS:
            raise ValueError("mi_io {} does not support {}: attach mi_io.py >= 1.1".format(mi_io.__version__, dataset))
        self.mi_io, self.model, self.dataset = mi_io, model, dataset
        self.fam = mi_io.family(model)
        self.layer, self.tower = int(layer), tower
        if (self.fam == "gtn") != (tower is not None):
            raise ValueError("GTN needs tower='step' or 'channel'; the other models need tower=None")
        if run is None:
            if dataset != "FordA":
                raise ValueError("pass run=... for datasets other than FordA")
            run = dict(FORDA_RUNS[model])
            if model == "vanilla":
                if vanilla_seed is None:
                    vanilla_seed, self.vanilla_seeds = pick_vanilla_seed(mi_io, input_root, dataset,
                                                                         run_root=run_root)
                run["seed"] = int(vanilla_seed)
        self.run = dict(run)
        if expected_arch == "auto":
            expected_arch = ({k: FORDA_SITES[model][k] for k in ("n_layers", "d_model")} if dataset == "FordA"
                             else None)
        self.expected_arch = expected_arch
        self.cap = mi_io.Capture(model, dataset, self.run, input_root=input_root, output_dir=tempfile.gettempdir(),
                                 data_dir=data_dir, run_root=run_root, code_dir=code_dir, expected=expected,
                                 batch_size=batch_size, device=device)
        self.cls_position = 0 if self.fam == "vanilla" else None
        self.spec = None
        self.capture_info = {}

    # -- 1. the frozen model and its checks ------------------------------------------------------------------------
    def prepare(self):
        """Locate, load (eval, float32, no gradients), build the model input with the model's own pipeline, and run
        Checks 5, 6 and 2 (mi_io.Capture up to pass_a: no file is written). Then pick the hook of block ``layer``."""
        cap = self.cap
        cap.locate().load_model().load_data().pass_a()
        net = cap.net
        net.requires_grad_(False)
        training = [n for n, m in net.named_modules() if m.training]
        if training:
            raise RuntimeError("modules still in training mode (dropout / BatchNorm statistics): {}".format(training[:5]))
        if self.expected_arch and cap.info["n_layers"] != self.expected_arch["n_layers"]:
            raise self.mi_io.CheckFailed("{} has {} blocks{}, expected {}".format(
                cap.paths["checkpoint"], cap.info["n_layers"], " per tower" if self.fam == "gtn" else "",
                self.expected_arch["n_layers"]))
        specs = [s for s in cap.specs if s["block_number"] == self.layer and
                 (s["key"].startswith(self.tower + "/") if self.tower else "/" not in s["key"])]
        if len(specs) != 1:
            raise ValueError("no hook for block {}{}; hooks: {}".format(
                self.layer, " of the {} tower".format(self.tower) if self.tower else "",
                [(s["key"], s["block_number"]) for s in cap.specs]))
        self.spec = specs[0]
        log("== site: {} {} block {}{} <- {}{}  (layer_index {}, position '{}')".format(
            self.model, self.dataset, self.layer, " ({} tower)".format(self.tower) if self.tower else "",
            self.spec["hook_name"], " [forward pre-hook]" if self.spec["kind"] == "pre" else "",
            self.spec["layer_index"], self.spec["position"]))
        return self

    @property
    def class_names(self):
        return list(self.cap.inp["class_names"])

    @property
    def class_to_raw(self):
        return list(self.cap.class_to_raw)

    @property
    def n_layers(self):
        return int(self.cap.info["n_layers"])

    # -- 2. capture ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def capture(self, mi=0):
        """Block output of the samples with mi_split == mi (0 = MI-train) -> float16 numpy [n, T_tok, d] in sample
        order ([CLS] dropped for vanilla). Batches are exactly those of pass A, so Check 1 compares like with like.
        Each batch goes to the CPU as float16 right away. Also sets self.sample_idx and self.y (class indices)."""
        if self.spec is None:
            raise RuntimeError("call prepare() first")
        mi_io, cap, spec = self.mi_io, self.cap, self.spec
        sel = np.asarray(cap.mi_split) == mi
        idx = np.flatnonzero(sel)
        N = len(cap.inp["x"])
        T, C = cap.raw["x_raw"].shape[1:]
        tok = T + 1 if self.fam == "vanilla" else (C if spec["key"].startswith("channel/") else T)
        out, pos = None, 0
        d1, maxabs, finite, se, ss = 0.0, 0.0, True, 0.0, 0.0
        store, t0 = {}, time.time()
        log("== capture (mi_split == {}): {} samples, hook {}, batch size {}".format(mi, len(idx), spec["hook_name"],
                                                                                    cap.batch_size))
        with mi_io.capture(self.model, [spec], store):
            for s, e in cap._batches(N, cap.batch_size):
                m = sel[s:e]
                if not m.any():
                    continue
                store.clear()
                xb, ab = cap._tensor_batch(s, e)
                lo, _ = mi_io.forward(self.model, cap.net, xb, ab)
                d1 = max(d1, float((lo.float().cpu() - torch.from_numpy(cap.logits[s:e])).abs().max()))
                a = store[spec["key"]].float()
                if a.shape[0] != e - s or a.shape[1] != tok:
                    raise mi_io.CheckFailed("hook {} gave shape {}, expected [{}, {}, d]".format(
                        spec["key"], tuple(a.shape), e - s, tok))
                if self.cls_position is not None and not spec["key"].startswith("channel/"):
                    a = torch.cat([a[:, :self.cls_position], a[:, self.cls_position + 1:]], 1)
                a = a[torch.from_numpy(m).to(a.device)]
                finite = finite and bool(torch.isfinite(a).all())
                maxabs = max(maxabs, float(a.abs().max()))
                a16 = a.half()
                se += float(((a16.float() - a) ** 2).sum())
                ss += float((a ** 2).sum())
                if out is None:
                    out = np.empty((len(idx),) + tuple(a.shape[1:]), dtype=np.float16)
                out[pos:pos + len(a)] = a16.cpu().numpy()
                pos += len(a)
        if pos != len(idx):
            raise mi_io.CheckFailed("captured {} samples, expected {}".format(pos, len(idx)))
        rel = float(np.sqrt(se / max(ss, 1e-30)))
        cap._check("1_hooks_do_not_change_logits (online, mi={})".format(mi), d1 <= 1e-6, max_abs_diff=d1,
                   note="exact" if d1 == 0 else "GPU non-determinism below 1e-6")
        cap._check("4_fp16_cast (online, mi={})".format(mi), finite and maxabs < FP16_MAX, max_abs=round(maxabs, 4),
                   rel_err="{:.2e}".format(rel))
        if self.expected_arch and out.shape[-1] != self.expected_arch["d_model"]:
            raise mi_io.CheckFailed("d_model {} != expected {}".format(out.shape[-1], self.expected_arch["d_model"]))
        if cap.device.type == "cuda":
            torch.cuda.empty_cache()
        info = dict(mi=int(mi), n_samples=int(len(idx)), tokens_per_sample=int(out.shape[1]), d=int(out.shape[2]),
                    hook_tokens=int(tok), cls_dropped=self.cls_position is not None, dtype="float16",
                    bytes=int(out.nbytes), max_abs=round(maxabs, 4), fp16_rel_err=rel, seconds=round(time.time() - t0, 1),
                    sample_idx_sha256=mi_io.sha256_array(idx.astype(np.int64)))
        self.capture_info[int(mi)] = info
        if mi == 0:
            self.sample_idx, self.y = idx, np.asarray(cap.inp["y_true"])[idx].astype(np.int64)
        log("  {} -> float16 {} ({:.2f} GB) in {:.1f} s | max |x| {:.3g} | fp16 rel err {:.1e}".format(
            spec["key"], out.shape, out.nbytes / 1e9, time.time() - t0, maxabs, rel))
        return out

    # -- 3. provenance -------------------------------------------------------------------------------------------
    def source(self):
        """JSON-able record of where the SAE's activations came from (stored in the SAE checkpoints)."""
        cap, mi_io, spec = self.cap, self.mi_io, self.spec
        test = np.asarray(cap.raw["split"]) == 1
        rec = dict(
            kind="online capture (no activation file)", online_acts_version=__version__,
            mi_io_version=mi_io.__version__, model=self.model, dataset=self.dataset, run=self.run,
            vanilla_seed_table=getattr(self, "vanilla_seeds", None),
            checkpoint_path=cap.paths["checkpoint"], checkpoint_sha256=cap.ckpt_sha, epoch=str(cap.info["epoch"]),
            n_layers=cap.info["n_layers"], parameters=cap.info["parameters"], model_config=cap.info["config"],
            acts_key=spec["key"], hook_name=spec["hook_name"],
            hook_kind="forward_pre_hook" if spec["kind"] == "pre" else "forward_hook",
            block_number=spec["block_number"], layer_index=spec["layer_index"], position=spec["position"],
            tower=self.tower, cls_position_dropped=self.cls_position, capture=self.capture_info,
            class_names=self.class_names, class_to_raw=self.class_to_raw, channel_names=cap.raw["channel_names"],
            norm_formula=cap.inp["norm"]["formula"] if cap.inp["norm"] else "none: raw values (GTN repo protocol)",
            mi_split_rule=mi_io.MI_SPLIT_RULE.get(self.dataset, mi_io.MI_SPLIT_RULE["default"]),
            mi_counts=cap.mi_counts, x_raw_sha256=mi_io.sha256_array(cap.raw["x_raw"]),
            reported_test_acc=cap.reported_acc,
            recomputed_test_acc=round(100 * float((cap.y_pred[test] == cap.inp["y_true"][test]).mean()), 4),
            checks=cap.checks, near_tie_samples=cap.near_tie_samples, batch_size=cap.batch_size,
            torch_version=str(torch.__version__),
            gpu=str(torch.cuda.get_device_name(0)) if cap.device.type == "cuda" else "cpu",
            created_utc=datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z")
        return _json_clean(rec, mi_io)

    # -- model runs ----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def logits(self, s, e, replace_fn=None):
        """Logits of samples s..e (file order); replace_fn([n, T_tok, d]) -> [n, T_tok, d] replaces the block output."""
        cap, mi_io = self.cap, self.mi_io
        xb, ab = cap._tensor_batch(s, e)
        if replace_fn is None:
            return mi_io.forward(self.model, cap.net, xb, ab)[0]
        with mi_io.replace_hook(self.model, self.spec["module"], replace_fn, pre=self.spec["kind"] == "pre"):
            return mi_io.forward(self.model, cap.net, xb, ab)[0]


# ---------------------------------------------------------------------------------------------------------- splice
PASSES = ("clean", "identity", "spliced", "zero_latent", "mean_swapped", "corner", "per_position_mean")
PASS_NOTE = {
    "clean": "no replacement",
    "identity": "m_n + off_t + x_c (self-check: must equal clean)",
    "spliced": "sae.reconstruct(x) = m_n + off_t + SAE(x_c)",
    "zero_latent": "m_n + off_t + b_dec/s (all latents 0)",
    "mean_swapped": "mbar + off_t + SAE(x_c) (own sample mean -> MI-train mean)",
    "corner": "mbar + off_t + b_dec/s = token_mean[t] + b_dec/s",
    "per_position_mean": "token_mean[t] (mean-ablation of the literature)",
}


def _ci(boot):
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


@torch.no_grad()
def splice_eval(site, sae_model, act_scale, mi=1, n_boot=1000, seed=0, out_dir=None, sae_lib=None, verbose=True):
    """The SAE spliced into the frozen model on the samples with mi_split == mi (FordA: TEST), as the 2 x 2 design of
    the module docstring, with paired-bootstrap 95% intervals. Needs an SAE trained with center="both".
    Writes splice.json and splice_per_sample.npz to out_dir (if given). Returns the report dict."""
    sae_lib = sae_lib or importlib.import_module("sae")
    cen = getattr(sae_model, "centering", None)
    if cen is None or cen.mode != "both":
        raise ValueError('the 2 x 2 splice needs an SAE trained with center="both" (got {})'.format(cen))
    cap = site.cap
    dev = cap.device
    sae_model = sae_model.to(dev).eval()
    s_ = float(act_scale)
    token_mean = torch.from_numpy(np.asarray(cen.token_mean, np.float32)).to(dev)               # [T, d]
    mbar = token_mean.mean(0)                                                                    # [d]
    bias = sae_lib.decode(sae_model, torch.zeros(1, sae_model.d_sae, device=dev), s_)[0]         # b_dec / s
    cls = site.cls_position is not None and not site.spec["key"].startswith("channel/")
    st = dict(identity=0.0, reconstruct=0.0, corner=0.0, sse=0.0, ss=0.0, sx=None, n=0, l0=0.0, xnorm=0.0, mask=None)

    def make_fn(kind):
        def fn(a):
            body = a[:, 1:] if cls else a
            x = body.float()
            m = x.mean(1, keepdim=True)
            xc = sae_lib.center(sae_model, x)                  # x - m_n - off_t
            keep = x - xc                                      # m_n + off_t: never seen by the SAE, kept exactly
            if kind == "identity":
                new = keep + xc
                st["identity"] = max(st["identity"], float((new - x).abs().max()))
            elif kind == "per_position_mean":
                new = token_mean.unsqueeze(0).expand_as(x)
            else:
                swapped = keep - m + mbar                      # mbar + off_t
                if kind in ("spliced", "mean_swapped"):
                    f = sae_model.encode(xc * s_)
                    lat = sae_lib.decode(sae_model, f, s_)     # (f @ W_dec + b_dec) / s
                    new = (keep if kind == "spliced" else swapped) + lat
                    if kind == "spliced":
                        ref = sae_lib.reconstruct(sae_model, x, s_)
                        st["reconstruct"] = max(st["reconstruct"], float((new - ref).abs().max()))
                        k = st["mask"]                         # statistics on the evaluated samples only
                        r = (xc[k] - lat[k]).reshape(-1, xc.shape[-1]).double()
                        xr = xc[k].reshape(-1, xc.shape[-1]).double()
                        st["sse"] += float(r.pow(2).sum())
                        st["ss"] += float(xr.pow(2).sum())
                        st["sx"] = xr.sum(0) if st["sx"] is None else st["sx"] + xr.sum(0)
                        st["n"] += len(xr)
                        st["l0"] += float((f[k] > 0).sum())
                        st["xnorm"] += float(x[k].reshape(-1, x.shape[-1]).norm(dim=1).sum())
                else:                                          # zero_latent / corner: every latent = 0
                    new = (keep if kind == "zero_latent" else swapped) + bias
                    if kind == "corner":
                        st["corner"] = max(st["corner"], float((new - (token_mean + bias)).abs().max()))
            new = new.to(body.dtype)
            return torch.cat([a[:, :1], new], 1) if cls else new
        return fn

    sel = np.asarray(cap.mi_split) == mi
    y_all = np.asarray(cap.inp["y_true"]).astype(np.int64)
    N = len(cap.inp["x"])
    res = {p: dict(ce=[], pred=[], kl=[]) for p in PASSES}
    d_clean = 0.0
    t0 = time.time()
    fns = {p: make_fn(p) for p in PASSES[1:]}
    for s, e in cap._batches(N, cap.batch_size):
        m = sel[s:e]
        if not m.any():
            continue
        mt = torch.from_numpy(m).to(dev)
        st["mask"] = mt
        y = torch.from_numpy(y_all[s:e]).to(dev)[mt]
        lo = {"clean": site.logits(s, e)}
        d_clean = max(d_clean, float((lo["clean"].float().cpu() - torch.from_numpy(cap.logits[s:e])).abs().max()))
        for p in PASSES[1:]:
            lo[p] = site.logits(s, e, fns[p])
        lp_clean = F.log_softmax(lo["clean"][mt].float(), -1)
        for p in PASSES:
            L = lo[p][mt].float()
            lp = F.log_softmax(L, -1)
            res[p]["ce"].append(F.cross_entropy(L, y, reduction="none").cpu())
            res[p]["pred"].append(L.argmax(-1).cpu())
            res[p]["kl"].append((lp_clean.exp() * (lp_clean - lp)).sum(-1).cpu())
    ce = {p: torch.cat(res[p]["ce"]).double().numpy() for p in PASSES}
    pred = {p: torch.cat(res[p]["pred"]).numpy() for p in PASSES}
    kl = {p: torch.cat(res[p]["kl"]).double().numpy() for p in PASSES}
    idx = np.flatnonzero(sel)
    y = y_all[idx]
    n = len(y)
    correct = {p: (pred[p] == y).astype(np.float64) for p in PASSES}

    # self-checks: the decomposition is exact and the passes are what they claim to be
    d_identity_logits = float(np.abs(ce["identity"] - ce["clean"]).max())
    agree_identity = float((pred["identity"] == pred["clean"]).mean())
    checks = dict(
        clean_logits_equal_pass_a=dict(passed=d_clean <= 1e-5, max_abs_diff=d_clean),
        decomposition_exact=dict(passed=st["identity"] <= 1e-4 and d_identity_logits <= 1e-4 and agree_identity == 1.0,
                                 max_abs_diff_activation=st["identity"], max_abs_diff_ce=d_identity_logits),
        spliced_equals_sae_reconstruct=dict(passed=st["reconstruct"] <= 1e-4, max_abs_diff=st["reconstruct"]),
        corner_equals_token_mean_plus_bias=dict(passed=st["corner"] <= 1e-4, max_abs_diff=st["corner"]))
    failed = [k for k, v in checks.items() if not v["passed"]]
    if failed:
        raise AssertionError("splice self-checks failed: {}".format({k: checks[k] for k in failed}))

    # paired bootstrap: the same resampled samples for every pass
    rng = np.random.default_rng(seed)
    B = rng.integers(0, n, size=(n_boot, n))
    ce_pt = {p: float(ce[p].mean()) for p in PASSES}
    ce_bt = {p: ce[p][B].mean(1) for p in PASSES}

    def summary(pt, bt):
        lo, hi = _ci(bt)
        return dict(value=float(pt), lo=lo, hi=hi)

    report_ce = {p: summary(ce_pt[p], ce_bt[p]) for p in PASSES}
    report_acc = {p: summary(100 * correct[p].mean(), 100 * correct[p][B].mean(1)) for p in PASSES}
    report_kl = {p: summary(kl[p].mean(), kl[p][B].mean(1)) for p in PASSES}
    GAPS = {
        "spliced_minus_clean": ("spliced", "clean", "CE the spliced SAE adds over the clean model"),
        "zero_latent_minus_clean": ("zero_latent", "clean",
                                    "CE left when only the per-sample mean + positional offset pass (latents 0): the "
                                    "part of the model's computation at this block that the bypass does not carry"),
        "zero_latent_minus_spliced": ("zero_latent", "spliced", "what the dictionary adds, own sample means kept"),
        "mean_swapped_minus_spliced": ("mean_swapped", "spliced",
                                       "need for the per-sample means, latents on (swap own mean -> MI-train mean)"),
        "corner_minus_zero_latent": ("corner", "zero_latent", "need for the per-sample means, latents off"),
        "per_position_mean_minus_clean": ("per_position_mean", "clean", "mean-ablation of the whole block output"),
    }
    gaps = {k: dict(summary(ce_pt[a] - ce_pt[b], ce_bt[a] - ce_bt[b]), meaning=t) for k, (a, b, t) in GAPS.items()}

    def ratio(num_a, num_b, den_a, den_b, name, note_undefined):
        den_bt = ce_bt[den_a] - ce_bt[den_b]
        den_pt = ce_pt[den_a] - ce_pt[den_b]
        den_lo, den_hi = _ci(den_bt)
        out = dict(formula="(CE_{a} - CE_{b}) / (CE_{c} - CE_{d})".format(a=num_a, b=num_b, c=den_a, d=den_b),
                   denominator=dict(value=den_pt, lo=den_lo, hi=den_hi))
        if den_lo > 0:
            num_bt = ce_bt[num_a] - ce_bt[num_b]
            with np.errstate(divide="ignore", invalid="ignore"):
                r_bt = num_bt / den_bt
            r_bt = r_bt[np.isfinite(r_bt)]
            out.update(defined=True, value=float((ce_pt[num_a] - ce_pt[num_b]) / den_pt),
                       lo=_ci(r_bt)[0], hi=_ci(r_bt)[1])
        else:
            out.update(defined=False, value=None, lo=None, hi=None, note=note_undefined)
        return out

    scores = {
        "primary_vs_zero_latent": ratio(
            "zero_latent", "spliced", "zero_latent", "clean", "primary",
            "not defined: with all latents at 0 the model is already as good as clean within the 95% interval, so the "
            "latents at this site are not needed for the model's performance (see the raw CEs)"),
        "secondary_vs_per_position_mean": ratio(
            "per_position_mean", "spliced", "per_position_mean", "clean", "secondary",
            "not defined: mean-ablating the whole block output does not raise the CE beyond its 95% interval"),
    }
    tot = st["ss"] - float((st["sx"] ** 2).sum()) / max(st["n"], 1)
    sae_stats = dict(var_explained_centred=1.0 - st["sse"] / max(tot, 1e-12), l0=st["l0"] / max(st["n"], 1),
                     tokens=st["n"], bias_norm_over_mean_token_norm=float(bias.norm()) / max(st["xnorm"] / max(st["n"], 1),
                                                                                              1e-12))
    later = list(range(site.spec["block_number"] + 1, site.n_layers + 1))
    notes = []
    if cls:
        notes.append("vanilla: [CLS] (position 0) is passed through unchanged. The SAE's effect reaches the [CLS] "
                     "readout only through the attention into [CLS] of block{} {} (the FFNs act per token).".format(
                         "s" if len(later) > 1 else "", ", ".join(map(str, later)) if later else "(none)"))
    if site.fam == "gtn":
        notes.append("GTN: only the {} tower is replaced; the other tower and the gate run unchanged.".format(
            site.tower))
    report = dict(
        site=dict(model=site.model, dataset=site.dataset, acts_key=site.spec["key"], hook=site.spec["hook_name"],
                  block=site.spec["block_number"], mi=int(mi)),
        n_samples=int(n), n_boot=int(n_boot), seed=int(seed), passes=PASS_NOTE, ce=report_ce, acc=report_acc,
        kl_vs_clean=report_kl, gaps=gaps, scores=scores, sae_on_these_samples=sae_stats, checks=checks, notes=notes,
        conclusions=_conclusions(gaps, scores), seconds=round(time.time() - t0, 1))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "splice.json"), "w") as f:
            json.dump(_json_clean(report), f, indent=1)
        np.savez_compressed(os.path.join(out_dir, "splice_per_sample.npz"), sample_idx=idx, y=y,
                            **{"ce_" + p: ce[p] for p in PASSES}, **{"pred_" + p: pred[p] for p in PASSES},
                            **{"kl_" + p: kl[p] for p in PASSES})
    if verbose:
        print_splice(report)
    return report


def _fmt(d, pct=False, digits=4):
    if d is None or d.get("value") is None:
        return "n/a"
    f = "{:.2f}" if pct else "{:.%df}" % digits
    return (f + " [" + f + ", " + f + "]").format(d["value"], d["lo"], d["hi"])


def _conclusions(gaps, scores):
    out = []
    g = gaps["zero_latent_minus_clean"]
    if g["lo"] > 0:
        out.append("With all latents at 0, CE rises by {} nats over clean: the per-sample means + positional offset do "
                   "not carry everything the model uses at this block.".format(_fmt(g)))
    else:
        out.append("With all latents at 0, CE is not significantly above clean ({} nats; the 95% interval reaches 0): "
                   "the per-sample means + positional offset already carry what the model needs here, so the latents "
                   "are not needed for its performance, and the per-position-mean score proves little."
                   .format(_fmt(g)))
    p = scores["primary_vs_zero_latent"]
    if p["defined"]:
        out.append("The dictionary recovers {} of that gap (primary score).".format(_fmt(p)))
    n1, n2 = gaps["mean_swapped_minus_spliced"], gaps["corner_minus_zero_latent"]
    for gname, gv, when in (("mean_swapped_minus_spliced", n1, "with latents on"),
                            ("corner_minus_zero_latent", n2, "with latents off")):
        verdict = "needed" if gv["lo"] > 0 else "not needed (the 95% interval reaches 0)"
        out.append("Per-sample means {}: swapping them for the MI-train mean changes CE by {} nats -> {}.".format(
            when, _fmt(gv), verdict))
    return out


def print_splice(r):
    c, a = r["ce"], r["acc"]
    s = r["site"]
    log("== splice test: {} {} {} (block {}), {} samples (mi_split == {}), {} paired bootstrap draws".format(
        s["model"], s["dataset"], s["acts_key"], s["block"], r["n_samples"], s["mi"], r["n_boot"]))
    log("   mean CE [95% CI] | accuracy % [95% CI]")
    w = 44
    log("   {:<24}{:<{w}}{:<{w}}".format("", "latents on (deviations kept)", "latents = 0 (deviations dropped)", w=w))
    for row, (p1, p2) in (("own sample mean", ("spliced", "zero_latent")),
                          ("MI-train mean swapped", ("mean_swapped", "corner"))):
        log("   {:<24}{:<{w}}{:<{w}}".format(row, "{}: {}".format(p1, _fmt(c[p1])), "{}: {}".format(p2, _fmt(c[p2])),
                                            w=w))
        log("   {:<24}{:<{w}}{:<{w}}".format("", "acc {}".format(_fmt(a[p1], pct=True)),
                                            "acc {}".format(_fmt(a[p2], pct=True)), w=w))
    log("   clean (no SAE):            CE {}  acc {}".format(_fmt(c["clean"]), _fmt(a["clean"], pct=True)))
    log("   per-position mean (lit.):  CE {}  acc {}".format(_fmt(c["per_position_mean"]),
                                                             _fmt(a["per_position_mean"], pct=True)))
    log("   KL(clean || spliced) {}".format(_fmt(r["kl_vs_clean"]["spliced"], digits=5)))
    log("   gaps (nats):")
    for k, g in r["gaps"].items():
        log("     {:<32} {}   {}".format(k, _fmt(g), g["meaning"]))
    log("   scores:")
    for k, sc in r["scores"].items():
        log("     {:<32} {}   {}".format(k, _fmt(sc) if sc["defined"] else "n/a", sc["formula"]))
        if not sc["defined"]:
            log("       " + sc["note"])
    st = r["sae_on_these_samples"]
    log("   SAE on these samples: var explained (centred) {:.4f}, l0 {:.2f}, |b_dec/s| / mean token norm {:.3g}".format(
        st["var_explained_centred"], st["l0"], st["bias_norm_over_mean_token_norm"]))
    log("   self-checks: " + ", ".join("{} {}".format(k, "PASS" if v["passed"] else "FAIL")
                                       for k, v in r["checks"].items()))
    for n_ in r["notes"]:
        log("   note: " + n_)
    log("   conclusions:")
    for line in r["conclusions"]:
        log("     - " + line)
