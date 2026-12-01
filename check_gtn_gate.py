"""
check_gtn_gate: does the GTN use its step tower at all?

Why: in the FordA GTN SAE notebook every splice pass at step/middle (block 4) gave exactly the clean CE (0.7481) and
KL 0.00000, even when the whole block output was replaced by per-position means. Two explanations are possible:
  (a) the gate is saturated: softmax(gate) gives the step tower weight 0 (in float32, exactly 0 once the gate-logit gap
      is above ~104), so nothing in the step tower can reach the logits;
  (b) the replacement never reaches the model (hook on the wrong module / net).
This report tells them apart.

GTN readout (module/transformer.py):
    z = [e1, e2]  (e1 = step tower output flattened [T*d], e2 = channel tower output flattened [C*d])
    g = softmax(gate_W @ z + gate_b)                              g[:, 0] = step weight, g[:, 1] = channel weight
    logits = g0 * (W1 @ e1) + g1 * (W2 @ e2) + b                  (W = output_linear.weight = [W1 | W2])

For every series (TRAIN and TEST) it records the gate logits, g, the step and channel parts of the logits and of the
gate logits, and checks that the parts add up to the model's logits. A probe then zeroes the hooked block output on a
few TEST batches and measures how much the step part of the gate input, g0 and the logits change.

In the FordA GTN notebook (after site.prepare(); sae-code dataset must contain this file):
    import check_gtn_gate
    rep = check_gtn_gate.gate_report(site, out_dir=cfg.out_dir)

Locally (the GTN run folder downloaded from Kaggle, e.g. <root>/trained-gtn-forda-model/FordA/best_train_loss_model.pt):
    python check_gtn_gate.py --input_root <root> --data_dir E:/Datasets/FordA --code_dir E:/models/gtn --out_dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

FLOAT32_ZERO_GAP = 103.97        # softmax over 2 logits underflows to exactly 0 in float32 beyond this gap (exp(-x) < 1.4e-45)


def _q(a):
    a = np.asarray(a, np.float64)
    if a.size == 0:
        return {}
    p = np.percentile(a, [0, 1, 50, 99, 100])
    return dict(min=float(p[0]), p1=float(p[1]), median=float(p[2]), p99=float(p[3]), max=float(p[4]),
                mean=float(a.mean()))


@torch.no_grad()
def _collect(site):
    cap, mi_io = site.cap, site.mi_io
    net = cap.net
    F1 = int(net._d_input) * int(net._d_model)
    W = net.output_linear.weight.double()
    b = net.output_linear.bias.double()
    Wg = net.gate.weight.double()
    bg = net.gate.bias.double()
    store = {}
    h_in = net.gate.register_forward_pre_hook(lambda m, args: store.__setitem__("z", args[0].detach()))
    h_out = net.gate.register_forward_hook(lambda m, i, o: store.__setitem__("gl", o.detach()))
    cols = {k: [] for k in ("gl", "g", "logits", "step_part", "chan_part", "step_raw", "gate_step", "gate_chan",
                            "recon_err")}
    N = len(cap.inp["x"])
    try:
        for s, e in cap._batches(N, cap.batch_size):
            store.clear()
            xb, ab = cap._tensor_batch(s, e)
            logits, g = mi_io.forward(site.model, net, xb, ab)
            z = store["z"].double()
            e1, e2 = z[:, :F1], z[:, F1:]
            g64 = g.double()
            step_raw = e1 @ W[:, :F1].T                       # what the step tower would add at gate weight 1
            chan_raw = e2 @ W[:, F1:].T
            step_part = g64[:, 0:1] * step_raw
            chan_part = g64[:, 1:2] * chan_raw
            recon = step_part + chan_part + b
            cols["gl"].append(store["gl"].double().cpu())
            cols["g"].append(g.float().cpu())                 # float32, as the model computes it (exact zeros kept)
            cols["logits"].append(logits.double().cpu())
            cols["step_part"].append(step_part.cpu())
            cols["chan_part"].append(chan_part.cpu())
            cols["step_raw"].append(step_raw.cpu())
            cols["gate_step"].append((e1 @ Wg[:, :F1].T).cpu())
            cols["gate_chan"].append((e2 @ Wg[:, F1:].T).cpu())
            cols["recon_err"].append((recon - logits.double()).abs().amax(1).cpu())
    finally:
        h_in.remove()
        h_out.remove()
    out = {k: torch.cat(v).numpy() for k, v in cols.items()}
    out["gate_bias"] = bg.cpu().numpy()
    out["out_bias"] = b.cpu().numpy()
    return out


@torch.no_grad()
def _probe(site, n_batches=8):
    """Zero the hooked block output on a few TEST batches. If the hook reaches the model, the step part of the gate
    input changes a lot; whether g0 and the logits change then says whether the gate lets the step tower through."""
    cap, mi_io = site.cap, site.mi_io
    net = cap.net
    F1 = int(net._d_input) * int(net._d_model)
    sel = np.asarray(cap.mi_split) == 1
    calls = dict(n=0)
    store = {}
    h_in = net.gate.register_forward_pre_hook(lambda m, args: store.__setitem__("z", args[0].detach()))
    res = dict(batches=0, samples=0, hook_calls=0, d_e1_max=0.0, e1_absmax=0.0, d_e2_max=0.0, d_g0_max=0.0,
               d_logits_max=0.0)

    def zero(a):
        calls["n"] += 1
        return torch.zeros_like(a)

    try:
        for s, e in cap._batches(len(cap.inp["x"]), cap.batch_size):
            if not sel[s:e].any():
                continue
            xb, ab = cap._tensor_batch(s, e)
            store.clear()
            lo0, g0 = mi_io.forward(site.model, net, xb, ab)
            z0 = store["z"]
            store.clear()
            with mi_io.replace_hook(site.model, site.spec["module"], zero, pre=site.spec["kind"] == "pre"):
                lo1, g1 = mi_io.forward(site.model, net, xb, ab)
            z1 = store["z"]
            res["d_e1_max"] = max(res["d_e1_max"], float((z1[:, :F1] - z0[:, :F1]).abs().max()))
            res["e1_absmax"] = max(res["e1_absmax"], float(z0[:, :F1].abs().max()))
            res["d_e2_max"] = max(res["d_e2_max"], float((z1[:, F1:] - z0[:, F1:]).abs().max()))
            res["d_g0_max"] = max(res["d_g0_max"], float((g1[:, 0] - g0[:, 0]).abs().max()))
            res["d_logits_max"] = max(res["d_logits_max"], float((lo1 - lo0).abs().max()))
            res["batches"] += 1
            res["samples"] += int(e - s)
            if res["batches"] >= n_batches:
                break
    finally:
        h_in.remove()
    res["hook_calls"] = calls["n"]
    return res


def gate_report(site, out_dir=None, n_probe_batches=8, verbose=True):
    """Gate and per-tower logit contributions on every series, plus the hook probe. Returns a JSON-able dict."""
    if site.fam != "gtn":
        raise ValueError("gate_report is for GTN sites")
    if site.spec is None:
        raise RuntimeError("call site.prepare() first")
    t0 = time.time()
    c = _collect(site)
    cap = site.cap
    y = np.asarray(cap.inp["y_true"]).astype(np.int64)
    split = np.asarray(cap.mi_split)
    g0 = c["g"][:, 0]
    gap = c["gl"][:, 1] - c["gl"][:, 0]                       # channel minus step gate logit
    gap_step = c["gate_step"][:, 1] - c["gate_step"][:, 0]
    gap_chan = c["gate_chan"][:, 1] - c["gate_chan"][:, 0]
    gap_bias = float(c["gate_bias"][1] - c["gate_bias"][0])
    pred = c["logits"].argmax(1)
    pred_chan_only = (c["chan_part"] + c["out_bias"]).argmax(1)
    pred_step_only = (c["step_raw"] + c["out_bias"]).argmax(1)
    rep = dict(site=dict(model=site.model, dataset=site.dataset, hook=site.spec["hook_name"]),
               recon_max_abs_err=float(c["recon_err"].max()), gate_bias_gap=gap_bias, splits={})
    for name, m in (("TRAIN", split == 0), ("TEST", split == 1)):
        rep["splits"][name] = dict(
            n=int(m.sum()),
            g_step=_q(g0[m]),
            g_step_exactly_0=float((g0[m] == 0).mean()),
            g_step_below_1em6=float((g0[m] < 1e-6).mean()),
            g_step_above_0p5=float((g0[m] > 0.5).mean()),
            gate_gap_channel_minus_step=_q(gap[m]),
            gap_above_float32_underflow=float((gap[m] > FLOAT32_ZERO_GAP).mean()),
            gate_gap_from_step_features=_q(gap_step[m]),
            gate_gap_from_channel_features=_q(gap_chan[m]),
            mean_abs_logit_step_part=float(np.abs(c["step_part"][m]).mean()),
            mean_abs_logit_channel_part=float(np.abs(c["chan_part"][m]).mean()),
            mean_abs_logit_step_raw=float(np.abs(c["step_raw"][m]).mean()),
            acc_model=float(100 * (pred[m] == y[m]).mean()),
            acc_channel_part_only=float(100 * (pred_chan_only[m] == y[m]).mean()),
            acc_step_tower_at_weight_1=float(100 * (pred_step_only[m] == y[m]).mean()),
            same_pred_channel_only=float((pred_chan_only[m] == pred[m]).mean()))
    rep["probe_zero_block"] = _probe(site, n_probe_batches)
    rep["verdict"] = _verdict(rep)
    rep["seconds"] = round(time.time() - t0, 1)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "gate_report.json"), "w") as f:
            json.dump(rep, f, indent=1)
        np.savez_compressed(os.path.join(out_dir, "gate_per_sample.npz"), y=y, mi_split=split, gate=c["g"],
                            gate_logits=c["gl"], logits=c["logits"], step_part=c["step_part"],
                            channel_part=c["chan_part"], step_raw=c["step_raw"], gate_step=c["gate_step"],
                            gate_channel=c["gate_chan"])
    if verbose:
        print_report(rep)
    return rep


def _verdict(rep):
    te, pr = rep["splits"]["TEST"], rep["probe_zero_block"]
    out = []
    hook_ok = pr["hook_calls"] >= pr["batches"] > 0 and pr["d_e1_max"] > 1e-3 * max(pr["e1_absmax"], 1e-12)
    if not hook_ok:
        out.append("HOOK PROBLEM: zeroing the hooked block does not change the step tower output that reaches the "
                   "gate (calls {}, max change {:.3g}). The splice result is then an artefact.".format(
                       pr["hook_calls"], pr["d_e1_max"]))
    else:
        out.append("The hook works: zeroing the block changes the step tower output at the gate by up to {:.3g} "
                   "(its values reach {:.3g}).".format(pr["d_e1_max"], pr["e1_absmax"]))
    if te["g_step_exactly_0"] == 1.0:
        out.append("The gate is saturated: the step weight is exactly 0 in float32 for every TEST series (gate-logit "
                   "gap median {:.4g}, min {:.4g}; underflow above ~{:.0f}). The step tower cannot reach the logits; "
                   "the model is the channel tower alone.".format(
                       te["gate_gap_channel_minus_step"]["median"], te["gate_gap_channel_minus_step"]["min"],
                       FLOAT32_ZERO_GAP))
    elif te["g_step"]["max"] < 1e-6:
        out.append("The step weight is below 1e-6 for every TEST series (max {:.3g}): the step tower is effectively "
                   "unused.".format(te["g_step"]["max"]))
    else:
        out.append("The step weight is not negligible (median {:.3g}, max {:.3g}): the step tower does reach the "
                   "logits.".format(te["g_step"]["median"], te["g_step"]["max"]))
    if hook_ok and pr["d_logits_max"] == 0.0:
        out.append("Zeroing the block leaves the logits exactly unchanged (max change 0.0), as in the splice test.")
    return out


def print_report(rep):
    print("== GTN gate check: {} {} (hooked {})".format(rep["site"]["model"], rep["site"]["dataset"],
                                                         rep["site"]["hook"]))
    print("   logits = g0 * step part + g1 * channel part + b: max reconstruction error {:.2e}".format(
        rep["recon_max_abs_err"]))
    for name, s in rep["splits"].items():
        g, gap = s["g_step"], s["gate_gap_channel_minus_step"]
        print("   {} ({} series)".format(name, s["n"]))
        print("     step weight g0        min {:.3g}  median {:.3g}  max {:.3g} | exactly 0: {:.1%} | < 1e-6: {:.1%}"
              " | > 0.5: {:.1%}".format(g["min"], g["median"], g["max"], s["g_step_exactly_0"],
                                        s["g_step_below_1em6"], s["g_step_above_0p5"]))
        print("     gate gap (chan-step)  min {:.4g}  median {:.4g}  max {:.4g} | > {:.0f} (float32 underflow): {:.1%}"
              .format(gap["min"], gap["median"], gap["max"], FLOAT32_ZERO_GAP, s["gap_above_float32_underflow"]))
        print("       from step features median {:.4g} | from channel features median {:.4g} | bias {:.4g}".format(
            s["gate_gap_from_step_features"]["median"], s["gate_gap_from_channel_features"]["median"],
            rep["gate_bias_gap"]))
        print("     mean |logit part|     step {:.4g} (at weight 1: {:.4g}) | channel {:.4g}".format(
            s["mean_abs_logit_step_part"], s["mean_abs_logit_step_raw"], s["mean_abs_logit_channel_part"]))
        print("     accuracy %            model {:.2f} | channel part only {:.2f} (same prediction {:.1%}) | "
              "step tower alone at weight 1 {:.2f}".format(s["acc_model"], s["acc_channel_part_only"],
                                                            s["same_pred_channel_only"],
                                                            s["acc_step_tower_at_weight_1"]))
    p = rep["probe_zero_block"]
    print("   probe: block output set to 0 on {} TEST series ({} hook calls): max change of step input to gate {:.3g} "
          "(its max |value| {:.3g}), of channel input {:.3g}, of g0 {:.3g}, of logits {:.3g}".format(
              p["samples"], p["hook_calls"], p["d_e1_max"], p["e1_absmax"], p["d_e2_max"], p["d_g0_max"],
              p["d_logits_max"]))
    print("   verdict:")
    for v in rep["verdict"]:
        print("     - " + v)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--input_root", required=True, help="folder that contains the GTN FordA run (any depth)")
    ap.add_argument("--data_dir", default=None, help="folder with FordA_TRAIN.ts / FordA_TEST.ts")
    ap.add_argument("--code_dir", default=None, help="GTN code (folder with module/transformer.py)")
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--tower", default="step")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--synthetic", action="store_true", help="tiny test model: skip the expected accuracy / shape")
    args = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import mi_io
    import online_acts
    kw = dict(expected=None, expected_arch=None) if args.synthetic else {}
    site = online_acts.OnlineSite(mi_io, "gtn", "FordA", args.layer, args.tower, input_root=args.input_root,
                                  data_dir=args.data_dir, code_dir=args.code_dir, device=args.device, **kw)
    site.prepare()
    gate_report(site, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
