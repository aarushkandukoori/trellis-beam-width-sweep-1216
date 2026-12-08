"""Toy beam width sweep for a bitshift trellis quantizer on synthetic Gaussian data.

Toy illustration only. Inspired by Gordon et al., MiSTiQ: MicroScaling Trellis
Quantization for Extreme KV Cache Compression (arXiv:2611.21216). That paper
combines trellis quantization with beam search. This script asks a narrow
question about a toy trellis of its own design: how wide must the beam be
before its distortion is close to an exhaustive Viterbi search, and does that
width grow with the number of trellis states?

Run from the repo root:  python3 src/run_demo.py
Needs only the Python 3 standard library. If matplotlib is installed it draws
the figure, otherwise a small built-in PNG writer draws the same figure.
"""

import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from trellis_toy import beam_mse, hash_values, scalar_1bit_mse, viterbi_mse  # noqa: E402

STATE_BITS = (6, 8, 10)   # toy trellis state sizes L (64, 256, 1024 states)
SEQ_LEN = 128             # elements per encoded sequence
N_SEQ = 16                # number of synthetic sequences
SEED = 1234
TOL = 0.01                # "close to Viterbi" means at most 1 percent excess MSE
OUT_DIR = os.path.join(os.path.dirname(HERE), "results")
STYLES = [("-", "o", "0.0"), ("--", "s", "0.35"), (":", "^", "0.55")]


def mean(vals):
    return sum(vals) / len(vals)


def make_data():
    """Synthetic data: N_SEQ sequences of i.i.d. standard Gaussian values, fixed seed."""
    rng = random.Random(SEED)
    return [[rng.gauss(0.0, 1.0) for _ in range(SEQ_LEN)] for _ in range(N_SEQ)]


def sweep(data):
    """For each state size, MSE at beam widths 1, 2, 4, ... up to all states."""
    res = {}
    for L in STATE_BITS:
        v = hash_values(L)
        n = 1 << L
        vit = mean([viterbi_mse(x, v, L, check=(i == 0)) for i, x in enumerate(data)])
        widths, mses = [], []
        b = 1
        while b < n:
            widths.append(b)
            mses.append(mean([beam_mse(x, v, L, b) for x in data]))
            b *= 2
        widths.append(n)   # a beam holding every state is exactly Viterbi
        mses.append(vit)
        within = next(w for w, m in zip(widths, mses) if m <= vit * (1.0 + TOL))
        res[L] = {"widths": widths, "mse": mses, "viterbi": vit, "within": within}

    # Self check: beam search that keeps all 2^L states must equal Viterbi.
    L0 = STATE_BITS[0]
    v0 = hash_values(L0)
    a = beam_mse(data[0], v0, L0, 1 << L0)
    b = viterbi_mse(data[0], v0, L0)
    if abs(a - b) > 1e-12 * max(1.0, b):
        raise RuntimeError("full-width beam does not match Viterbi")
    return res


def excess_pct(r):
    return [100.0 * (m / r["viterbi"] - 1.0) for m in r["mse"]]


def plot_matplotlib(res, scalar, rd, path):
    """Two panel figure with matplotlib (raises if matplotlib is unavailable)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 5.0), dpi=120)
    for (ls, mk, col), L in zip(STYLES, STATE_BITS):
        r = res[L]
        ax1.plot(r["widths"], r["mse"], linestyle=ls, marker=mk, color=col,
                 markersize=4, label="L = %d (%d states)" % (L, 1 << L))
        frac = [w / float(1 << L) for w in r["widths"]]
        ax2.plot(frac, excess_pct(r), linestyle=ls, marker=mk, color=col,
                 markersize=4, label="L = %d" % L)
    ax1.axhline(scalar, color="0.2", linestyle="-.", linewidth=1,
                label="scalar 1-bit Lloyd-Max")
    ax1.axhline(rd, color="0.5", linestyle=(0, (1, 3)), linewidth=1,
                label="Gaussian R(D) bound, 1 bit")
    ax1.set_xscale("log", base=2)
    ax1.set_xlabel("beam width B (states kept per step)", fontsize=8)
    ax1.set_ylabel("MSE per element", fontsize=8)
    ax1.set_title("Distortion vs beam width", fontsize=9)
    ax1.legend(fontsize=6.5, loc="upper right")
    ax2.axhline(100.0 * TOL, color="0.4", linestyle="-.", linewidth=1,
                label="%g%% excess" % (100.0 * TOL))
    ax2.set_xscale("log", base=2)
    ax2.set_xlabel("beam width as a fraction of states, B / 2^L", fontsize=8)
    ax2.set_ylabel("excess MSE over full Viterbi (%)", fontsize=8)
    ax2.set_title("Gap to exhaustive search", fontsize=9)
    ax2.legend(fontsize=6.5, loc="upper right")
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=7)
        ax.grid(True, color="0.85", linewidth=0.5)
    fig.suptitle("Toy bitshift trellis at 1 bit per element (synthetic Gaussian data)",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_fallback(res, scalar, rd, path):
    """Same two panels drawn by the standard library PNG writer."""
    from png_fallback import draw_figure
    s1, s2 = [], []
    for k, L in enumerate(STATE_BITS):
        r = res[L]
        xs = [math.log2(w) for w in r["widths"]]
        s1.append(("L=%d" % L, xs, r["mse"], k))
        s2.append(("L=%d" % L, [a - L for a in xs], excess_pct(r), k))
    p1 = {"title": "MSE VS BEAM WIDTH", "xlabel": "LOG2 BEAM WIDTH B",
          "ylabel": "MSE PER ELEMENT", "series": s1,
          "hlines": [("SCALAR 1-BIT", scalar), ("R(D) 1 BIT", rd)]}
    p2 = {"title": "GAP TO VITERBI", "xlabel": "LOG2 (B / 2^L)",
          "ylabel": "EXCESS MSE (%)", "series": s2,
          "hlines": [("1% EXCESS", 100.0 * TOL)]}
    draw_figure(path, "TOY BITSHIFT TRELLIS, 1 BIT PER ELEMENT (SYNTHETIC GAUSSIAN DATA)",
                [p1, p2])


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    data = make_data()
    scalar = scalar_1bit_mse(data)
    rd = 2.0 ** (-2.0 * 1.0)  # Gaussian distortion-rate bound D(R) = 2^(-2R), R = 1
    res = sweep(data)

    fig_path = os.path.join(OUT_DIR, "figure.png")
    try:
        plot_matplotlib(res, scalar, rd, fig_path)
        backend = "matplotlib"
    except Exception as exc:  # missing or broken matplotlib/numpy
        plot_fallback(res, scalar, rd, fig_path)
        backend = "built-in PNG writer (matplotlib unavailable: %s)" % type(exc).__name__

    mid = STATE_BITS[len(STATE_BITS) // 2]
    results = {
        "bits_per_element": 1.0,
        "seq_len": SEQ_LEN,
        "n_sequences": N_SEQ,
        "scalar_1bit_mse": round(scalar, 5),
        "rd_bound_1bit": round(rd, 5),
    }
    for L in STATE_BITS:
        results["viterbi_mse_L%d" % L] = round(res[L]["viterbi"], 5)
    results["greedy_mse_L%d" % mid] = round(res[mid]["mse"][0], 5)
    for L in STATE_BITS:
        results["beam_within_1pct_L%d" % L] = res[L]["within"]
    with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("Toy bitshift trellis at 1 bit per element on synthetic Gaussian data")
    print("  %d sequences of %d elements, seed %d" % (N_SEQ, SEQ_LEN, SEED))
    print("  scalar 1-bit Lloyd-Max MSE %.4f, Gaussian R(D) bound at 1 bit %.4f"
          % (scalar, rd))
    for L in STATE_BITS:
        r = res[L]
        n = 1 << L
        print("  L=%d (%d states): greedy %.4f, Viterbi %.4f, smallest B within %g%% "
              "of Viterbi = %d (%.3f of states)"
              % (L, n, r["mse"][0], r["viterbi"], 100.0 * TOL, r["within"],
                 r["within"] / float(n)))
        print("     B:   " + " ".join("%6d" % w for w in r["widths"]))
        print("     MSE: " + " ".join("%6.4f" % m for m in r["mse"]))
    print("  figure: results/figure.png (%s)" % backend)
    print("  numbers: results/results.json")
    print("  runtime %.1f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
