"""Reproduce Figure 4 of Berry, Dumais & O'Brien (1994) for a book-titles matrix built by build_matrix.py.

Figure 4: rank-2 truncated SVD of the (unweighted) term-document matrix, A_2 = U_2 S_2 V_2^T.
Following Section 3 of the paper:
  term i      at (U_2[i,0] * s_1, U_2[i,1] * s_2)
  document j  at (V_2[j,0] * s_1, V_2[j,1] * s_2)
Terms and documents are drawn in the same plane.

With 5,013 terms and 13,455 titles, labelling every point (as the 16 x 17 paper example does) would be
unreadable, so every point is drawn and only the terms farthest from the origin (and one far-out title per direction) are labelled.
Panel (a) shows every point; panel (b) zooms on the dense region where most titles lie.

Usage:  python plot_figure4.py [--data DIR] [--name LABEL] [--out PNG] [--unscaled] [--labels-terms N] [--labels-docs N]
"""
import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from adjustText import adjust_text
from scipy.sparse.linalg import svds

ROOT = Path(__file__).parent
DATA, FIGS = ROOT / "data", ROOT / "figures"

# Reference palette (dataviz skill): categorical slots 1 and 2, text inks, chrome.
TERM, DOC = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def rank2_svd(A):
    """Two largest singular triplets, ordered s_1 >= s_2, with a deterministic sign convention."""
    U, s, Vt = svds(A, k=2)
    order = np.argsort(-s)
    U, s, V = U[:, order], s[order], Vt[order].T
    # Singular vectors are only defined up to sign: make the largest-magnitude entry of each column of U positive.
    signs = np.sign(U[np.abs(U).argmax(axis=0), [0, 1]])
    return U * signs, s, V * signs


def draw(ax, T, D, terms, titles, n_terms, n_docs, keep=None, lims=None):
    """Scatter all points; label the n_terms terms and n_docs titles farthest from the origin
    (only among points for which keep(P) is True, if given)."""
    ax.set_facecolor("white")
    ax.scatter(D[:, 0], D[:, 1], s=6, c=DOC, alpha=0.35, linewidths=0, label=f"Book titles ({len(titles):,})", zorder=2)
    ax.scatter(T[:, 0], T[:, 1], s=10, c=TERM, alpha=0.8, linewidths=0, label=f"Terms ({len(terms):,})", zorder=3)
    if lims is not None:  # set limits before placing labels so they stay inside the panel
        ax.set_xlim(lims[0][0], lims[1][0]); ax.set_ylim(lims[0][1], lims[1][1])
    texts = []
    for P, names, n, spread, style in (
            (T, terms, n_terms, False, dict(fontsize=9, color=INK, fontweight="bold")),
            (D, titles, n_docs, True, dict(fontsize=8.5, color=INK2, fontweight="bold"))):
        ok = keep(P) if keep else np.ones(len(P), bool)
        idx = np.flatnonzero(ok)
        if spread:  # one title per direction: farthest point in each of n angular sectors
            ang = np.arctan2(P[idx, 1], P[idx, 0])
            sector = np.digitize(ang, np.linspace(ang.min(), ang.max(), n + 1)[1:-1])
            r = np.hypot(*P[idx].T)
            idx = [idx[sector == b][np.argmax(r[sector == b])] for b in range(n) if np.any(sector == b)]
            idx = [i for i in idx if np.hypot(*P[i]) > 0.3 * r.max()]  # skip points buried at the origin
        else:
            idx = idx[np.argsort(-np.hypot(*P[idx].T))][:n]
        for i in idx:
            label = f"B{i + 1}" if spread else names[i]
            texts.append(ax.text(*P[i], label, zorder=5, clip_on=True, **style))
        if spread:
            labelled = list(idx)
    adjust_text(texts, ax=ax, ensure_inside_axes=True, expand=(1.3, 1.6), arrowprops=dict(arrowstyle="-", color=AXIS, lw=0.6))
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    for side in ax.spines.values():
        side.set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    return labelled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--unscaled", action="store_true", help="plot U_2 and V_2 without multiplying by the singular values")
    ap.add_argument("--data", type=Path, default=DATA, help="folder holding tdm.npz, terms.txt, documents.csv")
    ap.add_argument("--name", default="academic book titles", help="what the documents are, for the figure title")
    ap.add_argument("--out", type=Path, help="output PNG (default: figures/figure4[_unscaled].png)")
    ap.add_argument("--labels-terms", type=int, default=25)
    ap.add_argument("--labels-docs", type=int, default=7)
    args = ap.parse_args()

    A = sp.load_npz(args.data / "tdm.npz")
    terms = (args.data / "terms.txt").read_text().splitlines()
    titles = pd.read_csv(args.data / "documents.csv")["title"].astype(str).tolist()

    U, s, V = rank2_svd(A)
    T, D = (U, V) if args.unscaled else (U * s, V * s)

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(18, 10), dpi=150,
                                          gridspec_kw={"width_ratios": [1, 1.25]})
    scale = "" if args.unscaled else r" $\times\,\sigma$"

    # (a) Full extent: the few high-frequency terms that define the two factors.
    draw(ax_all, T, D, terms, titles, args.labels_terms, 0)
    ax_all.set_title("(a) All points", color=INK, fontsize=11, loc="left")

    # (b) Zoom on the region holding 99% of the titles.
    lo, hi = np.percentile(D, 0.5, axis=0), np.percentile(D, 99.5, axis=0)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    inside = lambda P: np.all((P >= lo) & (P <= hi), axis=1)
    labelled = draw(ax_zoom, T, D, terms, titles, args.labels_terms, args.labels_docs, inside, (lo, hi))
    ax_zoom.set_title(f"(b) Zoom on the dense region ({inside(D).mean():.1%} of titles)",
                      color=INK, fontsize=11, loc="left")
    ax_all.add_patch(plt.Rectangle(lo, *(hi - lo), fill=False, ec=INK2, lw=0.8, ls="--", zorder=6))

    for ax in (ax_all, ax_zoom):
        ax.set_xlabel(f"Dimension 1{scale}   ($\\sigma_1$ = {s[0]:.2f})", color=INK2)
        ax.set_ylabel(f"Dimension 2{scale}   ($\\sigma_2$ = {s[1]:.2f})", color=INK2)
    key = "\n".join(f"{f'B{j + 1}':<8}{textwrap.shorten(titles[j], width=95, placeholder='...')}" for j in labelled)
    fig.text(0.5, 0.01, "Labelled titles (column j of A is title Bj):\n" + key, fontsize=8.5, color=INK2,
             va="bottom", ha="left", family="monospace")
    ax_all.legend(loc="best", frameon=False, markerscale=2.5, labelcolor=INK2)
    fig.suptitle(f"Two-dimensional plot of terms and documents: {A.shape[0]:,} terms x {A.shape[1]:,} "
                 f"{args.name}, rank-2 SVD (cf. Fig. 4 of Berry, Dumais & O'Brien)",
                 color=INK, fontsize=12.5, x=0.01, ha="left")

    out = args.out or FIGS / ("figure4_unscaled.png" if args.unscaled else "figure4.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0, 0.05 + 0.017 * len(labelled), 1, 1))
    fig.savefig(out)
    print(f"sigma_1 = {s[0]:.4f}, sigma_2 = {s[1]:.4f}")
    print("terms at the extremes of dim 1:", [terms[i] for i in np.argsort(-T[:, 0])[:6]])
    print("terms at the extremes of dim 2 (+):", [terms[i] for i in np.argsort(-T[:, 1])[:6]])
    print("terms at the extremes of dim 2 (-):", [terms[i] for i in np.argsort(T[:, 1])[:6]])
    print(f"saved {out}")


if __name__ == "__main__":
    main()
