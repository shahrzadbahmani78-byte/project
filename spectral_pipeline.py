#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
SPECTRAL THERMODYNAMICS PIPELINE — Z-SCORE SPARSIFICATION
- Loads CSVs from INPUT_DIR
- Step 2: visualises weight distribution with Z-score threshold (replaces Gaussian fit)
- Step 3: prunes edges below Mean + Z_THRESHOLD * Std (replaces Q3 slice)
- Steps 4-11: full thermodynamic pipeline (graph, Laplacian, null models, metrics)
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import math
import json
import time
from pathlib import Path
from typing import Tuple, List, Dict, Optional
from contextlib import contextmanager

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from numpy.linalg import eigvalsh
import faulthandler
faulthandler.enable()

# =============================================================================
# CONFIGURATION
# =============================================================================
INPUT_DIR  = Path("./input_adj")
OUTPUT_DIR = Path("./output_zscore_thermo")

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_NULL_ER   = 10   # ER null samples
N_NULL_CM   = 30   # CM null samples
Z_THRESHOLD = 1.0  # Keep edges with weight > (mean + Z_THRESHOLD * std)

# =============================================================================
# HELPERS
# =============================================================================

def slug(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s).strip("_")

@contextmanager
def timer(label: str):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(f"[TIMER] {label}: {time.perf_counter()-t0:.3f}s", flush=True)

def save_fig(path: Path, dpi: int = 200):
    plt.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"[SAVED] {path}", flush=True)
    plt.close()

# =============================================================================
# STEP 1 — Load adjacency matrix
# =============================================================================

def load_adj_matrix(path: Path) -> Tuple[np.ndarray, List[str]]:
    df = pd.read_csv(path, index_col=0)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    A = df.to_numpy(dtype=float, copy=True)
    np.fill_diagonal(A, 0.0)
    A = 0.5 * (A + A.T)
    return A, list(map(str, df.index.tolist()))

# =============================================================================
# STEP 2 & 3 — Z-score distribution plot + pruning (replaces Gaussian fit + Q3 slice)
# =============================================================================

def apply_zscore_sparsification(
    A: np.ndarray, out_dir: Path, tag: str, threshold: float = 1.0
) -> np.ndarray:
    weights = A[np.triu_indices_from(A, k=1)]
    weights = weights[weights > 0]

    if len(weights) == 0:
        raise ValueError("No non-zero weights found in matrix.")

    mu     = float(np.mean(weights))
    sigma  = float(np.std(weights))
    cutoff = mu + threshold * sigma

    # Step 2: visualise weight distribution with threshold marker
    plt.figure(figsize=(8, 5))
    plt.hist(weights, bins=50, alpha=0.7, color="skyblue", edgecolor="black", density=True)
    plt.axvline(cutoff, color="red",   linestyle="--", label=f"Threshold (Z={threshold})")
    plt.axvline(mu,     color="black", linestyle=":",  label=f"Mean (μ={mu:.3f})")
    plt.title(f"Weight Distribution & Z-Score Pruning\n{tag}")
    plt.xlabel("Edge Weight")
    plt.ylabel("Density")
    plt.legend()
    save_fig(out_dir / "zscore_distribution.png")

    stats = {
        "mean":         mu,
        "std":          sigma,
        "threshold_z":  float(threshold),
        "cutoff_value": cutoff,
        "edges_before": int(len(weights)),
        "edges_after":  int(np.count_nonzero(np.triu(A.copy(), k=1) >= cutoff)),
    }
    with open(out_dir / "zscore_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    # Step 3: prune
    B = A.copy()
    B[B < cutoff] = 0.0
    np.fill_diagonal(B, 0.0)
    B = 0.5 * (B + B.T)

    print(
        f"Z-Score Pruning: kept {stats['edges_after']} / {stats['edges_before']} edges "
        f"(cutoff={cutoff:.4f})",
        flush=True,
    )
    np.savez_compressed(out_dir / "A_sparse.npz", A_sparse=B)
    return B

# =============================================================================
# STEP 4 — Graph + Laplacian
# =============================================================================

def graph_from_adj(A: np.ndarray) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(range(A.shape[0]))
    ii, jj = np.where(A > 0.0)
    for i, j in zip(ii, jj):
        if i < j:
            G.add_edge(i, j, weight=float(A[i, j]))
    return G

def combinatorial_laplacian(G: nx.Graph) -> np.ndarray:
    return nx.laplacian_matrix(G, weight="weight").astype(float).toarray()

# =============================================================================
# STEP 5 — τ grid
# =============================================================================

def tau_grid(L: np.ndarray, n: int = 40, lo_frac: float = 0.01, hi_frac: float = 5.0) -> np.ndarray:
    evals   = np.clip(np.sort(eigvalsh(L)), 0.0, None)
    pos     = evals[evals > 1e-12]
    lam_min = pos[0]    if pos.size  > 0 else 1e-3
    lam_max = float(evals[-1]) if evals.size > 0 else 1.0
    lo = max(lo_frac / max(lam_max, 1e-6), 1e-4)
    hi = max(hi_frac / max(lam_min, 1e-6), lo * 10.0)
    return np.logspace(np.log10(lo), np.log10(hi), n)

# =============================================================================
# STEP 6 — Spectral thermodynamic quantities
# =============================================================================

def spectral_quantities(evals: np.ndarray, taus: np.ndarray) -> Dict[str, np.ndarray]:
    evals = np.clip(np.asarray(evals, float), 0.0, None)
    taus  = np.asarray(taus, float)
    n     = evals.shape[0]
    logn  = math.log(max(n, 2))

    lam_mat = np.tile(evals[:, None], (1, taus.size))
    w  = np.exp(-lam_mat * taus[None, :])
    Z  = np.sum(w, axis=0)
    p  = w / np.maximum(Z[None, :], 1e-300)

    logp     = np.log(np.clip(p, 1e-300, None))
    S        = -np.sum(p * logp, axis=0)
    F        = -(np.log(np.clip(Z, 1e-300, None)) / np.maximum(taus, 1e-300))
    U        = np.sum(p * lam_mat, axis=0)
    W        = -(np.log(np.clip(Z / max(n, 2), 1e-300, None)) / np.maximum(taus, 1e-300))
    Q        = (S - logn) / np.maximum(taus, 1e-300)
    eta_eff  = 1.0 - np.abs(Q) / np.maximum(W, 1e-300)
    eta_norm = S / logn

    return {"S": S, "F": F, "U": U, "eta_eff": eta_eff, "eta_norm": eta_norm, "Z": Z}

# =============================================================================
# STEP 7 — ER null model
# =============================================================================

def er_null(A: np.ndarray, taus: np.ndarray, n_samples: int, seed: int = 1234) -> Dict:
    rng          = np.random.default_rng(seed)
    N            = A.shape[0]
    real_weights = A[np.triu_indices(N, k=1)]
    real_weights = real_weights[real_weights > 0]
    num_edges    = len(real_weights)
    if num_edges == 0 or N < 2:
        return {}
    T   = taus.size
    acc = {k: np.full((n_samples, T), np.nan) for k in ["S", "F", "U", "eta"]}
    for s in range(n_samples):
        print(f"  [ER] sample {s+1}/{n_samples}", flush=True)
        G        = nx.gnm_random_graph(N, num_edges, seed=int(rng.integers(0, 2**31 - 1)))
        shuffled = rng.permutation(real_weights)
        edges    = list(G.edges())
        if len(edges) != num_edges:
            continue
        for i, (u, v) in enumerate(edges):
            G[u][v]["weight"] = float(shuffled[i])
        L  = nx.laplacian_matrix(G, weight="weight").astype(float).toarray()
        ev = np.linalg.eigvalsh(L)
        r  = spectral_quantities(ev, taus)
        acc["S"][s]   = r["S"]
        acc["F"][s]   = r["F"]
        acc["U"][s]   = r["U"]
        acc["eta"][s] = r["eta_eff"]
    return {k: np.nanmean(v, 0) for k, v in acc.items()}

# =============================================================================
# STEP 8 — CM null model
# =============================================================================

def cm_null(A: np.ndarray, taus: np.ndarray, n_samples: int, seed: int = 4321) -> Dict:
    rng          = np.random.default_rng(seed)
    N            = A.shape[0]
    real_weights = A[np.triu_indices(N, k=1)]
    real_weights = real_weights[real_weights > 0]
    num_edges    = len(real_weights)
    if num_edges == 0 or N < 2:
        return {}
    G_base  = nx.from_numpy_array((A > 0).astype(float))
    n_swap  = max(1, 5 * num_edges)
    T       = taus.size
    acc = {k: np.full((n_samples, T), np.nan) for k in ["S", "F", "U", "eta"]}
    for s in range(n_samples):
        print(f"  [CM] sample {s+1}/{n_samples}", flush=True)
        G_cm = G_base.copy()
        try:
            nx.double_edge_swap(
                G_cm, nswap=n_swap, max_tries=n_swap * 20,
                seed=int(rng.integers(0, 2**31 - 1)),
            )
        except Exception:
            G_cm = G_base.copy()
        shuffled = rng.permutation(real_weights)
        edges    = list(G_cm.edges())
        if len(edges) != num_edges:
            continue
        for i, (u, v) in enumerate(edges):
            G_cm[u][v]["weight"] = float(shuffled[i])
        L  = nx.laplacian_matrix(G_cm, weight="weight").astype(float).toarray()
        ev = np.linalg.eigvalsh(L)
        r  = spectral_quantities(ev, taus)
        acc["S"][s]   = r["S"]
        acc["F"][s]   = r["F"]
        acc["U"][s]   = r["U"]
        acc["eta"][s] = r["eta_eff"]
    return {k: np.nanmean(v, 0) for k, v in acc.items()}

# =============================================================================
# STEP 9 — Overlay plots
# =============================================================================

def save_overlay_plots(taus, real, er, cm, out_dir: Path, tag: str):
    pairs = [
        ("S", "S (Entropy)",         "S"),
        ("F", "F (Free Energy)",     "F"),
        ("U", "U (Internal Energy)", "U"),
    ]
    for real_key, ylabel, null_key in pairs:
        plt.figure(figsize=(7, 4))
        plt.xscale("log")
        plt.grid(True, which="both", alpha=0.25, linestyle="--")
        plt.plot(taus, real[real_key], label=f"REAL {ylabel}", linewidth=2.5, zorder=3)
        if er:
            plt.plot(taus, er[null_key], label=f"ER mean {ylabel}",  linewidth=1.5, alpha=0.85, zorder=2)
        if cm:
            plt.plot(taus, cm[null_key], label=f"CM mean {ylabel}",  linewidth=1.5, alpha=0.5,  zorder=1)
        plt.xlabel("τ")
        plt.ylabel(ylabel)
        plt.title(f"{tag} — {ylabel}")
        plt.legend(frameon=False)
        plt.tight_layout()
        save_fig(out_dir / f"overlay_{null_key}.png")


def save_eta_combined(taus, real, er, cm, metrics, out_dir: Path, tag: str):
    plt.figure(figsize=(10, 5))
    plt.xscale("log")
    plt.grid(True, which="both", alpha=0.25, linestyle="--")

    plt.plot(taus, real["eta_eff"], label="REAL η_eff", linewidth=2.5, zorder=3)
    if er:
        plt.plot(taus, er.get("eta", []), label="ER mean η_eff",  linewidth=1.5, alpha=0.85, zorder=2)
    if cm:
        plt.plot(taus, cm.get("eta", []), label="CM mean η_eff",  linewidth=1.5, alpha=0.5,  zorder=1, linestyle="--")

    marker_styles = {
        "tau_peak":   ("red",    "τ_peak  — max structure"),
        "tau_knee":   ("green",  "τ_knee  — structure collapses"),
        "tau_window": ("orange", "τ_window — mid-scale ref"),
        "tau_late":   ("purple", "τ_late   — end of axis"),
    }
    for key, (color, label) in marker_styles.items():
        plt.axvline(
            metrics[key], color=color, linestyle=":", linewidth=1.8,
            label=f"{label} ({metrics[key]:.2e})",
        )

    plt.xlabel("τ")
    plt.ylabel("η_eff")
    plt.title(f"{tag} — η_eff (REAL vs ER vs CM) + timescales")
    plt.legend(frameon=False, fontsize=8.5, loc="best")
    plt.tight_layout()
    save_fig(out_dir / "overlay_eta.png")

# =============================================================================
# STEP 10 — Metrics helpers
# =============================================================================

def auc_log_tau(taus: np.ndarray, y: np.ndarray) -> float:
    return float(np.trapezoid(y, np.log(taus + 1e-15)))

def midscale_mask(taus: np.ndarray, tau_late: float, eps: float = 1e-4) -> np.ndarray:
    lo = (2.0 * eps) ** 0.5 * tau_late
    hi = 3.0 * (6.0 * eps) ** (1.0 / 3.0) * tau_late
    if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
        return (taus >= lo) & (taus <= hi)
    lt  = np.log(taus + 1e-15)
    cut = np.nanpercentile(lt, 10.0)
    return lt >= cut

def slope_in_window(lt, y, lo, hi):
    m = (lt >= lo) & (lt <= hi)
    if m.sum() < 3:
        return np.nan
    X = np.vstack([lt[m], np.ones(m.sum())]).T
    beta, *_ = np.linalg.lstsq(X, y[m], rcond=None)
    return float(beta[0])

def calculate_metrics(taus, real_eta, cm_eta) -> dict:
    tau_early  = float(taus[0])
    tau_late   = float(taus[-1])
    tau_window = (10 ** -1.5) * tau_late
    tau_peak   = float(taus[np.nanargmax(real_eta)])

    log_taus = np.log(taus + 1e-15)
    d_eta    = np.gradient(real_eta, log_taus)
    tau_knee = float(taus[np.nanargmin(d_eta)])

    eta_star_g = float(np.nanmax(real_eta))
    auc_g      = auc_log_tau(taus, real_eta)
    cm_star_g  = float(np.nanmax(cm_eta))
    cm_auc_g   = auc_log_tau(taus, cm_eta)

    mask     = midscale_mask(taus, tau_late)
    midscale = None
    if mask.sum() >= 3:
        tm, em, cm_m = taus[mask], real_eta[mask], cm_eta[mask]
        lt       = np.log(tm + 1e-15)
        lo, hi   = float(lt.min()), float(lt.max())
        w1, w2   = lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3
        midscale = {
            "eta_star":       float(np.nanmax(em)),
            "auc":            auc_log_tau(tm, em),
            "cm_eta_star":    float(np.nanmax(cm_m)),
            "cm_auc":         auc_log_tau(tm, cm_m),
            "delta_eta_star": float(np.nanmax(em)) - float(np.nanmax(cm_m)),
            "delta_auc":      auc_log_tau(tm, em) - auc_log_tau(tm, cm_m),
            "slope_early":    slope_in_window(lt, em, lo, w1),
            "slope_mid":      slope_in_window(lt, em, w1, w2),
            "slope_late":     slope_in_window(lt, em, w2, hi),
        }

    return {
        "tau_early":  tau_early,
        "tau_peak":   tau_peak,
        "tau_window": tau_window,
        "tau_knee":   tau_knee,
        "tau_late":   tau_late,
        "global": {
            "eta_star":       eta_star_g,
            "auc":            auc_g,
            "cm_eta_star":    cm_star_g,
            "cm_auc":         cm_auc_g,
            "delta_eta_star": eta_star_g - cm_star_g,
            "delta_auc":      auc_g - cm_auc_g,
        },
        "midscale": midscale,
    }

# =============================================================================
# STEP 11 — Export metrics
# =============================================================================

def export_metrics(metrics: dict, out_dir: Path):
    row = {
        "tau_early":  metrics["tau_early"],
        "tau_peak":   metrics["tau_peak"],
        "tau_window": metrics["tau_window"],
        "tau_knee":   metrics["tau_knee"],
        "tau_late":   metrics["tau_late"],
    }
    for k, v in metrics["global"].items():
        row[f"global_{k}"] = v
    if metrics["midscale"]:
        for k, v in metrics["midscale"].items():
            row[f"midscale_{k}"] = v
    pd.DataFrame([row]).to_csv(out_dir / "metrics_summary.csv", index=False)
    print(f"[SAVED] {out_dir / 'metrics_summary.csv'}", flush=True)

    with open(out_dir / "metrics_summary.txt", "w") as f:
        f.write("=" * 65 + "\n")
        f.write("THERMODYNAMIC METRICS SUMMARY (Z-score sparsification)\n")
        f.write("=" * 65 + "\n\n")
        f.write("TIMESCALES\n" + "-" * 65 + "\n")
        for k in ["tau_early", "tau_peak", "tau_window", "tau_knee", "tau_late"]:
            f.write(f"  {k:20s}: {metrics[k]:.6e}\n")
        f.write("\nGLOBAL METRICS\n" + "-" * 65 + "\n")
        for k, v in metrics["global"].items():
            f.write(f"  {k:30s}: {v:12.6f}\n")
        if metrics["midscale"]:
            f.write("\nMID-SCALE METRICS\n" + "-" * 65 + "\n")
            for k, v in metrics["midscale"].items():
                f.write(f"  {k:30s}: {v:12.6f}\n")
    print(f"[SAVED] {out_dir / 'metrics_summary.txt'}", flush=True)

# =============================================================================
# MAIN
# =============================================================================

def main():
    print("\n" + "=" * 70)
    print("SPECTRAL THERMODYNAMICS PIPELINE — Z-SCORE SPARSIFICATION")
    print("=" * 70 + "\n")

    csv_files = sorted(INPUT_DIR.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV file(s) in {INPUT_DIR}\n")
    if not csv_files:
        print("[ERROR] No CSV files found.")
        return

    for idx, csv_path in enumerate(csv_files, 1):
        print(f"\n{'='*70}")
        print(f"[{idx}/{len(csv_files)}] {csv_path.name}")
        print("=" * 70)

        out_dir = OUTPUT_DIR / slug(csv_path.stem)
        out_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Load
            A, labels = load_adj_matrix(csv_path)
            print(f"Matrix loaded: {A.shape[0]} nodes", flush=True)

            # 2 & 3. Z-score distribution plot + pruning
            A_sparse = apply_zscore_sparsification(A, out_dir, csv_path.stem, threshold=Z_THRESHOLD)

            # 4. Graph + Laplacian
            G = graph_from_adj(A_sparse)
            print(f"Sparse graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
            if G.number_of_edges() == 0:
                print("[SKIP] No edges remain after Z-score pruning.")
                continue
            L = combinatorial_laplacian(G)

            # 5. τ grid
            taus = tau_grid(L, n=40)

            # 6. Real thermodynamic quantities
            evals = np.linalg.eigvalsh(L)
            real  = spectral_quantities(evals, taus)
            real["taus"] = taus

            # 7 & 8. Null models
            print("\nRunning ER null model...")
            er = er_null(A_sparse, taus, n_samples=N_NULL_ER)
            print("\nRunning CM null model...")
            cm = cm_null(A_sparse, taus, n_samples=N_NULL_CM)

            # 9. Overlay plots
            save_overlay_plots(taus, real, er, cm, out_dir, csv_path.stem)

            # Save curves
            np.savez_compressed(
                out_dir / "curves.npz",
                taus          = taus,
                real_eta_eff  = real["eta_eff"],
                real_eta_norm = real["eta_norm"],
                real_S        = real["S"],
                real_F        = real["F"],
                real_U        = real["U"],
                er_eta        = er.get("eta", np.array([])),
                er_S          = er.get("S",   np.array([])),
                er_F          = er.get("F",   np.array([])),
                er_U          = er.get("U",   np.array([])),
                cm_eta        = cm.get("eta", np.array([])),
                cm_S          = cm.get("S",   np.array([])),
                cm_F          = cm.get("F",   np.array([])),
                cm_U          = cm.get("U",   np.array([])),
            )
            print(f"[SAVED] {out_dir / 'curves.npz'}")

            # 10 & 11. Metrics + exports
            cm_eta_arr = cm.get("eta", np.zeros_like(real["eta_eff"]))
            metrics    = calculate_metrics(taus, real["eta_eff"], cm_eta_arr)
            export_metrics(metrics, out_dir)
            save_eta_combined(taus, real, er, cm, metrics, out_dir, csv_path.stem)

            print(f"\n[DONE] All outputs saved to: {out_dir.resolve()}")

        except Exception as e:
            import traceback
            print(f"[ERROR] {csv_path.name}: {e}")
            traceback.print_exc()
            continue

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print(f"Outputs: {OUTPUT_DIR.resolve()}")
    print("=" * 70)


if __name__ == "__main__":
    main()
