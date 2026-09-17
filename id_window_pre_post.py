#!/usr/bin/env python3
# =============================================================================
#  WINDOWED CUMULATIVE |dID|  vs  PRE- AND POST-SESSION ALIGNMENT
#  companion stage to id_pipeline_final.py · CABB corpus · `wo` condition
# =============================================================================
#
#  §3.2 of the main pipeline correlates the windowed cumulative |dID| with the
#  naming CHANGE score, deltaA = A_post - A_pre.  This script splits that change
#  score back into its two components and correlates each one separately, for
#  both behavioural measures:
#
#        naming  A_pre     naming  A_post
#        feature A_pre     feature A_post
#
#  Three windows (early / mid / late) x four outcomes = 12 partial correlations.
#
#  WHY THE TURN COUNT IS STILL PARTIALLED OUT
#  ------------------------------------------
#  `{w}_cum` is a SUM of per-turn |dID| over the turns that fall in the window,
#  so it grows with the number of turns in that window.  `{w}_n` is that turn
#  count.  Exactly as in §3.2, every cumulative result is reported with `{w}_n`
#  partialled out; the zero-order rho is printed beside it only so the size of
#  that mechanical component stays visible.  The partial is the rank-residual
#  partial Spearman of the main pipeline, evaluated on n - 3 df.
#
#  WHY PRE AND POST ARE NOT INTERCHANGEABLE
#  ----------------------------------------
#  A_post carries A_pre inside it: dyads that start aligned tend to end aligned.
#  A correlation with A_post therefore mixes "where the dyad ended up" with
#  "where it started".  The table adds one further column, `rho | turns, A_pre`,
#  which is A_post with BOTH the window turn count and the dyad's own baseline
#  partialled out (df = n - 4).  That column is the one to read if the question
#  is whether reorganisation predicts the endpoint over and above the baseline.
#
#  MULTIPLICITY
#  ------------
#  12 primary partials are reported.  Holm-adjusted p-values are given across
#  all 12, and separately within each behavioural measure (3 windows each).
#  Nothing is dropped on the basis of either; both are printed.
#
# -----------------------------------------------------------------------------
#  INPUTS
# -----------------------------------------------------------------------------
#  1  the windowed ID statistics produced by id_pipeline_final.py, either
#         <out>/id_final_per_dyad.csv        (preferred — carries `excluded`)
#     or  <out>/cache/win/<pair>.json        (the per-dyad cache)
#     Needed columns: file_id, {early,mid,late}_cum, {early,mid,late}_n.
#
#  2  the two behavioural summaries, each with PairCode, A_pre, A_post, deltaA:
#         behmetric/naming_convergence_deltaA/summary.csv
#         behmetric/feature_convergence_deltaA/summary.csv
#     Both are found automatically under --beh-root if not given explicitly;
#     a file is classified as naming or feature by its folder name.
#
#  Nothing here recomputes the intrinsic dimensionality.  Run the `windows`
#  stage of id_pipeline_final.py first (STRIDE 1 — every turn counted); this
#  script only reads what that stage cached.
#
# -----------------------------------------------------------------------------
#  USAGE
# -----------------------------------------------------------------------------
#      python3 id_window_pre_post.py                      # all defaults
#      python3 id_window_pre_post.py --root ~/mnt/drive-download-...
#      python3 id_window_pre_post.py \
#          --win-dir  .../id_final_out/cache/win \
#          --naming-csv  .../naming_convergence_deltaA/summary.csv \
#          --feature-csv .../feature_convergence_deltaA/summary.csv \
#          --out-dir  .../id_final_out
#
#  Outputs, under OUT_DIR:
#      id_window_pre_post_correlations.csv    one row per window x outcome
#      id_window_pre_post_report.txt          the printed report
#      Figure_S_windows_pre_post.{pdf,png}    forest plot (skipped w/o matplotlib)
# =============================================================================

import os, sys, glob, json, argparse, warnings
from math import lgamma, exp, log, sqrt

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ── defaults, matching id_pipeline_final.py ──────────────────────────────────
ROOT_DEFAULT = os.path.expanduser('~/mnt/drive-download-20260825T203535Z-1-001')

WINDOWS   = ['early', 'mid', 'late']
WIN_RANGE = {'early': '0-33 %', 'mid': '33-67 %', 'late': '67-100 %'}

# dyads whose stored embeddings do not match the adjacency matrix; identical to
# the fallback in id_pipeline_final.py.  Used only when id_final_per_dyad.csv
# (which carries its own `excluded` flag) is not available.
EXCLUDE_FALLBACK = {'013014', '097098', '127128', '153154'}


# =============================================================================
#  statistics — copied verbatim from id_pipeline_final.py, so that every number
#  here is produced by exactly the machinery that produced §3.2
# =============================================================================
def _betacf(a, b, x):
    MAXIT, EPS, FPMIN = 300, 3e-16, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < FPMIN: d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN: d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN: c = FPMIN
        d = 1.0 / d; de = d * c; h *= de
        if abs(de - 1.0) < EPS: break
    return h


def _betai(a, b, x):
    """Regularised incomplete beta function (Numerical Recipes)."""
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b)
             + a * log(x) + b * log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_sf2(t, df):
    """Two-sided Student-t p-value.  Matches scipy to 6+ significant figures."""
    t = float(abs(t))
    if df <= 0: return np.nan
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def rankdata(x):
    """Average ranks, ties handled as scipy does."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind='mergesort')
    r = np.empty(len(x), float)
    r[o] = np.arange(1, len(x) + 1)
    s = np.sort(x)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]: j += 1
        if j > i:
            r[o[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return r


def spearman(x, y):
    """rho and exact two-sided p from the t approximation, df = n - 2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y)
    rx, ry = rankdata(x[m]), rankdata(y[m])
    n = int(m.sum())
    r = float(np.corrcoef(rx, ry)[0, 1])
    if abs(r) >= 1.0: return r, 0.0, n
    t = r * sqrt((n - 2) / (1 - r * r))
    return r, t_sf2(t, n - 2), n


def fisher_ci(r, n, k=0, z=1.96):
    """Fisher CI; k = number of partialled covariates (se = 1/sqrt(n-k-3))."""
    se = 1.0 / sqrt(n - k - 3)
    zz = np.arctanh(np.clip(r, -0.999999, 0.999999))
    return float(np.tanh(zz - z * se)), float(np.tanh(zz + z * se))


def rank_residuals(y, z):
    """Ranks of y with the ranks of z linearly regressed out."""
    ry, rz = rankdata(y), rankdata(z)
    M = np.column_stack([np.ones(len(ry)), rz])
    return ry - M @ np.linalg.lstsq(M, ry, rcond=None)[0]


def partial_spearman(y, x, z):
    """Rank-residual partial Spearman, evaluated on n - 3 df."""
    y, x, z = (np.asarray(v, float) for v in (y, x, z))
    m = np.isfinite(y) & np.isfinite(x) & np.isfinite(z)
    y, x, z = y[m], x[m], z[m]
    n = len(y)
    ey, ex = rank_residuals(y, z), rank_residuals(x, z)
    r = float(np.corrcoef(ex, ey)[0, 1])
    t = r * sqrt((n - 3) / (1 - r * r))
    return r, t_sf2(t, n - 3), n


def partial_spearman_k(y, x, Z):
    """Partial Spearman with several covariates; Z is a list of arrays.
       df = n - 2 - k."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    Z = [np.asarray(z, float) for z in Z]
    m = np.isfinite(y) & np.isfinite(x)
    for z in Z:
        m &= np.isfinite(z)
    y, x, Z = y[m], x[m], [z[m] for z in Z]
    n, k = len(y), len(Z)
    M = np.column_stack([np.ones(n)] + [rankdata(z) for z in Z])
    res = lambda v: rankdata(v) - M @ np.linalg.lstsq(M, rankdata(v), rcond=None)[0]
    ey, ex = res(y), res(x)
    r = float(np.corrcoef(ex, ey)[0, 1])
    df = n - 2 - k
    return r, t_sf2(r * sqrt(df / (1 - r * r)), df), n, k


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, order preserved."""
    p = np.asarray(pvals, float)
    ok = np.isfinite(p)
    out = np.full(len(p), np.nan)
    idx = np.where(ok)[0]
    m = len(idx)
    if m == 0:
        return out
    order = idx[np.argsort(p[idx], kind='mergesort')]
    running = 0.0
    for rank, i in enumerate(order):
        adj = (m - rank) * p[i]
        running = max(running, adj)          # enforce monotonicity
        out[i] = min(1.0, running)
    return out


# =============================================================================
#  loading
# =============================================================================
def load_windows(win_dir, per_dyad_csv):
    """Per-dyad window statistics + the analytic-sample flag.
       Returns (DataFrame, source description)."""
    if per_dyad_csv and os.path.exists(per_dyad_csv):
        d = pd.read_csv(per_dyad_csv)
        src = per_dyad_csv
    else:
        files = sorted(glob.glob(os.path.join(win_dir, '*.json')))
        if not files:
            sys.exit(f'[no window statistics found]\n'
                     f'  looked for {per_dyad_csv}\n'
                     f'  and for    {os.path.join(win_dir, "*.json")}\n'
                     f'  run:  python3 id_pipeline_final.py windows   first')
        d = pd.DataFrame([json.load(open(p)) for p in files])
        src = f'{len(files)} cached window files in {win_dir}'

    d['file_id'] = d.file_id.astype(str).str.zfill(6)
    need = [f'{w}_{s}' for w in WINDOWS for s in ('cum', 'n')]
    missing = [c for c in need if c not in d.columns]
    if missing:
        sys.exit(f'[{src} is missing {missing}]')

    if 'excluded' not in d.columns:
        d['excluded'] = d.file_id.isin(EXCLUDE_FALLBACK)
    return d, src


def load_beh(path, label):
    """A behavioural summary: PairCode/file_id, A_pre, A_post, deltaA."""
    t = pd.read_csv(path)
    ic = ('PairCode' if 'PairCode' in t.columns
          else 'file_id' if 'file_id' in t.columns else None)
    if ic is None or 'A_pre' not in t.columns or 'A_post' not in t.columns:
        sys.exit(f'[{path} does not look like a {label} summary: '
                 f'needs PairCode/file_id, A_pre, A_post]')
    out = t[[ic, 'A_pre', 'A_post']].copy()
    out.columns = ['file_id', f'{label}_pre', f'{label}_post']
    out['file_id'] = out.file_id.astype(str).str.zfill(6)
    if 'deltaA' in t.columns:
        out[f'{label}_delta'] = t['deltaA'].values
    else:
        out[f'{label}_delta'] = out[f'{label}_post'] - out[f'{label}_pre']
    return out.dropna(subset=['file_id'])


def find_beh(beh_root, label, keys):
    """Locate a behavioural summary under beh_root by folder name."""
    hits = []
    for p in glob.glob(os.path.join(beh_root, '**', '*.csv'), recursive=True):
        low = p.lower()
        if not any(k in low for k in keys):
            continue
        try:
            head = pd.read_csv(p, nrows=5)
        except Exception:
            continue
        if {'A_pre', 'A_post'} <= set(head.columns):
            hits.append(p)
    if not hits:
        return None
    # prefer the shallowest path, then the one actually called summary.csv
    hits.sort(key=lambda p: (p.count(os.sep),
                             os.path.basename(p).lower() != 'summary.csv'))
    return hits[0]


# =============================================================================
#  the analysis
# =============================================================================
def analyse(a, outcomes):
    """One row per window x outcome.  `a` is the analytic sample."""
    rows = []
    for label, col in outcomes:
        for w in WINDOWS:
            cum, nturn = a[f'{w}_cum'], a[f'{w}_n']
            r0, p0, n0 = spearman(cum, a[col])
            r1, p1, nn = partial_spearman(a[col], cum, nturn)
            lo, hi = fisher_ci(r1, nn, k=1)
            row = {'outcome': label, 'window': w, 'range': WIN_RANGE[w], 'n': nn,
                   'rho_zero_order': r0, 'p_zero_order': p0,
                   'rho_partial_turns': r1, 'p_partial_turns': p1,
                   'ci_lo': lo, 'ci_hi': hi,
                   'rho_partial_turns_pre': np.nan,
                   'p_partial_turns_pre': np.nan}
            # a `_post` outcome additionally adjusted for its own baseline
            if label.endswith('_post'):
                pre = label.replace('_post', '_pre')
                if pre in a.columns:
                    r2, p2, _, _ = partial_spearman_k(a[col], cum, [nturn, a[pre]])
                    row['rho_partial_turns_pre'] = r2
                    row['p_partial_turns_pre'] = p2
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description='Windowed cumulative |dID| vs pre- and post-session '
                    'alignment, window turn count partialled out.')
    ap.add_argument('--root', default=ROOT_DEFAULT,
                    help='data root used by id_pipeline_final.py')
    ap.add_argument('--win-dir', default=None,
                    help='cache/win directory (default <root>/id_final_out/cache/win)')
    ap.add_argument('--per-dyad-csv', default=None,
                    help='id_final_per_dyad.csv (preferred over the cache)')
    ap.add_argument('--beh-root', default=None,
                    help='folder to search for the two summaries '
                         '(default <root>, then <root>/behmetric)')
    ap.add_argument('--naming-csv', default=None)
    ap.add_argument('--feature-csv', default=None)
    ap.add_argument('--out-dir', default=None,
                    help='default <root>/id_final_out')
    ap.add_argument('--no-figure', action='store_true')
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.root, 'id_final_out')
    win_dir = args.win_dir or os.path.join(out_dir, 'cache', 'win')
    per_dyad = args.per_dyad_csv or os.path.join(out_dir, 'id_final_per_dyad.csv')
    beh_root = args.beh_root or args.root

    d, src = load_windows(win_dir, per_dyad)

    naming_csv = args.naming_csv or find_beh(beh_root, 'naming',
                                             ('naming', 'name'))
    feature_csv = args.feature_csv or find_beh(beh_root, 'feature',
                                               ('feature', 'feat'))
    if naming_csv is None or feature_csv is None:
        sys.exit('[could not locate both behavioural summaries]\n'
                 f'  naming  -> {naming_csv}\n'
                 f'  feature -> {feature_csv}\n'
                 '  pass --naming-csv / --feature-csv, or point --beh-root at '
                 'the behmetric folder')

    naming = load_beh(naming_csv, 'naming')
    feature = load_beh(feature_csv, 'feature')
    d = d.merge(naming, on='file_id', how='left').merge(feature, on='file_id',
                                                        how='left')

    a = d[~d.excluded].reset_index(drop=True)          # the analytic sample

    outcomes = [('naming_pre', 'naming_pre'), ('naming_post', 'naming_post'),
                ('feature_pre', 'feature_pre'), ('feature_post', 'feature_post')]
    res = analyse(a, outcomes)

    # multiplicity, on the 12 primary partials
    res['p_holm_all12'] = holm(res.p_partial_turns.values)
    res['p_holm_within_measure'] = np.nan
    for label in res.outcome.unique():
        m = res.outcome == label
        res.loc[m, 'p_holm_within_measure'] = holm(res.loc[m, 'p_partial_turns'].values)

    # the change scores, for continuity with §3.2
    delta = analyse(a, [('naming_delta', 'naming_delta'),
                        ('feature_delta', 'feature_delta')])

    # ── report ───────────────────────────────────────────────────────────────
    L = []
    P = lambda s='': (L.append(s), print(s))

    star = lambda p: ' *' if p < .05 else (' †' if p < .10 else '')

    P('=' * 78)
    P('  WINDOWED CUMULATIVE |dID|  vs  PRE- AND POST-SESSION ALIGNMENT')
    P('=' * 78)
    P(f'  window statistics ....... {src}')
    P(f'  naming summary .......... {naming_csv}')
    P(f'  feature summary ......... {feature_csv}')
    P(f'  dyads loaded ............ {len(d)}   excluded {int(d.excluded.sum())}'
      f'  {sorted(d.file_id[d.excluded])}')
    P(f'  analytic sample ......... N = {len(a)}')
    P()
    P('  measure descriptives (analytic sample)')
    P(f'      {"variable":<16}{"M":>9}{"SD":>9}{"min":>9}{"max":>9}')
    for c in ['naming_pre', 'naming_post', 'naming_delta',
              'feature_pre', 'feature_post', 'feature_delta']:
        v = a[c].astype(float)
        P(f'      {c:<16}{v.mean():>9.3f}{v.std(ddof=1):>9.3f}'
          f'{v.min():>9.3f}{v.max():>9.3f}')
    P()
    P('  cumulative |dID| and window length')
    P(f'      {"window":<8}{"cum M":>9}{"cum SD":>9}{"turns M":>10}{"turns range":>16}')
    for w in WINDOWS:
        nn = a[f'{w}_n']
        rng = '%d-%d' % (int(nn.min()), int(nn.max()))
        P(f'      {w:<8}{a[f"{w}_cum"].mean():>9.2f}{a[f"{w}_cum"].std(ddof=1):>9.2f}'
          f'{nn.mean():>10.1f}{rng:>16}')
    P()
    P('  rho(cumulative |dID|, window turn count) — why the covariate is not optional')
    for w in WINDOWS:
        rc, pc, _ = spearman(a[f'{w}_cum'], a[f'{w}_n'])
        P(f'      {w:<8}rho = {rc:+.3f}   p = {pc:.3g}')
    P()

    for label, _ in outcomes:
        sub = res[res.outcome == label]
        P(f'  {label.upper().replace("_", " ")}')
        P(f'  {"window":<9}{"rho0":>8}{"p":>8}     {"rho | turns":>11}'
          f'{"95% CI":>18}{"p":>8}{"":>3}{"p Holm(12)":>11}')
        for _, r in sub.iterrows():
            P(f'  {r.window:<9}{r.rho_zero_order:+8.3f}{r.p_zero_order:8.3f}'
              f'     {r.rho_partial_turns:+11.3f}'
              f'   [{r.ci_lo:+.2f}, {r.ci_hi:+.2f}]{r.p_partial_turns:8.3f}'
              f'{star(r.p_partial_turns):<3}{r.p_holm_all12:11.3f}')
        if label.endswith('_post'):
            P('      same, with the dyad\'s own baseline partialled out too:')
            for _, r in sub.iterrows():
                P(f'      {r.window:<8} rho | turns, A_pre = '
                  f'{r.rho_partial_turns_pre:+.3f}   '
                  f'p = {r.p_partial_turns_pre:.3f}'
                  f'{star(r.p_partial_turns_pre)}')
        P()

    P('  for continuity with §3.2 — the change scores, same machinery')
    P(f'  {"outcome":<15}{"window":<8}{"rho | turns":>12}{"p":>9}')
    for _, r in delta.iterrows():
        P(f'  {r.outcome:<15}{r.window:<8}{r.rho_partial_turns:+12.3f}'
          f'{r.p_partial_turns:9.3f}{star(r.p_partial_turns)}')
    P()
    k = int((res.p_partial_turns < .05).sum())
    P(f'  {k}/12 primary partials significant at p < .05 uncorrected; '
      f'{int((res.p_holm_all12 < .05).sum())}/12 after Holm across all 12.')
    P(f'  largest |rho| = {res.rho_partial_turns.abs().max():.3f}  '
      f'({res.loc[res.rho_partial_turns.abs().idxmax(), "outcome"]}, '
      f'{res.loc[res.rho_partial_turns.abs().idxmax(), "window"]})')
    P('=' * 78)
    P('  * p < .05   † p < .10   (uncorrected)')

    os.makedirs(out_dir, exist_ok=True)
    full = pd.concat([res, delta], ignore_index=True)
    full.to_csv(os.path.join(out_dir, 'id_window_pre_post_correlations.csv'),
                index=False)
    open(os.path.join(out_dir, 'id_window_pre_post_report.txt'),
         'w').write('\n'.join(L))
    print('\nwritten to', out_dir)

    if not args.no_figure:
        make_figure(res, out_dir, len(a))


# =============================================================================
#  the figure — four forest panels, one per behavioural variable
# =============================================================================
def make_figure(res, out_dir, n):
    try:
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f'[figure skipped: matplotlib unavailable ({e})]')
        return

    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.size': 7, 'axes.labelsize': 7,
        'axes.titlesize': 7.5, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
        'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'legend.frameon': False, 'savefig.dpi': 600, 'figure.dpi': 160})
    C_REAL, C_CM, C_SEC, MUTED, LIGHT = '#1a1a1a', '#4f81bd', '#b8860b', '#6b6b6b', '#a8bcd4'

    order = ['naming_pre', 'naming_post', 'feature_pre', 'feature_post']
    titles = {'naming_pre': 'Naming  $A_{pre}$', 'naming_post': 'Naming  $A_{post}$',
              'feature_pre': 'Feature  $A_{pre}$', 'feature_post': 'Feature  $A_{post}$'}
    rows = [('late', 'Late'), ('mid', 'Mid'), ('early', 'Early')]

    fig, axes = plt.subplots(1, 4, figsize=(7.09, 2.35), sharex=True, sharey=True)
    fig.subplots_adjust(left=.075, right=.985, top=.78, bottom=.26, wspace=.18)

    for j, (ax, label) in enumerate(zip(axes, order)):
        sub = res[res.outcome == label].set_index('window')
        for i, (w, nice) in enumerate(rows):
            r = sub.loc[w]
            col = C_CM if r.p_partial_turns < .05 else (
                C_SEC if r.p_partial_turns < .10 else LIGHT)
            ax.plot([r.ci_lo, r.ci_hi], [i, i], color=col, lw=2.2,
                    solid_capstyle='round', zorder=2)
            ax.plot(r.rho_partial_turns, i, 'o', color=col, ms=5.5,
                    mec='white', mew=.8, zorder=3)
        ax.axvline(0, color=C_REAL, lw=.7, zorder=1)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([nice for _, nice in rows])
        # shared y: the row labels belong on the left-hand panel only
        ax.tick_params(axis='y', labelleft=(j == 0))
        ax.set_ylim(-.6, len(rows) - .4)
        ax.set_xlim(-.85, .85)
        ax.set_xticks([-.6, -.3, 0, .3, .6])
        ax.set_title(titles[label], pad=4)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
        for yb in [0.5, 1.5]:
            ax.axhline(yb, color='0.92', lw=.5, zorder=0)

    fig.text(.53, .075, 'Partial Spearman ρ with cumulative |ΔID|   '
             'window turn count controlled   (95 % CI)',
             ha='center', fontsize=6.8)
    fig.text(.075, .925, 'Windowed reorganisation against pre- and '
             f'post-session alignment (N = {n})',
             fontsize=7.2, style='italic', color='0.30')
    for ext in ('png', 'pdf'):
        fig.savefig(os.path.join(out_dir, f'Figure_S_windows_pre_post.{ext}'),
                    dpi=600, bbox_inches='tight')
    plt.close(fig)
    print('figure written')


if __name__ == '__main__':
    main()

# =============================================================================
#  NOTES
#    The partial is the rank-residual partial Spearman used throughout the main
#    pipeline: both variables are ranked, the ranks of the covariate are
#    linearly regressed out of each, and the correlation of the residuals is
#    tested on n - 3 df (n - 2 - k with k covariates).  The Fisher interval uses
#    se = 1 / sqrt(n - k - 3).
#    Holm (1979). A simple sequentially rejective multiple test procedure.
#      Scandinavian Journal of Statistics 6(2), 65-70.
# =============================================================================
