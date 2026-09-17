# project
## id_window_pre_post.py

Companion stage to `id_pipeline_final.py`. Correlates the windowed cumulative
|ΔID| (early / mid / late) with the **pre-** and **post-session** alignment
scores for both behavioural measures — naming and feature — instead of with the
change score `deltaA = A_post - A_pre` used in §3.2. The window turn count is
partialled out of every cumulative result, exactly as in the main pipeline, and
the `_post` outcomes are additionally reported with the dyad's own `A_pre`
partialled out.

Run the `windows` stage of the main pipeline first, then:

```
python3 id_window_pre_post.py --root <data root>
```

Inputs: the cached window statistics (`id_final_per_dyad.csv`, or
`cache/win/*.json`) and the two `summary.csv` files under `behmetric/`
(`naming_convergence_deltaA/`, `feature_convergence_deltaA/`), each carrying
`PairCode`, `A_pre`, `A_post`. Outputs a correlation table, a text report and a
four-panel forest plot.
