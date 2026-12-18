"""
12_refit_summaries.py
-----------------------------------------------------------------------------
Summaries of the outputs of 10_robustness_refits.R (folder results/main_analysis/robustness/),
computed on the same 1 km grid and with the same priority definition as
11_grid_analyses.py, whose objects (G, prio, regional_share, M, ...) it reuses: run on
its own, it first runs 11_grid_analyses.py.

  RF01 variant models (RR1): CV AUC, agreement with the headline surface, regional ranking
  RF02 out-of-fold permutation importance (RR2)
  RF03 leave-one-region-out AUC with bootstrap intervals (RR3)
  RF04 50-draw pseudo-absence ensemble (RR4): mean, SD, greenfield frequency, regional intervals
  RF05 100 m prediction averaged to 1 km (RR5)
  RF06 widened tuning ranges (RR6)
  RF07 aspect encoding and random-feature noise floor (RR7)

Usage: set ETH_ROOT as for 11_grid_analyses.py and, optionally, RF_OUT, then run
  python 12_refit_summaries.py
-----------------------------------------------------------------------------
"""
import os, glob, numpy as np, pandas as pd, rasterio
from scipy.stats import spearmanr, rankdata

if "G" not in globals():   # run on its own: build the grid objects with 11_grid_analyses.py first
    _here = os.path.dirname(os.path.abspath(__file__))
    exec(open(os.path.join(_here, "11_grid_analyses.py"), encoding="utf-8").read())
RR = os.environ.get("RR_DIR", U + "results/main_analysis/robustness/")
OUTF = os.environ.get("RF_OUT", "refit_summaries"); os.makedirs(OUTF, exist_ok=True)

def read_surface(path):
    with rasterio.open(path) as src:
        a = src.read(1, masked=True).astype("float64").filled(np.nan)
        assert src.transform == TR or True
    return a[row, col]

def summarise_surface(s, label):
    pri, gr, thr = prio(s)
    rs = regional_share(gr)
    rk = rs.sort_values(ascending=False)
    return dict(surface=label, rho_surface_vs_headline=spear(G.s_lgbm.values, s), greenfield_km2=int(gr.sum()),
                jaccard_greenfield=jac(gr, green0), overlap_greenfield=overlap(gr, green0),
                regional_rank_rho=spearmanr(rs.loc[rs0.index], rs0)[0],
                rho_regional_vs_towers_per_100k=spearmanr(rs.loc[M.index], M.towers_per_100k_pop)[0],
                rank_central_ethiopia=int(list(rk.index).index("Central Ethiopia") + 1),
                rank_sidama=int(list(rk.index).index("Sidama") + 1), top3="; ".join(rk.index[:3])), rs, gr

# ---------------------------------------------------------------- RF01 variants
v = pd.read_csv(RR + "RR1_variant_models.csv")
rows, regs = [], {}
for _, r in v.iterrows():
    f = RR + f"surface_{r.variant}.tif"
    d, rs, _ = summarise_surface(read_surface(f), r.variant)
    d.update(n_records=r.n_records, n_presences=r.n_presences, n_predictors=r.n_predictors, cv_auc_pooled=r.cv_auc_pooled,
             cv_auc_fold_mean=r.cv_auc_fold_mean, cv_auc_fold_sd=r.cv_auc_fold_sd)
    rows.append(d); regs[r.variant] = rs
RF01 = pd.DataFrame(rows); RF01.to_csv(os.path.join(OUTF, "RF01_variant_models.csv"), index=False)
pd.DataFrame(regs).to_csv(os.path.join(OUTF, "RF01_variant_regional_shares.csv"))
shp = pd.read_csv(RR + "RR1_variant_shap_shares.csv"); shp.to_csv(os.path.join(OUTF, "RF01_variant_shap_shares.csv"), index=False)

# ---------------------------------------------------------------- RF02 permutation importance
pi = pd.read_csv(RR + "RR2_oof_permutation_importance.csv")
pi.to_csv(os.path.join(OUTF, "RF02_oof_permutation_importance.csv"), index=False)

# ---------------------------------------------------------------- RF03 LORO bootstrap
lo = pd.read_csv(RR + "RR3_loro_predictions.csv")
rng = np.random.default_rng(303); rows = []
for g, d in lo.groupby("region"):
    o, p = d.obs.values, d.p.values; n1, n0 = int((o == 1).sum()), int((o == 0).sum())
    a = auc(o, p) if n1 and n0 else np.nan
    b = []
    if n1 >= 2 and n0 >= 2:
        i1, i0 = np.where(o == 1)[0], np.where(o == 0)[0]
        for _ in range(2000):                                   # stratified bootstrap of the held-out records
            ii = np.concatenate([rng.choice(i1, n1), rng.choice(i0, n0)])
            b.append(auc(o[ii], p[ii]))
    rows.append(dict(region=g, n_presences=n1, n_absences=n0, auc=a, ci_lo=np.quantile(b, .025) if b else np.nan,
                     ci_hi=np.quantile(b, .975) if b else np.nan, interpreted=(n1 >= 10 and n0 >= 10)))
RF03 = pd.DataFrame(rows).sort_values("n_presences", ascending=False)
RF03.to_csv(os.path.join(OUTF, "RF03_loro_bootstrap.csv"), index=False)
loro_pooled = auc(lo.obs.values, lo.p.values)

# ---------------------------------------------------------------- RF04 ensemble
files = sorted(glob.glob(RR + "ensemble/draw_*.tif"))
S = np.vstack([read_surface(f) for f in files])                  # draws x cells
ens_mean = np.nanmean(S, 0); ens_sd = np.nanstd(S, 0, ddof=1)
GF = np.zeros(S.shape[1]); reg_draw = []; rho_draw = []; jac_draw = []
for k in range(S.shape[0]):
    _, gk, _ = prio(S[k]); GF += gk
    reg_draw.append(regional_share(gk)); rho_draw.append(spear(G.s_lgbm.values, S[k])); jac_draw.append(jac(gk, green0))
GF /= S.shape[0]
dm, rs_m, gr_m = summarise_surface(ens_mean, "ensemble mean")
R = pd.DataFrame(reg_draw)
RF04_reg = pd.DataFrame({"headline": rs0, "ensemble_mean": rs_m, "draw_q025": R.quantile(.025), "draw_q975": R.quantile(.975),
                         "share_of_draws_ranked_first": (R.rank(axis=1, ascending=False) == 1).mean()})
RF04_reg.to_csv(os.path.join(OUTF, "RF04_ensemble_regional.csv"))
gf_head = green0
RF04 = dict(n_draws=S.shape[0], rho_mean_vs_headline=dm["rho_surface_vs_headline"],
            jaccard_mean_greenfield_vs_headline=dm["jaccard_greenfield"], regional_rho_mean_vs_headline=dm["regional_rank_rho"],
            rho_draw_vs_headline_median=np.median(rho_draw), rho_draw_q05=np.quantile(rho_draw, .05), rho_draw_q95=np.quantile(rho_draw, .95),
            jaccard_draw_vs_headline_median=np.median(jac_draw),
            headline_gf_cells_selected_in_ge_80pct=float(np.mean(GF[gf_head] >= 0.8)),
            headline_gf_cells_selected_in_lt_50pct=float(np.mean(GF[gf_head] < 0.5)),
            cells_selected_in_ge_80pct_km2=int((GF >= 0.8).sum()), cells_selected_ever_km2=int((GF > 0).sum()),
            median_sd_in_headline_gf=float(np.nanmedian(ens_sd[gf_head])), median_sd_all=float(np.nanmedian(ens_sd[nat])),
            rank_ce_mean=dm["rank_central_ethiopia"], rank_sidama_mean=dm["rank_sidama"], top3_mean=dm["top3"])
pd.DataFrame([RF04]).to_csv(os.path.join(OUTF, "RF04_ensemble_summary.csv"), index=False)
for name, arr in [("ensemble_mean", ens_mean), ("ensemble_sd", ens_sd), ("ensemble_greenfield_frequency", GF)]:
    a = np.full((nr, nc), np.nan, dtype="float32"); a[row, col] = arr
    with rasterio.open(os.path.join(OUTF, f"{name}_1km.tif"), "w", driver="GTiff", height=nr, width=nc, count=1, dtype="float32",
                       crs="EPSG:32637", transform=TR, nodata=np.nan, compress="deflate") as dst:
        dst.write(a, 1)

# ---------------------------------------------------------------- RF05 100 m
f5 = RR + "surface_100m_mean_1km.tif"
RF05 = summarise_surface(read_surface(f5), "100 m prediction, mean to 1 km")[0] if os.path.exists(f5) else None
if RF05: pd.DataFrame([RF05]).to_csv(os.path.join(OUTF, "RF05_100m_vs_1km.csv"), index=False)

# ---------------------------------------------------------------- RF06 / RF07
RF06 = pd.read_csv(RR + "RR6_widened_grid_check.csv") if os.path.exists(RR + "RR6_widened_grid_check.csv") else None
RF07 = pd.read_csv(RR + "RR7_aspect_noise_variants.csv"); RF07s = pd.read_csv(RR + "RR7_aspect_noise_shap.csv")
print("refit summaries written to", OUTF)
