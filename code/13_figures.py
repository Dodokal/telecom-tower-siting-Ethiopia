"""
13_figures.py
-----------------------------------------------------------------------------
Telecom tower siting, Ethiopia - Fig. S1 (predictor layers), Fig. 3 (predictor
importance), Fig. 4 (partial dependence and ICE), Fig. 9 (cross-model robustness),
Fig. 10 (regional greenfield shares by learner) and Fig. S8 (50-draw pseudo-absence
ensemble). The other figures are drawn by section S11 of 08_main_analysis.R.

Inputs
  RR_DIR : outputs of 10_robustness_refits.R (RR2, RR7, RR8 CSVs)
  RF_DIR : outputs of 12_refit_summaries.py (ensemble_*_1km.tif)
  SUIT   : headline LightGBM suitability raster (1 km), used as the land mask
  ADM1   : first-level boundaries (OCHA COD-AB v4, ET99 merged with Tigray)
  STACK  : rev_pred_stack_1km.tif of 08_main_analysis.R (21 predictors on the 1 km grid), optional 7th argument
  TAB    : result tables of 08_main_analysis.R (S5_*.csv, Table7_*.csv); the RF and XGBoost
           rasters 07_suitability_rf_1km.tif and 07_suitability_xgb_1km.tif must sit next to SUIT
Usage
  python 13_figures.py RR_DIR RF_DIR SUIT ADM1 OUT_DIR TAB [STACK]
-----------------------------------------------------------------------------
"""
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata

RR, RF, SUIT, ADM1, OUT, TAB = sys.argv[1:7]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})

def letter(ax, L, dx=-0.18, dy=1.02):
    ax.text(dx, dy, L, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")

AB = {"ETH_dist_to_road": "DRO", "ETH_builtup_2020": "BU", "ETH_tpi": "TPI", "ETH_dist_to_grid": "DGR", "ETH_slope": "SLP",
      "ETH_dist_to_airport": "DAIR", "ETH_nightlights_2023": "NLT", "ETH_dist_to_water": "DWAT", "ETH_elevation": "ELV",
      "ETH_tri": "TRI", "ETH_population": "POP", "ETH_precip_annual_mm": "PRCP", "ETH_aspect": "ASP",
      "ETH_dhs_electricity_access": "DHS_E", "ETH_dist_to_urban": "DURB", "ETH_dhs_internet_users": "DHS_I",
      "ETH_dist_to_primary_road": "DPR"}

# ---------------------------------------------------------------- Fig. 3
shp = pd.read_csv(os.path.join(RR, "RR8_shap_values_lightgbm.csv"))
fv = pd.read_csv(os.path.join(RR, "RR8_shap_feature_values_scaled.csv"))
pi = pd.read_csv(os.path.join(RR, "RR2_oof_permutation_importance.csv"))
feat = [c for c in shp.columns if c not in ("row_id", "label", "BIAS")]
# LightGBM returns contributions for the second factor level (pseudo-absence); flip them to the presence class
shp[feat] = -shp[feat]
ma = shp[feat].abs().mean(); share = (ma / ma.sum()).sort_values(ascending=False)
cont10 = [f for f in share.index if "_X" not in f][:10]

fig = plt.figure(figsize=(7.2, 6.6))
gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.55)
a, b, c, d = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
ys = np.arange(len(cont10))[::-1]
for m, mk, col, off, lab in [("LightGBM", "o", "#222222", 0.18, "LightGBM"), ("XGBoost", "s", "#4C78A8", 0.0, "XGBoost"),
                             ("RandomForest", "^", "#E45756", -0.18, "Random Forest")]:
    dd = pi[pi.model == m].set_index("predictor")
    a.errorbar(dd.loc[cont10, "auc_drop"], ys + off, xerr=dd.loc[cont10, "sd"], fmt=mk, color=col, ms=4.5, lw=0.8,
               capsize=0, label=lab, mfc=col if m == "LightGBM" else "white")
a.set_yticks(ys); a.set_yticklabels([AB[f] for f in cont10]); a.set_xlabel("Decrease in out-of-fold AUC")
a.set_title("Permutation importance (out-of-fold)", loc="left"); a.legend(loc="lower right", frameon=False, fontsize=8)
a.set_xlim(-0.003, 0.1)
top15 = share.index[:15]
b.barh(np.arange(15)[::-1], 100 * share.values[:15], color=["#222222" if "_X" not in f else "#9A9A9A" for f in top15], height=0.7)
b.set_yticks(np.arange(15)[::-1]); b.set_yticklabels([AB.get(f, f) for f in top15]); b.set_xlabel("Share of mean |SHAP| (%)")
b.set_title("SHAP importance (LightGBM)", loc="left")
rng = np.random.default_rng(1)
for k, f in enumerate(share.index[:10]):
    v = shp[f].values; r = rankdata(fv[f].values) / len(v)
    sc = c.scatter(v, (9 - k) + rng.uniform(-0.28, 0.28, len(v)), c=r, cmap="viridis", s=4, lw=0, rasterized=True)
c.axvline(0, color="#6B6B6B", lw=0.6)
c.set_yticks(np.arange(10)[::-1]); c.set_yticklabels([AB.get(f, f) for f in share.index[:10]]); c.set_xlabel("SHAP value (log-odds of presence)")
c.set_title("Per-record contributions", loc="left")
cb = fig.colorbar(sc, ax=c, pad=0.02, fraction=0.05); cb.set_ticks([0.02, 0.98]); cb.set_ticklabels(["low", "high"])
cb.set_label("Feature value")
cum = 100 * np.cumsum(share.values); rk = np.arange(1, len(cum) + 1)
cat = [i + 1 for i, f in enumerate(share.index) if "_X" in f]
d.axvspan(min(cat) - 0.5, max(cat) + 0.5, color="#E6E6E6", lw=0)
d.plot(rk, cum, "o-", color="#222222", ms=3, lw=1)
d.set_xlabel("Feature rank"); d.set_ylabel("Cumulative share of mean |SHAP| (%)"); d.set_ylim(0, 102)
d.set_title("Cumulative importance", loc="left"); d.text(np.mean(cat), 30, "categorical\nindicators", ha="center", fontsize=8)
for ax, L in zip([a, b, c, d], "abcd"): letter(ax, L, dx=-0.22)
fig.savefig(os.path.join(OUT, "Fig3_importance.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 4
ice = pd.read_csv(os.path.join(RR, "RR7_pdp_ice_lightgbm.csv")); rug = pd.read_csv(os.path.join(RR, "RR7_pdp_rug_values.csv"))
lab = {"ETH_dist_to_road": ("Distance to road (m)", True), "ETH_builtup_2020": ("Built-up surface (m² per 100 m cell)", False),
       "ETH_tpi": ("Topographic position index (m)", False), "ETH_dist_to_grid": ("Distance to medium-voltage grid (m)", True)}
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
for ax, f, L in zip(axs.flat, list(lab), "abcd"):
    piv = ice[ice.feature == f].pivot(index="row_id", columns="x", values="yhat"); xs = piv.columns.values
    for _, r in piv.iterrows(): ax.plot(xs, r.values, color="#9A9A9A", lw=0.3, alpha=0.12, rasterized=True)
    ax.plot(xs, piv.mean().values, color="black", lw=2)
    rg = rug[rug.feature == f]; inside = rg.value.between(xs.min(), xs.max())
    for cls, y, col in [(1, 1.035, "#B2182B"), (0, -0.035, "#2166AC")]:
        v = rg[(rg.label == cls) & inside].value
        ax.plot(v, np.full(len(v), y), "|", color=col, ms=6, mew=0.6, clip_on=False)
    if lab[f][1]: ax.set_xscale("symlog", linthresh=10)
    ax.set_xlabel(lab[f][0]); ax.set_ylim(-0.06, 1.06); ax.set_ylabel("Relative suitability score" if L in "ac" else "")
    letter(ax, L)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig4_PDP_ICE_lightgbm.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. S8
import rasterio, geopandas as gpd
def rd(p):
    with rasterio.open(p) as s: return s.read(1), s.bounds
mean, bnd = rd(os.path.join(RF, "ensemble_mean_1km.tif")); sd, _ = rd(os.path.join(RF, "ensemble_sd_1km.tif"))
fq, _ = rd(os.path.join(RF, "ensemble_greenfield_frequency_1km.tif")); land = np.isfinite(rd(SUIT)[0])
adm = gpd.read_file(ADM1).to_crs(32637); ext = [bnd.left, bnd.right, bnd.bottom, bnd.top]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0))
for ax, arr, cm, lb, vmax, L in [(axs[0], mean, "viridis", "Mean suitability score", 1.0, "a"),
                                 (axs[1], sd, "magma", "SD across draws", 0.3, "b"),
                                 (axs[2], fq, "cividis", "Share of draws greenfield", 1.0, "c")]:
    im = ax.imshow(np.where(land, arr, np.nan), extent=ext, cmap=cm, vmin=0, vmax=vmax, interpolation="nearest", rasterized=True)
    adm.boundary.plot(ax=ax, color="#F2F2F2", lw=0.5); adm.boundary.plot(ax=ax, color="#222222", lw=0.2)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_axis_off()
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.02, fraction=0.06, shrink=0.9)
    cb.set_label(lb); cb.set_ticks([0, vmax / 2, vmax])
    letter(ax, L, dx=-0.02, dy=0.98)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "FigS8_ensemble_maps.png")); plt.close(fig)
# ---------------------------------------------------------------- Fig. 9
rho = pd.read_csv(os.path.join(TAB, "S5_surface_spearman.csv")); ag = pd.read_csv(os.path.join(TAB, "S5_jenks_class_agreement.csv"))
nm = {"s_lgbm": "LightGBM", "s_rf": "RF", "s_xgb": "XGBoost", "s_mean": "Mean ens.", "MeanEns": "Mean ens.", "LightGBM": "LightGBM", "RF": "RF", "XGBoost": "XGBoost"}
order = ["LightGBM", "XGBoost", "RF", "Mean ens."]
M1 = pd.DataFrame(np.eye(4), index=order, columns=order); M2 = pd.DataFrame(np.nan, index=order, columns=order)
for _, r in rho.iterrows(): M1.loc[nm[r.a], nm[r.b]] = M1.loc[nm[r.b], nm[r.a]] = r.spearman_all_pixels
for _, r in ag.iterrows(): M2.loc[nm[r.a], nm[r.b]] = M2.loc[nm[r.b], nm[r.a]] = r.class_agreement_pct
Ls, b9 = rd(SUIT); Rs, _ = rd(SUIT.replace("07_suitability_1km", "07_suitability_rf_1km")); Xs, _ = rd(SUIT.replace("07_suitability_1km", "07_suitability_xgb_1km"))
sd9 = np.std(np.stack([Ls, Rs, Xs]).astype("float64"), axis=0, ddof=1)
fig = plt.figure(figsize=(7.2, 3.4)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.5, left=0.11, right=0.99, top=0.9, bottom=0.08)
axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
for ax, M, cm, lo, hi, fmt, lb in [(axs[0], M1, "Blues", 0.7, 1.0, "{:.2f}", "Spearman ρ"), (axs[1], M2, "Oranges", 30, 100, "{:.1f}", "Agreement (%)")]:
    im = ax.imshow(M.values, cmap=cm, vmin=lo, vmax=hi)
    for i in range(4):
        for j in range(4):
            v = M.values[i, j]
            if np.isfinite(v): ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8, color="white" if (v - lo) / (hi - lo) > 0.65 else "black")
    ax.set_xticks(range(4)); ax.set_yticks(range(4)); ax.set_xticklabels(order, rotation=35, ha="right"); ax.set_yticklabels(order); ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", pad=0.3, fraction=0.06); cb.set_label(lb)
e9 = [b9.left, b9.right, b9.bottom, b9.top]
im = axs[2].imshow(np.where(np.isfinite(Ls), sd9, np.nan), extent=e9, cmap="magma", vmin=0, vmax=0.4, interpolation="nearest", rasterized=True)
adm.boundary.plot(ax=axs[2], color="#BBBBBB", lw=0.3); axs[2].set_xlim(e9[0], e9[1]); axs[2].set_ylim(e9[2], e9[3]); axs[2].set_axis_off()
cb = fig.colorbar(im, ax=axs[2], orientation="horizontal", pad=0.03, fraction=0.06); cb.set_label("SD across learners"); cb.set_ticks([0, 0.2, 0.4])
fig.canvas.draw(); ytop = max(a.get_position().y1 for a in axs[:2]) + 0.03
for a, L in zip(axs, "abc"): fig.text(a.get_position().x0 - (0.1 if L != "c" else 0.0), ytop, L, fontsize=11, fontweight="bold", va="bottom")
fig.savefig(os.path.join(OUT, "Fig9_cross_model_robustness.png")); plt.close(fig)

# ---------------------------------------------------------------- Fig. 10
t7 = pd.read_csv(os.path.join(TAB, "Table7_regional_greenfield_all_models.csv"))
t7["lab"] = t7.region.where(t7.region != "Tigray", "Tigray†"); y = np.arange(len(t7))[::-1]
fig, ax = plt.subplots(figsize=(6.0, 4.6))
ax.hlines(y, t7.min_across_models, t7.max_across_models, color="#C8C8C8", lw=5, zorder=1)
for col, mk, c, lb in [("LightGBM", "o", "#222222", "LightGBM"), ("XGBoost", "s", "#4C78A8", "XGBoost"), ("RF", "^", "#E45756", "Random Forest"), ("MeanEns", "D", "#59A14F", "Mean ensemble")]:
    ax.scatter(t7[col], y, marker=mk, s=26, color=c, edgecolor="white", lw=0.4, zorder=3, label=lb)
ax.set_yticks(y); ax.set_yticklabels(t7.lab); ax.set_xlabel("Population in greenfield-priority cells (% of regional total)")
ax.set_xlim(0, 80); ax.legend(frameon=False, loc="lower right", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "Fig10_regional_share_by_model.png")); plt.close(fig)
# ---------------------------------------------------------------- Fig. S1
if len(sys.argv) > 7:
    from matplotlib.colors import ListedColormap
    with rasterio.open(sys.argv[7]) as st:
        AA = {dd: st.read(i + 1, masked=True).astype("float64").filled(np.nan) for i, dd in enumerate(st.descriptions)}; bb = st.bounds
    adm0 = adm.dissolve()
    eS = [bb.left, bb.right, bb.bottom, bb.top]
    LS = [("ETH_dist_to_road", "DRO: distance to road (km)", 1e-3), ("ETH_dist_to_primary_road", "DPR: distance to primary road (km)", 1e-3),
          ("ETH_dist_to_grid", "DGR: distance to MV grid (km)", 1e-3), ("ETH_dist_to_airport", "DAIR: distance to airport (km)", 1e-3),
          ("ETH_dist_to_urban", "DURB: distance to urban centre (km)", 1e-3), ("ETH_dist_to_water", "DWAT: distance to water (km)", 1e-3),
          ("ETH_builtup_2020", "BU: built-up surface (m² per 100 m cell)", 1), ("ETH_population", "POP: population (per 100 m cell)", 1),
          ("ETH_nightlights_2023", r"NLT: night-time lights (nW cm$^{-2}$ sr$^{-1}$)", 1), ("ETH_dhs_internet_users", "DHS_I: internet/mobile users (%)", 1),
          ("ETH_dhs_electricity_access", "DHS_E: electricity access (%)", 1), ("ETH_elevation", "ELV: elevation (m)", 1),
          ("ETH_slope", "SLP: slope (°)", 1), ("ETH_aspect", "ASP: aspect (°)", 1), ("ETH_tri", "TRI: terrain ruggedness (m)", 1),
          ("ETH_tpi", "TPI: topographic position (m)", 1), ("ETH_precip_annual_mm", "PRCP: annual precipitation (mm)", 1),
          ("ETH_landcover_2021", "LC: land cover (WorldCover class)", "cat"), ("ETH_smod_2020", "SMOD: settlement class", "cat"),
          ("ETH_protected_areas", "PA: protected area", "bin"), ("ETH_flood_binary", "FLOOD: flood zone", "bin")]
    def fmtS(v):
        av = abs(v); t = f"{v:,.0f}" if av >= 100 else f"{v:.1f}" if av >= 10 else f"{v:.2f}" if av >= 1 else f"{v:.3f}"
        return t.replace("-", "−")
    fig, axs = plt.subplots(7, 3, figsize=(7.2, 10.6))
    for ax, (k, t, f) in zip(axs.flat, LS):
        a = AA[k].copy()
        if f in ("cat", "bin"):
            cls = np.unique(a[np.isfinite(a)]).astype(int)
            cols = ["#F2E8CF", "#2C7FB8"] if f == "bin" else plt.get_cmap("tab10")(np.linspace(0, 1, 10))[:len(cls)]
            idx = np.full(a.shape, np.nan)
            for j, cc in enumerate(cls): idx[a == cc] = j
            im = ax.imshow(idx, extent=eS, cmap=ListedColormap(cols), vmin=-0.5, vmax=len(cls) - 0.5, interpolation="nearest", rasterized=True)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02, ticks=range(len(cls)))
            cb.ax.set_xticklabels([str(cc) for cc in cls], fontsize=7)
        else:
            a = a * f; lo, hi = np.nanquantile(a, [.02, .98])
            im = ax.imshow(a, extent=eS, cmap="magma", vmin=lo, vmax=hi, interpolation="nearest", rasterized=True)
            cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.06, pad=0.02)
            cb.set_ticks([lo, hi]); cb.ax.set_xticklabels([fmtS(lo), fmtS(hi)], fontsize=7)
        adm0.boundary.plot(ax=ax, color="#555555", lw=0.3)
        ax.set_xlim(eS[0], eS[1]); ax.set_ylim(eS[2], eS[3]); ax.set_axis_off(); ax.set_title(t, fontsize=8, loc="left")
    fig.tight_layout(h_pad=0.6, w_pad=0.6); fig.savefig(os.path.join(OUT, "FigS1_predictor_layers.png"), dpi=300); plt.close(fig)
print("figures written to", OUT)
