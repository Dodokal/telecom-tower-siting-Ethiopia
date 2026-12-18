"""
11_grid_analyses.py
-----------------------------------------------------------------------------
Telecom tower siting, Ethiopia - analyses on the 1 km grid. Reads the outputs of
08_main_analysis.R (rev_grid_table.rds, CSVs) and 10_robustness_refits.R
(robustness/), and writes CSV tables to OUT.

Every quantity is recomputed from the R outputs; the script first checks that
it reproduces the headline greenfield area (109,630 cells) and the regional
greenfield shares of the regional table, and stops otherwise.

  PP01 mapping intensity by region and its relation to greenfield shares
  PP02 regional rankings that do not depend on mapped towers
  PP03 baselines and transformed scores in the priority formula
  PP04 reference set of the percentile and effect of the 5 km criterion
  PP05-PP09 equity: enrichment, conditional means, weighting strength,
       settlement classes, unbenchmarked DHS surfaces
  PP10-PP11 Ookla: matched comparison, decile AUCs with DeLong CIs
  PP12 corrected resampled t-tests and spatial block bootstrap
  PP13 nearest-neighbour distances of greenfield cells
  PP14 the 15 presences dropped for missing predictors
  PP15 covariate distributions at 100 m and 1 km
  PP16 overlap coefficients for the threshold grid
  PP17 bootstrap CIs of regional rank correlations
  PP18 common quantile classes across learners

Usage: set ETH_ROOT (folder with training_table.csv and results/) and, optionally,
PP_OUT (output folder), then run  python 11_grid_analyses.py
-----------------------------------------------------------------------------
"""
import os, numpy as np, pandas as pd, geopandas as gpd, rasterio, pyreadr
import statsmodels.api as sm
from scipy import ndimage, stats as st
from scipy.stats import rankdata, spearmanr
from scipy.spatial import cKDTree
from rasterio.warp import reproject, Resampling
from affine import Affine

U = os.environ.get("ETH_ROOT", "K:/ETH TOWERS/")
REV = U + "results/main_analysis/"
RR = U + "results/main_analysis/robustness/"
OUT = os.environ.get("PP_OUT", "grid_analyses")
os.makedirs(OUT, exist_ok=True)
def wcsv(df, name): df.to_csv(os.path.join(OUT, name), index=False); return df

# ---------------------------------------------------------------- inputs ----
G = list(pyreadr.read_r(REV + "rev_grid_table.rds").values())[0]
tt = pd.read_csv(U + "training_table.csv")
pa = pd.read_csv(U + "presence_absence.csv")
adm = gpd.read_file(U + "eth_admin_boundaries/eth_admin1_tigray_merged.shp").to_crs(32637)
a0 = gpd.read_file(U + "eth_admin_boundaries/eth_admin0.shp").to_crs(32637)
t6 = pd.read_csv(REV + "Table6_regional_debt_lightgbm.csv").set_index("region")
xs = np.sort(G.x.unique()); ys = np.sort(G.y.unique())[::-1]; nc, nr = len(xs), len(ys)
col = np.rint((G.x.values - xs[0]) / 1000).astype(int); row = np.rint((ys[0] - G.y.values) / 1000).astype(int)
TR = Affine(1000, 0, xs[0] - 500, 0, -1000, ys[0] + 500)
nat = G.s_lgbm.notna().values
popv = G["pop"].values; P = np.where(np.isfinite(popv), popv, 0.0)
reg = G.region.values
def to_grid(v):
    a = np.full((nr, nc), np.nan); a[row, col] = v; return a
def grid_index(x, y):
    c = np.floor((x - (xs[0] - 500)) / 1000).astype(int); r = np.floor(((ys[0] + 500) - y) / 1000).astype(int)
    lut = pd.Series(np.arange(len(G)), index=pd.MultiIndex.from_arrays([row, col]))
    return lut.reindex(pd.MultiIndex.from_arrays([r, c])).values
with rasterio.open(REV + "rev_pred_stack_1km.tif") as src:
    names = list(src.descriptions); A = src.read(masked=True).astype("float64").filled(np.nan)
S1K = {n: A[i][row, col] for i, n in enumerate(names)}; del A
with rasterio.open(U + "ETH_towers/ETH_ookla_mobile_tests_2019_2024_1km.tif") as src:   # 'tests' band, any grid
    ok_arr = src.read(1).astype("float64"); inv = ~src.transform
    cc_, rr_ = inv * (G.x.values, G.y.values); cc_ = np.floor(cc_).astype(int); rr_ = np.floor(rr_).astype(int)
    inside = (rr_ >= 0) & (rr_ < src.height) & (cc_ >= 0) & (cc_ < src.width)
tv = np.zeros(len(G)); tv[inside] = ok_arr[rr_[inside], cc_[inside]]
tests = np.nan_to_num(tv) > 0
assert tests[nat].sum() == 15168, tests[nat].sum()           # = Table S10 (cells with observed tests)
obs3 = ndimage.maximum_filter(np.nan_to_num(to_grid(tests.astype(float))), size=3, mode="constant", cval=0)[row, col] > 0
inh = nat & np.isfinite(popv) & (popv > 0)

# ---------------------------------------------------------------- helpers ----
def auc(obs, p):
    ok = np.isfinite(p); obs = np.asarray(obs)[ok]; p = np.asarray(p)[ok]
    n1 = (obs == 1).sum(); n0 = (obs == 0).sum()
    if n1 == 0 or n0 == 0: return np.nan
    r = rankdata(p); return (r[obs == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def delong_ci(obs, p):
    ok = np.isfinite(p); obs = np.asarray(obs)[ok]; p = np.asarray(p)[ok]
    x = p[obs == 1]; yv = p[obs == 0]; m, n = len(x), len(yv)
    if m < 2 or n < 2: return np.nan, np.nan, np.nan
    tz = rankdata(np.concatenate([x, yv])); tx = rankdata(x); ty = rankdata(yv)
    a = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    se = np.sqrt(np.var((tz[:m] - tx) / n, ddof=1) / m + np.var(1 - (tz[m:] - ty) / m, ddof=1) / n)
    return a, a - 1.96 * se, a + 1.96 * se
def spear(a, b):
    ok = np.isfinite(a) & np.isfinite(b); return spearmanr(a[ok], b[ok])[0]
def rescale_vec(v, lo=0.01, hi=0.99):
    q = np.nanquantile(v, [lo, hi]); return np.clip((v - q[0]) / (q[1] - q[0]), 0, 1)
def jac(a, b): return (a & b).sum() / (a | b).sum()
def overlap(a, b): return (a & b).sum() / min(a.sum(), b.sum())
def prio(s, pct=0.90, radius=5000, gapv=None, distv=None):
    gapv = G.gap.values if gapv is None else gapv
    distv = G.dist.values if distv is None else distv
    pri = s * G.demand.values * gapv
    thr = np.nanquantile(pri, pct)                         # = R quantile(type 7)
    green = (pri >= thr) & (distv >= radius)
    green = np.where(np.isnan(pri) | np.isnan(distv), False, green)
    return pri, green, thr
def regional_share(green):
    d = pd.DataFrame({"region": reg, "pop": P, "g": green}); d = d[pd.notna(d.region)]
    return d.groupby("region").apply(lambda x: 100 * x.loc[x.g, "pop"].sum() / x["pop"].sum())
def wq(v, w, q):
    o = np.argsort(v); cw = np.cumsum(w[o]); return v[o][np.searchsorted(cw, q * cw[-1])]

# --------------------------------------------- reproduce the headline result ----
pri0, green0, thr0 = prio(G.s_lgbm.values)
rs0 = regional_share(green0)
assert green0.sum() == 109630, green0.sum()
assert np.allclose(rs0.loc[t6.index].values, t6.greenfield_pop_pct.values, atol=1e-6)
print("headline reproduced: 109,630 greenfield cells; regional shares match Table 4")

# ---------------------------------------------------- PP01 mapping intensity ----
pres = pa[pa.label == 1]
pg = gpd.GeoDataFrame(pres, geometry=gpd.points_from_xy(pres.lon, pres.lat), crs=4326).to_crs(32637)
pj = gpd.sjoin(pg, adm[["adm1_name", "geometry"]], how="left", predicate="within")
pj["adm1_name"] = pj["adm1_name"].fillna("outside boundary")
Gr = G[G.region.notna()]
M = Gr.groupby("region").agg(area_km2=("cell", "size"), population=("pop", "sum"))
M = M.join(pj.groupby("adm1_name").size().rename("towers_mapped")) \
     .join(pj[pj.point_id.isin(tt.point_id)].groupby("adm1_name").size().rename("presences_modelled")).fillna(0)
far = (Gr.dist >= 5000)
M["pop_beyond_5km_of_mapped_tower_pct"] = Gr.assign(f=far).groupby("region").apply(lambda d: 100 * d.loc[d.f, "pop"].sum() / d["pop"].sum())
M["towers_per_1000km2"] = 1000 * M.towers_mapped / M.area_km2
M["towers_per_100k_pop"] = 1e5 * M.towers_mapped / M.population
M["greenfield_pop_pct"] = rs0
s9 = pd.read_csv(REV + "S9_regional_confirmed_gap.csv").set_index("region")
M = M.join(s9[["confirmed_gap_greenfield_pop_pct", "ookla_gap_greenfield_pop_pct"]])
wcsv(M.reset_index().rename(columns={"index": "region"}), "PP01_mapping_intensity_by_region.csv")
n_out = int((pj.adm1_name == "outside boundary").sum())

# ----------------------------------- PP02 rankings independent of mapped towers ----
# (i) gap from distance to the nearest cell with observed tests (no mapped-tower input at all)
dO = ndimage.distance_transform_edt(~to_grid(tests.astype(float)).astype(bool)) * 1000.0
dO = dO[row, col]
pri_O, green_O, _ = prio(G.s_lgbm.values, gapv=rescale_vec(np.where(nat, dO, np.nan)), distv=dO)
M["observed_test_gap_pop_pct"] = regional_share(green_O)
# (ii) suitability x demand only (no gap term): population share in the top decile
sd = np.where(nat, G.s_lgbm.values * G.demand.values, np.nan)
M["suitability_demand_topdecile_pop_pct"] = regional_share(np.nan_to_num(sd >= np.nanquantile(sd, 0.9)).astype(bool))
# (iii) mapping-density adjustment: residual of log greenfield share on log towers per 100k
X = sm.add_constant(np.log(M.towers_per_100k_pop)); fit_adj = sm.OLS(np.log(M.greenfield_pop_pct), X).fit()
M["greenfield_adjusted_for_mapping_intensity"] = fit_adj.resid
rows = []
for c in ["greenfield_pop_pct", "confirmed_gap_greenfield_pop_pct", "ookla_gap_greenfield_pop_pct",
          "observed_test_gap_pop_pct", "suitability_demand_topdecile_pop_pct", "greenfield_adjusted_for_mapping_intensity"]:
    r1, p1 = spearmanr(M[c], M.towers_per_100k_pop); r2, p2 = spearmanr(M[c], M.towers_per_1000km2)
    r3, _ = spearmanr(M[c], M.greenfield_pop_pct)
    top = M[c].sort_values(ascending=False).index
    rows.append(dict(ranking=c, rho_vs_towers_per_100k=r1, p_100k=p1, rho_vs_towers_per_1000km2=r2, p_1000km2=p2,
                     rho_vs_headline=r3, rank_central_ethiopia=int(list(top).index("Central Ethiopia") + 1),
                     rank_sidama=int(list(top).index("Sidama") + 1), top3="; ".join(top[:3])))
PP02 = wcsv(pd.DataFrame(rows), "PP02_alternative_regional_rankings.csv")
wcsv(M.reset_index().rename(columns={"index": "region"}), "PP01_mapping_intensity_by_region.csv")
print("mapping-intensity slope (log-log):", fit_adj.params.round(3).to_dict(), "R2", round(fit_adj.rsquared, 3))

# --------------------------------------------- PP03 baselines and transforms ----
oof = pd.read_csv(REV + "S1_oof_predictions.csv")
lg = oof[oof.model == "LightGBM"].sort_values("row_id"); y = tt.label.values; fold = lg.fold.values
assert np.allclose(lg.x.values, tt.x_proj.values)
def Xglm(dro, bu): return np.column_stack([np.ones(len(dro)), np.log1p(dro), bu])
Xtr = Xglm(tt.ETH_dist_to_road.values, tt.ETH_builtup_2020.values); mu = Xtr[:, 1:].mean(0); sdv = Xtr[:, 1:].std(0)
Z = lambda X_: np.column_stack([X_[:, 0], (X_[:, 1:] - mu) / sdv])
p_cv = np.full(len(y), np.nan)
for k in np.unique(fold):
    te = fold == k; p_cv[te] = sm.Logit(y[~te], Z(Xtr[~te])).fit(disp=0).predict(Z(Xtr[te]))
glm = sm.Logit(y, Z(Xtr)).fit(disp=0)
glm_cv = dict(auc_pooled=auc(y, p_cv), auc_fold_mean=np.mean([auc(y[fold == k], p_cv[fold == k]) for k in np.unique(fold)]))
s_glm = np.full(len(G), np.nan); okk = nat & np.isfinite(S1K["ETH_dist_to_road"]) & np.isfinite(S1K["ETH_builtup_2020"])
s_glm[okk] = glm.predict(Z(Xglm(S1K["ETH_dist_to_road"][okk], S1K["ETH_builtup_2020"][okk])))
lp = np.clip(lg.p.values, 1e-6, 1 - 1e-6)
cal = sm.Logit(y, sm.add_constant(np.log(lp / (1 - lp)))).fit(disp=0)
sl = np.clip(G.s_lgbm.values, 1e-6, 1 - 1e-6)
s_cal = np.where(nat, 1 / (1 + np.exp(-(cal.params[0] + cal.params[1] * np.log(sl / (1 - sl))))), np.nan)
s_rank = np.full(len(G), np.nan); s_rank[nat] = rankdata(G.s_lgbm.values[nat]) / nat.sum()
lpop = np.log1p(popv); qq = np.nanquantile(lpop[nat], [0.01, 0.99])
s_lpop = np.where(nat, np.clip((lpop - qq[0]) / (qq[1] - qq[0]), 0, 1), np.nan)
variants = {"LightGBM (headline)": G.s_lgbm.values, "XGBoost": G.s_xgb.values, "Random Forest": G.s_rf.values,
            "Mean ensemble": G.s_mean.values, "LightGBM, calibrated (Platt)": s_cal, "LightGBM, percentile rank": s_rank,
            "2-covariate GLM (DRO, BU)": s_glm, "log population": s_lpop, "constant (s = 1)": np.where(nat, 1.0, np.nan)}
def compare(name, s, extra=None):
    pri, gr, thr = prio(s); rs = regional_share(gr)
    d = dict(surface=name, greenfield_km2=int(gr.sum()), jaccard_vs_headline=jac(gr, green0), overlap_vs_headline=overlap(gr, green0),
             regional_rho_vs_headline=spearmanr(rs.loc[rs0.index], rs0)[0],
             rho_regional_vs_towers_per_100k=spearmanr(rs.loc[M.index], M.towers_per_100k_pop)[0],
             ookla_auc_score=(auc(tests[inh], s[inh]) if np.nanstd(s[inh]) > 0 else 0.5),
             ookla_auc_priority=auc(tests[inh], pri[inh]), greenfield_cells_with_tests_3x3_pct=100 * obs3[gr].mean(),
             first="; ".join(rs.sort_values(ascending=False).index[:2]))
    if extra: d.update(extra)
    return d, rs
rows, REG = [], {}
for nm_, s in variants.items():
    d, rs = compare(nm_, s); rows.append(d); REG[nm_] = rs
PP03 = wcsv(pd.DataFrame(rows), "PP03_baselines_and_transforms.csv")
wcsv(pd.DataFrame(REG).reset_index().rename(columns={"index": "region"}), "PP03_regional_shares_by_score.csv")
wcsv(pd.DataFrame([dict(model="2-covariate GLM (log1p DRO, BU)", **glm_cv,
                        coef_const=glm.params[0], coef_log1p_dro_std=glm.params[1], coef_bu_std=glm.params[2]),
                   dict(model="Platt calibration of LightGBM OOF", auc_pooled=np.nan, auc_fold_mean=np.nan,
                        coef_const=cal.params[0], coef_log1p_dro_std=cal.params[1], coef_bu_std=np.nan)]), "PP03_glm_and_platt.csv")

# ------------------------------------------------- PP04 reference set, 5 km ----
top_dec = np.isfinite(pri0) & (pri0 >= thr0)
far5 = nat & (G.dist.values >= 5000)
wcsv(pd.DataFrame([dict(reference_cells=int(np.isfinite(pri0).sum()), national_cells=int(nat.sum()),
                        threshold_q90=thr0, topdecile_cells=int(top_dec.sum()), greenfield_cells=int(green0.sum()),
                        greenfield_share_of_topdecile_pct=100 * green0.sum() / top_dec.sum(),
                        cells_beyond_5km_pct=100 * far5.sum() / nat.sum(),
                        pop_beyond_5km_pct=100 * P[far5].sum() / P[nat].sum(),
                        priority_exact_zero_pct=100 * np.mean(pri0[np.isfinite(pri0)] == 0))]), "PP04_priority_reference_set.csv")

# ------------------------------------------------------------- PP05-PP09 equity ----
inet, elec = G.inet.values, G.elec.values
def eqw_fun(i=inet, e=elec, w=0.5): return w * (1 - rescale_vec(i, .02, .98)) + (1 - w) * (1 - rescale_vec(e, .02, .98))
eqw = eqw_fun(); okb = nat & np.isfinite(pri0) & np.isfinite(eqw)
assert abs(spear(pri0, eqw) - (-0.2007)) < 5e-4
def enrich(sel, hg):
    o = P[okb & hg & sel].sum() / P[okb & hg].sum(); e = P[okb & sel].sum() / P[okb].sum(); return o, e, o / e
rows = []
for qn, qv in [("top quintile", 0.8), ("top decile", 0.9)]:
    for basis in ["population", "cells"]:
        t_ = wq(eqw[okb], P[okb], qv) if basis == "population" else np.nanquantile(eqw[okb], qv)
        hg = eqw >= t_
        for sn, sel in [("greenfield", green0), ("top-decile priority", top_dec)]:
            o, e, r = enrich(sel, hg)
            rows.append(dict(high_gap=qn, defined_by=basis, set=sn, high_gap_pop_share_pct=100 * P[okb & hg].sum() / P[okb].sum(),
                             observed_pct=100 * o, expected_pct=100 * e, enrichment_ratio=r))
PP05 = wcsv(pd.DataFrame(rows), "PP05_equity_enrichment.csv")
cls = np.full(len(G), -1); nz = okb & (pri0 > 0)
dq = np.nanquantile(pri0[nz], np.linspace(0, 1, 11))
cls[nz] = np.clip(np.searchsorted(dq, pri0[nz], side="right") - 1, 0, 9) + 1; cls[okb & (pri0 == 0)] = 0
D = pd.DataFrame({"cls": cls[okb], "gapv": eqw[okb], "popv": P[okb]})
PP06 = wcsv(D.groupby("cls").apply(lambda d: pd.Series({
    "cells": len(d), "mean_gap": d.gapv.mean(),
    "popweighted_mean_gap": np.average(d.gapv, weights=d.popv) if d.popv.sum() > 0 else np.nan,
    "pop_share_pct": 100 * d.popv.sum() / P[okb].sum()})).reset_index(), "PP06_equity_by_priority_class.csv")
hg_pop = eqw >= wq(eqw[okb], P[okb], 0.8)
def topdec(v): return okb & (v >= np.nanquantile(v[okb], 0.9))
un = topdec(pri0); rows = []
rp = np.full(len(G), np.nan); rp[okb] = rankdata(pri0[okb]) / okb.sum()
re_ = np.full(len(G), np.nan); re_[okb] = rankdata(eqw[okb]) / okb.sum()
combos = [(f"priority x equity^{a}", pri0 * eqw ** a) for a in [0, 0.5, 1, 2, 4]] + \
         [("mean of percentile ranks", (rp + re_) / 2), ("product of percentile ranks", rp * re_)]
for nm_, v in combos:
    td = topdec(v)
    rows.append(dict(combination=nm_, rho_with_priority=spear(pri0, v), jaccard_topdecile_vs_unweighted=jac(td, un),
                     high_gap_pop_captured_pct=100 * P[td & hg_pop].sum() / P[okb & hg_pop].sum(),
                     topdecile_pop_share_pct=100 * P[td].sum() / P[okb].sum()))
PP07 = wcsv(pd.DataFrame(rows), "PP07_equity_weighting_strength.csv")
smod = S1K["ETH_smod_2020"]
PP08 = wcsv(pd.DataFrame({"smod": smod[okb], "pri": pri0[okb], "gapv": eqw[okb], "popv": P[okb], "green": green0[okb]})
            .groupby("smod").apply(lambda d: pd.Series({
                "cells": len(d), "pop_share_pct": 100 * d.popv.sum() / P[okb].sum(), "mean_priority": d.pri.mean(),
                "mean_gap": d.gapv.mean(), "popweighted_gap": np.average(d.gapv, weights=d.popv) if d.popv.sum() > 0 else np.nan,
                "greenfield_cells_pct": 100 * d.green.mean()})).reset_index(), "PP08_equity_by_settlement_class.csv")
def to_1km(path):
    with rasterio.open(path) as src:
        dst = np.full((nr, nc), np.nan)
        reproject(src.read(1).astype("float64"), dst, src_transform=src.transform, src_crs=src.crs, src_nodata=src.nodata,
                  dst_transform=TR, dst_crs="EPSG:32637", dst_nodata=np.nan, resampling=Resampling.bilinear)
    return dst[row, col]
D24 = U + "DHS2024_surfaces/"
chk = to_1km(D24 + "ETH_dhs2024_internet_users_5km.tif"); assert np.nanmax(np.abs(chk - inet)) < 1e-6   # = R resample(bilinear)
eq_mo = eqw_fun(to_1km(D24 + "ETH_dhs2024_internet_users_5km_model_only.tif"), to_1km(D24 + "ETH_dhs2024_electricity_access_5km_model_only.tif"))
hg_mo = eq_mo >= wq(eq_mo[okb], P[okb], 0.8)
o, e, r = enrich(green0, hg_mo)
PP09 = wcsv(pd.DataFrame([dict(surfaces="benchmarked (headline)", rho_priority_vs_gap=spear(pri0, eqw), enrichment_greenfield_top20pop=enrich(green0, hg_pop)[2]),
                          dict(surfaces="model only (not benchmarked)", rho_priority_vs_gap=spear(pri0, eq_mo), enrichment_greenfield_top20pop=r,
                               rho_with_benchmarked_index=spear(eqw, eq_mo))]), "PP09_equity_unbenchmarked.csv")

# --------------------------------------------------------------- PP10-PP11 Ookla ----
ip = np.where(inh)[0]; rk = rankdata(popv[ip], method="ordinal"); dec = (np.floor((rk - 1) * 10 / len(ip)) + 1).astype(int)
bu = S1K["ETH_builtup_2020"][ip]; buq = np.zeros(len(ip), int); pos = np.isfinite(bu) & (bu > 0)
buq[pos] = (np.floor((rankdata(bu[pos], method="ordinal") - 1) * 5 / pos.sum()) + 1).astype(int)
df_ = pd.DataFrame({"st": dec * 10 + buq, "g": green0[ip], "t": tests[ip], "o3": obs3[ip]})
tab = df_.groupby(["st", "g"]).agg(n=("t", "size"), t=("t", "mean"), o3=("o3", "mean")).unstack("g")
w_g = tab[("n", True)].fillna(0); ok_st = tab[("n", False)].fillna(0) > 0
dem = G.demand.values[ip]; hd = dem >= np.nanmedian(dem[green0[ip]])
PP10 = wcsv(pd.DataFrame([
    dict(group="greenfield cells", n=int(green0[ip].sum()), tests_in_cell_pct=100 * tests[ip][green0[ip]].mean(), tests_3x3_pct=100 * obs3[ip][green0[ip]].mean()),
    dict(group="all other inhabited cells", n=int((~green0[ip]).sum()), tests_in_cell_pct=100 * tests[ip][~green0[ip]].mean(), tests_3x3_pct=100 * obs3[ip][~green0[ip]].mean()),
    dict(group="other cells, standardised to the greenfield population x built-up mix", n=int((~green0[ip]).sum()),
         tests_in_cell_pct=100 * np.nansum(w_g[ok_st] * tab[("t", False)][ok_st]) / w_g[ok_st].sum(),
         tests_3x3_pct=100 * np.nansum(w_g[ok_st] * tab[("o3", False)][ok_st]) / w_g[ok_st].sum()),
    dict(group="other cells with demand >= greenfield median", n=int((hd & ~green0[ip]).sum()),
         tests_in_cell_pct=100 * tests[ip][hd & ~green0[ip]].mean(), tests_3x3_pct=100 * obs3[ip][hd & ~green0[ip]].mean()),
    dict(group="share of all test-positive cells that are greenfield", n=int(tests[ip].sum()),
         tests_in_cell_pct=100 * tests[ip][green0[ip]].sum() / tests[ip].sum(), tests_3x3_pct=np.nan)]), "PP10_ookla_matched_comparison.csv")
preds = {"LightGBM suitability": G.s_lgbm.values, "log population": np.log1p(popv), "built-up surface": S1K["ETH_builtup_2020"],
         "night-time lights": S1K["ETH_nightlights_2023"], "-distance to road": -S1K["ETH_dist_to_road"]}
rows = []
for d_ in range(1, 11):
    ii = ip[dec == d_]
    for pn, pv in preds.items():
        a, lo, hi = delong_ci(tests[ii], pv[ii]); rows.append(dict(pop_decile=d_, predictor=pn, auc=a, ci_lo=lo, ci_hi=hi, n_cells_with_tests=int(tests[ii].sum())))
PP11 = wcsv(pd.DataFrame(rows), "PP11_ookla_auc_within_deciles.csv")

# ------------------------------------------------- PP12 corrected learner tests ----
pf = pd.read_csv(REV + "S2_metrics_per_fold.csv")
fa = pf[pf.rule == "fixed_0.5"].pivot(index="fold", columns="model", values="auc")
nte = np.array([(fold == k).sum() for k in sorted(np.unique(fold))]); ratio = np.mean(nte / (len(fold) - nte)); J = len(nte)
blk = gpd.read_file(REV + "S0_cv_blocks.gpkg").to_crs(32637).reset_index(drop=True); blk["bid"] = np.arange(len(blk))
ptsg = gpd.GeoDataFrame(tt[["point_id"]], geometry=gpd.points_from_xy(tt.x_proj, tt.y_proj), crs=32637)
bid = np.array(gpd.sjoin(ptsg, blk[["bid", "geometry"]], how="left", predicate="within").drop_duplicates("point_id").bid.values, float)
miss = np.isnan(bid)
if miss.any(): bid[miss] = gpd.sjoin_nearest(ptsg[miss], blk[["bid", "geometry"]], how="left").drop_duplicates("point_id").bid.values
OO = {m: oof[oof.model == m].sort_values("row_id").p.values for m in oof.model.unique()}
ub = np.unique(bid); ib = {b: np.where(bid == b)[0] for b in ub}
pairs = [("Stacked", "LightGBM"), ("Stacked", "RandomForest"), ("Stacked", "XGBoost"), ("Stacked", "MaxEnt"),
         ("LightGBM", "RandomForest"), ("LightGBM", "XGBoost"), ("LightGBM", "MaxEnt")]
rng = np.random.default_rng(2026); boot = {p_: [] for p_ in pairs}
for _ in range(2000):
    ii = np.concatenate([ib[b] for b in rng.choice(ub, len(ub), replace=True)])
    for a, b in pairs: boot[(a, b)].append(auc(y[ii], OO[a][ii]) - auc(y[ii], OO[b][ii]))
rows = []
for a, b in pairs:
    d = (fa[a] - fa[b]).values; m = d.mean(); se_c = np.sqrt((1 / J + ratio) * d.var(ddof=1)); tcrit = st.t.ppf(.975, J - 1)
    tost = lambda mg: max(st.t.sf((m + mg) / se_c, J - 1), st.t.cdf((m - mg) / se_c, J - 1))
    bb = np.array(boot[(a, b)])
    rows.append(dict(comparison=f"{a} vs {b}", mean_fold_diff=m, corrected_ci_lo=m - tcrit * se_c, corrected_ci_hi=m + tcrit * se_c,
                     corrected_t_p=2 * st.t.sf(abs(m / se_c), J - 1), corrected_tost_p_0_01=tost(0.01), corrected_tost_p_0_02=tost(0.02),
                     pooled_diff=auc(y, OO[a]) - auc(y, OO[b]), block_boot_ci_lo=np.quantile(bb, .025), block_boot_ci_hi=np.quantile(bb, .975),
                     block_boot_p=min(1, 2 * min((bb <= 0).mean(), (bb >= 0).mean())), n_blocks=len(ub), test_train_ratio=ratio))
PP12 = wcsv(pd.DataFrame(rows), "PP12_corrected_learner_comparisons.csv")
wcsv(pd.DataFrame([dict(model=m, auc_pooled=auc(y, OO[m])) for m in OO]), "PP12_pooled_auc.csv")

# -------------------------------------------------- PP13 NND, greenfield cells ----
kt = cKDTree(np.column_stack([tt.x_proj.values, tt.y_proj.values]))
def qsum(d, lab): return dict(set=lab, n=len(d), median_km=np.median(d) / 1e3, q25_km=np.quantile(d, .25) / 1e3, q75_km=np.quantile(d, .75) / 1e3,
                              q90_km=np.quantile(d, .9) / 1e3, q95_km=np.quantile(d, .95) / 1e3)
gi = np.where(green0)[0]; ai = np.where(nat)[0]
dg = kt.query(np.column_stack([G.x.values[gi], G.y.values[gi]]))[0]; da = kt.query(np.column_stack([G.x.values[ai], G.y.values[ai]]))[0]
nn_cv = np.concatenate([cKDTree(np.column_stack([tt.x_proj.values[fold != k], tt.y_proj.values[fold != k]]))
                        .query(np.column_stack([tt.x_proj.values[fold == k], tt.y_proj.values[fold == k]]))[0] for k in np.unique(fold)])
PP13 = wcsv(pd.DataFrame([qsum(dg, "greenfield cells"), qsum(da, "all national cells"), qsum(nn_cv, "spatial block CV test-to-train")]), "PP13_nnd_greenfield.csv")
share_beyond = 100 * np.mean(dg > np.quantile(nn_cv, .9))

# --------------------------------------------------- PP14 dropped presences ----
drop = pa[(pa.label == 1) & ~pa.point_id.isin(tt.point_id)].copy()
dgdf = gpd.GeoDataFrame(drop, geometry=gpd.points_from_xy(drop.lon, drop.lat), crs=4326).to_crs(32637)
border = a0.geometry.union_all()
dgdf["inside_national_boundary"] = dgdf.within(border); dgdf["distance_to_border_km"] = dgdf.geometry.distance(border.boundary) / 1000
dgdf = gpd.sjoin(dgdf, adm[["adm1_name", "geometry"]], how="left", predicate="within")
dgdf["nearest_region"] = [adm.iloc[adm.distance(g_).argmin()].adm1_name for g_ in dgdf.geometry]
ci = grid_index(dgdf.geometry.x.values, dgdf.geometry.y.values)
dgdf["layers_missing_at_1km"] = [sum(np.isnan(v[int(i)]) for v in S1K.values()) if np.isfinite(i) else 21 for i in ci]
PP14 = wcsv(pd.DataFrame(dgdf.drop(columns="geometry")[["point_id", "lon", "lat", "adm1_name", "nearest_region", "inside_national_boundary",
                                                         "distance_to_border_km", "layers_missing_at_1km"]]), "PP14_dropped_presences.csv")

# ------------------------------------------------------- PP15 covariate shift ----
tidx = grid_index(tt.x_proj.values, tt.y_proj.values).astype(int)
cont = [c for c in S1K if c in tt.columns and c not in ["ETH_landcover_2021", "ETH_smod_2020", "ETH_protected_areas", "ETH_flood_binary"]]
rows = []
for c in cont:
    v100 = tt[c].values; v1k = S1K[c][tidx]; vg = S1K[c][nat]; vg = vg[np.isfinite(vg)]
    rows.append(dict(predictor=c.replace("ETH_", ""), train_100m_median=np.median(v100), train_1km_median=np.nanmedian(v1k), grid_1km_median=np.median(vg),
                     train_100m_q90=np.quantile(v100, .9), train_1km_q90=np.nanquantile(v1k, .9), grid_1km_q90=np.quantile(vg, .9),
                     rho_100m_vs_1km_at_points=spear(v100, v1k), ks_100m_vs_1km_at_points=st.ks_2samp(v100, v1k[np.isfinite(v1k)]).statistic))
PP15 = wcsv(pd.DataFrame(rows), "PP15_covariate_shift_100m_1km.csv")
dro_pres = dict(at_100m=100 * np.mean(tt.ETH_dist_to_road.values[y == 1] <= 100), at_1km=100 * np.nanmean(S1K["ETH_dist_to_road"][tidx][y == 1] <= 100))
dwat_sentinel = dict(train_pct=100 * np.mean(tt.ETH_dist_to_water.values >= 4.6e6), grid_pct=100 * np.nanmean(S1K["ETH_dist_to_water"][nat] >= 4.6e6),
                     max_valid_train_km=tt.ETH_dist_to_water.values[tt.ETH_dist_to_water.values < 4.6e6].max() / 1000)

# ------------------------------------------------- PP16 threshold overlap ----
rows = []
for pq in [0.85, 0.90, 0.95]:
    for rd in [3000, 5000, 7000]:
        _, gr, _ = prio(G.s_lgbm.values, pq, rd); rs = regional_share(gr)
        rows.append(dict(percentile=pq, radius_km=rd / 1000, greenfield_km2=int(gr.sum()), greenfield_pct=100 * gr.sum() / nat.sum(),
                         jaccard=jac(gr, green0), overlap_coefficient=overlap(gr, green0), regional_rho=spearmanr(rs.loc[rs0.index], rs0)[0],
                         top5="; ".join(rs.sort_values(ascending=False).index[:5])))
PP16 = wcsv(pd.DataFrame(rows), "PP16_threshold_overlap.csv")

# -------------------------------------------- PP17 regional rho bootstrap ----
t7 = pd.read_csv(REV + "Table7_regional_greenfield_all_models.csv").set_index("region")
rng = np.random.default_rng(55); rows = []
for m in ["XGBoost", "RF", "MeanEns"]:
    b = []
    for _ in range(5000):
        ii = rng.choice(len(t7), len(t7), replace=True)
        if len(np.unique(ii)) >= 4: b.append(spearmanr(t7.LightGBM.values[ii], t7[m].values[ii])[0])
    rows.append(dict(model=m, rho=spearmanr(t7.LightGBM, t7[m])[0], boot_ci_lo=np.nanquantile(b, .025), boot_ci_hi=np.nanquantile(b, .975)))
PP17 = wcsv(pd.DataFrame(rows), "PP17_regional_rho_bootstrap.csv")
wcsv(t7.reset_index(), "PP17_regional_greenfield_four_surfaces.csv")

# ------------------------------------------- PP18 common quantile classes ----
def qclass(v):
    c = np.full(len(v), -1); ok = np.isfinite(v)
    c[ok] = (np.floor((rankdata(v[ok], method="average") - 0.5) * 5 / ok.sum())).astype(int) + 1; return c
QC = {m: qclass(G[s].values) for m, s in [("LightGBM", "s_lgbm"), ("XGBoost", "s_xgb"), ("RF", "s_rf"), ("MeanEns", "s_mean")]}
rows = [dict(a=a, b=b, quintile_agreement_pct=100 * np.mean(QC[a][nat] == QC[b][nat]))
        for i, a in enumerate(QC) for b in list(QC)[i + 1:]]
PP18 = wcsv(pd.DataFrame(rows), "PP18_common_quintile_agreement.csv")

print("PP01-PP18 written to", OUT)
SUMMARY = dict(n_outside=n_out, share_greenfield_beyond_cv90=share_beyond, dro_pres=dro_pres, dwat=dwat_sentinel,
               mapping_slope=fit_adj.params.to_dict(), mapping_r2=fit_adj.rsquared)
print(SUMMARY)
