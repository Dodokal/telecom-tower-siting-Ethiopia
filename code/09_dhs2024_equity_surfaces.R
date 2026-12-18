# =============================================================================
# 09_dhs2024_equity_surfaces.R
# Ethiopia DHS 2024-25 -> 5 km surfaces of household electricity (main lighting source),
# internet use and mobile-phone ownership, for the equity index (Eq. 3).
#
# Runs LOCALLY only. Raw DHS files and cluster coordinates must not be shared
# (DHS terms of use). Everything written to OUT_SHARE is aggregated and safe to share.
#
# Needs the 1 km stack written by section S4 of 08_main_analysis.R.
# Run:  source("K:/ETH TOWERS/09_dhs2024_equity_surfaces.R")
# =============================================================================
suppressPackageStartupMessages({
  library(haven); library(data.table); library(sf); library(terra); library(ranger); library(blockCV)
})
sf_use_s2(FALSE)

## ---- CONFIG -----------------------------------------------------------------
ROOT      <- "K:/ETH TOWERS"
DHS_DIR   <- file.path(ROOT, "DHS")                            # folder with the unzipped DHS files
STACK_1KM <- file.path(ROOT, "results", "main_analysis", "rev_pred_stack_1km.tif")
ADM1_PATH <- file.path(ROOT, "eth_admin_boundaries", "eth_admin1_tigray_merged.shp")
OUT_SHARE <- file.path(ROOT, "DHS2024_surfaces")                # aggregated outputs (shareable)
OUT_PRIV  <- file.path(DHS_DIR, "private_do_not_share")         # cluster-level data (NOT shareable)
COVS <- c("ETH_population", "ETH_builtup_2020", "ETH_nightlights_2023", "ETH_dist_to_road",
          "ETH_dist_to_primary_road", "ETH_dist_to_urban", "ETH_dist_to_grid", "ETH_dist_to_airport",
          "ETH_elevation", "ETH_slope", "ETH_precip_annual_mm")
GRID_KM <- 5; BLOCK_M <- 50000; SEED <- 2024
## ----------------------------------------------------------------------------
for (d in c(OUT_SHARE, OUT_PRIV)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
say <- function(...) cat(format(Sys.time(), "%H:%M:%S "), sprintf(...), "\n")
find1 <- function(pat) {
  f <- list.files(DHS_DIR, pattern = pat, recursive = TRUE, full.names = TRUE, ignore.case = TRUE)
  if (!length(f)) stop("Not found in DHS_DIR: ", pat, "  -> unzip the DHS files there first.")
  f[1]
}
num  <- function(x) as.numeric(zap_labels(x))
yes  <- function(x, ok = 0:1) { v <- num(x); ifelse(v %in% ok, as.numeric(v == 1), NA_real_) }
wmean <- function(y, w) { k <- !is.na(y); if (!any(k)) NA_real_ else sum(w[k] * y[k]) / sum(w[k]) }

## ---- 1. read recodes (Stata) ---------------------------------------------------
hr <- read_dta(find1("^ETHR8.*\\.DTA$"), col_select = any_of(c("hv001", "hv005", "hv024", "hv025", "hv206", "hv262", "hv243a")))
ir <- read_dta(find1("^ETIR8.*\\.DTA$"), col_select = any_of(c("v001", "v005", "v024", "v025", "v169a", "v171a")))
mr <- read_dta(find1("^ETMR8.*\\.DTA$"), col_select = any_of(c("mv001", "mv005", "mv024", "mv025", "mv169a", "mv171a")))
say("read: %d households, %d women, %d men", nrow(hr), nrow(ir), nrow(mr))
need <- list(hr = c("hv206", "hv262", "hv243a"), ir = c("v171a"), mr = c("mv171a"))
for (n in names(need)) { miss <- setdiff(need[[n]], names(get(n)))
  if (length(miss)) stop(n, " recode lacks: ", paste(miss, collapse = ", "), " - send me names(", n, ")") }

# Electricity indicator = electricity is the household's main source of lighting (hv262 == 1).
# hv206 ("has electricity") also counts solar lanterns as electricity in DHS 2024-25 (3,884 of
# 6,290 solar-lantern households answered yes), which grid-related covariates cannot see.
light <- function(x) { v <- num(x); ifelse(v %in% c(1:14, 95, 96), as.numeric(v == 1), NA_real_) }
H <- data.table(clu = num(hr$hv001), w = num(hr$hv005) / 1e6, reg = as_factor(hr$hv024),
                elec = light(hr$hv262), elec_any = yes(hr$hv206), mob_hh = yes(hr$hv243a))
# internet use in the last 12 months: v171a == 1 (0 never, 2 before last 12 months, 3 yes-time unknown)
inet <- function(x) { v <- num(x); ifelse(v %in% 0:3, as.numeric(v == 1), NA_real_) }
P <- rbind(data.table(clu = num(ir$v001), w = num(ir$v005) / 1e6, reg = as_factor(ir$v024), sex = "women",
                      inet = inet(ir$v171a), mob_own = if ("v169a" %in% names(ir)) yes(ir$v169a) else NA_real_),
           data.table(clu = num(mr$mv001), w = num(mr$mv005) / 1e6, reg = as_factor(mr$mv024), sex = "men",
                      inet = inet(mr$mv171a), mob_own = if ("mv169a" %in% names(mr)) yes(mr$mv169a) else NA_real_))

## ---- 2. national and regional direct estimates (survey-weighted; shareable) ----
nat <- data.table(indicator = c("electricity main lighting source (hv262 = 1)", "has electricity incl. solar lanterns (hv206)",
                                 "household mobile phone (hv243a)",
                                 "internet use last 12 m, women (v171a)", "internet use last 12 m, men (mv171a)",
                                 "internet use last 12 m, women+men", "owns mobile phone, women", "owns mobile phone, men"),
                  percent = 100 * c(wmean(H$elec, H$w), wmean(H$elec_any, H$w), wmean(H$mob_hh, H$w),
                                    P[sex == "women", wmean(inet, w)], P[sex == "men", wmean(inet, w)], P[, wmean(inet, w)],
                                    P[sex == "women", wmean(mob_own, w)], P[sex == "men", wmean(mob_own, w)]))
fwrite(nat, file.path(OUT_SHARE, "DHS2024_national_direct_estimates.csv"))
print(nat)
regd <- merge(H[, .(elec = 100 * wmean(elec, w), elec_any = 100 * wmean(elec_any, w), mobile_hh = 100 * wmean(mob_hh, w), n_hh = .N), by = reg],
              P[, .(inet = 100 * wmean(inet, w), n_persons = .N), by = reg], by = "reg")
fwrite(regd, file.path(OUT_SHARE, "DHS2024_regional_direct_estimates.csv"))

## ---- 3. cluster indicators + GPS (PRIVATE) ---------------------------------------
cl <- merge(H[, .(elec = wmean(elec, w), mob_hh = wmean(mob_hh, w), n_hh = .N), by = clu],
            P[, .(inet = wmean(inet, w), n_p = sum(!is.na(inet))), by = clu], by = "clu", all = TRUE)
ge <- st_read(find1("^ETGE8.*\\.shp$"), quiet = TRUE)
ge <- ge[!(ge$LATNUM == 0 & ge$LONGNUM == 0) & !is.na(ge$LATNUM), c("DHSCLUST", "URBAN_RURA")]
ge <- merge(ge, cl, by.x = "DHSCLUST", by.y = "clu")
ge <- st_transform(ge, 32637)
say("clusters with GPS and data: %d (urban %d, rural %d)", nrow(ge), sum(ge$URBAN_RURA == "U"), sum(ge$URBAN_RURA == "R"))

## ---- 4. covariates: mean within the DHS displacement buffer (2 km urban, 5 km rural) ----
s1k <- rast(STACK_1KM)
miss <- setdiff(COVS, names(s1k)); if (length(miss)) stop("stack lacks: ", paste(miss, collapse = ", "))
s1k <- s1k[[COVS]]
buf <- st_buffer(ge, ifelse(ge$URBAN_RURA == "U", 2000, 5000))
X <- terra::extract(s1k, vect(buf), fun = mean, na.rm = TRUE)[, -1]
xy <- st_coordinates(ge)
D <- data.table(as.data.frame(st_drop_geometry(ge)), X, x = xy[, 1], y = xy[, 2])
fwrite(D, file.path(OUT_PRIV, "DHS2024_cluster_indicators_with_covariates_PRIVATE.csv"))

## ---- 5. covariate model (random forest + coordinates) with spatial CV -------------
grid5 <- aggregate(s1k, fact = GRID_KM, fun = "mean", na.rm = TRUE)
G5 <- as.data.frame(grid5, cells = TRUE, na.rm = FALSE); xy5 <- xyFromCell(grid5, G5$cell)
G5$x <- xy5[, 1]; G5$y <- xy5[, 2]; ok5 <- complete.cases(G5[, c(COVS, "x", "y")])
feats <- c(COVS, "x", "y")
fit_surface <- function(target, wcol) {
  d <- D[!is.na(get(target)) & complete.cases(D[, ..feats])]
  f <- as.formula(paste(target, "~", paste(feats, collapse = " + ")))
  pts <- st_as_sf(d, coords = c("x", "y"), crs = 32637, remove = FALSE)
  set.seed(SEED)
  cv <- cv_spatial(x = pts, size = BLOCK_M, k = 10, selection = "random", iteration = 50,
                   progress = FALSE, plot = FALSE, report = FALSE, seed = SEED)
  pred <- rep(NA_real_, nrow(d))
  for (k in 1:10) {
    tr <- cv$folds_ids != k
    m <- ranger(f, data = d[tr], case.weights = d[[wcol]][tr], num.trees = 1000, seed = SEED)
    pred[!tr] <- predict(m, d[!tr])$predictions
  }
  obs <- d[[target]]; wt <- d[[wcol]]
  met <- data.table(indicator = target, n_clusters = nrow(d),
                    rmse = sqrt(sum(wt * (obs - pred)^2) / sum(wt)),
                    r2 = 1 - sum(wt * (obs - pred)^2) / sum(wt * (obs - wmean(obs, wt))^2),
                    spearman = cor(obs, pred, method = "spearman"))
  m <- ranger(f, data = d, case.weights = d[[wcol]], num.trees = 1000, seed = SEED, importance = "permutation")
  r <- rast(grid5[[1]]); values(r) <- NA
  r[G5$cell[ok5]] <- pmin(pmax(predict(m, G5[ok5, feats])$predictions, 0), 1)
  names(r) <- target
  list(r = r, met = met, imp = data.table(indicator = target, covariate = names(m$variable.importance),
                                          importance = m$variable.importance))
}
say("fitting surfaces (spatial 10-fold CV, %d km blocks)...", BLOCK_M / 1000)
res <- list(inet = fit_surface("inet", "n_p"), elec = fit_surface("elec", "n_hh"), mob_hh = fit_surface("mob_hh", "n_hh"))
met <- rbindlist(lapply(res, `[[`, "met")); print(met)
fwrite(met, file.path(OUT_SHARE, "DHS2024_surface_spatialCV_metrics.csv"))
fwrite(rbindlist(lapply(res, `[[`, "imp")), file.path(OUT_SHARE, "DHS2024_surface_covariate_importance.csv"))

## ---- 6. benchmark each region to the survey's direct estimate (logit shift) ----------
# The covariate model reproduces within-region patterns but shrinks regional levels towards the
# national mean. Standard small-area benchmarking: shift each region's surface on the logit scale so
# that its population-weighted mean equals the survey-weighted direct regional estimate.
adm <- st_transform(st_read(ADM1_PATH, quiet = TRUE), 32637)
adm$rid <- seq_len(nrow(adm))
reg5 <- rasterize(vect(adm), grid5, field = "rid")
rv <- values(reg5, mat = FALSE); pop5 <- grid5[["ETH_population"]]; popv <- values(pop5, mat = FALSE)
key <- function(x) { x <- tolower(trimws(as.character(x))); x[x == "gambella"] <- "gambela"; x }
regd[, key := key(reg)]; adm$key <- key(adm$adm1_name)
miss <- setdiff(adm$key, regd$key); if (length(miss)) stop("no survey estimate for: ", paste(miss, collapse = ", "))
col_direct <- c(inet = "inet", elec = "elec", mob_hh = "mobile_hh")
clamp_p <- function(p) pmin(pmax(p, 0.001), 0.999)
bench <- list()
for (k in names(res)) {
  v <- values(res[[k]]$r, mat = FALSE); v0 <- v
  for (r in adm$rid) {
    idx <- which(rv == r & !is.na(v) & !is.na(popv) & popv > 0)
    if (!length(idx)) next
    tgt <- clamp_p(regd[key == adm$key[r], get(col_direct[[k]])] / 100)
    w <- popv[idx]; lp <- qlogis(clamp_p(v[idx]))
    f <- function(d) sum(w * plogis(lp + d)) / sum(w) - tgt
    d <- uniroot(f, c(-20, 20), tol = 1e-8)$root
    v[idx] <- plogis(lp + d)
    bench[[length(bench) + 1]] <- data.table(indicator = k, region = adm$adm1_name[r],
      survey_direct = round(100 * tgt, 1), model_before = round(100 * sum(w * v0[idx]) / sum(w), 1),
      after_benchmark = round(100 * sum(w * v[idx]) / sum(w), 1), logit_shift = round(d, 3))
  }
  res[[k]]$r_model <- res[[k]]$r; values(res[[k]]$r) <- v
}
bench <- rbindlist(bench); print(bench)
fwrite(bench, file.path(OUT_SHARE, "DHS2024_benchmarking_by_region.csv"))

## ---- 7. write surfaces + quicklooks (all shareable) ---------------------------------
out_names <- c(inet = "ETH_dhs2024_internet_users_5km.tif", elec = "ETH_dhs2024_electricity_access_5km.tif",
               mob_hh = "ETH_dhs2024_mobile_phone_hh_5km.tif")
for (k in names(res)) {
  writeRaster(res[[k]]$r, file.path(OUT_SHARE, out_names[[k]]), overwrite = TRUE, gdal = "COMPRESS=DEFLATE")
  writeRaster(res[[k]]$r_model, file.path(OUT_SHARE, sub("_5km", "_5km_model_only", out_names[[k]])),
              overwrite = TRUE, gdal = "COMPRESS=DEFLATE")
}
png(file.path(OUT_SHARE, "DHS2024_surfaces_quicklook.png"), width = 2400, height = 1600, res = 150)
par(mfrow = c(2, 3))
for (k in names(res)) { plot(res[[k]]$r_model, main = paste(k, "- model only"), range = c(0, 1)); plot(st_geometry(adm), add = TRUE, lwd = 0.4) }
for (k in names(res)) { plot(res[[k]]$r, main = paste(k, "- benchmarked"), range = c(0, 1)); plot(st_geometry(adm), add = TRUE, lwd = 0.4) }
dev.off()
say("DONE. Send me the folder %s (aggregated only). Never send %s.", OUT_SHARE, OUT_PRIV)
