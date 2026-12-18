# =============================================================================
# 10_robustness_refits.R
# -----------------------------------------------------------------------------
# Telecom tower siting, Ethiopia - robustness refits. Everything that needs only
# the 1 km grid (baselines, enrichment, Ookla matching, corrected tests, ...) is
# done afterwards in 11_grid_analyses.py from the files written here.
#
#   RR1  variant models, same outer folds, fixed final LightGBM hyperparameters:
#        all predictors | no OSM-derived covariates | no DHS covariates |
#        Tigray records excluded | trained on 1 km covariates
#        -> spatial-CV AUC, national surface, TreeSHAP shares
#   RR2  out-of-fold permutation importance (LightGBM, XGBoost, RF)
#   RR3  leave-one-region-out predictions (for bootstrap CIs)
#   RR4  50 pseudo-absence draws of the headline design -> 50 surfaces
#   RR5  prediction at 100 m, averaged to 1 km
#   RR6  widened hyperparameter ranges (non-nested, outer folds)
#   RR7  aspect encoding, noise-floor feature, PDP/ICE data for Fig. 4
#   RR8  per-record SHAP values of the final model (Fig. 3c)
#
# Run after 08_main_analysis.R (it reads its checkpoints):
#     source("K:/ETH TOWERS/10_robustness_refits.R")
# Each block checkpoints in results/main_analysis/robustness/ckpt; re-source to resume.
# Expected time on a laptop: about 2.5-3 h (RR4 and RR5 are the long ones).
# =============================================================================

ROOT      <- "K:/ETH TOWERS"
TERRA_TMP <- "K:/TEMP/terra_eth_towers"     # terra temporary files (a drive with enough space)
N_DRAWS   <- 50                             # pseudo-absence draws in RR4
N_PERM    <- 10                             # permutations per predictor in RR2
RUN_RR5_100M <- TRUE                        # FALSE skips the 100 m prediction
RUN_RR6_TUNE <- TRUE                        # FALSE skips the widened-grid check

## ---- 0. load the verified pipeline (resumes from its checkpoints, ~2-4 min) ----
source(file.path(ROOT, "08_main_analysis.R"))
dir.create(TERRA_TMP, showWarnings = FALSE, recursive = TRUE)
terra::terraOptions(progress = 0, memfrac = 0.5, tempdir = TERRA_TMP)

RR_DIR <- file.path(OUT_DIR, "robustness"); RR_CK <- file.path(RR_DIR, "ckpt")
ENS_DIR <- file.path(RR_DIR, "ensemble")
for (d in c(RR_DIR, RR_CK, ENS_DIR)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
rr_ck <- function(name, fn) {
  f <- file.path(RR_CK, paste0(name, ".rds"))
  if (file.exists(f)) { say("[resume] %s loaded from checkpoint", name); return(readRDS(f)) }
  t0 <- Sys.time(); say("===== %s started =====", name)
  out <- fn(); saveRDS(out, f); gc(verbose = FALSE)
  say("===== %s done (%.1f min) =====", name, as.numeric(difftime(Sys.time(), t0, units = "mins")))
  out
}
rr_csv <- function(x, name) readr::write_csv(x, file.path(RR_DIR, name))
suit <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
write_surface <- function(v, path) {
  r <- rast(suit); values(r) <- v
  writeRaster(r, path, overwrite = TRUE, datatype = "FLT4S",
              gdal = c("COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES"))
}

# workflow with the final LightGBM hyperparameters for any predictor subset
make_wf <- function(preds, data) {
  r <- recipe(as.formula(paste("label_fct ~", paste(preds, collapse = " + "))), data = data) %>%
    step_novel(all_nominal_predictors()) %>% step_unknown(all_nominal_predictors()) %>%
    step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
    step_zv(all_predictors()) %>% step_normalize(all_numeric_predictors())
  finalize_workflow(workflow() %>% add_recipe(r) %>% add_model(spec_lgbm), S4$best$lgbm)
}
cv_wf <- function(wf, df, fold_ids) {
  p <- rep(NA_real_, nrow(df))
  for (k in sort(unique(fold_ids))) {
    te <- which(fold_ids == k); tr <- setdiff(seq_len(nrow(df)), te)
    if (!length(te) || length(unique(df$label[tr])) < 2) next
    f <- fit(wf, data = df[tr, ])
    p[te] <- predict(f, df[te, ], type = "prob")$.pred_presence
  }
  fa <- tapply(seq_len(nrow(df)), fold_ids, function(i) auc_fast(df$label[i], p[i]))
  list(p = p, auc_pooled = auc_fast(df$label, p),
       auc_fold_mean = mean(fa, na.rm = TRUE), auc_fold_sd = sd(fa, na.rm = TRUE))
}
shap_shares <- function(fit, df) {
  Xb  <- as.matrix(bake(extract_recipe(fit), new_data = df, all_predictors()))
  eng <- extract_fit_engine(fit)
  cb  <- tryCatch(predict(eng, Xb, type = "contrib"),
                  error = function(e) predict(eng, Xb, predcontrib = TRUE))
  cb  <- as.matrix(cb)
  if (ncol(cb) == ncol(Xb) + 1) colnames(cb) <- c(colnames(Xb), "BIAS")
  sh  <- cb[, setdiff(colnames(cb), "BIAS"), drop = FALSE]
  tibble(feature = colnames(sh), mean_abs_shap = colMeans(abs(sh))) %>%
    mutate(share = mean_abs_shap / sum(mean_abs_shap)) %>% arrange(desc(share))
}

# region of every training record (for Tigray exclusion and LORO)
train_region <- local({
  adm <- st_read(ADM1_PATH, quiet = TRUE) %>% st_transform(32637)
  pts <- st_as_sf(train, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE) %>%
    st_join(adm %>% select(region = all_of(ADM1_NAME_FIELD)), join = st_intersects)
  pts <- pts[!duplicated(pts$row_id), ]
  r <- pts$region[match(train$row_id, pts$row_id)]; r[is.na(r)] <- "unassigned"; r
})
say("training records by region: %s", paste(names(table(train_region)), table(train_region), collapse = "; "))

# =============================================================================
# RR1 - VARIANT MODELS (same outer folds, fixed final LightGBM hyperparameters)
# =============================================================================
RR1 <- rr_ck("RR1_variants", function() {
  osm_vars <- c("ETH_dist_to_road", "ETH_dist_to_primary_road", "ETH_dist_to_airport", "ETH_dist_to_urban")
  dhs_vars <- c("ETH_dhs_electricity_access", "ETH_dhs_internet_users")
  # training table with covariates taken from the 1 km prediction stack
  s1k <- rast(file.path(OUT_DIR, "rev_pred_stack_1km.tif"))
  v1k <- as.data.frame(terra::extract(s1k, cbind(train$x_proj, train$y_proj)))
  df1k <- train
  for (v in final_predictors) {
    if (v %in% cat_cols) df1k[[v]] <- factor(as.character(v1k[[v]]), levels = levels(train[[v]]))
    else df1k[[v]] <- v1k[[v]]
  }
  keep1k <- complete.cases(as.data.frame(df1k[, setdiff(final_predictors, cat_cols)]))
  say("RR1: %d of %d training records have complete 1 km covariates", sum(keep1k), nrow(train))
  notig <- train_region != "Tigray"
  V <- list(
    all_predictors = list(df = train, preds = final_predictors, folds = train$fold),
    no_osm_covariates = list(df = train, preds = setdiff(final_predictors, osm_vars), folds = train$fold),
    no_dhs_covariates = list(df = train, preds = setdiff(final_predictors, dhs_vars), folds = train$fold),
    no_tigray_records = list(df = train[notig, ], preds = final_predictors, folds = train$fold[notig]),
    trained_on_1km = list(df = df1k[keep1k, ], preds = final_predictors, folds = train$fold[keep1k]))
  res <- list(); shp <- list(); oofv <- list()
  for (nm in names(V)) {
    v <- V[[nm]]; say("RR1 variant %s (%d records, %d predictors)", nm, nrow(v$df), length(v$preds))
    wf <- make_wf(v$preds, v$df)
    cv <- cv_wf(wf, v$df, v$folds)
    full <- fit(wf, data = v$df)
    s <- predict_grid(full)
    write_surface(s, file.path(RR_DIR, paste0("surface_", nm, ".tif")))
    shp[[nm]] <- shap_shares(full, v$df) %>% mutate(variant = nm)
    oofv[[nm]] <- tibble(variant = nm, row_id = v$df$row_id, obs = v$df$label, p = cv$p)
    res[[nm]] <- tibble(variant = nm, n_records = nrow(v$df), n_presences = sum(v$df$label == 1),
                        n_predictors = length(v$preds), cv_auc_pooled = cv$auc_pooled,
                        cv_auc_fold_mean = cv$auc_fold_mean, cv_auc_fold_sd = cv$auc_fold_sd) %>%
      bind_cols(compare_surface(s))
    rm(full, s); gc(verbose = FALSE)
  }
  out <- list(summary = bind_rows(res), shap = bind_rows(shp), oof = bind_rows(oofv))
  rr_csv(out$summary, "RR1_variant_models.csv"); rr_csv(out$shap, "RR1_variant_shap_shares.csv")
  rr_csv(out$oof, "RR1_variant_oof_predictions.csv")
  out
})

# =============================================================================
# RR2 - OUT-OF-FOLD PERMUTATION IMPORTANCE (fixed final hyperparameters)
# =============================================================================
RR2 <- rr_ck("RR2_oof_permutation", function() {
  wfs <- list(LightGBM = finalize_workflow(wf_lgbm, S4$best$lgbm),
              XGBoost = finalize_workflow(wf_xgb, S4$best$xgb),
              RandomForest = finalize_workflow(wf_rf, S4$best$rf))
  n <- nrow(train); np_ <- length(final_predictors); out <- list()
  for (m in names(wfs)) {
    say("RR2 %s", m); set.seed(2100)
    p0 <- rep(NA_real_, n); PP <- array(NA_real_, c(n, np_, N_PERM))
    for (k in sort(unique(train$fold))) {
      te <- which(train$fold == k); tr <- setdiff(seq_len(n), te)
      f <- fit(wfs[[m]], data = train[tr, ])
      p0[te] <- predict(f, train[te, ], type = "prob")$.pred_presence
      # all permuted copies of the test fold in one prediction call
      big <- vector("list", np_ * N_PERM); i <- 0
      for (j in seq_len(np_)) for (r in seq_len(N_PERM)) {
        i <- i + 1; d <- train[te, ]; d[[final_predictors[j]]] <- sample(d[[final_predictors[j]]]); big[[i]] <- d }
      pb <- predict(f, bind_rows(big), type = "prob")$.pred_presence
      pb <- matrix(pb, nrow = length(te))           # column i = (predictor j, permutation r)
      i <- 0
      for (j in seq_len(np_)) for (r in seq_len(N_PERM)) { i <- i + 1; PP[te, j, r] <- pb[, i] }
    }
    base <- auc_fast(train$label, p0)
    out[[m]] <- bind_rows(lapply(seq_len(np_), function(j) {
      drops <- sapply(seq_len(N_PERM), function(r) base - auc_fast(train$label, PP[, j, r]))
      tibble(model = m, predictor = final_predictors[j], oof_auc = base,
             auc_drop = mean(drops), sd = sd(drops)) }))
  }
  out <- bind_rows(out) %>% group_by(model) %>%
    mutate(relative = auc_drop / max(auc_drop), rank = rank(-auc_drop)) %>% ungroup()
  rr_csv(out, "RR2_oof_permutation_importance.csv")
  out
})

# =============================================================================
# RR3 - LEAVE-ONE-REGION-OUT PREDICTIONS (for bootstrap CIs of held-out AUC)
# =============================================================================
RR3 <- rr_ck("RR3_loro_predictions", function() {
  p <- rep(NA_real_, nrow(train))
  for (g in unique(train_region)) {
    te <- which(train_region == g); tr <- setdiff(seq_len(nrow(train)), te)
    f <- fit(lgbm_fixed_wf, data = train[tr, ])
    p[te] <- predict(f, train[te, ], type = "prob")$.pred_presence
  }
  out <- tibble(row_id = train$row_id, region = train_region, obs = train$label, p = p)
  rr_csv(out, "RR3_loro_predictions.csv")
  say("RR3 LORO pooled AUC = %.3f", auc_fast(out$obs, out$p))
  out
})

# =============================================================================
# RR4 - 50 PSEUDO-ABSENCE DRAWS OF THE HEADLINE DESIGN (population-weighted, 1 km, 1:1)
# =============================================================================
RR4_pool <- rr_ck("RR4_pool", function() {
  # identical to the population-weighted pool of S7 (same seed, same rules)
  pop100 <- load1(find_layer("ETH_population"))
  smp <- spatSample(pop100, 1e6, method = "regular", na.rm = TRUE)[, 1]; smp <- smp[is.finite(smp)]
  floor_val <- as.numeric(quantile(log1p(smp[smp > 0]), 0.10))
  w100 <- ifel(is.na(pop100), NA, max(log1p(terra::clamp(pop100, lower = 0, values = TRUE)), floor_val))
  w1k <- aggregate(w100, PRED_AGGREGATION_FACT, sum, na.rm = TRUE)
  N_POOL <- 15000
  set.seed(101)
  s <- spatSample(w1k, N_POOL * 1.3, method = "weights", na.rm = TRUE, cells = TRUE, xy = TRUE, replace = TRUE)
  hr <- res(w1k)[1] / 2
  xy <- cbind(s$x + runif(nrow(s), -hr, hr), s$y + runif(nrow(s), -hr, hr))
  keep <- !is.na(terra::extract(pop100, xy)[, 1])
  xy <- xy[keep, , drop = FALSE][seq_len(min(N_POOL, sum(keep))), ]
  pool <- data.frame(x_proj = xy[, 1], y_proj = xy[, 2])
  for (v in final_predictors) {
    r <- load1(find_layer(v)); pxy <- cbind(pool$x_proj, pool$y_proj)
    if (!same.crs(r, "EPSG:32637")) pxy <- crds(project(vect(pxy, crs = "EPSG:32637"), crs(r)))
    pool[[v]] <- terra::extract(r, pxy, method = if (v %in% cat_cols) "simple" else "bilinear")[, 1]
  }
  for (v in setdiff(final_predictors, cat_cols)) pool[[v]][is.na(pool[[v]])] <- median(train[[v]], na.rm = TRUE)
  for (v in cat_cols) { x <- as.character(pool[[v]]); x[is.na(x)] <- names(which.max(table(train[[v]])))
    pool[[v]] <- factor(x, levels = union(levels(train[[v]]), unique(x))) }
  pres <- train %>% filter(label == 1)
  pool$dist_to_presence <- FNN::get.knnx(cbind(pres$x_proj, pres$y_proj),
                                         cbind(pool$x_proj, pool$y_proj), k = 1)$nn.dist[, 1]
  say("RR4 pool: %d candidate points, %d beyond 1 km of a presence", nrow(pool), sum(pool$dist_to_presence >= 1000))
  pool
})
RR4 <- rr_ck("RR4_ensemble", function() {
  pres <- train %>% filter(label == 1)
  elig <- RR4_pool[RR4_pool$dist_to_presence >= 1000, ]
  for (d in seq_len(N_DRAWS)) {
    f_d <- file.path(ENS_DIR, sprintf("draw_%02d.tif", d))
    if (file.exists(f_d)) next
    say("RR4 draw %d/%d", d, N_DRAWS); set.seed(5000 + d)
    ab <- elig[sample(nrow(elig), nrow(pres)), ]
    df <- bind_rows(pres %>% select(x_proj, y_proj, all_of(final_predictors), label),
                    ab %>% transmute(x_proj, y_proj, !!!syms(final_predictors), label = 0L))
    for (c in cat_cols) df[[c]] <- factor(as.character(df[[c]]), levels = levels(train[[c]]))
    df$label_fct <- factor(ifelse(df$label == 1, "presence", "absence"), levels = c("presence", "absence"))
    s <- predict_grid(fit(lgbm_fixed_wf, data = df))
    write_surface(s, f_d); rm(s); gc(verbose = FALSE)
  }
  tibble(draw = seq_len(N_DRAWS), file = sprintf("draw_%02d.tif", seq_len(N_DRAWS)),
         exists = file.exists(file.path(ENS_DIR, sprintf("draw_%02d.tif", seq_len(N_DRAWS)))))
})

# =============================================================================
# RR5 - PREDICTION AT 100 m, AVERAGED TO 1 km (headline LightGBM model)
# =============================================================================
if (RUN_RR5_100M) RR5 <- rr_ck("RR5_100m_prediction", function() {
  f100 <- file.path(RR_DIR, "surface_lgbm_100m.tif")
  s100 <- rast(lapply(final_predictors, function(v) load1(find_layer(v))))
  names(s100) <- final_predictors
  lev <- lapply(cat_cols, function(c) levels(train[[c]])); names(lev) <- cat_cols
  fun100 <- function(model, data, ...) {
    out <- rep(NA_real_, nrow(data)); ok <- stats::complete.cases(data)
    if (any(ok)) {
      d <- as.data.frame(data[ok, , drop = FALSE])
      for (c in cat_cols) d[[c]] <- factor(as.character(d[[c]]), levels = lev[[c]])
      out[ok] <- predict(model, d, type = "prob")$.pred_presence
    }
    out
  }
  if (!file.exists(f100))
    terra::predict(s100, S4$fits$lgbm, fun = fun100, na.rm = FALSE, filename = f100, overwrite = TRUE,
                   wopt = list(datatype = "FLT4S", gdal = c("COMPRESS=DEFLATE", "PREDICTOR=3", "TILED=YES")))
  p100 <- rast(f100)
  p1k <- aggregate(p100, fact = PRED_AGGREGATION_FACT, fun = "mean", na.rm = TRUE)
  if (!compareGeom(p1k, suit, stopOnError = FALSE)) p1k <- resample(p1k, suit, method = "near")
  write_surface(values(p1k, mat = FALSE), file.path(RR_DIR, "surface_100m_mean_1km.tif"))
  cmp <- compare_surface(values(p1k, mat = FALSE))
  rr_csv(cmp, "RR5_100m_vs_1km_surface.csv")
  say("RR5 100 m -> 1 km: rho vs headline %.3f, greenfield Jaccard %.3f", cmp$rho_surface_vs_headline, cmp$jaccard_greenfield)
  cmp
})

# =============================================================================
# RR6 - WIDENED HYPERPARAMETER RANGES (non-nested check on the outer folds)
# =============================================================================
if (RUN_RR6_TUNE) RR6 <- rr_ck("RR6_widened_grids", function() {
  outer <- rsample::manual_rset(
    splits = lapply(seq_len(N_OUTER_FOLDS), function(k) {
      te <- which(train$fold == k)
      rsample::make_splits(list(analysis = setdiff(seq_len(nrow(train)), te), assessment = te), data = train) }),
    ids = paste0("Fold", seq_len(N_OUTER_FOLDS)))
  p_feat <- S0$n_features
  g_orig <- build_grids(0)
  set.seed(4201)
  g_wide <- list(
    rf = grid_latin_hypercube(mtry(range = c(2, 12)), min_n(range = c(1, 20)), size = 20),
    xgb = grid_latin_hypercube(trees(range = c(300, 2000)), tree_depth(range = c(3, 16)),
                               learn_rate(range = c(-3, -1)), min_n(range = c(2, 25)),
                               sample_prop(range = c(0.5, 1.0)), mtry(range = c(2, 12)),
                               loss_reduction(range = c(-3, 1)), size = 20),
    lgbm = grid_latin_hypercube(trees(range = c(300, 2000)), tree_depth(range = c(3, 16)),
                                learn_rate(range = c(-3, -1)), min_n(range = c(2, 25)),
                                mtry(range = c(2, 12)), size = 20))
  wfl <- list(rf = wf_rf, xgb = wf_xgb, lgbm = wf_lgbm); rows <- list()
  for (m in names(wfl)) for (gname in c("original", "widened")) {
    say("RR6 %s %s grid", m, gname)
    gr <- if (gname == "original") g_orig[[m]] else g_wide[[m]]
    rs <- tune_grid(wfl[[m]], resamples = outer, grid = gr, metrics = tune_metrics,
                    control = control_grid(save_pred = FALSE))
    best <- show_best(rs, metric = "roc_auc", n = 1)
    rows[[paste(m, gname)]] <- best %>% mutate(model = m, grid = gname, n_candidates = nrow(gr),
                                               n_features = p_feat, across(everything(), as.character))
  }
  out <- bind_rows(rows); rr_csv(out, "RR6_widened_grid_check.csv"); out
})

# =============================================================================
# RR7 - ASPECT ENCODING, NOISE-FLOOR FEATURE, AND PDP/ICE DATA FOR FIG. 4
# =============================================================================
RR7 <- rr_ck("RR7_aspect_noise_pdp", function() {
  set.seed(7007)
  d <- train
  d$ETH_aspect_sin <- sin(d$ETH_aspect * pi / 180); d$ETH_aspect_cos <- cos(d$ETH_aspect * pi / 180)
  d$NOISE_uniform <- runif(nrow(d))
  base <- final_predictors
  V <- list(all_predictors = base,
            no_aspect = setdiff(base, "ETH_aspect"),
            aspect_sin_cos = c(setdiff(base, "ETH_aspect"), "ETH_aspect_sin", "ETH_aspect_cos"),
            plus_random_noise = c(base, "NOISE_uniform"))
  res <- list(); shp <- list()
  for (nm in names(V)) {
    say("RR7 variant %s", nm)
    wf <- make_wf(V[[nm]], d); cv <- cv_wf(wf, d, d$fold); full <- fit(wf, data = d)
    shp[[nm]] <- shap_shares(full, d) %>% mutate(variant = nm)
    res[[nm]] <- tibble(variant = nm, n_predictors = length(V[[nm]]), cv_auc_pooled = cv$auc_pooled,
                        cv_auc_fold_mean = cv$auc_fold_mean, cv_auc_fold_sd = cv$auc_fold_sd)
  }
  rr_csv(bind_rows(res), "RR7_aspect_noise_variants.csv"); rr_csv(bind_rows(shp), "RR7_aspect_noise_shap.csv")
  # PDP + ICE (all training records) for the top-4 continuous predictors of the final model
  top4 <- S4$top4; rows <- list()
  for (v in top4) {
    gv <- unique(as.numeric(quantile(train[[v]], seq(0.01, 0.99, length.out = 30), na.rm = TRUE)))
    for (g in gv) { dd <- train; dd[[v]] <- g
      pp <- predict(S4$fits$lgbm, dd, type = "prob")$.pred_presence
      rows[[paste(v, g)]] <- tibble(feature = v, x = g, row_id = train$row_id, yhat = pp) }
  }
  ice <- bind_rows(rows); rr_csv(ice, "RR7_pdp_ice_lightgbm.csv")
  rr_csv(tibble(feature = rep(top4, each = nrow(train)), row_id = rep(train$row_id, length(top4)),
                value = unlist(lapply(top4, function(v) train[[v]])), label = rep(train$label, length(top4))),
         "RR7_pdp_rug_values.csv")
  bind_rows(res)
})

# =============================================================================
# RR8 - PER-RECORD SHAP VALUES OF THE FINAL LIGHTGBM MODEL (to redraw Fig. 3 in serif type)
# =============================================================================
RR8 <- rr_ck("RR8_shap_matrix", function() {
  Xb  <- as.matrix(bake(extract_recipe(S4$fits$lgbm), new_data = train, all_predictors()))
  eng <- extract_fit_engine(S4$fits$lgbm)
  cb  <- tryCatch(predict(eng, Xb, type = "contrib"),
                  error = function(e) predict(eng, Xb, predcontrib = TRUE))
  cb  <- as.matrix(cb)
  colnames(cb) <- c(colnames(Xb), "BIAS")[seq_len(ncol(cb))]
  rr_csv(as_tibble(cb) %>% mutate(row_id = train$row_id, label = train$label), "RR8_shap_values_lightgbm.csv")
  rr_csv(as_tibble(Xb) %>% mutate(row_id = train$row_id), "RR8_shap_feature_values_scaled.csv")
  TRUE
})

say("############ 10_robustness_refits.R DONE - outputs in %s ############", RR_DIR)
