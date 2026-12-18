# =============================================================================
# 08_main_analysis.R
# -----------------------------------------------------------------------------
# Telecom tower siting, Ethiopia - main analysis. Regenerates the results of the
# paper from the training table, the predictor rasters and the 1 km surface of
# 05_model_and_suitability.R.
#
#   S0  design: training table, collinearity screen, 50 km folds, feature inventory
#   S1  nested spatial CV: out-of-fold (OOF) predictions, thresholds chosen on
#       the inner folds, tuned MaxEnt, stack weights
#   S2  performance tables, paired tests (Wilcoxon, DeLong, bootstrap CI, TOST
#       equivalence), calibration (Brier, BSS, slope, reliability)
#   S3  CV diagnostics: nearest-neighbour distances, Moran's I and variogram of
#       the OOF residuals, block-size sensitivity
#   S4  final fits, 1 km prediction stack, check of the refit against the
#       surface of script 05, exact TreeSHAP (LightGBM), permutation
#       importance, PDP/ICE
#   S5  suitability, priority, equity and regional tables
#   S6  equity diagnostics
#   S7  pseudo-absence sensitivity grid (buffer x ratio x sampling)
#   S8  presence-sample tests: rarefaction, biased thinning, leave-one-region-out
#   S9  external check against Ookla mobile-test tiles
#   S10 summary of every number in one file (summary_main_analysis.txt)
#   S11 figures
#
# Order: S5 needs the DHS 2024-25 surfaces of 09_dhs2024_equity_surfaces.R,
# which needs the 1 km stack written in S4. On a first run the script stops
# before S5 and says so; run 09, then source this script again (it resumes
# from the checkpoints).
#
# Run:  source("K:/ETH TOWERS/08_main_analysis.R")   (set ROOT in the CONFIG block)
# Each section checkpoints to OUT_DIR/ckpt; re-source to resume after an
# interruption. To redo one section, delete its .rds in OUT_DIR/ckpt.
# =============================================================================

## ---- 0. CONFIG (edit only this block) --------------------------------------
ROOT      <- "K:/ETH TOWERS"
GEE_DIR   <- file.path(ROOT, "ETH_towers")
RES_DIR   <- file.path(ROOT, "results")
TRAIN_CSV <- file.path(ROOT, "training_table.csv")
OUT_DIR   <- file.path(RES_DIR, "main_analysis")

# ADM1 polygons used for Table 6 (regional states + chartered cities).
# The polygon with P-code ET99 in the source file is assigned to Tigray (current administration);
# a merged copy is written once and used for every regional statistic and map.
ADM1_RAW        <- "K:/ETH TOWERS/eth_admin_boundaries/eth_admin1.shp"
ADM1_PATH       <- "K:/ETH TOWERS/eth_admin_boundaries/eth_admin1_tigray_merged.shp"
if (!file.exists(ADM1_PATH)) local({
  a  <- sf::st_make_valid(sf::st_transform(sf::st_read(ADM1_RAW, quiet = TRUE), 32637))
  nf <- names(a)[grepl("^adm1_name$", names(a), ignore.case = TRUE)][1]
  a[[nf]][a$adm1_pcode == "ET99"] <- "Tigray"
  a$adm1_name <- a[[nf]]
  m  <- dplyr::summarise(dplyr::group_by(a["adm1_name"], adm1_name), .groups = "drop")
  m  <- sf::st_make_valid(sf::st_transform(m, 4326))
  sf::st_write(m, ADM1_PATH, quiet = TRUE)
  cat("Merged ADM1 written:", ADM1_PATH, "-", nrow(m), "units\n")
})
ADM1_NAME_FIELD <- local({
  a  <- sf::st_drop_geometry(sf::st_read(ADM1_PATH, quiet = TRUE))
  ch <- names(a)[sapply(a, is.character)]
  hit <- grep("adm1|region|name_1|shapename", ch, ignore.case = TRUE, value = TRUE)
  hit <- hit[!grepl("pcode|code|ref|alt", hit, ignore.case = TRUE)]
  if (length(hit)) hit[1] else {
    nu <- sapply(a[ch], function(x) length(unique(x)))
    ch[which.max(ifelse(nu <= 30, nu, -1))]
  }
})
cat("ADM1 name column used:", ADM1_NAME_FIELD, "\n")

# Equity index (Eq. 3): DHS 2024-25 surfaces from 09_dhs2024_equity_surfaces.R (survey-benchmarked, 5 km).
# The DHS 2016 layers remain model PREDICTORS (DHS_I, DHS_E); only the downstream equity analysis uses 2024-25.
EQ_INET_TIF <- file.path(ROOT, "DHS2024_surfaces", "ETH_dhs2024_internet_users_5km.tif")
EQ_ELEC_TIF <- file.path(ROOT, "DHS2024_surfaces", "ETH_dhs2024_electricity_access_5km.tif")

# Optional: 1 km Ookla mobile-test count raster from the GEE snippet
# (07_gee_ookla_tests.js). If missing, the 100 m ETH_ookla raster is used.
OOKLA_MULTI_TIF <- file.path(GEE_DIR, "ETH_ookla_mobile_tests_2019_2024_1km.tif")

# Optional: point to the RF / XGBoost 1 km surfaces used in Table 3 / Table 7.
# "" = auto-detect in RES_DIR; if not found they are re-predicted from refits.
SUIT_RF_TIF  <- ""
SUIT_XGB_TIF <- ""

FAST <- FALSE      # TRUE = fewer replicates (first pass, ~2.5 h instead of ~5 h)
N_THREADS <- 4     # set 2 if the laptop overheats

## ---- pipeline constants: identical to script 05 (do not change) --------------------
EXCLUDE_FROM_PREDICTORS   <- c("ETH_ookla_mobile_dl_kbps", "ETH_water_occurrence",
                               "ETH_dist_to_existing_tower")
EXCLUDE_FROM_RASTER_STACK <- c("ETH_ookla_mobile_dl_kbps", "ETH_water_occurrence")
CATEGORICAL_NAMES <- c("ETH_landcover_2021", "ETH_smod_2020",
                       "ETH_protected_areas", "ETH_flood_binary")
BLOCK_SIZE_M  <- 50000; N_OUTER_FOLDS <- 10; N_INNER_FOLDS <- 5
VIF_THRESHOLD <- 10;    COR_THRESHOLD <- 0.85; TUNE_GRID_SIZE <- 12
DENSIFICATION_RADIUS_M <- 5000; PRED_AGGREGATION_FACT <- 10

## ---- packages ----------------------------------------------------------------
pk <- c("terra", "sf", "dplyr", "tibble", "readr", "tidyr", "purrr",
        "tidymodels", "ranger", "xgboost", "lightgbm", "bonsai", "stacks",
        "blockCV", "maxnet", "classInt", "pROC", "FNN", "spdep", "gstat",
        "data.table", "ggplot2", "patchwork", "jsonlite", "scales")
miss <- setdiff(pk, rownames(installed.packages()))
if (length(miss)) install.packages(miss, dependencies = TRUE)
suppressPackageStartupMessages({
  library(terra); library(sf); library(dplyr); library(tibble); library(readr)
  library(tidyr); library(purrr); library(tidymodels); library(ranger)
  library(xgboost); library(lightgbm); library(bonsai); library(stacks)
  library(blockCV); library(maxnet); library(classInt); library(pROC)
  library(FNN); library(spdep); library(gstat); library(data.table)
  library(ggplot2); library(patchwork); library(jsonlite); library(scales)
})
`%||%` <- function(a, b) if (is.null(a)) b else a
select <- dplyr::select; filter <- dplyr::filter; rename <- dplyr::rename
set.seed(42); sf::sf_use_s2(FALSE)
# terra temporary files go to a drive with enough space; old leftovers in this subfolder are removed first
# own subfolder: only this folder is emptied, nothing else in K:/TEMP is touched
TERRA_TMP <- "K:/TEMP/terra_eth_towers"; dir.create(TERRA_TMP, showWarnings = FALSE, recursive = TRUE)
unlink(list.files(TERRA_TMP, full.names = TRUE), recursive = TRUE)
terra::terraOptions(progress = 0, memfrac = 0.5, tempdir = TERRA_TMP)
data.table::setDTthreads(2)
options(dplyr.summarise.inform = FALSE)

FIG_DIR  <- file.path(OUT_DIR, "figures"); CKPT_DIR <- file.path(OUT_DIR, "ckpt")
for (d in c(OUT_DIR, FIG_DIR, CKPT_DIR)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
LOG <- file.path(OUT_DIR, "run_log.txt")

## ---- helpers -------------------------------------------------------------------
say <- function(...) {
  msg <- paste0(format(Sys.time(), "%H:%M:%S"), "  ", sprintf(...))
  cat(msg, "\n"); cat(msg, "\n", file = LOG, append = TRUE)
}
ckpt <- function(name, fn) {
  f <- file.path(CKPT_DIR, paste0(name, ".rds"))
  if (file.exists(f)) { say("[resume] %s loaded from checkpoint", name); return(readRDS(f)) }
  t0 <- Sys.time(); say("===== %s started =====", name)
  out <- fn(); saveRDS(out, f); gc(verbose = FALSE)
  say("===== %s done (%.1f min) =====", name, as.numeric(difftime(Sys.time(), t0, units = "mins")))
  out
}
wcsv <- function(x, name) readr::write_csv(x, file.path(OUT_DIR, name))
theme_pub <- function() theme_bw(base_size = 10) +
  theme(panel.grid.minor = element_blank(), plot.title = element_text(face = "bold"),
        legend.position = "bottom", strip.background = element_rect(fill = "grey95", colour = NA))
save_fig <- function(p, name, w = 8, h = 5)
  ggsave(file.path(FIG_DIR, name), p, width = w, height = h, dpi = 300, bg = "white")

find_layer <- function(stem, required = TRUE) {
  cands <- c(file.path(GEE_DIR, paste0(stem, ".tif")),
             file.path(GEE_DIR, paste0("ETH_", stem, ".tif")))
  hit <- cands[file.exists(cands)]
  if (length(hit)) return(hit[1])
  if (required) stop("Layer not found: ", stem, " (looked in ", GEE_DIR, ")")
  NULL
}
load1 <- function(f) { r <- rast(f); if (nlyr(r) > 1) r <- r[[1]]; r }

# Rank-based AUC (identical to pROC::auc, much faster on big vectors)
auc_fast <- function(obs, p) {
  ok <- !is.na(obs) & !is.na(p); obs <- obs[ok]; p <- p[ok]
  n1 <- sum(obs == 1); n0 <- sum(obs == 0)
  if (n1 == 0 || n0 == 0) return(NA_real_)
  r <- data.table::frank(p, ties.method = "average")
  n1 <- as.numeric(n1); n0 <- as.numeric(n0)   # avoid integer overflow on 1 M+ pixels
  (sum(r[obs == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
spearman_fast <- function(x, y) {
  ok <- is.finite(x) & is.finite(y)
  if (sum(ok) < 3) return(NA_real_)
  cor(data.table::frank(x[ok], ties.method = "average"),
      data.table::frank(y[ok], ties.method = "average"))
}
jaccard <- function(a, b) { a <- a %in% TRUE; b <- b %in% TRUE
  u <- sum(a | b); if (u == 0) NA_real_ else sum(a & b) / u }

# threshold rule of script 05: grid 0.05..0.95, maximise TSS
tss_best_threshold <- function(obs, p) {
  thr_grid <- seq(0.05, 0.95, by = 0.01)
  tss <- vapply(thr_grid, function(t) {
    pr <- p >= t
    se <- if (sum(obs == 1)) mean(pr[obs == 1]) else 0
    sp <- if (sum(obs == 0)) mean(!pr[obs == 0]) else 0
    se + sp - 1 }, numeric(1))
  thr_grid[which.max(tss)]
}
bin_metrics <- function(obs, p, thr) {
  pred <- as.integer(p >= thr)
  tp <- sum(pred == 1 & obs == 1); fn <- sum(pred == 0 & obs == 1)
  tn <- sum(pred == 0 & obs == 0); fp <- sum(pred == 1 & obs == 0)
  sens <- if (tp + fn) tp / (tp + fn) else NA; spec <- if (tn + fp) tn / (tn + fp) else NA
  prec <- if (tp + fp) tp / (tp + fp) else NA
  f1 <- if (!is.na(prec) && !is.na(sens) && (prec + sens) > 0) 2 * prec * sens / (prec + sens) else NA
  n <- length(obs); po <- (tp + tn) / n
  pe <- ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n^2
  tibble(thr = thr, sens = sens, spec = spec, tss = sens + spec - 1,
         bal_acc = (sens + spec) / 2, f1 = f1,
         kappa = if (pe < 1) (po - pe) / (1 - pe) else NA)
}
# raster rescale of script 05 (1st/99th percentile, clamped) - vector version
rescale_vec <- function(v, lo_q = 0.01, hi_q = 0.99) {
  q <- as.numeric(quantile(v, c(lo_q, hi_q), na.rm = TRUE))
  pmin(pmax((v - q[1]) / (q[2] - q[1]), 0), 1)
}
rescale01 <- function(r, lo_q = 0.01, hi_q = 0.99) {
  # same quantiles as before; the full-grid vector is freed before quantile() to lower peak RAM
  v <- values(r, mat = FALSE); v <- v[!is.na(v)]; invisible(gc(FALSE))
  q <- as.numeric(quantile(v, c(lo_q, hi_q))); rm(v); invisible(gc(FALSE))
  terra::clamp((r - q[1]) / (q[2] - q[1]), 0, 1)
}

say("############ 08_main_analysis.R started (FAST = %s) ############", FAST)

# =============================================================================
# S0 - DESIGN (same logic and seeds as script 05)
# =============================================================================
S0 <- ckpt("S0_design", function() {
  train_raw <- read_csv(TRAIN_CSV, show_col_types = FALSE)
  META_COLS <- intersect(c("point_id", "label", "source", "x_proj", "y_proj", "lon", "lat"),
                         names(train_raw))
  predictor_cols <- setdiff(setdiff(names(train_raw), META_COLS), EXCLUDE_FROM_PREDICTORS)
  n_raw <- nrow(train_raw)
  train <- train_raw %>% drop_na(all_of(predictor_cols))
  say("training table: %d rows raw, %d after NA drop (presence %d / absence %d)",
      n_raw, nrow(train), sum(train$label == 1), sum(train$label == 0))
  cat_cols  <- intersect(CATEGORICAL_NAMES, predictor_cols)
  cont_cols <- setdiff(predictor_cols, cat_cols)
  for (col in cat_cols) train[[col]] <- as.factor(train[[col]])
  train$label_fct <- factor(ifelse(train$label == 1, "presence", "absence"),
                            levels = c("presence", "absence"))
  train$row_id <- seq_len(nrow(train))

  # --- collinearity screen (as in script 05) ---
  X <- as.data.frame(train[, cont_cols]); X <- X[, sapply(X, is.numeric), drop = FALSE]
  dropped <- character(0); log_rows <- list(); step <- 0
  repeat {
    step <- step + 1; if (ncol(X) < 2) break
    cm <- abs(cor(X, method = "spearman", use = "complete.obs")); diag(cm) <- 0
    if (max(cm, na.rm = TRUE) >= COR_THRESHOLD) {
      w <- which(cm == max(cm), arr.ind = TRUE)[1, ]
      v1 <- colnames(X)[w[1]]; v2 <- colnames(X)[w[2]]
      mc <- colMeans(cm, na.rm = TRUE); drop <- if (mc[v1] >= mc[v2]) v1 else v2
      log_rows[[step]] <- tibble(step = step, rule = "rho", pair = paste(v1, v2, sep = " ~ "),
                                 dropped = drop, value = round(cm[v1, v2], 3))
      X[[drop]] <- NULL; dropped <- c(dropped, drop); next
    }
    vifs <- sapply(seq_along(X), function(i) {
      y <- X[[i]]; Xo <- X[, -i, drop = FALSE]
      1 / (1 - summary(lm(y ~ ., data = Xo))$r.squared) })
    names(vifs) <- colnames(X)
    if (max(vifs, na.rm = TRUE) >= VIF_THRESHOLD) {
      drop <- names(which.max(vifs))
      log_rows[[step]] <- tibble(step = step, rule = "vif", pair = NA, dropped = drop,
                                 value = round(max(vifs), 2))
      X[[drop]] <- NULL; dropped <- c(dropped, drop)
    } else break
  }
  final_vifs <- sapply(seq_along(X), function(i) {
    y <- X[[i]]; Xo <- X[, -i, drop = FALSE]; 1 / (1 - summary(lm(y ~ ., data = Xo))$r.squared) })
  retained_cont <- colnames(X); final_predictors <- c(retained_cont, cat_cols)
  wcsv(bind_rows(log_rows), "S0_collinearity_log.csv")
  wcsv(tibble(predictor = retained_cont, final_VIF = round(final_vifs, 2)), "S0_final_VIF.csv")

  # --- folds (as in script 05: blockCV defaults -> HEXAGONAL blocks) ---
  pts_sf <- st_as_sf(train, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE)
  cvb <- cv_spatial(x = pts_sf, column = "label", size = BLOCK_SIZE_M, k = N_OUTER_FOLDS,
                    selection = "random", iteration = 50, biomod2 = FALSE,
                    progress = FALSE, plot = FALSE, report = FALSE, seed = 42)
  train$fold <- cvb$folds_ids
  blk <- cvb$blocks
  n_vert <- tryCatch(nrow(st_coordinates(st_geometry(blk)[1])) - 1, error = function(e) NA)
  fold_tab <- train %>% count(fold, label) %>% pivot_wider(names_from = label, values_from = n,
                                                             names_prefix = "label_")
  wcsv(fold_tab, "S0_fold_sizes.csv")
  say("blocks: %s-sided polygons, %d blocks; fold sizes %d-%d",
      n_vert, nrow(blk), min(table(train$fold)), max(table(train$fold)))
  st_write(st_as_sf(blk), file.path(OUT_DIR, "S0_cv_blocks.gpkg"), delete_dsn = TRUE, quiet = TRUE)

  # --- feature inventory: what actually enters the models ---
  rec <- recipe(as.formula(paste("label_fct ~", paste(final_predictors, collapse = " + "))),
                data = train) %>%
    step_novel(all_nominal_predictors()) %>% step_unknown(all_nominal_predictors()) %>%
    step_dummy(all_nominal_predictors(), one_hot = FALSE) %>%
    step_zv(all_predictors()) %>% step_normalize(all_numeric_predictors())
  baked <- bake(prep(rec), new_data = NULL, all_predictors())
  dummies <- setdiff(names(baked), retained_cont)
  inv <- tibble(feature = names(baked),
                type = ifelse(feature %in% retained_cont, "continuous", "dummy (k-1 treatment)"))
  wcsv(inv, "S0_feature_inventory.csv")
  lv <- lapply(cat_cols, function(c) tibble(variable = c, levels = paste(levels(train[[c]]), collapse = ","),
                                            n_levels = nlevels(train[[c]])))
  wcsv(bind_rows(lv), "S0_categorical_levels.csv")
  say("predictors: %d candidate continuous, %d retained continuous + %d categorical = %d; ",
      length(cont_cols), length(retained_cont), length(cat_cols), length(final_predictors))
  say("model features after dummy coding: %d (%d continuous + %d dummies)",
      ncol(baked), length(retained_cont), length(dummies))
  list(train = train, final_predictors = final_predictors, retained_cont = retained_cont,
       cat_cols = cat_cols, cont_cols_candidate = cont_cols, dropped = dropped, rec = rec,
       n_features = ncol(baked), dummies = dummies, n_raw = n_raw, blocks_sides = n_vert,
       n_blocks = nrow(blk))
})
train <- S0$train; final_predictors <- S0$final_predictors; cat_cols <- S0$cat_cols
retained_cont <- S0$retained_cont; rec <- S0$rec

# ---- model specs (as in script 05) ----
spec_rf <- rand_forest(trees = 1000, mtry = tune(), min_n = tune()) %>%
  set_engine("ranger", importance = "permutation", num.threads = N_THREADS) %>%
  set_mode("classification")
spec_xgb <- boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(), min_n = tune(),
                       sample_size = tune(), mtry = tune(), loss_reduction = tune()) %>%
  set_engine("xgboost", nthread = N_THREADS) %>% set_mode("classification")
spec_lgbm <- boost_tree(trees = tune(), tree_depth = tune(), learn_rate = tune(), min_n = tune(),
                        mtry = tune()) %>%
  set_engine("lightgbm", num_threads = N_THREADS) %>% set_mode("classification")
wf_rf   <- workflow() %>% add_recipe(rec) %>% add_model(spec_rf)
wf_xgb  <- workflow() %>% add_recipe(rec) %>% add_model(spec_xgb)
wf_lgbm <- workflow() %>% add_recipe(rec) %>% add_model(spec_lgbm)
mtry_max <- max(2, floor(sqrt(length(final_predictors))))
build_grids <- function(seed_offset = 0) {
  set.seed(42 + seed_offset)
  g_rf <- grid_latin_hypercube(finalize(mtry(range = c(2, mtry_max)), train[, final_predictors]),
                               min_n(range = c(1, 20)), size = TUNE_GRID_SIZE)
  set.seed(43 + seed_offset)
  g_xgb <- grid_latin_hypercube(trees(range = c(300, 1500)), tree_depth(range = c(3, 10)),
                                learn_rate(range = c(-3, -1)), min_n(range = c(2, 25)),
                                sample_prop(range = c(0.5, 1.0)),
                                finalize(mtry(range = c(2, mtry_max)), train[, final_predictors]),
                                loss_reduction(range = c(-3, 1)), size = TUNE_GRID_SIZE)
  set.seed(44 + seed_offset)
  g_lgbm <- grid_latin_hypercube(trees(range = c(300, 1500)), tree_depth(range = c(3, 10)),
                                 learn_rate(range = c(-3, -1)), min_n(range = c(2, 25)),
                                 finalize(mtry(range = c(2, mtry_max)), train[, final_predictors]),
                                 size = TUNE_GRID_SIZE)
  list(rf = g_rf, xgb = g_xgb, lgbm = g_lgbm)
}
tune_metrics   <- metric_set(roc_auc, mn_log_loss)
ctrl_grid_args <- control_stack_grid()

# ---- MaxEnt helpers ----
MX_GRID <- expand.grid(regmult = c(0.5, 1, 2, 4), classes = c("lq", "lqh", "lqhp"),
                       stringsAsFactors = FALSE)
mx_frame <- function(df, ref = NULL) {        # proper factors (tuned MaxEnt)
  X <- as.data.frame(df[, final_predictors, drop = FALSE])
  for (c in cat_cols) {
    lv <- if (is.null(ref)) levels(factor(X[[c]])) else levels(ref[[c]])
    x <- as.character(X[[c]]); x[!x %in% lv] <- names(which.max(table(x[x %in% lv])))[1]
    X[[c]] <- factor(x, levels = lv)
  }
  X
}
mx_matrix_fixed <- function(df) {                # behaviour of script 05 (factor codes as numbers)
  X <- as.data.frame(df[, final_predictors, drop = FALSE])
  for (c in cat_cols) X[[c]] <- as.integer(as.factor(X[[c]]))
  X
}
fit_mx <- function(Xtr, ytr, regmult, classes) {
  Xtr <- Xtr[, vapply(Xtr, function(v) length(unique(v)) > 1, logical(1)), drop = FALSE]  # constant cols break hinges
  maxnet::maxnet(p = ytr, data = Xtr, regmult = regmult,
                 f = maxnet::maxnet.formula(p = ytr, data = Xtr, classes = classes))
}
pred_mx <- function(fit, Xte) as.numeric(predict(fit, newdata = Xte, type = "logistic"))

# =============================================================================
# S1 - NESTED SPATIAL CV (as in script 05) + saved OOF + inner thresholds + MaxEnt tuning
# =============================================================================
run_outer_fold <- function(k) {
  f_ck <- file.path(CKPT_DIR, sprintf("S1_fold_%02d.rds", k))
  if (file.exists(f_ck)) return(readRDS(f_ck))
  say("S1 outer fold %d/%d", k, N_OUTER_FOLDS)
  idx_test <- which(train$fold == k); idx_train <- setdiff(seq_len(nrow(train)), idx_test)
  train_k <- train[idx_train, ]; test_k <- train[idx_test, ]
  inner_pts <- st_as_sf(train_k, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE)
  inner_blocks <- tryCatch(
    cv_spatial(x = inner_pts, column = "label", size = BLOCK_SIZE_M, k = N_INNER_FOLDS,
               selection = "random", iteration = 30, biomod2 = FALSE, progress = FALSE,
               plot = FALSE, report = FALSE, seed = 100 + k), error = function(e) NULL)
  inner_fallback <- is.null(inner_blocks)
  inner_ids <- if (inner_fallback) sample(rep_len(seq_len(N_INNER_FOLDS), nrow(train_k)))
               else inner_blocks$folds_ids
  inner_resamples <- rsample::manual_rset(
    splits = lapply(seq_len(N_INNER_FOLDS), function(j) {
      te <- which(inner_ids == j)
      rsample::make_splits(list(analysis = setdiff(seq_len(nrow(train_k)), te), assessment = te),
                           data = train_k) }),
    ids = paste0("InnerFold", seq_len(N_INNER_FOLDS)))
  grids <- build_grids(seed_offset = k)
  res <- list(
    rf   = tune_grid(wf_rf,   resamples = inner_resamples, grid = grids$rf,
                     metrics = tune_metrics, control = ctrl_grid_args),
    xgb  = tune_grid(wf_xgb,  resamples = inner_resamples, grid = grids$xgb,
                     metrics = tune_metrics, control = ctrl_grid_args),
    lgbm = tune_grid(wf_lgbm, resamples = inner_resamples, grid = grids$lgbm,
                     metrics = tune_metrics, control = ctrl_grid_args))
  wfs <- list(rf = wf_rf, xgb = wf_xgb, lgbm = wf_lgbm)
  out_pred <- list(); thr <- list(); params <- list()
  for (m in names(res)) {
    best <- select_best(res[[m]], metric = "roc_auc")
    params[[m]] <- best %>% mutate(model = m, fold = k)
    inner <- collect_predictions(res[[m]], parameters = best, summarize = FALSE)
    thr[[m]] <- tss_best_threshold(as.integer(inner$label_fct == "presence"), inner$.pred_presence)
    fit_m <- fit(finalize_workflow(wfs[[m]], best), data = train_k)
    out_pred[[m]] <- predict(fit_m, test_k, type = "prob")$.pred_presence
  }
  # stacked ensemble (as in script 05)
  stack_k <- stacks() %>% add_candidates(res$rf, name = "rf") %>%
    add_candidates(res$xgb, name = "xgb") %>% add_candidates(res$lgbm, name = "lgbm") %>%
    blend_predictions(metric = metric_set(roc_auc),
                      penalty = 10 ^ seq(-4, -0.5, length.out = 15),
                      mixture = c(0.0, 0.25, 0.5, 0.75, 1.0)) %>% fit_members()
  out_pred$stack <- predict(stack_k, test_k, type = "prob")$.pred_presence
  thr$stack <- tryCatch({                 # meta-learner applied to inner OOF candidate preds
    ds <- stack_k$data_stack
    p_in <- predict(stack_k$coefs, ds, type = "prob")$.pred_presence
    tss_best_threshold(as.integer(ds[[stack_k$outcome %||% "label_fct"]] == "presence"), p_in)
  }, error = function(e) { say("  stack inner threshold failed (%s) -> 0.5", conditionMessage(e)); 0.5 })
  weights <- map_dfr(c("rf", "xgb", "lgbm"), function(m) tryCatch(
    collect_parameters(stack_k, m) %>% filter(coef != 0) %>% transmute(candidate = m, member, coef),
    error = function(e) tibble()))
  weights <- weights %>% mutate(fold = k, penalty = stack_k$penalty$penalty,
                                mixture = stack_k$penalty$mixture)
  # MaxEnt as in script 05 (fixed regmult 1, lqh, categorical as integer codes) - reproduction
  ytr <- as.integer(train_k$label)
  fit0 <- fit_mx(mx_matrix_fixed(train_k), ytr, 1.0, "lqh")
  out_pred$maxent_fixed <- pred_mx(fit0, mx_matrix_fixed(test_k))
  # MaxEnt tuned on the same inner spatial folds (regmult x feature classes), true factors
  Xk <- mx_frame(train_k)
  mx_inner <- map_dfr(seq_len(nrow(MX_GRID)), function(g) {
    p_in <- rep(NA_real_, nrow(train_k))
    for (j in seq_len(N_INNER_FOLDS)) {
      te <- which(inner_ids == j); tr <- setdiff(seq_len(nrow(train_k)), te)
      if (length(unique(ytr[tr])) < 2 || !length(te)) next
      f <- tryCatch(fit_mx(Xk[tr, ], ytr[tr], MX_GRID$regmult[g], MX_GRID$classes[g]),
                    error = function(e) NULL)
      if (!is.null(f)) p_in[te] <- pred_mx(f, mx_frame(train_k[te, ], ref = Xk))
    }
    tibble(g = g, auc = auc_fast(ytr, p_in), p = list(p_in))
  })
  gbest <- mx_inner$g[which.max(mx_inner$auc)]
  thr$maxent <- tss_best_threshold(ytr, mx_inner$p[[gbest]])
  thr$maxent_fixed <- 0.5
  fit1 <- fit_mx(Xk, ytr, MX_GRID$regmult[gbest], MX_GRID$classes[gbest])
  out_pred$maxent <- pred_mx(fit1, mx_frame(test_k, ref = Xk))
  params$maxent <- tibble(regmult = MX_GRID$regmult[gbest], classes = MX_GRID$classes[gbest],
                          inner_auc = max(mx_inner$auc, na.rm = TRUE), model = "maxent", fold = k)
  lab <- c(rf = "RandomForest", xgb = "XGBoost", lgbm = "LightGBM", stack = "Stacked",
           maxent = "MaxEnt", maxent_fixed = "MaxEnt_fixed")
  oof <- map_dfr(names(out_pred), function(m) tibble(
    model = lab[[m]], fold = k, row_id = test_k$row_id, x = test_k$x_proj, y = test_k$y_proj,
    obs = as.integer(test_k$label == 1), p = out_pred[[m]], thr_inner = thr[[m]]))
  r <- list(oof = oof, params = params, weights = weights, inner_fallback = inner_fallback)
  saveRDS(r, f_ck); rm(res, stack_k); gc(verbose = FALSE)
  r
}
S1 <- ckpt("S1_nested_cv", function() {
  folds <- lapply(seq_len(N_OUTER_FOLDS), run_outer_fold)
  oof <- bind_rows(lapply(folds, `[[`, "oof"))
  wcsv(oof, "S1_oof_predictions.csv")
  hp <- bind_rows(lapply(folds, function(f) bind_rows(lapply(f$params, function(x)
    mutate(x, across(everything(), as.character))))))
  wcsv(hp, "S1_hyperparameters_per_fold.csv")
  w <- bind_rows(lapply(folds, `[[`, "weights")); wcsv(w, "S1_stack_member_weights.csv")
  say("inner spatial blocking fell back to random folds in %d outer folds",
      sum(sapply(folds, `[[`, "inner_fallback")))
  list(oof = oof, hp = hp, weights = w)
})

# =============================================================================
# S2 - PERFORMANCE, PAIRED TESTS, CALIBRATION
# =============================================================================
S2 <- ckpt("S2_performance", function() {
  oof <- S1$oof
  # per-fold metrics under three threshold rules
  pf <- oof %>% group_by(model, fold) %>% group_modify(~ {
    o <- .x$obs; p <- .x$p
    if (length(unique(o)) < 2) return(tibble())
    bind_rows(
      bin_metrics(o, p, .x$thr_inner[1]) %>% mutate(rule = "inner_cv_TSSmax"),
      bin_metrics(o, p, tss_best_threshold(o, p)) %>% mutate(rule = "testfold_TSSmax"),
      bin_metrics(o, p, 0.5) %>% mutate(rule = "fixed_0.5")) %>%
      mutate(auc = auc_fast(o, p),
             auc_pr = yardstick::pr_auc_vec(factor(ifelse(o == 1, "presence", "absence"),
                                                   levels = c("presence", "absence")), p))
  }) %>% ungroup()
  wcsv(pf, "S2_metrics_per_fold.csv")
  summ <- pf %>% pivot_longer(c(auc, auc_pr, tss, kappa, sens, spec, bal_acc, f1, thr),
                              names_to = "metric") %>%
    group_by(rule, model, metric) %>%
    summarise(mean = mean(value, na.rm = TRUE), sd = sd(value, na.rm = TRUE), .groups = "drop")
  wcsv(summ, "S2_metrics_summary.csv")
  # reproducibility vs. the published run
  old <- file.path(RES_DIR, "02_cv_metrics_per_fold.csv")
  if (file.exists(old)) {
    o <- read_csv(old, show_col_types = FALSE) %>% select(model, fold, auc_old = auc)
    rep <- pf %>% filter(rule == "fixed_0.5") %>% select(model, fold, auc) %>%
      inner_join(o, by = c("model", "fold")) %>% mutate(diff = auc - auc_old)
    wcsv(rep, "S2_reproducibility_vs_published.csv")
    say("reproducibility: max |AUC_new - AUC_published| per fold = %.4f", max(abs(rep$diff)))
  }
  # pooled OOF AUC with DeLong 95% CI
  pooled <- oof %>% group_by(model) %>% group_modify(~ {
    r <- pROC::roc(.x$obs, .x$p, quiet = TRUE, direction = "<")
    ci <- as.numeric(pROC::ci.auc(r, method = "delong"))
    tibble(auc_pooled = ci[2], ci_lo = ci[1], ci_hi = ci[3], n = nrow(.x))
  }) %>% ungroup()
  wcsv(pooled, "S2_pooled_auc_delong.csv")
  # paired comparisons
  fa <- pf %>% filter(rule == "fixed_0.5") %>% select(model, fold, auc) %>%
    pivot_wider(names_from = model, values_from = auc)
  tost <- function(d, margin) {      # two one-sided t tests on fold differences
    n <- length(d); se <- sd(d) / sqrt(n); m <- mean(d)
    max(pt((m + margin) / se, n - 1, lower.tail = FALSE), pt((m - margin) / se, n - 1))
  }
  set.seed(7)
  cmp <- function(a, b) {
    d <- fa[[a]] - fa[[b]]
    boot <- replicate(10000, mean(sample(d, replace = TRUE)))
    ra <- pROC::roc(oof$obs[oof$model == a], oof$p[oof$model == a], quiet = TRUE, direction = "<")
    rb <- pROC::roc(oof$obs[oof$model == b], oof$p[oof$model == b], quiet = TRUE, direction = "<")
    dl <- pROC::roc.test(ra, rb, paired = TRUE, method = "delong")
    w <- suppressWarnings(wilcox.test(fa[[a]], fa[[b]], paired = TRUE))
    tibble(comparison = paste(a, "vs", b), mean_diff = mean(d),
           boot_ci_lo = quantile(boot, 0.025), boot_ci_hi = quantile(boot, 0.975),
           wilcoxon_V = unname(w$statistic), wilcoxon_p = w$p.value,
           delong_pooled_diff = unname(diff(rev(dl$estimate))), delong_p = dl$p.value,
           tost_p_margin_0.01 = tost(d, 0.01), tost_p_margin_0.02 = tost(d, 0.02))
  }
  pairs <- list(c("Stacked", "LightGBM"), c("Stacked", "RandomForest"), c("Stacked", "XGBoost"),
                c("Stacked", "MaxEnt"), c("Stacked", "MaxEnt_fixed"), c("LightGBM", "RandomForest"),
                c("LightGBM", "XGBoost"), c("LightGBM", "MaxEnt"))
  tests <- bind_rows(lapply(pairs, function(x) cmp(x[1], x[2])))
  wcsv(tests, "S2_paired_tests.csv")
  # calibration on pooled OOF
  cal <- oof %>% group_by(model) %>% group_modify(~ {
    o <- .x$obs; p <- pmin(pmax(.x$p, 1e-6), 1 - 1e-6)
    bs <- mean((p - o)^2); ref <- mean(o) * (1 - mean(o))
    b <- cut(p, seq(0, 1, 0.1), include.lowest = TRUE)
    nb <- tapply(o, b, length); ob <- tapply(o, b, mean); pb <- tapply(p, b, mean)
    keep <- !is.na(nb)
    rel <- sum(nb[keep] * (pb[keep] - ob[keep])^2) / length(o)
    res <- sum(nb[keep] * (ob[keep] - mean(o))^2) / length(o)
    lr <- glm(o ~ qlogis(p), family = binomial)
    li <- glm(o ~ offset(qlogis(p)), family = binomial)
    tibble(brier = bs, brier_ref = ref, bss = 1 - bs / ref, rmse = sqrt(bs),
           murphy_reliability = rel, murphy_resolution = res, murphy_uncertainty = ref,
           ece = sum(nb[keep] * abs(pb[keep] - ob[keep])) / length(o),
           cal_intercept = unname(coef(li)[1]), cal_slope = unname(coef(lr)[2]),
           auc_same_preds = auc_fast(o, p), n_bins_populated = sum(keep))
  }) %>% ungroup()
  wcsv(cal, "S2_calibration.csv")
  # reliability diagram: 10 equal-count bins, Wilson 95% CI
  relbins <- oof %>% filter(model %in% c("LightGBM", "Stacked", "RandomForest", "XGBoost", "MaxEnt")) %>%
    group_by(model) %>% mutate(bin = ntile(p, 10)) %>% group_by(model, bin) %>%
    summarise(mean_pred = mean(p), obs_freq = mean(obs), n = n(), .groups = "drop") %>%
    mutate(z = 1.96, lo = (obs_freq + z^2 / (2 * n) - z * sqrt(obs_freq * (1 - obs_freq) / n + z^2 / (4 * n^2))) / (1 + z^2 / n),
           hi = (obs_freq + z^2 / (2 * n) + z * sqrt(obs_freq * (1 - obs_freq) / n + z^2 / (4 * n^2))) / (1 + z^2 / n))
  wcsv(relbins, "S2_reliability_bins.csv")
  p_rel <- ggplot(relbins, aes(mean_pred, obs_freq)) +
    geom_abline(linetype = "dashed", colour = "grey50") +
    geom_errorbar(aes(ymin = lo, ymax = hi), width = 0, colour = "grey40") +
    geom_point(aes(size = n), colour = "#1f4e79") + geom_line(colour = "#1f4e79") +
    facet_wrap(~ model, nrow = 1) + coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
    labs(x = "Mean predicted probability (decile bin)", y = "Observed presence fraction",
         title = "Reliability of nested out-of-fold predictions (10 equal-count bins, 95% Wilson CI)") +
    theme_pub() + theme(legend.position = "none")
  save_fig(p_rel, "FigS4_reliability_OOF.png", w = 12, h = 3.4)
  say("Brier (LightGBM, pooled OOF) = %.4f; AUC from same predictions = %.3f",
      cal$brier[cal$model == "LightGBM"], cal$auc_same_preds[cal$model == "LightGBM"])
  list(per_fold = pf, summary = summ, pooled = pooled, tests = tests, calibration = cal)
})

# =============================================================================
# S4 - FINAL FITS, 1 km STACK, VERIFICATION, SHAP, PERMUTATION IMPORTANCE, PDP
# =============================================================================
S4 <- ckpt("S4_final", function() {
  outer_resamples <- rsample::manual_rset(
    splits = lapply(seq_len(N_OUTER_FOLDS), function(k) {
      te <- which(train$fold == k)
      rsample::make_splits(list(analysis = setdiff(seq_len(nrow(train)), te), assessment = te),
                           data = train) }), ids = paste0("Fold", seq_len(N_OUTER_FOLDS)))
  grids <- build_grids(0)
  best <- list(); fits <- list()
  for (m in c("rf", "xgb", "lgbm")) {
    wf <- list(rf = wf_rf, xgb = wf_xgb, lgbm = wf_lgbm)[[m]]
    rs <- tune_grid(wf, resamples = outer_resamples, grid = grids[[m]], metrics = tune_metrics,
                    control = control_grid(save_pred = FALSE))
    best[[m]] <- select_best(rs, metric = "roc_auc")
    fits[[m]] <- fit(finalize_workflow(wf, best[[m]]), data = train)
  }
  wcsv(bind_rows(lapply(names(best), function(m) mutate(best[[m]], model = m,
                 across(everything(), as.character)))), "S4_final_hyperparameters.csv")
  # ---- 1 km prediction stack (as in script 05), cached to disk ----
  stack_f <- file.path(OUT_DIR, "rev_pred_stack_1km.tif")
  if (!file.exists(stack_f)) {
    tifs <- list.files(GEE_DIR, pattern = "\\.tif$", full.names = TRUE)
    tifs <- tifs[!grepl("^_", basename(tifs))]
    tifs <- tifs[!tools::file_path_sans_ext(basename(tifs)) %in% EXCLUDE_FROM_RASTER_STACK]
    stems <- tools::file_path_sans_ext(basename(tifs))
    keep <- stems %in% final_predictors
    s100 <- rast(lapply(tifs[keep], function(f) { r <- load1(f)
      names(r) <- tools::file_path_sans_ext(basename(f)); r }))
    s100 <- s100[[intersect(final_predictors, names(s100))]]
    tmpl <- aggregate(s100[[1]], fact = PRED_AGGREGATION_FACT, fun = "mean", na.rm = TRUE)
    s1k <- resample(s100, tmpl, method = "average")
    cl <- intersect(cat_cols, names(s100))
    if (length(cl)) { cr <- resample(s100[[cl]], tmpl, method = "near")
      for (c in cl) s1k[[c]] <- cr[[c]] }
    popr <- load1(find_layer("ETH_population"))
    pop_1k_mean <- if (compareGeom(popr, s100[[1]], stopOnError = FALSE))
      resample(popr, tmpl, method = "average") else resample(popr, tmpl, method = "bilinear")
    s1k <- mask(s1k, pop_1k_mean >= 0, maskvalue = 0)
    writeRaster(s1k, stack_f, overwrite = TRUE, gdal = c("COMPRESS=DEFLATE", "TILED=YES"))
  }
  s1k <- rast(stack_f)
  # ---- verification: refit LightGBM vs published 07_suitability_1km.tif ----
  suit_pub <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
  set.seed(11)
  cand_cells <- which(!is.na(values(suit_pub, mat = FALSE)))
  cells <- cand_cells[sample.int(length(cand_cells), min(20000, length(cand_cells)))]
  df <- as.data.frame(s1k[cells]); for (c in cat_cols)
    df[[c]] <- factor(as.character(df[[c]]), levels = levels(train[[c]]))
  ok <- complete.cases(df)
  p_new <- predict(fits$lgbm, df[ok, ], type = "prob")$.pred_presence
  p_old <- values(suit_pub, mat = FALSE)[cells][ok]
  verify <- tibble(n = sum(ok), spearman = spearman_fast(p_new, p_old),
                   pearson = cor(p_new, p_old), max_abs_diff = max(abs(p_new - p_old)),
                   mean_abs_diff = mean(abs(p_new - p_old)))
  wcsv(verify, "S4_refit_vs_published_surface.csv")
  say("refit LightGBM vs published surface: Spearman %.4f, max |diff| %.4f",
      verify$spearman, verify$max_abs_diff)
  # ---- exact TreeSHAP for LightGBM (log-odds units) ----
  prep_rec <- extract_recipe(fits$lgbm)
  Xb <- as.matrix(bake(prep_rec, new_data = train, all_predictors()))
  eng <- extract_fit_engine(fits$lgbm)
  contrib <- tryCatch(predict(eng, Xb, type = "contrib"),
                      error = function(e) predict(eng, Xb, predcontrib = TRUE))
  contrib <- as.matrix(contrib)
  if (ncol(contrib) == ncol(Xb) + 1) colnames(contrib) <- c(colnames(Xb), "BIAS")
  raw <- tryCatch(predict(eng, Xb, type = "raw"), error = function(e) predict(eng, Xb, rawscore = TRUE))
  shap_check <- max(abs(rowSums(contrib) - raw))
  sh <- contrib[, setdiff(colnames(contrib), "BIAS"), drop = FALSE]
  shap_imp <- tibble(feature = colnames(sh), mean_abs_shap = colMeans(abs(sh))) %>%
    arrange(desc(mean_abs_shap)) %>%
    mutate(share = mean_abs_shap / sum(mean_abs_shap), cum_share = cumsum(share),
           type = ifelse(feature %in% retained_cont, "continuous", "dummy"))
  wcsv(shap_imp, "S4_shap_lightgbm_treeshap.csv")
  wcsv(as_tibble(sh) %>% mutate(row_id = train$row_id, label = train$label), "S4_shap_values_lightgbm.csv")
  say("TreeSHAP additivity check (max |sum(SHAP) - raw score|) = %.2e; features = %d; dummy share = %.2f%%",
      shap_check, ncol(sh), 100 * sum(shap_imp$share[shap_imp$type == "dummy"]))
  # ---- model-agnostic permutation importance (drop in training AUC, 20 permutations) ----
  perm_imp <- function(fit, label) {
    base <- auc_fast(train$label, predict(fit, train, type = "prob")$.pred_presence)
    map_dfr(final_predictors, function(v) {
      drops <- replicate(20, { d <- train; d[[v]] <- sample(d[[v]])
        base - auc_fast(train$label, predict(fit, d, type = "prob")$.pred_presence) })
      tibble(model = label, predictor = v, auc_drop = mean(drops), sd = sd(drops))
    })
  }
  set.seed(21)
  pim <- bind_rows(perm_imp(fits$lgbm, "LightGBM"), perm_imp(fits$xgb, "XGBoost"),
                   perm_imp(fits$rf, "RandomForest")) %>%
    group_by(model) %>% mutate(relative = auc_drop / max(auc_drop)) %>% ungroup()
  wcsv(pim, "S4_permutation_importance.csv")
  # ---- corrected partial dependence (+ centred ICE) for top-4 continuous by SHAP ----
  top4 <- head(shap_imp$feature[shap_imp$type == "continuous"], 4)
  pd_rows <- list(); ice_rows <- list(); set.seed(31)
  ice_id <- sample(nrow(train), min(60, nrow(train)))
  for (v in top4) {
    gv <- unique(as.numeric(quantile(train[[v]], seq(0.01, 0.99, length.out = 30), na.rm = TRUE)))
    pv <- sapply(gv, function(g) { d <- train; d[[v]] <- g
      pp <- predict(fits$lgbm, d, type = "prob")$.pred_presence
      c(mean(pp), pp[ice_id]) })
    pd_rows[[v]] <- tibble(feature = v, x = gv, pd = pv[1, ])
    ice_rows[[v]] <- tibble(feature = v, x = rep(gv, each = length(ice_id)),
                            id = rep(ice_id, times = length(gv)), yhat = as.vector(pv[-1, ])) %>%
      group_by(id) %>% mutate(yhat_c = yhat - first(yhat)) %>% ungroup()
  }
  pd <- bind_rows(pd_rows); ice <- bind_rows(ice_rows)
  wcsv(pd, "S4_partial_dependence_lightgbm.csv")
  p_pd <- ggplot() +
    geom_line(data = ice, aes(x, yhat, group = id), colour = "grey75", linewidth = 0.25) +
    geom_line(data = pd, aes(x, pd), colour = "#c0392b", linewidth = 1.1) +
    geom_rug(data = train %>% select(all_of(top4)) %>% pivot_longer(everything(), names_to = "feature"),
             aes(x = value), sides = "b", alpha = 0.3, length = unit(0.02, "npc")) +
    facet_wrap(~ feature, scales = "free_x", nrow = 2) +
    labs(x = NULL, y = "Predicted P(tower)",
         title = "Partial dependence (red) and individual conditional expectation (grey), LightGBM") +
    theme_pub()
  save_fig(p_pd, "Fig4_PDP_ICE_lightgbm.png", w = 9, h = 6.5)
  list(best = best, fits = fits, verify = verify, shap = shap_imp, shap_check = shap_check,
       perm = pim, pd = pd, top4 = top4)
})

# =============================================================================
# S5 - SUITABILITY, PRIORITY, EQUITY AND REGIONAL TABLES
# =============================================================================
S5 <- ckpt("S5_tables", function() {
  if (!(file.exists(EQ_INET_TIF) && file.exists(EQ_ELEC_TIF)))
    stop("The 1 km predictor stack is written. Now run 09_dhs2024_equity_surfaces.R, ",
         "then source this script again (it resumes from the checkpoints).")
  s1k <- rast(file.path(OUT_DIR, "rev_pred_stack_1km.tif"))
  suit_lgbm <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
  if (!compareGeom(s1k, suit_lgbm, stopOnError = FALSE)) s1k <- resample(s1k, suit_lgbm, "near")
  detect <- function(manual, pats) {
    if (nzchar(manual) && file.exists(manual)) return(manual)
    fl <- list.files(RES_DIR, pattern = "\\.tif$", full.names = TRUE, recursive = TRUE)
    fl <- fl[!grepl("main_analysis", fl, fixed = TRUE)]
    for (p in pats) { h <- fl[grepl(p, basename(fl), ignore.case = TRUE)]; if (length(h)) return(h[1]) }
    NULL
  }
  predict_surface <- function(fit) {
    v <- as.data.frame(s1k, cells = TRUE, na.rm = FALSE)
    ok <- complete.cases(v); df <- v[ok, -1]
    for (c in cat_cols) df[[c]] <- factor(as.character(df[[c]]), levels = levels(train[[c]]))
    out <- rep(NA_real_, ncell(s1k)); pr <- numeric(0)
    idx <- split(seq_len(nrow(df)), ceiling(seq_len(nrow(df)) / 200000))
    for (ii in idx) pr <- c(pr, predict(fit, df[ii, ], type = "prob")$.pred_presence)
    out[v$cell[ok]] <- pr; r <- rast(suit_lgbm); values(r) <- out; r
  }
  f_rf <- detect(SUIT_RF_TIF, c("^.*(rf|random).*suit.*1km.*\\.tif$", "suit.*(rf|random).*\\.tif$"))
  f_xgb <- detect(SUIT_XGB_TIF, c("^.*xgb.*suit.*\\.tif$", "suit.*xgb.*\\.tif$", "xgboost.*\\.tif$"))
  say("RF surface: %s | XGB surface: %s", f_rf %||% "re-predict", f_xgb %||% "re-predict")
  suit_rf  <- if (!is.null(f_rf)) resample(load1(f_rf), suit_lgbm, "near") else predict_surface(S4$fits$rf)
  suit_xgb <- if (!is.null(f_xgb)) resample(load1(f_xgb), suit_lgbm, "near") else predict_surface(S4$fits$xgb)
  if (is.null(f_rf)) writeRaster(suit_rf, file.path(OUT_DIR, "rev_suitability_rf_1km.tif"), overwrite = TRUE)
  if (is.null(f_xgb)) writeRaster(suit_xgb, file.path(OUT_DIR, "rev_suitability_xgb_1km.tif"), overwrite = TRUE)
  suit_mean <- (suit_lgbm + suit_rf + suit_xgb) / 3
  cell_km2 <- prod(res(suit_lgbm)) / 1e6

  # ---- priority components (100 m transform -> 1 km bilinear) ----
  pop100 <- load1(find_layer("ETH_population")); bld100 <- load1(find_layer("ETH_builtup_2020"))
  demand <- rescale01(log1p(pop100)) * rescale01(bld100)
  demand <- rescale01(resample(demand, suit_lgbm, method = "bilinear"))
  dist_tower <- resample(load1(find_layer("ETH_dist_to_existing_tower")), suit_lgbm, method = "bilinear")
  gap <- rescale01(dist_tower)
  pop1k <- aggregate(pop100, fact = PRED_AGGREGATION_FACT, fun = "sum", na.rm = TRUE)
  if (!compareGeom(pop1k, suit_lgbm, stopOnError = FALSE)) pop1k <- resample(pop1k, suit_lgbm, "near")
  # equity inputs
  i_r <- resample(load1(EQ_INET_TIF), suit_lgbm, "bilinear")      # DHS 2024-25 internet use (women + men)
  e_r <- resample(load1(EQ_ELEC_TIF), suit_lgbm, "bilinear")      # DHS 2024-25 electricity as main lighting source (hv262 = 1)
  # regions
  if (!nzchar(ADM1_PATH) || !file.exists(ADM1_PATH)) stop("Set ADM1_PATH in the CONFIG block.")
  adm <- st_read(ADM1_PATH, quiet = TRUE) %>% st_transform(crs(suit_lgbm))
  nf <- if (nzchar(ADM1_NAME_FIELD)) ADM1_NAME_FIELD else names(adm)[sapply(adm, is.character)][1]
  adm <- adm %>% group_by(region = .data[[nf]]) %>% summarise(.groups = "drop")
  reg_r <- rasterize(vect(adm), suit_lgbm, field = "region")
  G <- data.table(cell = seq_len(ncell(suit_lgbm)),
                  s_lgbm = values(suit_lgbm, mat = FALSE), s_rf = values(suit_rf, mat = FALSE),
                  s_xgb = values(suit_xgb, mat = FALSE), s_mean = values(suit_mean, mat = FALSE),
                  demand = values(demand, mat = FALSE), gap = values(gap, mat = FALSE),
                  dist = values(dist_tower, mat = FALSE), pop = values(pop1k, mat = FALSE),
                  inet = values(i_r, mat = FALSE), elec = values(e_r, mat = FALSE),
                  region = as.character(levels(reg_r)[[1]]$region[match(values(reg_r, mat = FALSE),
                                                                       levels(reg_r)[[1]][, 1])]))
  xy <- xyFromCell(suit_lgbm, G$cell); G[, `:=`(x = xy[, 1], y = xy[, 2])]
  saveRDS(G, file.path(OUT_DIR, "rev_grid_table.rds"))
  n_nat <- sum(!is.na(G$s_lgbm))

  # ---- Table 3: Jenks classes (fisher breaks on a regular 50k sample) ----
  jenks_class <- function(v) {
    vv <- v[!is.na(v)]; si <- round(seq(1, length(vv), length.out = min(20000, length(vv))))
    b <- classIntervals(vv[si], n = 5, style = "fisher", largeN = Inf)$brks   # deterministic (no random sub-sampling)
    b[1] <- -Inf; b[6] <- Inf
    cls <- rep(NA_integer_, length(v)); cls[!is.na(v)] <- findInterval(vv, b, rightmost.closed = TRUE)
    list(cls = cls, brks = b)
  }
  J <- lapply(c(LightGBM = "s_lgbm", XGBoost = "s_xgb", RF = "s_rf", MeanEns = "s_mean"),
              function(s) jenks_class(G[[s]]))
  t3 <- bind_rows(lapply(names(J), function(m) tibble(model = m, class = 1:5,
          km2 = as.numeric(table(factor(J[[m]]$cls, levels = 1:5))) * cell_km2) %>%
          mutate(pct = 100 * km2 / sum(km2))))
  wcsv(t3, "Table3_suitability_classes.csv")
  wcsv(bind_rows(lapply(names(J), function(m) tibble(model = m, break_1 = J[[m]]$brks[2], break_2 = J[[m]]$brks[3],
       break_3 = J[[m]]$brks[4], break_4 = J[[m]]$brks[5]))), "Table3_jenks_breaks.csv")
  for (m in names(J)) { rr <- rast(suit_lgbm); values(rr) <- J[[m]]$cls
    writeRaster(rr, file.path(OUT_DIR, paste0("rev_jenks_class_", m, ".tif")), overwrite = TRUE, datatype = "INT1U") }
  agree <- expand.grid(a = names(J), b = names(J), stringsAsFactors = FALSE) %>% filter(a < b) %>%
    rowwise() %>% mutate(class_agreement_pct = 100 * mean(J[[a]]$cls == J[[b]]$cls, na.rm = TRUE)) %>% ungroup()
  rho_mat <- expand.grid(a = c("s_lgbm", "s_rf", "s_xgb", "s_mean"), b = c("s_lgbm", "s_rf", "s_xgb", "s_mean"),
                         stringsAsFactors = FALSE) %>% filter(a < b) %>%
    rowwise() %>% mutate(spearman_all_pixels = spearman_fast(G[[a]], G[[b]])) %>% ungroup()
  wcsv(agree, "S5_jenks_class_agreement.csv"); wcsv(rho_mat, "S5_surface_spearman.csv")

  # ---- priority / greenfield / densification (one function for every surface) ----
  prio_fun <- function(s, pct = 0.90, radius = DENSIFICATION_RADIUS_M, gapv = G$gap) {
    pri <- s * G$demand * gapv
    thr <- as.numeric(quantile(pri, pct, na.rm = TRUE))
    green <- (pri >= thr) & (G$dist >= radius); green[is.na(green)] <- FALSE
    dens <- (s >= quantile(s, 0.75, na.rm = TRUE)) & (G$demand >= quantile(G$demand, 0.75, na.rm = TRUE)) &
      (G$dist < radius); dens[is.na(dens)] <- FALSE
    list(pri = pri, green = green, dens = dens)
  }
  regional <- function(P, s, eqp = NULL, eqgap = NULL) {
    d <- data.table(region = G$region, pop = G$pop, g = P$green, dn = P$dens, s = s)
    if (!is.null(eqp)) d[, `:=`(eqp = eqp, eqgap = eqgap)]
    d <- d[!is.na(region)]
    d[, .(area_km2 = .N * cell_km2, pop = sum(pop, na.rm = TRUE),
          greenfield_pop_pct = 100 * sum(pop[g], na.rm = TRUE) / sum(pop, na.rm = TRUE),
          densification_pop_pct = 100 * sum(pop[dn], na.rm = TRUE) / sum(pop, na.rm = TRUE),
          greenfield_km2 = sum(g) * cell_km2, densification_km2 = sum(dn) * cell_km2,
          mean_suitability = mean(s, na.rm = TRUE),
          mean_equity_gap = if (!is.null(eqp)) mean(eqgap, na.rm = TRUE) else NA_real_,
          mean_equity_priority = if (!is.null(eqp)) mean(eqp, na.rm = TRUE) else NA_real_),
      by = region][order(-greenfield_pop_pct)]
  }
  surfaces <- c(LightGBM = "s_lgbm", XGBoost = "s_xgb", RF = "s_rf", MeanEns = "s_mean")
  PR <- lapply(surfaces, function(s) prio_fun(G[[s]]))
  pub_prio <- file.path(RES_DIR, "08_priority_score.tif")
  if (file.exists(pub_prio)) {
    pp <- values(resample(load1(pub_prio), suit_lgbm, "near"), mat = FALSE)
    say("recomputed vs published priority: Spearman %.5f, max |diff| %.2e",
        spearman_fast(pp, PR$LightGBM$pri), max(abs(pp - PR$LightGBM$pri), na.rm = TRUE))
  }
  t4 <- bind_rows(lapply(names(PR), function(m) tibble(model = m,
          greenfield_km2 = sum(PR[[m]]$green) * cell_km2, densification_km2 = sum(PR[[m]]$dens) * cell_km2,
          national_km2 = n_nat * cell_km2) %>%
          mutate(greenfield_pct = 100 * greenfield_km2 / national_km2,
                 densification_pct = 100 * densification_km2 / national_km2,
                 other_km2 = national_km2 - greenfield_km2 - densification_km2)))
  wcsv(t4, "Table4_priority_classes_all_models.csv")
  nat_green_pop <- 100 * sum(G$pop[PR$LightGBM$green], na.rm = TRUE) / sum(G$pop[!is.na(G$s_lgbm)], na.rm = TRUE)
  say("national population share in greenfield-priority cells (LightGBM) = %.1f%%", nat_green_pop)

  # ---- equity (Eq. 3-4) and Table 5 ----
  pct_res <- function(v) rescale_vec(v, 0.02, 0.98)
  eq_fun <- function(w = 0.5, pri = PR$LightGBM$pri) {
    gap_i <- 1 - pct_res(G$inet); gap_e <- 1 - pct_res(G$elec)
    eqw <- w * gap_i + (1 - w) * gap_e
    list(eqw = eqw, peq = rescale_vec(pri * eqw))
  }
  EQ <- eq_fun(0.5)
  peq <- EQ$peq; okq <- !is.na(peq)
  qs <- quantile(peq, c(0.5, 0.75, 0.9), na.rm = TRUE)
  cls5 <- cut(peq, c(-Inf, qs, Inf), labels = c("very_low_le_median", "low", "moderate", "high_top_decile"))
  t5 <- tibble(class = levels(cls5), km2 = as.numeric(table(cls5)) * cell_km2) %>%
    mutate(pct = 100 * km2 / sum(km2), denominator_cells = sum(okq),
           denominator_with_pop_gt0 = sum(okq & G$pop > 0, na.rm = TRUE))
  wcsv(t5, "Table5_equity_classes.csv")
  rho_gap <- spearman_fast(PR$LightGBM$pri, EQ$eqw); rho_adj <- spearman_fast(PR$LightGBM$pri, peq)
  top_un <- PR$LightGBM$pri >= quantile(PR$LightGBM$pri, 0.9, na.rm = TRUE)
  top_eq <- peq >= quantile(peq, 0.9, na.rm = TRUE)
  ws <- bind_rows(lapply(c(0.3, 0.5, 0.7), function(w) { e <- eq_fun(w)
    te <- e$peq >= quantile(e$peq, 0.9, na.rm = TRUE)
    tibble(w_internet = w, rho_priority_vs_gap = spearman_fast(PR$LightGBM$pri, e$eqw),
           rho_priority_vs_equity_adjusted = spearman_fast(PR$LightGBM$pri, e$peq),
           jaccard_topdecile_unweighted_vs_adjusted = jaccard(top_un, te),
           n_pixels = sum(!is.na(e$eqw) & !is.na(PR$LightGBM$pri))) }))
  wcsv(ws, "TableS3_equity_weights_all_pixels.csv")
  say("rho(priority, equity GAP) = %.4f | rho(priority, equity-ADJUSTED priority) = %.4f | top-decile Jaccard = %.3f",
      rho_gap, rho_adj, jaccard(top_un, top_eq))

  # ---- Table 6 (LightGBM) and Table 7 (all models, all regions) ----
  t6 <- regional(PR$LightGBM, G$s_lgbm, eqp = peq, eqgap = EQ$eqw)
  wcsv(t6, "Table6_regional_debt_lightgbm.csv")
  t7 <- bind_rows(lapply(names(PR), function(m) regional(PR[[m]], G[[surfaces[[m]]]])[, model := m]))
  t7w <- t7 %>% select(region, model, greenfield_pop_pct) %>%
    pivot_wider(names_from = model, values_from = greenfield_pop_pct) %>%
    rowwise() %>% mutate(min_across_models = min(c_across(all_of(names(PR)))),
                         max_across_models = max(c_across(all_of(names(PR))))) %>% ungroup() %>%
    arrange(desc(LightGBM))
  wcsv(t7w, "Table7_regional_greenfield_all_models.csv")
  rank_rho <- sapply(setdiff(names(PR), "LightGBM"), function(m)
    cor(t7w$LightGBM, t7w[[m]], method = "spearman"))
  say("regional rank rho vs LightGBM: %s", paste(names(rank_rho), round(rank_rho, 3), collapse = "; "))

  # ---- Table S2: threshold grid + rank stability + Jaccard vs headline ----
  ts <- bind_rows(lapply(c(0.85, 0.90, 0.95), function(pq) bind_rows(lapply(c(3000, 5000, 7000), function(rd) {
    P <- prio_fun(G$s_lgbm, pq, rd); rg <- regional(P, G$s_lgbm)
    mm <- merge(t6[, .(region, base = greenfield_pop_pct)], rg[, .(region, v = greenfield_pop_pct)], by = "region")
    tibble(percentile = pq, radius_km = rd / 1000, greenfield_km2 = sum(P$green) * cell_km2,
           greenfield_pct = 100 * sum(P$green) / n_nat,
           jaccard_vs_headline = jaccard(P$green, PR$LightGBM$green),
           regional_rank_rho_vs_headline = cor(mm$base, mm$v, method = "spearman"),
           top5_regions = paste(head(rg$region, 5), collapse = "; "))
  }))))
  wcsv(ts, "TableS2_threshold_sensitivity.csv")
  list(G_path = file.path(OUT_DIR, "rev_grid_table.rds"), t3 = t3, t4 = t4, t5 = t5, t6 = t6, t7 = t7w,
       rank_rho = rank_rho, ts = ts, ws = ws, rho_gap = rho_gap, rho_adj = rho_adj,
       jac_top = jaccard(top_un, top_eq), nat_green_pop = nat_green_pop, n_nat = n_nat,
       cell_km2 = cell_km2, agree = agree, rho_mat = rho_mat,
       green_lgbm = PR$LightGBM$green, dens_lgbm = PR$LightGBM$dens, pri_lgbm = PR$LightGBM$pri,
       peq = peq, eqw = EQ$eqw)
})

# =============================================================================
# S6 - EQUITY DIAGNOSTICS
# =============================================================================
S6 <- ckpt("S6_equity", function() {
  G <- readRDS(S5$G_path); suit <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
  pri <- S5$pri_lgbm; eqw <- S5$eqw
  # (a) scale matching: aggregate both to 5 km (DHS native) and to regions
  r_pri <- rast(suit); values(r_pri) <- pri; r_eq <- rast(suit); values(r_eq) <- eqw
  a_pri <- aggregate(r_pri, 5, mean, na.rm = TRUE); a_eq <- aggregate(r_eq, 5, mean, na.rm = TRUE)
  rho5 <- spearman_fast(values(a_pri, mat = FALSE), values(a_eq, mat = FALSE))
  reg <- data.table(region = G$region, pri = pri, eq = eqw)[!is.na(region), .(pri = mean(pri, na.rm = TRUE),
         eq = mean(eq, na.rm = TRUE)), by = region]
  rho_reg <- cor(reg$pri, reg$eq, method = "spearman")
  # (b) spatially thinned resampling: 1 random pixel per 25 km block, 1000 draws
  ok <- which(!is.na(pri) & !is.na(eqw))
  blk <- paste(floor(G$x[ok] / 25000), floor(G$y[ok] / 25000))
  sp <- split(ok, blk); set.seed(5)
  draws <- replicate(if (FAST) 300 else 1000, { id <- vapply(sp, function(v) v[sample.int(length(v), 1)], 1L)
    spearman_fast(pri[id], eqw[id]) })
  # (c) absolute-gap variant (no percentile clipping)
  sc <- function(v) if (max(v, na.rm = TRUE) > 1.5) v / 100 else v
  eq_abs <- 0.5 * ((1 - sc(G$inet)) + (1 - sc(G$elec)))
  peq_abs <- rescale_vec(pri * eq_abs)
  rho_abs <- spearman_fast(pri, eq_abs)
  # (d) Addis clipping diagnostic
  q98i <- quantile(G$inet, 0.98, na.rm = TRUE); q98e <- quantile(G$elec, 0.98, na.rm = TRUE)
  addis <- grepl("addis", G$region, ignore.case = TRUE)
  addis_diag <- tibble(addis_cells = sum(addis), share_inet_above_p98 = mean(G$inet[addis] >= q98i, na.rm = TRUE),
                       share_elec_above_p98 = mean(G$elec[addis] >= q98e, na.rm = TRUE),
                       mean_raw_inet = mean(sc(G$inet[addis]), na.rm = TRUE),
                       mean_raw_elec = mean(sc(G$elec[addis]), na.rm = TRUE),
                       mean_gap_rescaled = mean(eqw[addis], na.rm = TRUE),
                       mean_gap_absolute = mean(eq_abs[addis], na.rm = TRUE))
  reg_abs <- data.table(region = G$region, peq = S5$peq, peq_abs = peq_abs, eq = eqw, eq_abs = eq_abs)[
    !is.na(region), .(mean_equity_gap = mean(eq, na.rm = TRUE), mean_equity_gap_absolute = mean(eq_abs, na.rm = TRUE),
                      mean_equity_priority = mean(peq, na.rm = TRUE),
                      mean_equity_priority_absolute = mean(peq_abs, na.rm = TRUE)), by = region]
  out <- tibble(rho_1km_all_pixels = S5$rho_gap, rho_5km_aggregated = rho5, rho_regional_means = rho_reg,
                n_regions = nrow(reg), rho_thinned_median = median(draws),
                rho_thinned_q025 = quantile(draws, 0.025), rho_thinned_q975 = quantile(draws, 0.975),
                n_blocks = length(sp), rho_absolute_gap = rho_abs,
                rho_priority_vs_adjusted = S5$rho_adj, jaccard_topdecile = S5$jac_top)
  wcsv(out, "S6_equity_rho_diagnostics.csv"); wcsv(addis_diag, "S6_addis_clipping.csv")
  wcsv(reg_abs, "S6_regional_equity_absolute_vs_rescaled.csv")
  say("equity rho: 1 km %.3f | 5 km %.3f | regional %.3f | thinned 95%% [%.3f, %.3f]",
      S5$rho_gap, rho5, rho_reg, quantile(draws, 0.025), quantile(draws, 0.975))
  list(out = out, addis = addis_diag, reg = reg_abs)
})

# =============================================================================
# S3 - CV LEAKAGE DIAGNOSTICS - true OOF residuals
# =============================================================================
lgbm_fixed_wf <- finalize_workflow(wf_lgbm, S4$best$lgbm)
cv_auc_fixed <- function(df, fold_ids) {
  p <- rep(NA_real_, nrow(df))
  for (k in sort(unique(fold_ids))) {
    te <- which(fold_ids == k); tr <- setdiff(seq_len(nrow(df)), te)
    if (length(unique(df$label[tr])) < 2) next
    f <- fit(lgbm_fixed_wf, data = df[tr, ])
    p[te] <- predict(f, df[te, ], type = "prob")$.pred_presence
  }
  fa <- tapply(seq_len(nrow(df)), fold_ids, function(i) auc_fast(df$label[i], p[i]))
  list(p = p, auc_pooled = auc_fast(df$label, p), auc_fold_mean = mean(fa, na.rm = TRUE))
}
S3 <- ckpt("S3_cv_diagnostics", function() {
  G <- readRDS(S5$G_path)
  xy <- cbind(train$x_proj, train$y_proj)
  nn_cv <- unlist(lapply(sort(unique(train$fold)), function(k) {
    te <- train$fold == k; FNN::get.knnx(xy[!te, ], xy[te, , drop = FALSE], k = 1)$nn.dist[, 1] }))
  set.seed(3); rf_ids <- sample(rep_len(1:10, nrow(train)))
  nn_rand <- unlist(lapply(1:10, function(k) { te <- rf_ids == k
    FNN::get.knnx(xy[!te, ], xy[te, , drop = FALSE], k = 1)$nn.dist[, 1] }))
  okc <- which(!is.na(G$s_lgbm)); pc <- sample(okc, min(50000, length(okc)))
  nn_pred <- FNN::get.knnx(xy, cbind(G$x[pc], G$y[pc]), k = 1)$nn.dist[, 1]
  nnd <- bind_rows(tibble(type = "Random 10-fold CV: test-to-train", d_km = nn_rand / 1000),
                   tibble(type = "Spatial block CV (50 km): test-to-train", d_km = nn_cv / 1000),
                   tibble(type = "Prediction grid-to-train", d_km = nn_pred / 1000))
  nnd_s <- nnd %>% group_by(type) %>% summarise(median_km = median(d_km), q25 = quantile(d_km, .25),
                                                q75 = quantile(d_km, .75), q90 = quantile(d_km, .9))
  wcsv(nnd_s, "S3_nearest_neighbour_distances.csv")
  p_nnd <- ggplot(nnd, aes(d_km, colour = type)) + stat_ecdf(linewidth = 0.9) +
    scale_x_continuous(trans = "log10") +
    labs(x = "Nearest-neighbour distance to training data (km, log scale)", y = "Cumulative proportion",
         colour = NULL, title = "Distance distributions: CV test points vs. prediction locations") +
    theme_pub() + guides(colour = guide_legend(nrow = 3))
  save_fig(p_nnd, "FigS5_NND_ecdf.png", w = 7, h = 5)
  # Moran's I correlogram + variogram on TRUE nested OOF residuals (LightGBM)
  oof <- S1$oof %>% filter(model == "LightGBM") %>% arrange(row_id)
  resid <- oof$obs - oof$p; cxy <- cbind(oof$x, oof$y)
  bands <- list(c(0, 10), c(10, 25), c(25, 50), c(50, 75), c(75, 100), c(100, 150))
  mor <- map_dfr(bands, function(b) {
    nb <- dnearneigh(cxy, b[1] * 1000, b[2] * 1000); has <- card(nb) > 0
    if (sum(has) < 10) return(tibble(band_km = paste0(b[1], "-", b[2]), moran_I = NA, p = NA, n_with_neigh = sum(has)))
    mt <- moran.test(resid, nb2listw(nb, style = "W", zero.policy = TRUE), zero.policy = TRUE)
    tibble(band_km = paste0(b[1], "-", b[2]), moran_I = unname(mt$estimate[1]), p = mt$p.value,
           n_with_neigh = sum(has)) })
  wcsv(mor, "S3_moran_correlogram_OOF_residuals.csv")
  vd <- data.frame(x = oof$x, y = oof$y, r = resid)
  vg <- gstat::variogram(r ~ 1, locations = ~ x + y, data = vd, cutoff = 150000, width = 5000)
  vfits <- map_dfr(c("Exp", "Sph"), function(m) {
    f <- tryCatch(fit.variogram(vg, vgm(psill = var(resid) * 0.5, model = m, range = 20000,
                                        nugget = var(resid) * 0.5)), error = function(e) NULL)
    if (is.null(f)) return(tibble(model = m))
    tibble(model = m, nugget = f$psill[1], psill = f$psill[2], range_param_km = f$range[2] / 1000,
           practical_range_km = ifelse(m == "Exp", 3, 1) * f$range[2] / 1000,
           sse = attr(f, "SSErr"), singular_fit = isTRUE(attr(f, "singular"))) })
  wcsv(vfits, "S3_variogram_OOF_residuals.csv"); wcsv(as_tibble(vg) %>% select(np, dist, gamma), "S3_variogram_points.csv")
  # Block-size sensitivity (fixed tuned LightGBM)
  pts <- st_as_sf(train, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE)
  seeds <- if (FAST) 42 else c(42, 43, 44)
  bs <- map_dfr(c(10, 25, 50, 100, 150), function(km) map_dfr(seeds, function(sd) {
    cv <- tryCatch(cv_spatial(x = pts, column = "label", size = km * 1000, k = 10, selection = "random",
                              iteration = 30, biomod2 = FALSE, progress = FALSE, plot = FALSE,
                              report = FALSE, seed = sd), error = function(e) NULL)
    if (is.null(cv)) return(tibble(block_km = km, seed = sd, auc_pooled = NA, auc_fold_mean = NA))
    r <- cv_auc_fixed(train, cv$folds_ids)
    tibble(block_km = km, seed = sd, auc_pooled = r$auc_pooled, auc_fold_mean = r$auc_fold_mean) }))
  rnd <- map_dfr(seeds, function(sd) { set.seed(sd); r <- cv_auc_fixed(train, sample(rep_len(1:10, nrow(train))))
    tibble(block_km = 0, seed = sd, auc_pooled = r$auc_pooled, auc_fold_mean = r$auc_fold_mean) })
  bsz <- bind_rows(rnd, bs); wcsv(bsz, "S3_block_size_sensitivity.csv")
  say("NND median km: %s", paste(nnd_s$type, round(nnd_s$median_km, 1), collapse = " | "))
  list(nnd = nnd_s, moran = mor, vario = vfits, block = bsz)
})

# =============================================================================
# Shared machinery for S7/S8: national grid predictions for alternative designs
# =============================================================================
GRID_PRED <- local({
  G <- readRDS(S5$G_path)
  s1k <- rast(file.path(OUT_DIR, "rev_pred_stack_1km.tif"))
  v <- as.data.frame(s1k, cells = TRUE, na.rm = FALSE)
  ok <- complete.cases(v)
  df <- v[ok, -1]
  for (c in cat_cols) df[[c]] <- factor(as.character(df[[c]]), levels = levels(train[[c]]))
  list(G = G, df = df, cell = v$cell[ok])
})
predict_grid <- function(fit) {
  out <- rep(NA_real_, nrow(GRID_PRED$G)); idx <- split(seq_len(nrow(GRID_PRED$df)),
                                                       ceiling(seq_len(nrow(GRID_PRED$df)) / 200000))
  pr <- unlist(lapply(idx, function(ii) predict(fit, GRID_PRED$df[ii, ], type = "prob")$.pred_presence))
  out[GRID_PRED$cell] <- pr; out
}
compare_surface <- function(s) {
  G <- GRID_PRED$G; base <- G$s_lgbm
  pri <- s * G$demand * G$gap; thr <- quantile(pri, 0.9, na.rm = TRUE)
  green <- (pri >= thr) & (G$dist >= DENSIFICATION_RADIUS_M); green[is.na(green)] <- FALSE
  d <- data.table(region = G$region, pop = G$pop, g = green)[!is.na(region),
        .(v = 100 * sum(pop[g], na.rm = TRUE) / sum(pop, na.rm = TRUE)), by = region]
  b <- S5$t6[, .(region, base = greenfield_pop_pct)]; m <- merge(b, d, by = "region")
  tb <- base >= quantile(base, 0.9, na.rm = TRUE); ts_ <- s >= quantile(s, 0.9, na.rm = TRUE)
  tibble(rho_surface_vs_headline = spearman_fast(s, base), jaccard_top10_suitability = jaccard(tb, ts_),
         greenfield_pct = 100 * sum(green) / S5$n_nat, jaccard_greenfield = jaccard(green, S5$green_lgbm),
         regional_rank_rho = cor(m$base, m$v, method = "spearman"))
}
fold_ids_for <- function(df, seed) {
  pts <- st_as_sf(df, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE)
  cv <- tryCatch(cv_spatial(x = pts, column = "label", size = BLOCK_SIZE_M, k = N_OUTER_FOLDS,
                            selection = "random", iteration = 30, biomod2 = FALSE, progress = FALSE,
                            plot = FALSE, report = FALSE, seed = seed), error = function(e) NULL)
  if (is.null(cv)) { set.seed(seed); sample(rep_len(1:5, nrow(df))) } else cv$folds_ids
}

# =============================================================================
# S7 - PSEUDO-ABSENCE SENSITIVITY
# =============================================================================
S7 <- ckpt("S7_pseudoabsence", function() {
  pop100 <- load1(find_layer("ETH_population"))
  suit <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
  # weights as in 02_build_training_table: log1p(pop), floored at the 10th pct of inhabited cells
  smp <- spatSample(pop100, 1e6, method = "regular", na.rm = TRUE)[, 1]; smp <- smp[is.finite(smp)]
  floor_val <- as.numeric(quantile(log1p(smp[smp > 0]), 0.10))
  w100 <- ifel(is.na(pop100), NA, max(log1p(terra::clamp(pop100, lower = 0, values = TRUE)), floor_val))
  w1k <- aggregate(w100, PRED_AGGREGATION_FACT, sum, na.rm = TRUE)
  N_POOL <- if (FAST) 8000 else 15000
  draw <- function(method) {
    set.seed(if (method == "weights") 101 else 202)
    s <- spatSample(w1k, N_POOL * 1.3, method = method, na.rm = TRUE, cells = TRUE, xy = TRUE, replace = method == "weights")
    hr <- res(w1k)[1] / 2
    xy <- cbind(s$x + runif(nrow(s), -hr, hr), s$y + runif(nrow(s), -hr, hr))
    keep <- !is.na(terra::extract(pop100, xy)[, 1]); xy[keep, , drop = FALSE][seq_len(min(N_POOL, sum(keep))), ]
  }
  pool <- rbind(data.frame(draw("weights"), scheme = "population_weighted"),
                data.frame(draw("random"), scheme = "uniform"))
  names(pool)[1:2] <- c("x_proj", "y_proj")
  # extract predictors at pool points from the 100 m layers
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
  designs <- bind_rows(
    expand.grid(scheme = "population_weighted", buffer_km = c(0.5, 1, 2, 5),
                abs_per_pres = c(0.5, 1, 2), stringsAsFactors = FALSE),
    expand.grid(scheme = "uniform", buffer_km = c(1, 5), abs_per_pres = 1, stringsAsFactors = FALSE))
  reps <- if (FAST) 1 else 3
  res <- list()
  for (i in seq_len(nrow(designs))) for (r in seq_len(reps)) {
    d <- designs[i, ]; key <- sprintf("S7_%s_b%s_r%s_rep%d", d$scheme, d$buffer_km, d$abs_per_pres, r)
    f_ck <- file.path(CKPT_DIR, paste0(key, ".rds"))
    if (file.exists(f_ck)) { res[[key]] <- readRDS(f_ck); next }
    say("S7 %s", key); set.seed(1000 * i + r)
    elig <- pool[pool$scheme == d$scheme & pool$dist_to_presence >= d$buffer_km * 1000, ]
    n_abs <- min(nrow(elig), round(nrow(pres) * d$abs_per_pres))
    ab <- elig[sample(nrow(elig), n_abs), ]
    df <- bind_rows(pres %>% select(x_proj, y_proj, all_of(final_predictors), label),
                    ab %>% transmute(x_proj, y_proj, !!!syms(final_predictors), label = 0L))
    for (c in cat_cols) df[[c]] <- factor(as.character(df[[c]]), levels = levels(train[[c]]))
    df$label_fct <- factor(ifelse(df$label == 1, "presence", "absence"), levels = c("presence", "absence"))
    cv <- cv_auc_fixed(df, fold_ids_for(df, 500 + r))
    o <- df$label; p <- cv$p
    full <- fit(lgbm_fixed_wf, data = df)
    s <- predict_grid(full)
    row <- tibble(design = key, scheme = d$scheme, buffer_km = d$buffer_km, abs_per_pres = d$abs_per_pres,
                  rep = r, n_pres = nrow(pres), n_abs = n_abs, cv_auc_pooled = cv$auc_pooled,
                  cv_auc_fold_mean = cv$auc_fold_mean, brier = mean((p - o)^2, na.rm = TRUE)) %>%
      bind_cols(compare_surface(s))
    saveRDS(row, f_ck); res[[key]] <- row; rm(full, s); gc(verbose = FALSE)
  }
  out <- bind_rows(res); wcsv(out, "S7_pseudoabsence_sensitivity_runs.csv")
  summ <- out %>% group_by(scheme, buffer_km, abs_per_pres) %>%
    summarise(across(c(cv_auc_pooled, cv_auc_fold_mean, brier, rho_surface_vs_headline,
                       jaccard_top10_suitability, greenfield_pct, jaccard_greenfield,
                       regional_rank_rho), ~ mean(.x, na.rm = TRUE)), n_reps = n(), .groups = "drop")
  wcsv(summ, "TableS4_pseudoabsence_sensitivity.csv")
  p7 <- ggplot(summ %>% filter(scheme == "population_weighted"),
               aes(factor(buffer_km), cv_auc_pooled, colour = factor(abs_per_pres), group = factor(abs_per_pres))) +
    geom_point(size = 2.5) + geom_line() +
    geom_hline(data = summ %>% filter(scheme == "uniform"), aes(yintercept = cv_auc_pooled), linetype = "dashed") +
    labs(x = "Exclusion buffer around presences (km)", y = "Spatial-CV AUC (pooled OOF)",
         colour = "Pseudo-absences per presence",
         title = "Pseudo-absence design sensitivity (dashed = uniform background)") + theme_pub()
  save_fig(p7, "FigS6_pseudoabsence_sensitivity.png", w = 7, h = 4.5)
  list(runs = out, summary = summ)
})

# =============================================================================
# S8 - PRESENCE-SAMPLE TESTS
# =============================================================================
S8 <- ckpt("S8_presence_sample", function() {
  pres <- train %>% filter(label == 1); absn <- train %>% filter(label == 0)
  reps <- if (FAST) 2 else 5
  run_subset <- function(keep_pres, tag, rep) {
    key <- sprintf("S8_%s_rep%d", tag, rep); f_ck <- file.path(CKPT_DIR, paste0(key, ".rds"))
    if (file.exists(f_ck)) return(readRDS(f_ck))
    say("S8 %s", key)
    ab <- absn[sample(nrow(absn), min(nrow(absn), length(keep_pres))), ]
    df <- bind_rows(pres[keep_pres, ], ab)
    cv <- cv_auc_fixed(df, fold_ids_for(df, 700 + rep))
    s <- predict_grid(fit(lgbm_fixed_wf, data = df))
    row <- tibble(scenario = tag, rep = rep, n_pres = length(keep_pres), cv_auc_pooled = cv$auc_pooled,
                  cv_auc_fold_mean = cv$auc_fold_mean) %>% bind_cols(compare_surface(s))
    saveRDS(row, f_ck); row
  }
  out <- list()
  for (fr in c(0.25, 0.5, 0.75)) for (r in seq_len(reps)) { set.seed(800 + 10 * fr * 100 + r)
    out[[length(out) + 1]] <- run_subset(sample(nrow(pres), round(fr * nrow(pres))), paste0("random_", fr * 100, "pct"), r) }
  nl <- grep("night|ntl|viirs|light", names(train), ignore.case = TRUE, value = TRUE)[1]
  dr <- grep("dist_to_road", names(train), ignore.case = TRUE, value = TRUE)[1]
  for (r in seq_len(reps)) {
    if (!is.na(nl)) { set.seed(900 + r); w <- rank(pres[[nl]])
      out[[length(out) + 1]] <- run_subset(sample(nrow(pres), round(0.5 * nrow(pres)), prob = w), "biased_keep_bright_50pct", r) }
    if (!is.na(dr)) { set.seed(950 + r); w <- rank(-pres[[dr]])
      out[[length(out) + 1]] <- run_subset(sample(nrow(pres), round(0.5 * nrow(pres)), prob = w), "biased_keep_nearroad_50pct", r) }
  }
  thin <- bind_rows(out); wcsv(thin, "S8_presence_thinning_runs.csv")
  thin_s <- thin %>% group_by(scenario) %>% summarise(across(-rep, ~ mean(.x, na.rm = TRUE)), n_reps = n())
  wcsv(thin_s, "TableS5_presence_thinning.csv")
  # leave-one-region-out transferability
  if (!nzchar(ADM1_PATH) || !file.exists(ADM1_PATH)) stop("Set ADM1_PATH in CONFIG.")
  adm <- st_read(ADM1_PATH, quiet = TRUE)
  nf <- if (nzchar(ADM1_NAME_FIELD)) ADM1_NAME_FIELD else names(adm)[sapply(adm, is.character)][1]
  pts <- st_as_sf(train, coords = c("x_proj", "y_proj"), crs = 32637, remove = FALSE) %>%
    st_join(adm %>% st_transform(32637) %>% select(region = all_of(nf)), join = st_intersects)
  pts <- pts[!duplicated(pts$row_id), ]
  reg <- pts$region; reg[is.na(reg)] <- "unassigned"
  p_loro <- rep(NA_real_, nrow(train)); rows <- list()
  for (g in unique(reg)) {
    te <- which(reg == g); tr <- setdiff(seq_len(nrow(train)), te)
    f <- fit(lgbm_fixed_wf, data = train[tr, ])
    p_loro[te] <- predict(f, train[te, ], type = "prob")$.pred_presence
    rows[[g]] <- tibble(region = g, n_pres = sum(train$label[te] == 1), n_abs = sum(train$label[te] == 0),
                        auc_heldout = auc_fast(train$label[te], p_loro[te]))
  }
  lo <- bind_rows(rows) %>% arrange(desc(n_pres))
  wcsv(lo, "TableS6_leave_one_region_out.csv")
  say("LORO pooled AUC = %.3f", auc_fast(train$label, p_loro))
  list(thinning = thin_s, loro = lo, loro_pooled_auc = auc_fast(train$label, p_loro),
       share_osm_of_sites = 357 / (10288 + 3500))
})

# =============================================================================
# S9 - EXTERNAL CHECK AGAINST OOKLA MOBILE TESTS
# =============================================================================
S9 <- ckpt("S9_ookla", function() {
  G <- readRDS(S5$G_path); suit <- load1(file.path(RES_DIR, "07_suitability_1km.tif"))
  if (file.exists(OOKLA_MULTI_TIF)) {
    ok_r <- resample(load1(OOKLA_MULTI_TIF), suit, "near") > 0; src <- "GEE multi-quarter tests"
  } else {
    o100 <- load1(find_layer("ETH_ookla_mobile_dl_kbps"))
    o1k <- aggregate(!is.na(o100) & (o100 > 0), PRED_AGGREGATION_FACT, max, na.rm = TRUE)
    ok_r <- resample(o1k, suit, "near") > 0; src <- "single GEE Ookla layer (ETH_ookla_mobile_dl_kbps)"
  }
  obs <- as.integer(values(ok_r, mat = FALSE)); obs[is.na(obs)] <- 0L
  nb3 <- focal(ok_r, w = 3, fun = "max", na.rm = TRUE)
  obs3 <- as.integer(values(nb3, mat = FALSE)); obs3[is.na(obs3)] <- 0L
  inh <- !is.na(G$s_lgbm) & !is.na(G$pop) & G$pop > 0
  s1k <- rast(file.path(OUT_DIR, "rev_pred_stack_1km.tif"))
  colv <- function(pat) { n <- grep(pat, names(s1k), ignore.case = TRUE, value = TRUE)[1]
    if (is.na(n)) rep(NA, nrow(G)) else values(s1k[[n]], mat = FALSE) }
  base <- tibble(
    predictor = c("LightGBM suitability", "log population", "built-up surface", "night-time lights", "-distance to road"),
    auc = c(auc_fast(obs[inh], G$s_lgbm[inh]), auc_fast(obs[inh], log1p(G$pop[inh])),
            auc_fast(obs[inh], colv("builtup")[inh]), auc_fast(obs[inh], colv("night|ntl|light")[inh]),
            auc_fast(obs[inh], -colv("dist_to_road")[inh])))
  dec <- ntile(G$pop[inh], 10)
  strat <- tibble(pop_decile = 1:10, auc = sapply(1:10, function(d)
    auc_fast(obs[inh][dec == d], G$s_lgbm[inh][dec == d])), n_obs = sapply(1:10, function(d) sum(obs[inh][dec == d])))
  gr <- S5$green_lgbm
  contam <- tibble(source = src, inhabited_cells = sum(inh), cells_with_tests = sum(obs[inh]),
                   pct_greenfield_cells_with_tests = 100 * mean(obs[gr]),
                   pct_greenfield_cells_tests_3x3 = 100 * mean(obs3[gr]),
                   pct_other_inhabited_cells_with_tests = 100 * mean(obs[inh & !gr]),
                   pct_greenfield_pop_in_cells_with_tests_3x3 = 100 * sum(G$pop[gr & obs3 == 1], na.rm = TRUE) /
                     sum(G$pop[gr], na.rm = TRUE))
  # confirmed-gap greenfield and alternative (Ookla-based) gap layer
  conf <- gr & obs3 == 0
  rr <- rast(suit); values(rr) <- ifelse(obs == 1, 1, NA)
  dO <- values(distance(rr), mat = FALSE)
  pri2 <- G$s_lgbm * G$demand * rescale_vec(dO)
  g2 <- (pri2 >= quantile(pri2, 0.9, na.rm = TRUE)) & (G$dist >= DENSIFICATION_RADIUS_M) & obs3 == 0
  g2[is.na(g2)] <- FALSE
  regs <- data.table(region = G$region, pop = G$pop, g = gr, c = conf, g2 = g2, o3 = obs3)[!is.na(region),
            .(greenfield_pop_pct = 100 * sum(pop[g], na.rm = TRUE) / sum(pop, na.rm = TRUE),
              confirmed_gap_greenfield_pop_pct = 100 * sum(pop[c], na.rm = TRUE) / sum(pop, na.rm = TRUE),
              ookla_gap_greenfield_pop_pct = 100 * sum(pop[g2], na.rm = TRUE) / sum(pop, na.rm = TRUE),
              pct_greenfield_cells_with_tests_3x3 = 100 * mean(o3[g] == 1)), by = region][order(-greenfield_pop_pct)]
  rho_alt <- cor(regs$greenfield_pop_pct, regs$ookla_gap_greenfield_pop_pct, method = "spearman")
  rho_conf <- cor(regs$greenfield_pop_pct, regs$confirmed_gap_greenfield_pop_pct, method = "spearman")
  wcsv(base, "S9_ookla_external_auc.csv"); wcsv(strat, "S9_ookla_auc_within_population_deciles.csv")
  wcsv(contam, "S9_greenfield_vs_ookla.csv"); wcsv(regs, "S9_regional_confirmed_gap.csv")
  say("Ookla external AUC (suitability) = %.3f vs log-pop %.3f; greenfield cells with tests (3x3) = %.1f%%",
      base$auc[1], base$auc[2], contam$pct_greenfield_cells_tests_3x3)
  list(base = base, strat = strat, contam = contam, regs = regs, rho_alt = rho_alt, rho_conf = rho_conf,
       confirmed_km2 = sum(conf) * S5$cell_km2, ookla_gap_km2 = sum(g2) * S5$cell_km2)
})

# =============================================================================
# S11 - REGENERATED FIGURES (5, 6, 7, 8, 9, 10) from the unified tables
# =============================================================================
S11 <- ckpt("S11_figures", function() {
  G <- readRDS(S5$G_path)
  adm <- st_read(ADM1_PATH, quiet = TRUE) %>% st_transform(32637)
  cls_lab <- c("Very low", "Low", "Moderate", "High", "Very high")
  cls_col <- c("#1a7837", "#a6dba0", "#ffffbf", "#fdae61", "#d7191c")
  ok <- !is.na(G$s_lgbm)
  base_map <- function(df, fill, values, labels, title, legend) {
    ggplot() + geom_raster(data = df, aes(x, y, fill = .data[[fill]])) +
      geom_sf(data = adm, fill = NA, colour = "grey25", linewidth = 0.2) +
      scale_fill_manual(values = values, labels = labels, name = legend, drop = FALSE, na.translate = FALSE) +
      coord_sf(crs = 32637, datum = NA) + labs(title = title, x = NULL, y = NULL) +
      theme_void(base_size = 9) + theme(plot.title = element_text(face = "bold", hjust = 0.5),
                                        legend.position = "bottom")
  }
  # Fig 5: Jenks classes, three learners
  jc <- lapply(c(LightGBM = "LightGBM", XGBoost = "XGBoost", RF = "RF"), function(m)
    values(rast(file.path(OUT_DIR, paste0("rev_jenks_class_", m, ".tif"))), mat = FALSE))
  mk <- function(m, ttl) { d <- data.frame(x = G$x[ok], y = G$y[ok], c = factor(jc[[m]][ok], levels = 1:5))
    base_map(d, "c", cls_col, cls_lab, ttl, "Suitability class") }
  f5 <- (mk("LightGBM", "(a) LightGBM") | mk("XGBoost", "(b) XGBoost") | mk("RF", "(c) Random Forest")) +
    plot_layout(guides = "collect") & theme(legend.position = "bottom")
  save_fig(f5, "Fig5_suitability_classes_3models.png", w = 13, h = 5.2)
  # Fig 7: equity-adjusted priority, four quantile classes
  pe <- S5$peq; q <- quantile(pe, c(0.5, 0.75, 0.9), na.rm = TRUE)
  d7 <- data.frame(x = G$x, y = G$y, c = cut(pe, c(-Inf, q, Inf), labels = c("Very low (<= median)", "Low", "Moderate", "High (top decile)")))
  d7 <- d7[!is.na(d7$c), ]
  f7 <- base_map(d7, "c", c("#1a7837", "#a6dba0", "#fdae61", "#d7191c"), levels(d7$c),
                 "Digital-equity-adjusted deployment priority", "Class")
  save_fig(f7, "Fig7_equity_adjusted_priority.png", w = 7, h = 6.5)
  # Fig 6: priority deployment classes (LightGBM), same symbology as the first-submission map
  c6 <- ifelse(S5$dens_lgbm %in% TRUE, "Densification", ifelse(S5$green_lgbm %in% TRUE, "Greenfield", "No priority"))
  d6 <- data.frame(x = G$x[ok], y = G$y[ok], c = factor(c6[ok], levels = c("Greenfield", "Densification", "No priority")))
  f6 <- base_map(d6, "c", c("#267300", "#e60000", "white"), levels(d6$c), "Priority deployment surface", "Priority class")
  save_fig(f6, "Fig6_priority_classes.png", w = 7, h = 6.5)
  # Fig 8: priority vs equity gap (all pixels with both values)
  d8 <- data.frame(pri = S5$pri_lgbm, gap = S5$eqw); d8 <- d8[complete.cases(d8), ]
  f8 <- ggplot(d8, aes(pri, gap)) + geom_bin_2d(bins = 70) +
    scale_fill_viridis_c(trans = "log10", name = "Pixels") +
    labs(x = "Modelled priority score s(x)·d(x)·g(x)", y = "DHS-derived equity gap (Eq. 3)",
         title = sprintf("Spearman rho = %.3f (n = %s pixels)", S5$rho_gap, format(nrow(d8), big.mark = ","))) +
    theme_pub() + theme(legend.position = "right")
  save_fig(f8, "Fig8_priority_vs_equity_gap.png", w = 7, h = 5)
  # Fig 9: robustness (rho matrix, class agreement, per-pixel SD)
  nm <- c(s_lgbm = "LightGBM", s_rf = "RF", s_xgb = "XGBoost", s_mean = "Mean ens.")
  rm9 <- bind_rows(S5$rho_mat, S5$rho_mat %>% rename(a = b, b = a)) %>%
    mutate(a = nm[a], b = nm[b]) %>% bind_rows(tibble(a = nm, b = nm, spearman_all_pixels = 1))
  f9a <- ggplot(rm9, aes(a, b, fill = spearman_all_pixels)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.2f", spearman_all_pixels)), size = 3) +
    scale_fill_gradient(low = "#f7fbff", high = "#08519c", limits = c(0.7, 1), name = "rho") +
    labs(x = NULL, y = NULL, title = "(a) Pixel Spearman rho") + theme_pub()
  ag <- S5$agree %>% mutate(a = recode(a, MeanEns = "Mean ens."), b = recode(b, MeanEns = "Mean ens."))
  ag <- bind_rows(ag, ag %>% rename(a = b, b = a))
  f9b <- ggplot(ag, aes(a, b, fill = class_agreement_pct)) + geom_tile(colour = "white") +
    geom_text(aes(label = sprintf("%.1f", class_agreement_pct)), size = 3) +
    scale_fill_gradient(low = "#fff5eb", high = "#a63603", limits = c(30, 100), name = "%") +
    labs(x = NULL, y = NULL, title = "(b) Jenks class agreement (%)") + theme_pub()
  sdv <- apply(cbind(G$s_lgbm, G$s_rf, G$s_xgb), 1, sd)
  d9 <- data.frame(x = G$x, y = G$y, sd = sdv)[ok, ]
  f9c <- ggplot() + geom_raster(data = d9, aes(x, y, fill = sd)) +
    geom_sf(data = adm, fill = NA, colour = "grey25", linewidth = 0.2) +
    scale_fill_viridis_c(option = "magma", name = "SD") + coord_sf(crs = 32637, datum = NA) +
    labs(title = "(c) Between-model SD", x = NULL, y = NULL) + theme_void(base_size = 9) +
    theme(plot.title = element_text(face = "bold"))
  save_fig((f9a | f9b | f9c) + plot_layout(widths = c(1, 1, 1.3)), "Fig9_cross_model_robustness.png", w = 14, h = 4.8)
  # Fig 10: regional greenfield population share by model (range = model uncertainty)
  t7 <- S5$t7 %>% pivot_longer(c(LightGBM, XGBoost, RF, MeanEns), names_to = "model", values_to = "share") %>%
    mutate(region = factor(region, levels = rev(S5$t7$region)),
           flag = ifelse(grepl("tigray", region, ignore.case = TRUE), "Tigray: presence layer pre-conflict (see text)", NA))
  f10 <- ggplot(t7, aes(share, region)) +
    geom_segment(data = S5$t7 %>% mutate(region = factor(region, levels = rev(S5$t7$region))),
                 aes(x = min_across_models, xend = max_across_models, y = region, yend = region),
                 colour = "grey70", linewidth = 2.2, lineend = "round") +
    geom_point(aes(colour = model, shape = model), size = 2.3) +
    labs(x = "Population in greenfield-priority pixels (% of regional total)", y = NULL,
         colour = NULL, shape = NULL, title = "Regional greenfield share by classifier (bar = range across models)") +
    theme_pub()
  save_fig(f10, "Fig10_regional_share_by_model.png", w = 8, h = 6)
  TRUE
})

# =============================================================================
# S10 - SUMMARY OF EVERY NUMBER (summary_main_analysis.txt)
# =============================================================================
sink(file.path(OUT_DIR, "summary_main_analysis.txt"))
cat("SUMMARY OF THE MAIN ANALYSIS -", format(Sys.time()), "\n\n")
cat("== S0 design ==\n"); cat("rows raw/used:", S0$n_raw, "/", nrow(train), " presences:", sum(train$label == 1),
    " absences:", sum(train$label == 0), "\n")
cat("candidate continuous:", length(S0$cont_cols_candidate), " dropped:", paste(S0$dropped, collapse = ","),
    " retained continuous:", length(retained_cont), " categorical:", length(cat_cols),
    " model features:", S0$n_features, " dummies:", length(S0$dummies), "\n")
cat("CV blocks: polygons with", S0$blocks_sides, "sides,", S0$n_blocks, "blocks\n\n")
cat("== S2 metrics (inner-CV threshold) ==\n")
print(S2$summary %>% filter(rule == "inner_cv_TSSmax", metric %in% c("auc", "auc_pr", "tss", "kappa", "f1", "bal_acc", "thr")) %>%
        mutate(v = sprintf("%.3f +/- %.3f", mean, sd)) %>% select(model, metric, v) %>%
        pivot_wider(names_from = metric, values_from = v), width = 200)
cat("\n== S2 metrics with the test-fold threshold of script 05 (for comparison) ==\n")
print(S2$summary %>% filter(rule == "testfold_TSSmax", metric %in% c("tss", "kappa", "f1")) %>%
        mutate(v = sprintf("%.3f", mean)) %>% select(model, metric, v) %>% pivot_wider(names_from = metric, values_from = v))
cat("\n"); print(S2$pooled); cat("\n"); print(S2$tests, width = 200); cat("\n"); print(S2$calibration, width = 200)
cat("\n== S3 CV diagnostics ==\n"); print(S3$nnd); print(S3$moran); print(S3$vario)
print(S3$block %>% group_by(block_km) %>% summarise(auc_pooled = mean(auc_pooled), auc_fold_mean = mean(auc_fold_mean)))
cat("\n== S4 final model ==\n"); print(S4$verify); cat("TreeSHAP additivity:", S4$shap_check, "\n")
print(head(S4$shap, 15)); cat("dummy share of |SHAP|:", round(100 * sum(S4$shap$share[S4$shap$type == "dummy"]), 2), "%\n")
cat("top-5 cum share:", round(100 * S4$shap$cum_share[5], 1), "% ; top-10:", round(100 * S4$shap$cum_share[10], 1), "%\n")
cat("\n== S5 tables ==\n"); print(S5$t3, n = 40); print(S5$t4); print(S5$t5); print(S5$t6, width = 200)
print(S5$t7, width = 200); print(S5$rank_rho); print(S5$ts, width = 200); print(S5$ws, width = 200)
cat("rho(priority, gap):", S5$rho_gap, " rho(priority, equity-adjusted):", S5$rho_adj, " top-decile Jaccard:", S5$jac_top, "\n")
cat("national pop share in greenfield cells:", S5$nat_green_pop, "%\n"); print(S5$agree); print(S5$rho_mat)
cat("\n== S6 equity ==\n"); print(S6$out, width = 200); print(S6$addis, width = 200); print(S6$reg, width = 200)
cat("\n== S7 pseudo-absence ==\n"); print(S7$summary, width = 200, n = 40)
cat("\n== S8 presence sample ==\n"); print(S8$thinning, width = 200); print(S8$loro, n = 40)
cat("LORO pooled AUC:", S8$loro_pooled_auc, "\n")
cat("\n== S9 Ookla ==\n"); print(S9$base); print(S9$strat); print(S9$contam, width = 200); print(S9$regs, width = 200)
cat("rho regional greenfield vs Ookla-gap greenfield:", S9$rho_alt, " vs confirmed-gap:", S9$rho_conf, "\n")
cat("confirmed-gap greenfield km2:", S9$confirmed_km2, " Ookla-gap greenfield km2:", S9$ookla_gap_km2, "\n")
cat("\n== session ==\n"); print(sessionInfo())
sink()
terra::tmpFiles(current = TRUE, orphan = TRUE, old = TRUE, remove = TRUE)
say("############ ALL DONE - zip and send: %s ############", OUT_DIR)
