# =============================================================================
# 00_setup.R
# Telecom tower siting, Ethiopia - installs the R packages used by scripts 02-10.
# Run once:  source("00_setup.R")
# Developed with R 4.4 on Windows 11. Python packages for scripts 11-13: see
# requirements.txt (pip install -r requirements.txt).
# =============================================================================
if (getRversion() < "4.3.0") warning("The pipeline was developed with R 4.4; R >= 4.3 is recommended.")

required <- c(
  # spatial
  "terra", "sf", "tidyterra",
  # spatial cross-validation and diagnostics
  "blockCV", "spdep", "gstat", "FNN",
  # models
  "tidymodels", "rsample", "yardstick", "ranger", "xgboost", "lightgbm", "bonsai", "stacks", "maxnet",
  # interpretation
  "fastshap", "pdp", "vip",
  # statistics and classes
  "pROC", "classInt",
  # data handling
  "dplyr", "tidyr", "tibble", "readr", "purrr", "fs", "data.table", "jsonlite", "haven", "tidytext",
  # figures
  "ggplot2", "patchwork", "viridis", "scales"
)
missing <- setdiff(required, rownames(installed.packages()))
if (length(missing)) install.packages(missing, repos = "https://cloud.r-project.org")
invisible(lapply(required, requireNamespace, quietly = TRUE))
message("All ", length(required), " packages are installed.")
writeLines(capture.output(sessionInfo()), "sessionInfo.txt")
