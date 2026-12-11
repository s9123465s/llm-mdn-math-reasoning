#!/usr/bin/env Rscript
# Install R packages required by code/figures/*.R (Main Figures 2-5)
pkgs <- c("tidyverse", "dplyr", "tidyr", "readr", "purrr", "tibble", "ggplot2", "patchwork", "scales")
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing) > 0) {
  install.packages(missing, repos = "https://cloud.r-project.org")
}
message("All required R packages are installed.")
