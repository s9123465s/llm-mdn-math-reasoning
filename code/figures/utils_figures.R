# utils_figures.R
#
# Plotting helpers shared by the figure scripts in code/figures/
# (fig2_plot.R, fig3_plot.R, fig5_plot.R). Sourced, not run directly:
#   source("code/figures/utils_figures.R")
#
# Keeping these in one place guarantees that every figure uses the same
# condition colours, reads its inputs the same way, and exports at the same
# resolution.

suppressPackageStartupMessages(library(tidyverse))

# Arithmetic (AWP) / non-arithmetic (NWP) word problems
CONDITIONS        <- c("AWP", "NWP")
CONDITION_COLOURS <- c(AWP = "#2C7FB8", NWP = "#F28E2B")

# Panel sizes are specified in pixels on a 100 px-per-inch design canvas
# (e.g. 900 x 400 px = 9 x 4 in). PNGs are written at 300 dpi (3x the pixel
# size); PDFs are vector.
PX_PER_INCH <- 100

#' Read a summary CSV from results/summaries/ (with fallback to data/processed/ or data/).
read_processed <- function(file) {
  candidates <- c(
    file.path("results/summaries", file),
    file.path("data/processed", file),
    file.path("data", file)
  )
  hit <- candidates[file.exists(candidates)][1]
  if (is.na(hit)) {
    stop(file, " not found in results/summaries/, data/processed/, or data/.", call. = FALSE)
  }
  read_csv(hit, show_col_types = FALSE)
}

#' Save a figure as results/figures/<name>.pdf and results/figures/<name>.png.
#' @param size_px named numeric vector c(width = , height = ), in pixels.
save_panel <- function(plot, name, size_px) {
  width  <- size_px[["width"]]  / PX_PER_INCH
  height <- size_px[["height"]] / PX_PER_INCH
  dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
  ggsave(file.path("results/figures", paste0(name, ".pdf")), plot, width = width, height = height)
  ggsave(file.path("results/figures", paste0(name, ".png")), plot, width = width, height = height, dpi = 300, bg = "white")
  message("Saved results/figures/", name, ".[pdf|png]")
}
