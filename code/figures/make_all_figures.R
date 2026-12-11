# make_all_figures.R
#
# One command to regenerate every manuscript figure (Figures 2-5) from
# results/summaries/, results/model_predictions/, and supp_data/.
# Run from the repo root: Rscript code/figures/make_all_figures.R
#
# (Figure 1, the study framework, is a schematic and has no plotting code.)
#
# Each figure script runs in its own R process, so a script that stops early
# cannot abort the others.

figure_scripts <- c(
  "Figure 2" = "code/figures/fig2_plot.R",
  "Figure 3" = "code/figures/fig3_plot.R",
  "Figure 4" = "code/figures/fig4_plot.R",
  "Figure 5" = "code/figures/fig5_plot.R"
)

rscript <- file.path(R.home("bin"), "Rscript")
status <- vapply(names(figure_scripts), function(figure) {
  message("=== ", figure, " ===")
  system2(rscript, figure_scripts[[figure]])
}, integer(1))

if (any(status != 0)) {
  stop("Failed: ", paste(names(status)[status != 0], collapse = ", "), call. = FALSE)
}
message("\nDone. See results/figures/ for output files.")
