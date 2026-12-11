#!/usr/bin/env Rscript
# fig2_plot.R
# Reproduces Main Figure 2 (panels a, b, c and combined figure) directly from
# repository relative paths (supp_data/, results/summaries/, results/model_predictions/).
#
# Run from the repository root:
#   Rscript code/figures/fig2_plot.R

source("code/figures/utils_figures.R")
suppressPackageStartupMessages(library(patchwork))
if (!exists("CONDITIONS")) CONDITIONS <- c("AWP", "NWP")

# --- paths & constants ----------------------------------------------------------------
SUM_FILE   <- "supp_data/Supplementary_Data_1_ModelB_876layers.csv"
PEAK_FILE  <- "results/summaries/ModelB_peak_layers.csv"
PRED_DIR   <- "results/model_predictions/ModelB_peaks"

NETWORK_LEVELS  <- c("MDN", "LN", "DMN")
NETWORK_LABELS  <- c(MDN = "Multiple-demand network", LN = "Language network", DMN = "Default mode network")
NETWORK_COLOURS <- c(MDN = "#2a78d6", LN = "#eb6834", DMN = "#1baf7a")
INK <- "#2b2b2a"; INK2 <- "#5f5e5a"; GRID <- "#e6e5e0"; BAND <- "#e2e1db"; SURFACE <- "#ffffff"

ABC_NET <- c(MD_netw = "MDN", Lang_netw = "LN", DM_netw = "DMN")
LLM_DISPLAY_LEVELS <- c(
  "FoxBrain-70B",
  "Llama-3.1-8B",
  "Llama-3.3-70B-Instruct",
  "Qwen2.5-VL-3B-Instruct",
  "Qwen3-32B"
)
LLM_SHAPES <- c(21, 24, 22, 23, 25)

# Refit-test BY-adjusted P for predicted AWP - NWP difference (family F6)
REFIT_P_ADJ <- c(MDN = 0.036, LN = 1.000, DMN = 1.000)
P_LABEL     <- "refit adjusted "
# Partial r | condition, set for FoxBrain-70B peak layers (Table S5)
PARTIAL_R   <- c(MDN = 0.312, LN = 0.239, DMN = 0.088)

SENS_FILE    <- "results/summaries/fig2d_condition_sensitivity.csv"
BRAIN_IMAGES <- c(MDN = "data/figure_assets/brain_MDN.png", LN = "data/figure_assets/brain_LN.png", DMN = "data/figure_assets/brain_DMN.png")

PANEL_SIZE_PX <- list(A = c(width = 900, height = 400), B = c(width = 900, height = 400),
                      C = c(width = 900, height = 480), D = c(width = 600, height = 480))
PT_SIZE_A     <- 0.32
LEGEND_SIZE_A <- 0.28
LEGEND_TEXT_A <- 0.75
LEGEND_ROWS_A <- 1
LEGEND_GAP_A  <- 8
COMBINED_MM   <- c(width = 180, height = 200)
TEXT_SCALE          <- 1.25
TEXT_SCALE_COMBINED <- 1.25
STRIP_TEXT_REL      <- 0.85

# --- helpers --------------------------------------------------------------------------
as_network_factor <- function(df) {
  mutate(df,
         network_code = as.character(network),
         network = factor(network, levels = NETWORK_LEVELS, labels = NETWORK_LABELS[NETWORK_LEVELS])
  )
}
fmt   <- function(x, d = 3) paste0(ifelse(x < 0, "-", ""), formatC(abs(x), format = "f", digits = d))
fmt_p <- function(p) ifelse(p < 0.001, "< 0.001", paste("=", formatC(p, format = "f", digits = 3)))
txt   <- function(base, rel = 1) base * rel / .pt

theme_fig <- function(base) {
  theme_classic(base_size = base) %+replace% theme(
    text = element_text(colour = INK), axis.text = element_text(colour = INK2, size = base * 0.88),
    axis.title = element_text(colour = INK, size = base), axis.line = element_line(colour = INK2, linewidth = 0.35),
    axis.ticks = element_line(colour = INK2, linewidth = 0.35),
    panel.grid.major.y = element_line(colour = GRID, linewidth = 0.3),
    strip.background = element_blank(), strip.text = element_text(colour = INK, face = "bold", size = base * STRIP_TEXT_REL, margin = margin(2, 0, 4, 0)),
    legend.position = "bottom", legend.text = element_text(colour = INK2, size = base * 0.88), legend.title = element_text(size = base * 0.92),
    plot.title = element_text(face = "bold", size = base * 1.05, hjust = 0, margin = margin(0, 0, 4, 0)),
    plot.tag = element_text(face = "bold", size = base * 1.25), panel.spacing.x = unit(0.8, "lines")
  )
}
network_rule <- function() {
  geom_segment(
    data = tibble(network = factor(NETWORK_LABELS, levels = NETWORK_LABELS), code = NETWORK_LEVELS),
    aes(x = -Inf, xend = Inf, y = Inf, yend = Inf, colour = code),
    inherit.aes = FALSE, linewidth = 1.2, show.legend = FALSE
  )
}

# --- load -----------------------------------------------------------------------------
sumB  <- read_csv(SUM_FILE, show_col_types = FALSE)
peakB <- read_csv(PEAK_FILE, show_col_types = FALSE)

sigB <- sumB %>% filter(p.adjust(Overall_P, method = "BY") < 0.05)
threshold <- min(abs(sigB$Overall_R))

peak_layers <- peakB %>%
  transmute(
    llm     = Model,
    network = unname(ABC_NET[Network]),
    r       = Peak_R,
    layer   = Peak_Layer
  ) %>%
  as_network_factor() %>%
  mutate(llm = factor(llm, levels = LLM_DISPLAY_LEVELS))

# Read FoxBrain-70B peak-layer predictions for panels b & c
fox_peaks <- peakB %>% filter(Model == "FoxBrain-70B")
pred_list <- lapply(seq_len(nrow(fox_peaks)), function(i) {
  net_disp <- unname(ABC_NET[fox_peaks$Network[i]])
  lyr      <- fox_peaks$Peak_Layer[i]
  f_pred   <- file.path(PRED_DIR, sprintf("result_FoxBrain-70B_Layer%d_%s.csv", lyr, net_disp))
  read_csv(f_pred, show_col_types = FALSE) %>%
    transmute(network = net_disp, condition = Condition, y_true, y_pred)
})
predictions <- bind_rows(pred_list) %>%
  as_network_factor() %>%
  mutate(condition = factor(condition, levels = CONDITIONS), fill_key = ifelse(condition == "AWP", network_code, "open"))

pooled_correlation <- predictions %>%
  group_by(network_code, network) %>%
  summarise(r = cor(y_true, y_pred), .groups = "drop") %>%
  mutate(partial_r = PARTIAL_R[network_code])

condition_stats <- predictions %>%
  group_by(network_code, network) %>%
  summarise(
    delta = mean(y_pred[condition == "AWP"]) - mean(y_pred[condition == "NWP"]),
    p_BY  = REFIT_P_ADJ[first(network_code)],
    .groups = "drop"
  )

sens <- if (file.exists(SENS_FILE)) read_csv(SENS_FILE, show_col_types = FALSE) else NULL

# --- panels ---------------------------------------------------------------------------
make_panels <- function(base, text_scale = 1, legend_rows_a = 1, wrap_strips_c = FALSE) {
  tb <- base * text_scale
  pt <- function(rel = 1) txt(tb, rel)

  ## a: peak r per LLM
  pa_data <- peak_layers %>% mutate(
    above = r >= threshold,
    fill_key = ifelse(above, network_code, "open"),
    lab = if ("layer" %in% names(.)) paste0(fmt(r), "\nL", layer) else fmt(r),
    below = r < threshold & r > threshold - 0.09
  )
  A <- ggplot(pa_data, aes(llm, r)) +
    geom_hline(yintercept = 0, colour = GRID, linewidth = 0.25) +
    geom_hline(yintercept = threshold, linetype = "22", colour = INK2, linewidth = 0.4) +
    geom_text(
      data = tibble(network = factor(NETWORK_LABELS[[tail(NETWORK_LEVELS, 1)]], levels = NETWORK_LABELS[NETWORK_LEVELS])),
      aes(x = Inf, y = threshold, label = paste0("corrected threshold r = ", fmt(threshold))),
      inherit.aes = FALSE, hjust = 1.02, vjust = -0.5, size = pt(0.72), colour = INK2
    ) +
    network_rule() +
    geom_point(aes(shape = llm, colour = network_code, fill = fill_key), size = base * PT_SIZE_A, stroke = 0.5) +
    geom_text(data = ~ filter(.x, !below), aes(label = lab), vjust = -0.55, nudge_y = 0.02, size = pt(0.7), colour = INK, lineheight = 0.85) +
    geom_text(data = ~ filter(.x, below), aes(label = lab), vjust = 1.45, nudge_y = -0.02, size = pt(0.7), colour = INK, lineheight = 0.85) +
    facet_wrap(~network, nrow = 1) +
    scale_shape_manual(
      values = setNames(LLM_SHAPES, LLM_DISPLAY_LEVELS), name = NULL,
      guide = guide_legend(nrow = legend_rows_a, override.aes = list(colour = INK2, fill = INK2, size = base * LEGEND_SIZE_A, stroke = 0.4))
    ) +
    scale_colour_manual(values = NETWORK_COLOURS, guide = "none") +
    scale_fill_manual(values = c(NETWORK_COLOURS, open = SURFACE), guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(0.06, 0.22))) +
    coord_cartesian(clip = "off") +
    labs(x = NULL, y = "Peak cross-validated r", title = "Peak encoding performance (filled: above corrected threshold)") +
    theme_fig(tb) + theme(
      axis.text.x = element_blank(), axis.ticks.x = element_blank(), axis.line.x = element_blank(),
      legend.text = element_text(colour = INK2, size = tb * LEGEND_TEXT_A, margin = margin(l = 3, r = LEGEND_GAP_A)),
      legend.key.size = unit(base * 0.9, "pt"), legend.key.width = unit(base * 0.8, "pt"),
      legend.margin = margin(0, 0, 0, 0), legend.box.spacing = unit(2, "pt")
    )

  ## b: observed vs predicted
  lab_b <- pooled_correlation %>% mutate(
    label = if ("partial_r" %in% names(.)) paste0("r = ", fmt(r), "\npartial r = ", fmt(partial_r)) else paste0("r = ", fmt(r))
  )
  B <- ggplot(predictions, aes(y_pred, y_true)) +
    network_rule() +
    geom_smooth(aes(group = 1), method = "lm", formula = y ~ x, colour = INK, fill = BAND, linewidth = 0.55, alpha = 0.8) +
    geom_point(aes(colour = network_code, fill = fill_key), shape = 21, size = base * 0.17, stroke = 0.45) +
    geom_text(data = lab_b, aes(x = -Inf, y = Inf, label = label), inherit.aes = FALSE, hjust = -0.08, vjust = 1.6,
              size = pt(0.8), colour = INK, lineheight = 0.9) +
    facet_wrap(~network, nrow = 1, scales = "free_x") +
    scale_colour_manual(values = NETWORK_COLOURS, guide = "none") +
    scale_fill_manual(values = c(NETWORK_COLOURS, open = SURFACE), guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(0.03, 0.18))) +
    coord_cartesian(clip = "off") +
    labs(x = "Cross-validated predicted response (FoxBrain-70B, peak layer)", y = "Observed response (z)",
         title = "Observed and predicted item responses (filled: AWP, open: NWP)") +
    theme_fig(tb)

  ## c: AWP vs NWP
  violin_top <- predictions %>% group_by(network, condition) %>%
    summarise(top = max(y_pred) + 3 * 1.1 * bw.nrd0(y_pred), .groups = "drop") %>% pull(top) %>% max()
  y_range <- c(min(predictions$y_pred, na.rm = TRUE), violin_top); y_span <- diff(y_range)
  bracket_y <- y_range[2] + 0.06 * y_span; tick_len <- 0.03 * y_span
  lab_c <- condition_stats %>% mutate(
    label = ifelse(
      p_BY < 0.05,
      sprintf(if (wrap_strips_c) 'atop(Delta*" = %s", "%s"*italic(P)*" %s")' else 'Delta*" = %s, %s"*italic(P)*" %s"',
              fmt(delta, 2), P_LABEL, fmt_p(p_BY)),
      sprintf('Delta*" = %s, n.s."', fmt(delta, 2))
    ),
    y = if (wrap_strips_c) bracket_y + 0.03 * y_span else y_range[2] + 0.13 * y_span
  )
  bracket <- lab_c %>% select(network) %>%
    crossing(tribble(~x, ~xend, ~y, ~yend,
                     1, 2, bracket_y, bracket_y,
                     1, 1, bracket_y, bracket_y - tick_len,
                     2, 2, bracket_y, bracket_y - tick_len))
  C <- ggplot(predictions, aes(condition, y_pred)) +
    network_rule() +
    geom_violin(aes(fill = network_code, alpha = condition), trim = FALSE, width = 0.78, adjust = 1.1,
                scale = "width", colour = NA) +
    geom_point(aes(colour = network_code, fill = fill_key), shape = 21, size = base * 0.13, stroke = 0.35,
               position = position_jitter(width = 0.06, height = 0, seed = 123)) +
    geom_boxplot(aes(fill = fill_key), width = 0.13, outlier.shape = NA, colour = INK, linewidth = 0.35, alpha = 0.75) +
    geom_segment(data = bracket, aes(x = x, xend = xend, y = y, yend = yend), inherit.aes = FALSE,
                 colour = INK, linewidth = 0.35) +
    geom_text(data = lab_c, aes(x = 1.5, y = y, label = label), parse = TRUE, size = pt(0.78), colour = INK,
              vjust = if (wrap_strips_c) 0 else 0.5) +
    facet_wrap(~network, nrow = 1, labeller = labeller(network = label_wrap_gen(if (wrap_strips_c) 16 else 100))) +
    scale_colour_manual(values = NETWORK_COLOURS, guide = "none") +
    scale_fill_manual(values = c(NETWORK_COLOURS, open = SURFACE), guide = "none") +
    scale_alpha_manual(values = c(AWP = 0.30, NWP = 0.12), guide = "none") +
    scale_y_continuous(expand = expansion(mult = c(0.04, if (wrap_strips_c) 0.30 else 0.12))) +
    coord_cartesian(clip = "off") +
    labs(x = "Condition", y = "Cross-validated predicted response", title = "Predicted condition difference") +
    theme_fig(tb)

  ## d: prediction beyond condition (optional)
  D <- NULL
  if (!is.null(sens)) {
    sd_ <- sens %>% mutate(
      network = factor(network, levels = NETWORK_LEVELS),
      measure = factor(measure, levels = c("Pooled r", "Partial r | condition, set", "Within AWP", "Within NWP"),
                       labels = c("Pooled", "Partial r\n| condition, set", "Within\nAWP", "Within\nNWP"))
    )
    D <- ggplot(sd_, aes(measure, r, colour = network)) +
      geom_hline(yintercept = 0, colour = INK2, linewidth = 0.3) +
      geom_errorbar(aes(ymin = lo, ymax = hi), width = 0, linewidth = 0.5, position = position_dodge(0.6)) +
      geom_point(size = base * 0.27, position = position_dodge(0.6)) +
      scale_colour_manual(values = NETWORK_COLOURS, name = NULL) +
      labs(x = NULL, y = "r (95% bootstrap CI)", title = "Prediction beyond condition") +
      theme_fig(tb) + theme(legend.position = "top", legend.justification = "right", legend.margin = margin(0, 0, -4, 0))
  }
  list(A = A, B = B, C = C, D = D)
}

# --- save -----------------------------------------------------------------------------
P <- make_panels(base = 12, text_scale = TEXT_SCALE, legend_rows_a = LEGEND_ROWS_A)
save_panel(P$A, "fig2a_peak_layer", PANEL_SIZE_PX$A)
save_panel(P$B, "fig2b_predicted_vs_observed", PANEL_SIZE_PX$B)
save_panel(P$C, "fig2c_condition_contrast", PANEL_SIZE_PX$C)
if (!is.null(P$D)) save_panel(P$D, "fig2d_condition_sensitivity", PANEL_SIZE_PX$D)

Q <- make_panels(base = 7, text_scale = TEXT_SCALE_COMBINED, wrap_strips_c = TEXT_SCALE_COMBINED > 1 && !is.null(sens))
rows <- list(Q$A + labs(tag = "a"), Q$B + labs(tag = "b"),
             if (is.null(Q$D)) Q$C + labs(tag = "c") else (Q$C + labs(tag = "c")) + (Q$D + labs(tag = "d")) + plot_layout(widths = c(1.35, 1)))
heights <- c(1, 1, 1)
if (all(file.exists(BRAIN_IMAGES)) && requireNamespace("png", quietly = TRUE)) {
  gl <- lapply(seq_along(NETWORK_LEVELS), function(i) grid::rasterGrob(png::readPNG(BRAIN_IMAGES[[NETWORK_LEVELS[i]]]), interpolate = TRUE,
                                                                       x = unit((2 * i - 1) / 6, "npc"), width = unit(0.31, "npc"), height = unit(1, "npc")))
  brains <- wrap_elements(full = grid::gTree(children = do.call(grid::gList, gl)))
  rows <- c(list(brains), rows); heights <- c(0.45, heights)
}
fig <- wrap_plots(rows, ncol = 1, heights = heights)
h <- COMBINED_MM[["height"]] + if (length(heights) == 4) 30 else 0
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
ggsave("results/figures/fig2_combined.pdf", fig, width = COMBINED_MM[["width"]], height = h, units = "mm", device = if (capabilities("cairo")) cairo_pdf else pdf)
ggsave("results/figures/fig2_combined.png", fig, width = COMBINED_MM[["width"]], height = h, units = "mm", dpi = 600, bg = "white")
message("Saved results/figures/fig2_combined.pdf / .png")
