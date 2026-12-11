#!/usr/bin/env Rscript
# fig5_plot.R
# Reproduces Main Figure 5 (individual panels fig5a..fig5d and combined fig5_behaviour)
# directly from repository relative paths (results/summaries/ and results/model_predictions/).
#
# Run from the repository root:
#   Rscript code/figures/fig5_plot.R

source("code/figures/utils_figures.R")
suppressPackageStartupMessages(library(patchwork))

# --- paths & sizes --------------------------------------------------------------------
f5a_path  <- "results/summaries/fig5a_observed_brain_behavior.csv"
f5b_path  <- "results/summaries/fig5b_predicted_mdn_behavior.csv"
peak_path <- "results/summaries/Efficiency_peak_layers.csv"
null_path <- "results/model_predictions/refit_null_MDN_FoxBrain_L25.csv"

TEXT_SCALE       <- 1.2
BASE_PT          <- 12
PANEL_SIZE_PX    <- c(width = 600,  height = 500)
COMBINED_SIZE_PX <- c(width = 1200, height = 1000)

NETWORK_LEVELS <- c("MDN", "LN", "DMN")
NET_COL  <- c(MDN = "#2a78d6", LN = "#eb6834", DMN = "#1baf7a")
INK <- "#2b2b2a"; INK2 <- "#5f5e5a"; GRID <- "#e6e5e0"; SURFACE <- "#ffffff"; NULLFILL <- "#d3d1c7"

LLM_ORDER <- c(
  "FoxBrain-70B",
  "Llama-3.3-70B-Instruct",
  "Llama-3.1-8B",
  "Qwen2.5-VL-3B-Instruct",
  "Qwen3-32B"
)

# Updated statistics from item-level efficiency reanalysis (Main R6 / Table S10)
OBS_BB <- tibble(
  network   = factor(c("MDN", "LN", "DMN"), levels = NETWORK_LEVELS),
  partial_r = c(-0.262, 0.171, 0.107),
  boot_lo   = c(-0.429, 0.021, -0.073),
  boot_hi   = c(-0.060, 0.294, 0.321),
  p_adj     = c(0.017, 0.152, 0.427)
)
CONTRAST_SUBTITLE <- "MDN - LN: -0.43, adj. p = 0.003\nMDN - DMN: -0.37, adj. p = 0.002"
REFIT_ADJ_P <- 0.163

# --- helpers --------------------------------------------------------------------------
fmt   <- function(x, d = 3) paste0(ifelse(x < 0, "-", ""), formatC(abs(x), format = "f", digits = d))
fmt_p <- function(p, label = "p") ifelse(is.na(p), paste(label, "= n/a"),
                                         ifelse(p < 0.001, paste(label, "< 0.001"), paste(label, "=", formatC(p, format = "f", digits = 3))))
txt   <- function(size_pt) size_pt / .pt

theme_fig <- function(base) {
  theme_classic(base_size = base) %+replace% theme(
    text = element_text(colour = INK), axis.text = element_text(colour = INK2, size = base * 0.88),
    axis.title = element_text(colour = INK, size = base), axis.line = element_line(colour = INK2, linewidth = 0.35),
    axis.ticks = element_line(colour = INK2, linewidth = 0.35),
    panel.grid.major.y = element_line(colour = GRID, linewidth = 0.3),
    plot.title = element_text(face = "bold", size = base * 1.05, hjust = 0, margin = margin(0, 0, 4, 0)),
    plot.subtitle = element_text(size = base * 0.8, colour = INK2, hjust = 0, lineheight = 0.95, margin = margin(0, 0, 5, 0)),
    plot.tag = element_text(face = "bold", size = base * 1.25),
    plot.margin = margin(6, 10, 6, 6)
  )
}

# --- load -----------------------------------------------------------------------------
if (!file.exists(f5a_path) || !file.exists(peak_path)) {
  stop("Cannot find Figure 5 files in results/summaries/.", call. = FALSE)
}

IT <- read_csv(f5a_path, show_col_types = FALSE) %>%
  transmute(
    condition      = Condition,
    MDN_obs_adj    = MD_netw_resid,
    efficiency_adj = efficiency_resid
  )

PK <- read_csv(peak_path, show_col_types = FALSE) %>%
  mutate(llm = factor(Model, levels = LLM_ORDER))
THR_E <- PK$r_threshold_BY[1]
ceil  <- PK$noise_ceiling_SB[1]

null_df <- read_csv(null_path, na = c("", "NA"), show_col_types = FALSE)
obs <- null_df$partial_r[null_df$type == "observed"][1]
nul <- null_df$partial_r[null_df$type != "observed" | is.na(null_df$type)]

# --- panels ---------------------------------------------------------------------------
tb <- BASE_PT * TEXT_SCALE
pt <- function(rel) txt(tb * rel)

## a: observed MDN vs efficiency (residualized)
b <- OBS_BB[OBS_BB$network == "MDN", ]
IT$fillkey <- ifelse(IT$condition == "AWP", "MDN", "open")
pa <- ggplot(IT, aes(MDN_obs_adj, efficiency_adj)) +
  geom_smooth(method = "lm", formula = y ~ x, colour = INK, fill = GRID, linewidth = 0.6) +
  geom_point(aes(fill = fillkey), shape = 21, colour = NET_COL[["MDN"]], size = 2.2, stroke = 0.6) +
  annotate(
    "label", x = -Inf, y = -Inf, hjust = 0, vjust = 0, size = pt(0.85), colour = INK, lineheight = 0.95,
    fill = alpha(SURFACE, 0.85), label.size = 0, label.padding = unit(3, "pt"),
    label = paste0("partial r = ", fmt(b$partial_r), " [", fmt(b$boot_lo, 2), ", ", fmt(b$boot_hi, 2), "]\n",
                   fmt_p(b$p_adj, "adjusted p"))
  ) +
  scale_fill_manual(values = c(MDN = NET_COL[["MDN"]], open = SURFACE), guide = "none") +
  labs(
    x = "MDN response (residual)", y = "Efficiency (residual)",
    title = "MDN response and efficiency",
    subtitle = "residuals after condition and stimulus set\nfilled: AWP, open: NWP"
  ) +
  theme_fig(tb)

## b: network specificity
pb <- ggplot(OBS_BB, aes(network, partial_r, colour = network)) +
  geom_hline(yintercept = 0, colour = INK2, linewidth = 0.3) +
  geom_errorbar(aes(ymin = boot_lo, ymax = boot_hi), width = 0, linewidth = 0.7) +
  geom_point(size = 3.2) +
  geom_text(aes(y = boot_hi, label = fmt_p(p_adj, "adj. p")), vjust = -0.8, size = pt(0.8), colour = INK2) +
  scale_colour_manual(values = NET_COL, guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.16))) +
  labs(
    x = NULL, y = "Partial r with efficiency (95% CI)",
    title = "Network specificity",
    subtitle = CONTRAST_SUBTITLE
  ) +
  theme_fig(tb)

## c: LLM embeddings predict efficiency
pc <- ggplot(PK, aes(llm, Overall_R)) +
  geom_blank() +
  geom_hline(yintercept = ceil, colour = NULLFILL, linewidth = 2) +
  annotate("text", x = 0.6, y = ceil, label = paste0("noise ceiling ", fmt(ceil, 3)), hjust = 0, vjust = -0.7,
           size = pt(0.8), colour = INK2) +
  geom_hline(yintercept = THR_E, colour = INK2, linewidth = 0.45, linetype = "22") +
  annotate("text", x = 0.6, y = THR_E, label = paste0("corrected threshold r = ", fmt(THR_E)), hjust = 0, vjust = -0.7,
           size = pt(0.8), colour = INK2) +
  geom_point(size = 3.2, colour = INK) +
  geom_text(aes(label = paste0(fmt(Overall_R), "\nL", Layer)), vjust = -0.45, size = pt(0.8), colour = INK, lineheight = 0.9) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.2)) +
  labs(x = NULL, y = "Peak cross-validated r", title = "Efficiency score prediction performance") +
  theme_fig(tb) + theme(axis.text.x = element_text(angle = 35, hjust = 1, vjust = 1))

## d: predicted MDN x efficiency against the refit shuffle null
lab_d <- paste0("partial r = ", fmt(obs), "\n", fmt_p(REFIT_ADJ_P, "adjusted p"))
pd <- ggplot(data.frame(r = nul), aes(r)) +
  geom_histogram(bins = 40, fill = NULLFILL, colour = SURFACE, linewidth = 0.2) +
  geom_vline(xintercept = obs, colour = NET_COL[["MDN"]], linewidth = 0.9) +
  annotate("text", x = obs, y = Inf, label = lab_d, hjust = -0.08, vjust = 1.3, size = pt(0.85), colour = INK, lineheight = 0.95) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.35))) +
  labs(
    x = "Partial r, predicted MDN x efficiency", y = "Shuffles",
    title = "Predicted MDN vs refit null",
    subtitle = "MDN encoding refitted to responses shuffled\nwithin condition x set"
  ) +
  theme_fig(tb)

# --- save -----------------------------------------------------------------------------
save_panel(pa, "fig5a_MDN_efficiency",         PANEL_SIZE_PX)
save_panel(pb, "fig5b_network_specificity",    PANEL_SIZE_PX)
save_panel(pc, "fig5c_LLM_predict_efficiency", PANEL_SIZE_PX)
save_panel(pd, "fig5d_predMDN_null",           PANEL_SIZE_PX)

fig <- ((pa + labs(tag = "a")) | (pb + labs(tag = "b"))) / ((pc + labs(tag = "c")) | (pd + labs(tag = "d")))
save_panel(fig, "fig5_behaviour", COMBINED_SIZE_PX)
