#!/usr/bin/env Rscript
# fig3_plot.R
# Outputs both individual panels (fig3a..fig3d) and combined figure (fig3_reliability)
# Clean ROI labels without voxel percentages

source("code/figures/utils_figures.R")
suppressPackageStartupMessages(library(patchwork))

FIGURE_SIZE_PX <- c(width = 1320, height = 740)
PANEL_SIZE_PX  <- list(
  a = c(width = 1320, height = 320),
  b = c(width = 480,  height = 460),
  c = c(width = 480,  height = 460),
  d = c(width = 480,  height = 460)
)
TEXT_SCALE <- 1.2
BASE_PT    <- 11

NETWORK_LEVELS  <- c("MDN", "DMN", "LN")
NETWORK_COLOURS <- c(MDN = "#2a78d6", DMN = "#1baf7a", LN = "#eb6834")
INK <- "#222222"; INK2 <- "#5f5e5a"; GRID <- "#eeeeee"; SURFACE <- "#ffffff"

fmt <- function(x, d = 3) paste0(ifelse(x < 0, "-", ""), formatC(abs(x), format = "f", digits = d))
txt <- function(pt) pt / .pt

clean_roi_name <- function(reg, meas) {
  s <- ifelse(is.na(reg) | reg == "", as.character(meas), as.character(reg))
  s <- str_remove(s, "\\.nii$")
  s <- str_remove(s, "_-?\\d+_-?\\d+_-?\\d+$")
  s <- str_remove(s, "^(MD|DM|Lang)_")
  s
}

# --- load & prepare data --------------------------------------------------------------
rel_raw <- read_processed("fig3_reliability.csv") %>%
  mutate(
    network = factor(network, levels = NETWORK_LEVELS),
    sb_r    = if ("median_sb_r" %in% names(.)) median_sb_r else (2 * median_raw_r / (1 + median_raw_r))
  )

roi_counts <- rel_raw %>%
  filter(level == "ROI") %>%
  count(network, name = "n_rois")

net_df <- rel_raw %>%
  filter(level == "Network") %>%
  left_join(roi_counts, by = "network") %>%
  arrange(factor(network, levels = NETWORK_LEVELS)) %>%
  mutate(
    y_idx = rev(seq_len(n())),
    y_lab = paste0(network, "\n(", n_rois, " ROIs)"),
    y_raw = y_idx + 0.14,
    y_sb  = y_idx - 0.14
  )

roi_df <- rel_raw %>%
  filter(level == "ROI") %>%
  mutate(roi_label = clean_roi_name(region, measure))

# --- Panel a: Forest plot for whole-network composite reliability ---------------------
tb <- BASE_PT * TEXT_SCALE
pt <- function(rel = 1) txt(tb * rel)

net_long <- bind_rows(
  net_df %>% transmute(
    network, y = y_raw, x = median_raw_r, xmin = raw_low, xmax = raw_high,
    metric = "Raw split-half r (95% interval)",
    lbl = paste0("raw r = ", fmt(median_raw_r)),
    lbl_x = pmax(raw_high, median_raw_r) + 0.012
  ),
  net_df %>% transmute(
    network, y = y_sb, x = sb_r, xmin = NA_real_, xmax = NA_real_,
    metric = "Spearman\u2013Brown corrected reliability",
    lbl = paste0("SB = ", fmt(sb_r)),
    lbl_x = sb_r + 0.014
  )
) %>%
  mutate(
    metric = factor(metric, levels = c("Raw split-half r (95% interval)", "Spearman\u2013Brown corrected reliability")),
    fill_col = ifelse(metric == "Raw split-half r (95% interval)", as.character(network), "open")
  )

pa <- ggplot(net_long, aes(x = x, y = y)) +
  geom_hline(yintercept = c(1.5, 2.5), colour = GRID, linewidth = 0.45) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey65", linewidth = 0.5) +
  geom_linerange(
    data = ~ filter(.x, !is.na(xmin)),
    aes(xmin = xmin, xmax = xmax, colour = network),
    linewidth = 0.85
  ) +
  geom_point(
    aes(shape = metric, colour = network, fill = fill_col),
    size = 3.8, stroke = 0.95
  ) +
  geom_text(
    data = ~ filter(.x, metric == "Raw split-half r (95% interval)"),
    aes(x = lbl_x, label = lbl, colour = network),
    hjust = 0, size = pt(0.80), fontface = "bold", show.legend = FALSE
  ) +
  geom_text(
    data = ~ filter(.x, metric == "Spearman\u2013Brown corrected reliability"),
    aes(x = lbl_x, label = lbl),
    hjust = 0, size = pt(0.76), colour = INK2, show.legend = FALSE
  ) +
  scale_y_continuous(breaks = net_df$y_idx, labels = net_df$y_lab, expand = expansion(mult = c(0.16, 0.16))) +
  scale_x_continuous(limits = c(-0.12, 0.43), breaks = seq(-0.1, 0.4, 0.1)) +
  scale_colour_manual(values = NETWORK_COLOURS, guide = "none") +
  scale_fill_manual(values = c(NETWORK_COLOURS, open = SURFACE), guide = "none") +
  scale_shape_manual(
    name = NULL,
    values = c("Raw split-half r (95% interval)" = 23, "Spearman\u2013Brown corrected reliability" = 23),
    guide = guide_legend(
      override.aes = list(colour = INK2, fill = c(INK2, SURFACE), size = 3.5, stroke = 0.9)
    )
  ) +
  labs(
    x = "Centered split-half reliability (voxel-averaged whole-network BOLD signal)",
    y = NULL,
    title = "Whole-network BOLD composite reliability"
  ) +
  theme_classic(base_size = tb) +
  theme(
    text = element_text(colour = INK),
    axis.text = element_text(colour = INK, size = tb * 0.88),
    axis.title.x = element_text(colour = INK, size = tb * 0.88, margin = margin(t = 5)),
    axis.line = element_line(colour = INK, linewidth = 0.55),
    axis.ticks = element_line(colour = INK, linewidth = 0.5),
    legend.position = "top",
    legend.justification = "left",
    legend.text = element_text(colour = INK, size = tb * 0.84, margin = margin(l = 2, r = 14)),
    legend.margin = margin(0, 0, 2, 0),
    plot.title = element_text(face = "bold", size = tb * 0.98, hjust = 0, margin = margin(b = 2)),
    plot.tag = element_text(face = "bold", size = tb * 1.25),
    plot.margin = margin(6, 12, 8, 6)
  )

# --- Panels b, c, d: Clean _old-style forest plots for constituent ROIs ---------------
make_roi_panel <- function(net_code) {
  col_net <- NETWORK_COLOURS[[net_code]]
  net_r   <- net_df$median_raw_r[net_df$network == net_code][1]

  sub <- roi_df %>%
    filter(network == net_code) %>%
    arrange(median_raw_r) %>%
    mutate(y_pos = seq_len(n()))

  n_r <- nrow(sub)

  ggplot(sub, aes(x = median_raw_r, y = y_pos)) +
    geom_vline(xintercept = 0, linetype = "dashed", colour = "grey65", linewidth = 0.5) +
    geom_vline(xintercept = net_r, linetype = "dotdash", colour = col_net, linewidth = 0.65) +
    annotate(
      "text", x = net_r + 0.015, y = n_r + 0.72,
      label = paste0("Composite r = ", fmt(net_r)),
      hjust = 0, vjust = 0.5, size = pt(0.75), fontface = "bold", colour = col_net
    ) +
    geom_linerange(aes(xmin = raw_low, xmax = raw_high), colour = col_net, linewidth = 0.72) +
    geom_point(size = 2.9, colour = col_net, fill = col_net, shape = 21) +
    geom_text(
      aes(x = raw_high + 0.018, label = fmt(median_raw_r)),
      hjust = 0, size = pt(0.75), colour = INK2
    ) +
    scale_y_continuous(
      breaks = sub$y_pos, labels = sub$roi_label,
      limits = c(0.45, n_r + 1.15), expand = c(0, 0)
    ) +
    scale_x_continuous(limits = c(-0.26, 0.76), breaks = seq(-0.2, 0.6, 0.2)) +
    labs(
      x = "ROI split-half reliability (raw r)",
      y = NULL,
      title = paste0(net_code, " constituent ROIs")
    ) +
    theme_classic(base_size = tb) +
    theme(
      text = element_text(colour = INK),
      axis.text = element_text(colour = INK, size = tb * 0.84),
      axis.title.x = element_text(colour = INK, size = tb * 0.86, margin = margin(t = 4)),
      axis.line = element_line(colour = INK, linewidth = 0.55),
      axis.ticks = element_line(colour = INK, linewidth = 0.5),
      plot.title = element_text(face = "bold", size = tb * 0.95, colour = col_net, hjust = 0, margin = margin(b = 4)),
      plot.tag = element_text(face = "bold", size = tb * 1.25, colour = col_net),
      plot.margin = margin(6, 10, 6, 6)
    )
}

pb <- make_roi_panel("MDN")
pc <- make_roi_panel("DMN")
pd <- make_roi_panel("LN")

# --- save individual panels & combined figure -----------------------------------------
save_panel(pa, "fig3a_whole_network", PANEL_SIZE_PX$a)
save_panel(pb, "fig3b_MDN_ROIs",      PANEL_SIZE_PX$b)
save_panel(pc, "fig3c_DMN_ROIs",      PANEL_SIZE_PX$c)
save_panel(pd, "fig3d_LN_ROIs",       PANEL_SIZE_PX$d)

fig3_redesigned <- (pa + labs(tag = "a")) /
  ((pb + labs(tag = "b")) | (pc + labs(tag = "c")) | (pd + labs(tag = "d"))) +
  plot_layout(heights = c(0.95, 1.55))

save_panel(fig3_redesigned, "fig3_reliability", FIGURE_SIZE_PX)
