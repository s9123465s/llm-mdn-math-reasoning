#!/usr/bin/env Rscript
# fig4_plot.R (consistent model labels Qwen2.5-VL-3B-Instruct and Qwen3-32B)
#
# Run from the repository root:
#   Rscript code/figures/fig4_plot.R

suppressPackageStartupMessages(library(tidyverse))

ABC_PEAK_FILE <- "results/summaries/ABC_peak_r.csv"

NETWORK_LEVELS  <- c("MDN", "LN", "DMN")
NETWORK_COLOURS <- c(MDN = "#2a78d6", LN = "#eb6834", DMN = "#1baf7a")
INK2 <- "#5f5e5a"; MUTED <- "#8a8984"; LEGEND_B <- "#c9c8c2"
TEXT_SCALE <- 1.2

ABC_NET <- c(MD_netw = "MDN", Lang_netw = "LN", DM_netw = "DMN")
LLM_LEVELS <- c(
  "FoxBrain-70B",
  "Llama-3.1-8B",
  "Llama-3.3-70B-Instruct",
  "Qwen2.5-VL-3B-Instruct",
  "Qwen3-32B"
)

# --- load -----------------------------------------------------------------------------
peak <- read_csv(ABC_PEAK_FILE, show_col_types = FALSE) %>%
  mutate(network = unname(ABC_NET[Network]), llm = Model)

best_layers <- bind_rows(
  peak %>% transmute(llm, network, analysis = "B: LLM embeddings", r = r_B, layer = Peak_Layer_B),
  peak %>% transmute(llm, network, analysis = "C: Surface + LLM",  r = r_C, layer = Peak_Layer_C)
)
surface_baseline <- peak %>% group_by(network) %>%
  summarise(r = first(r_A), n_values = n_distinct(round(r_A, 10)), .groups = "drop")
if (any(surface_baseline$n_values > 1)) stop("Model A r differs between LLMs within a network in ", ABC_PEAK_FILE)
surface_baseline <- select(surface_baseline, network, r)

best_layers <- best_layers %>%
  mutate(
    llm = factor(llm, levels = LLM_LEVELS),
    network_code = as.character(network),
    network  = factor(network, levels = NETWORK_LEVELS),
    fill_key = ifelse(analysis == "B: LLM embeddings", network_code, "C")
  )
surface_baseline <- surface_baseline %>% mutate(network = factor(network, levels = NETWORK_LEVELS))

# --- plot -----------------------------------------------------------------------------
ANALYSIS_SHAPES <- c("B: LLM embeddings" = 21, "C: Surface + LLM" = 24)
ANALYSIS_LABELS <- c(
  "B: LLM embeddings" = "B: LLM embeddings",
  "C: Surface + LLM"  = "C: Sentence Feature + LLM embeddings"
)

fig4 <- ggplot(best_layers, aes(x = llm, y = r, group = analysis)) +
  geom_hline(
    data = surface_baseline,
    aes(yintercept = r, linetype = "A: Surface"),
    colour = MUTED, linewidth = 0.6
  ) +
  geom_hline(yintercept = 0, linetype = "dotted", colour = "grey60") +
  geom_point(aes(shape = analysis, colour = network_code, fill = fill_key),
             position = position_dodge(width = 0.5), size = 2.8, stroke = 0.7) +
  geom_text(
    aes(label = paste0("L", layer)),
    position = position_dodge(width = 0.5), vjust = -0.9, size = 3 * TEXT_SCALE, colour = INK2, show.legend = FALSE
  ) +
  facet_wrap(~network, nrow = 1) +
  scale_shape_manual(name = NULL, values = ANALYSIS_SHAPES, labels = ANALYSIS_LABELS) +
  scale_colour_manual(values = NETWORK_COLOURS, guide = "none") +
  scale_fill_manual(values = c(NETWORK_COLOURS, C = INK2), guide = "none") +
  scale_linetype_manual(
    name = NULL,
    values = c("A: Surface" = "dashed"),
    labels = c("A: Surface" = "A: Sentence Feature")
  ) +
  guides(
    linetype = guide_legend(order = 1, override.aes = list(colour = MUTED, linewidth = 0.6)),
    shape = guide_legend(order = 2, override.aes = list(colour = INK2, fill = c(LEGEND_B, INK2), size = 2.6))
  ) +
  theme_classic(base_size = 12 * TEXT_SCALE) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    legend.position = "top",
    legend.box = "horizontal",
    legend.margin = margin(1, 4, 1, 4)
  ) +
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.09))) +
  labs(x = NULL, y = "Cross-validated Pearson r", shape = NULL, linetype = NULL)

# --- save -----------------------------------------------------------------------------
dir.create("results/figures", showWarnings = FALSE, recursive = TRUE)
ggsave("results/figures/fig4_model_comparison.pdf", fig4, width = 9, height = 7)
ggsave("results/figures/fig4_model_comparison.png", fig4, width = 9, height = 7, dpi = 300, bg = "white")
source_data <- bind_rows(
  best_layers %>% transmute(network = as.character(network), analysis, llm = as.character(llm), layer, r),
  surface_baseline %>% transmute(network = as.character(network), analysis = "A: Surface", llm = NA_character_, layer = NA, r)
) %>% arrange(factor(network, levels = NETWORK_LEVELS), analysis, llm)
write_csv(source_data, "results/summaries/fig4_source_data.csv")
message("Data: ", ABC_PEAK_FILE)
message("Saved results/figures/fig4_model_comparison.[pdf|png] and results/summaries/fig4_source_data.csv")
