# DAPO 2025-2026
# Team LambDA
# Latent Factors Making You Age:
# Senescence Biomarker Drivers and Anomaly Detection
# Final R Code

## Install & load packages ----
#install.packages(c("ggplot2", "stargazer", dplyr", "tidyr", "corrplot", "stats", "car", "readxl"))
library(ggplot2)
library(dplyr)
library(tidyr)
library(corrplot)
library(stats)
library(car)
library(readxl)
library(stargazer)

## Load the datasets ----
main <- read_excel("../DAPO initial.xlsx", sheet = 1)
delta <- read_excel("../DAPO initial.xlsx", sheet = 2)
cols_anthro <- c("weight", "BMI", "body fat", "VO2 max", "SBP", "DBP", "glu", "waist")
cols_demo <- c("Age")
cols_medic <- c("Obese", "Normal glucose", "DBP high", "SBP high", "Stage 1 Hypertension", "Stage 2 Hypertension", "Low pulse pressure")
cols_behav <- c("LPA", "MVPA", "VPA", "sedentary behavior", "standing", "steps", "sleep duration")
log_cell <- c("IL1b", "il6", "tnfa")
invlog_cell <- c("p21 log inverse", "p16 log inverse", "IL1b log inverse", "il6 log inverse", "tnfa log inverse")
senescence <- c("p16", "p21")
original <- c(senescence, log_cell, cols_anthro, cols_demo, cols_behav)

## Log variables ----
vars_to_log <- c(cols_behav, cols_anthro, cols_demo)
log_vars <- c()
for (p in vars_to_log) {
  new_col <- paste0("log_", p)
  if (any(main[[p]] <= 0, na.rm = TRUE)) {
    warning(p, " has values ≤ 0; using log1p()")
    main[[new_col]] <- log1p(main[[p]])
  } else {
    main[[new_col]] <- log(main[[p]])
  }
  log_vars <- c(log_vars, new_col)
}
log_anthro <- c("log_weight", "log_BMI", "log_body fat", "log_VO2 max", "log_SBP", "log_DBP", "log_glu", "log_waist")
log_behav <- c("log_LPA", "log_MVPA", "log_VPA", "log_sedentary behavior", "log_standing", "log_steps", "log_sleep duration")
log_demo <- c("log_Age")

## Exploratory Data Analysis ----
## Correlation matrix
cor_original <- cor(main[, original], use = "complete.obs")
corrplot(cor_original, order = "original", type = "upper", tl.col = "black", tl.srt = 45)
cor_log <- cor(main[,c(senescence, log_cell, log_vars)], use = "complete.obs")
corrplot(cor_log, order = "original", type = "upper", tl.col = "black", tl.srt = 45)
cor_medic <- cor(main[, c(log_cell, cols_behav, cols_medic)], use = "complete.obs")
corrplot(cor_medic, order = "original", type = "upper", tl.col = "black", tl.srt = 45)

## Econometric Analysis ----
## Full models
for (p in senescence) {
  fm_org <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, log_anthro, log_demo, log_behav)])
  ## fm_full <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, log_anthro, log_demo, log_behav, log_medic)])
  fm_age <- lm(as.formula(paste(p, "~ log_Age")), data = main[, c(p, log_demo)])
  ##cat("\n========== Full Model for", p, "==========\n")
  ##print(summary(fm_full))
  cat("\n========== Original Model for", p, "==========\n")
  print(summary(fm_org))
  cat("\n========== Age-only Model for", p, "==========\n")
  print(summary(fm_age))
}

## Individual models
for (p in senescence) {
  for (c in c(log_anthro, log_behav)) {
    fm_c <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, c, log_demo)])
    cat("\n========== Model:", p, "~", c, "==========\n")
    print(summary(fm_c))
  }
}

## Group models
for (p in senescence) {
  fm_anthro <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, cols_anthro, cols_demo)])
  fm_behav <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, cols_behav, cols_demo)])
  fm_medic <- lm(as.formula(paste(p, "~ .")), data = main[, c(p, cols_medic, cols_demo)])
  cat("\n========== Model:", p, "~ Anthropometric ==========\n")
  print(summary(fm_anthro))
  cat("\n========== Model:", p, "~ Behavioral ==========\n")
  print(summary(fm_behav))
  cat("\n========== Model:", p, "~ Medical ==========\n")
  print(summary(fm_medic))
}


     ##
    ###
     ##
     ##
     ##
   ######


## Explore combination of variables ----
## Setup & Initial Screen
outcomes <- c("p16", "p21")
mandatory_vars <- c("log_Age")
vars <- unique(c(log_vars))
vars <- setdiff(vars, mandatory_vars)

cat("Pre-screening variables...\n")
p_vals <- sapply(vars, function(v) {
  fmla_p16 <- as.formula(paste0("p16 ~ `", v, "`"))
  fmla_p21 <- as.formula(paste0("p21 ~ `", v, "`"))
  
  p_p16 <- coef(summary(lm(fmla_p16, data = main)))[2, 4]
  p_p21 <- coef(summary(lm(fmla_p21, data = main)))[2, 4]
  min(p_p16, p_p21)
})

# Keep variables that show at least weak univariate significance
keep_vars <- vars[p_vals < 0.5]
cat("Variables reduced from", length(vars), "to", length(keep_vars), "\n")

## Generate combinations
max_k <- min(7, length(keep_vars))

if (max_k == 0) {
  cat("Note: No background covariates passed pre-screening. Testing base mandatory models only.\n")
  combos <- list(character(0))
} else {
  combos <- unlist(lapply(1:max_k, function(k) combn(keep_vars, k, simplify = FALSE)), recursive = FALSE)
  combos <- c(list(character(0)), combos) # Include base model
}

cat("Testing", length(combos) * 2, "total models (combinations * outcomes). This may take a moment...\n")

## Clean Data and Search ----
dat <- na.omit(main[, c(outcomes, mandatory_vars, keep_vars)])

res_list <- list()
counter <- 1

for (y in outcomes) {
  for (covars in combos) {
    
    # Build formula safely escaping ALL variables with backticks
    escaped_mandatory <- paste0("`", mandatory_vars, "`", collapse = " + ")
    
    if (length(covars) > 0) {
      escaped_covars <- paste0("`", covars, "`", collapse = " + ")
      all_covars_str <- paste(escaped_mandatory, escaped_covars, sep = " + ")
      covars_record <- paste(c(mandatory_vars, covars), collapse = " + ")
    } else {
      all_covars_str <- escaped_mandatory
      covars_record <- paste(mandatory_vars, collapse = " + ")
    }
    
    fmla_str <- paste0(y, " ~ ", all_covars_str)
    
    # Fit model
    fit <- lm(as.formula(fmla_str), data = dat)
    fit_summary <- summary(fit)
    
    # Extract coefficients and p-value
    coef_no_int <- fit_summary$coefficients[-1, , drop = FALSE]
    min_p_val <- min(coef_no_int[, 4])
    
    # Find all significant variables
    p_vals_no_int <- coef_no_int[, 4]
    sig_vars_raw <- rownames(coef_no_int)[p_vals_no_int < 0.05]
    sig_vars <- gsub("`", "", sig_vars_raw)
    sig_count <- length(sig_vars)
    sig_vars_str <- paste(sig_vars, collapse = ",") 
    
    best_var_raw <- rownames(coef_no_int)[which.min(coef_no_int[, 4])]
    best_var <- gsub("`", "", best_var_raw)
    
    # Extract model evaluation
    fstat <- fit_summary$fstatistic
    overall_p <- ifelse(is.null(fstat), NA, pf(fstat[1], fstat[2], fstat[3], lower.tail = FALSE))
    adj_r2 <- fit_summary$adj.r.squared
    
    res_list[[counter]] <- data.frame(
      outcome = y, 
      covariates = covars_record,
      best_variable = best_var,
      formula_str = fmla_str,
      min_p_value = min_p_val,
      overall_p_value = overall_p,
      adj_r_squared = adj_r2,
      sig_count = sig_count,
      sig_vars_str = sig_vars_str,
      stringsAsFactors = FALSE
    )
    counter <- counter + 1
  }
}

## Compile and Review ----
# ---------------------------
results <- do.call(rbind, res_list)
results <- results[order(-results$sig_count, -results$adj_r_squared), ]

## Visualization ----
format_covars <- function(cov_str, sig_str) {
  vars_vec <- trimws(unlist(strsplit(cov_str, "\\+")))
  sig_vec <- if(is.na(sig_str) || sig_str == "") character(0) else unlist(strsplit(sig_str, ","))
  
  formatted_vec <- sapply(vars_vec, function(v) {
    if(v %in% sig_vec) paste0(v, "*") else v
  })
  paste(formatted_vec, collapse = " + ")
}

for (o in outcomes) {
  
    top_sub <- results %>%
    filter(outcome == o) %>%
    slice_head(n = 5) %>%
    mutate(Rank_Num = row_number(),
           Rank_Label = paste("Rank", row_number()))
  
  if(nrow(top_sub) == 0) {
    cat(sprintf("\nNo models found for %s.\n", o))
    next
  }

  top_sub$formatted_covariates <- mapply(format_covars, top_sub$covariates, top_sub$sig_vars_str)
  
  # Create a formatted legend block for the caption using the asterisked strings
  legend_text <- paste(paste0("Rank ", top_sub$Rank_Num, ": ", top_sub$formatted_covariates), collapse = "\n")
  
  # Pivot data
  plot_long <- top_sub %>%
    pivot_longer(
      cols = c(adj_r_squared, min_p_value, overall_p_value),
      names_to = "Metric",
      values_to = "Value"
    ) %>%
    mutate(
      Metric = factor(Metric, 
                      levels = c("adj_r_squared", "overall_p_value", "min_p_value"), 
                      labels = c("Adjusted R-Squared", "Overall Model P-Value", "Most Significant Variable P-Value")),
      Panel = ifelse(Metric == "Adjusted R-Squared", "Model Fit (Adj R²)", "Significance (P-Values)"),
      Panel = factor(Panel, levels = c("Model Fit (Adj R²)", "Significance (P-Values)"))
    )
  
    # Generate the plot
    outcome_plot <- ggplot(plot_long, aes(x = Rank_Label, y = Value, fill = Metric)) +
    geom_bar(stat = "identity", position = position_dodge2(preserve = "single", width = 0.8), color = "black", alpha = 0.8) +
    facet_wrap(~ Panel, scales = "free_y", ncol = 1) +
    scale_fill_brewer(palette = "Paired") +
    geom_hline(data = subset(plot_long, Panel == "Significance (P-Values)"), 
               aes(yintercept = 0.05), linetype = "dashed", color = "red", linewidth = 0.75) +
    labs(
      title = sprintf("Top 5 Regression Models for %s", toupper(o)),
      subtitle = "With anthropometric and behavioural variables, holding age constant",
      x = NULL,
      y = "Metric Value",
      caption = paste0("Model Variables (* indicates p < 0.05):\n", legend_text)
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(face = "bold", size = 14),
      plot.subtitle = element_text(size = 11, margin = margin(b = 10)),
      strip.text = element_text(face = "bold", size = 11, background = element_rect(fill = "gray90", color = NA)),
      axis.text.x = element_text(face = "bold", size = 11),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_text(size = 9),
      plot.caption = element_text(hjust = 0, size = 10, face = "italic", color = "grey30", margin = margin(t = 15)),
      panel.spacing = unit(1, "lines")
    )
  
  print(outcome_plot)
  cat(sprintf("\nSuccessfully plotted Top 5 models for %s.\n", o))
}


## Find and isolate most explainable model ----
cols_final <- c("log_waist", "log_MVPA", "log_SBP", "log_DBP", "log_weight")
final_models <- list()
for (p in senescence) {
  fml <- as.formula(paste(p, "~ ."))
  model_data <- main[, c(p, cols_final, cols_demo)]
  fm_final <- lm(fml, data = model_data)
  final_models[[p]] <- fm_final
  
  cat("\n========== Model:", p, "~", paste(cols_final, collapse = " + "), "==========\n")
  print(summary(fm_final))
}
stargazer(final_models[["p16"]], final_models[["p21"]],
          type   = "html",
          out    = "models.html",
          title  = "Final Models",
          digits = 3,
          model.numbers = FALSE)


     ####
   ##   ###
          ##
        ##
     ###
  ##########


## Residual diagnostics for fm_final on p16 ----
fm_final_p16 <- lm(as.formula(paste("p16 ~ .")), data = main[, c("p16", cols_final, cols_demo)])

cat("\n========== RESIDUAL ANALYSIS: p16 ~ log_waist, log_MVPA, log_SBP, log_DBP, log_weight ==========\n")

## Standard diagnostic plots
par(mfrow = c(2, 2))
plot(fm_final_p16)
par(mfrow = c(1, 1))

## Additional diagnostic plots
par(mfrow = c(2, 2))

## Histogram of residuals
hist(residuals(fm_final_p16), main = "Histogram of Residuals", xlab = "Residuals", col = "skyblue")

## Residuals vs Order
plot(residuals(fm_final_p16), main = "Residuals vs Order", ylab = "Residuals", xlab = "Observation Order", type = "p")
abline(h = 0, col = "red")

## Q-Q plot
qqnorm(residuals(fm_final_p16), main = "Q-Q Plot")
qqline(residuals(fm_final_p16), col = "red")

## ACF plot (autocorrelation)
acf(residuals(fm_final_p16), main = "ACF of Residuals")

par(mfrow = c(1, 1))

## Normality test
cat("\n[ Normality Tests ]\n")
shapiro_test <- shapiro.test(residuals(fm_final_p16))
cat("Shapiro-Wilk Test: W =", shapiro_test$statistic, ", p-value =", shapiro_test$p.value, "\n")
if (shapiro_test$p.value > 0.05) {
  cat("  -> Residuals appear normally distributed (p > 0.05)\n")
} else {
  cat("  -> Residuals may deviate from normality (p < 0.05)\n")
}

## Homoscedasticity (Breusch-Pagan)
cat("\n[ Homoscedasticity Test (Breusch-Pagan) ]\n")
bp_test <- car::ncvTest(fm_final_p16)
print(bp_test)
if (bp_test$p > 0.05) {
  cat("  -> Homoscedasticity assumption appears satisfied (p > 0.05)\n")
} else {
  cat("  -> Heteroscedasticity may be present (p < 0.05)\n")
}

## VIF
cat("\n[ Variance Inflation Factor (VIF) ]\n")
vif_values <- car::vif(fm_final_p16)
print(vif_values)
cat("  -> VIF > 5-10 suggests potential multicollinearity\n")

## Cook's distance
cat("\n[ Influential Observations (Cook's Distance) ]\n")
cooksd <- cooks.distance(fm_final_p16)
influential <- which(cooksd > 4/length(cooksd))
if (length(influential) > 0) {
  cat("Potentially influential observations (Cook's distance > 4/n):\n")
  print(influential)
} else {
  cat("No influential observations detected.\n")
}


     ######
   ##     ##
      ####
          ###
  ##      ##
    #######


## Plot individual p-values ----

# 1. Setup lists and target variables
p_value_list <- list()

# 2. Loop through the dependent variables
for (p in senescence) {
  
  # Create a temporary list to hold individual variable results for this marker
  temp_results <- list()
  
  # Loop through every single predictor individually
  for (v in c(log_anthro, log_behav)) {
    
    # Fit an individual model: target ~ predictor + covariates (Age)
    # Using backticks to safely handle spaces in variable names dynamically
    fmla_str <- paste0("`", p, "` ~ `", v, "` + `", paste(log_demo, collapse = "` + `"), "`")
    fm_indiv <- lm(as.formula(fmla_str), data = main)
    
    # Extract the coefficients
    coef_summary <- summary(fm_indiv)$coefficients
    
    # Strip backticks from row names to safely match the extracted variable
    vars_stripped <- gsub("`", "", rownames(coef_summary))
    var_idx <- which(vars_stripped == v)
    
    # Store the result strictly for the current variable 'v'
    temp_results[[v]] <- data.frame(
      Dependent = p,
      Variable = v,
      P_Value = coef_summary[var_idx, 4]
    )
  }
  
  # Bind all individual results for this dependent variable and store in the main list
  p_value_list[[p]] <- do.call(rbind, temp_results)
}

# 3. Combine list into a single dataframe
df_plot <- do.call(rbind, p_value_list)
rownames(df_plot) <- NULL

# --- Transform Data for Plotting ---
df_plot$Base_Variable <- toupper(df_plot$Variable)
df_plot$Target <- toupper(df_plot$Dependent)

# Label the source category (Anthro vs Behav) for faceted grouping
df_plot$Category <- ifelse(df_plot$Variable %in% cols_anthro, "Anthropometric", "Behavioral")

# Enforce order for Target Markers
df_plot$Target <- factor(df_plot$Target, levels = c("P16", "P21"))

# 4. Plotting the P-Values using ggplot2
p_val_main_plot <- ggplot(df_plot, aes(x = Base_Variable, y = P_Value, fill = Target)) +
  geom_bar(stat = "identity", width = 0.75, position = position_dodge(width = 0.75), color = "black", alpha = 0.8) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "red", linewidth = 1) +
  scale_fill_brewer(palette = "Paired", name = "Target Marker") +
  facet_grid(~ Category, scales = "free_x", space = "free_x") + # Split Anthro and Behav cleanly into panels
  labs(
    title = "Significance of Anthropometric & Behavioral Predictors",
    subtitle = "Individual main effects (Controlling for Age) across P16 and P21",
    x = "Predictor Variable",
    y = "P-Value"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    strip.text = element_text(face = "bold", size = 11, background = element_rect(fill = "gray90", color = NA)),
    axis.text.x = element_text(face = "bold", size = 9, angle = 45, hjust = 1), # Angled for readability
    axis.text.y = element_text(size = 9),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    panel.spacing = unit(1, "lines") # Give breathing room between the two panels
  )

# Display the plot
print(p_val_main_plot)


      ####
     ## ##
   ##   ##
  ##########
       ##
      ####


## Loop through cellular variables individuall as well ----

p_value_list <- list()

# 2. Loop through the dependent variables
for (p in senescence) {
  
  # Create a temporary list to hold individual variable results for this marker
  temp_results <- list()
  
  # Loop through every single predictor individually in log_cell
  for (v in log_cell) {
    
    # Skip self-regression (e.g., evaluating p16's effect on p16)
    if (v == p) next
    
    # Fit an individual model: target ~ predictor + covariates (Age)
    # Using backticks to safely handle spaces in variable names dynamically
    fmla_str <- paste0("`", p, "` ~ `", v, "` + `", paste(log_demo, collapse = "` + `"), "`")
    fm_indiv <- lm(as.formula(fmla_str), data = main)
    
    # Extract the coefficients
    coef_summary <- summary(fm_indiv)$coefficients
    
    # Strip backticks from row names to safely match the extracted variable
    vars_stripped <- gsub("`", "", rownames(coef_summary))
    var_idx <- which(vars_stripped == v)
    
    # Store the result strictly for the current variable 'v'
    temp_results[[v]] <- data.frame(
      Dependent = p,
      Variable = v,
      P_Value = coef_summary[var_idx, 4]
    )
  }
  
  # Bind all individual results for this dependent variable and store in the main list
  p_value_list[[p]] <- do.call(rbind, temp_results)
}

# 3. Combine list into a single dataframe
df_plot <- do.call(rbind, p_value_list)
rownames(df_plot) <- NULL

# --- Transform Data for Plotting ---
df_plot$Base_Variable <- toupper(df_plot$Variable)
df_plot$Target <- toupper(df_plot$Dependent)

# Label the source category (Standardized to Cellular)
df_plot$Category <- "Cellular Biomarkers"

# Enforce order for Target Markers
df_plot$Target <- factor(df_plot$Target, levels = c("P16", "P21"))

# 4. Plotting the P-Values using ggplot2
p_val_main_plot <- ggplot(df_plot, aes(x = Base_Variable, y = P_Value, fill = Target)) +
  geom_bar(stat = "identity", width = 0.75, position = position_dodge(width = 0.75), color = "black", alpha = 0.8) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "red", linewidth = 1) +
  scale_fill_brewer(palette = "Paired", name = "Target Marker") +
  facet_grid(~ Category, scales = "free_x", space = "free_x") + # Retained for visual framing
  labs(
    title = "Significance of Cellular Biomarker Predictors",
    subtitle = "Individual main effects (Controlling for Age) across P16 and P21",
    x = "Predictor Variable",
    y = "P-Value"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    strip.text = element_text(face = "bold", size = 11, background = element_rect(fill = "gray90", color = NA)),
    axis.text.x = element_text(face = "bold", size = 11), # Removed 45-degree angle since there are fewer variables
    axis.text.y = element_text(size = 9),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    panel.spacing = unit(1, "lines") 
  )

# Display the plot
print(p_val_main_plot)


           #
         ## #
       ###   #
     ###      #
   ####        #
  ###############


     #######
    ### 
    ## ####
          ##
   ##    ###
     #####


## Delta dataset ----
## Group delta variables ----
colnames(delta)[1] <- "mvpa"
delta$'biomarker pca' <- NULL
cols_senescence <- c("delta p16", "delta p21")
cols_anthro <- c("delta waist", "delta vo2max", "delta weight", "delta BMI", "delta fat")
cols_bio <- c("delta il1b", "delta il6", "delta tnfa")

corr_all <- cor(delta, use = "complete.obs")
corrplot(corr_all, order = "original", type = "upper", tl.col = "black", tl.srt = 45)

## Create interaction variables ----
for (c in cols_anthro) {
  cleaned_name <- gsub("^delta\\s+", "", c)
  interaction_name <- paste(cleaned_name, "mvpa", sep = "_x_")
  delta[[interaction_name]] <- delta[[c]] * delta[['mvpa']]
}
cols_interaction <- c("waist_x_mvpa", "vo2max_x_mvpa", "weight_x_mvpa", "BMI_x_mvpa", "fat_x_mvpa")

## Econometric analysis for delta dataset ----
## Group models
for (p in cols_senescence) {
  fm_basic <- lm(as.formula(paste0("`", p, "` ~ .")), data = delta[, c(p, 'mvpa', cols_anthro, cols_bio)])
  fm_full <- lm(as.formula(paste0("`", p, "` ~ .")), data = delta[, c(p, 'mvpa', cols_anthro, cols_bio, cols_interaction)])
  fm_anthro <- lm(as.formula(paste0("`", p, "` ~ .")), data = delta[, c(p, 'mvpa', cols_anthro)])
  fm_anthro_full <- lm(as.formula(paste0("`", p, "` ~ .")), data = delta[, c(p, 'mvpa', cols_anthro, cols_interaction)])
  cat("\n========== Full Model for", p, "==========\n")
  print(summary(fm_full))
  cat("\n========== Basic Model for", p, "==========\n")
  print(summary(fm_basic))
  cat("\n========== Anthropometric Model for", p, "==========\n")
  print(summary(fm_anthro))
  cat("\n========== Anthropometric + Interaction Model for", p, "==========\n")
  print(summary(fm_anthro_full))
}

## Individual and interaction models
for (p in cols_senescence) {
  for (c in c(cols_anthro)) {
    fm_basic <- lm(as.formula(paste0("`", p, "` ~ `", c, "` + mvpa")), data = delta)
    cat("\n========== Basic Model for", p, "with", c, "==========\n")
    print(summary(fm_basic))
    interaction_name <- paste(gsub("^delta\\s+", "", c), "mvpa", sep = "_x_")
    fm_interaction <- lm(as.formula(paste0("`", p, "` ~ `", c, "` + mvpa + `", interaction_name, "`")), data = delta)
    cat("\n========== Interaction Model for", p, "with", c, "==========\n")
    print(summary(fm_interaction))
  }
}


       #####
     ##     
    ##  ###
   ###     ##
   ##     ##
     #####


## Extract and graph significance for individual and interaction variables ----
p_value_list <- list()

# 2. Loop through the dependent variables to extract p-values
for (p in cols_senescence) {
  
  temp_results <- list()
  
  for (v in cols_anthro) {
    # Determine the exact interaction variable name dynamically
    # e.g., "delta waist" -> "waist_x_mvpa"
    base_name <- gsub("^delta\\s+", "", v)
    int_var <- paste0(base_name, "_x_mvpa")
    
    # --- A. Standalone Model (Variable + MVPA covariate only) ---
    fmla_stand <- paste0("`", p, "` ~ `mvpa` + `", v, "`")
    fm_stand <- lm(as.formula(fmla_stand), data = delta)
    coef_stand <- summary(fm_stand)$coefficients
    
    # Extract P-value safely
    vars_stand <- gsub("`", "", rownames(coef_stand))
    idx_stand <- which(vars_stand == v)
    
    df_stand <- data.frame(
      Dependent = p,
      Variable = v,
      P_Value = coef_stand[idx_stand, 4]
    )
    
    # --- B. Interaction Model (Variable + MVPA + Interaction only) ---
    fmla_int <- paste0("`", p, "` ~ `mvpa` + `", v, "` + `", int_var, "`")
    fm_int <- lm(as.formula(fmla_int), data = delta)
    coef_int <- summary(fm_int)$coefficients
    
    # Extract P-value safely
    vars_int <- gsub("`", "", rownames(coef_int))
    idx_int <- which(vars_int == int_var)
    
    df_int <- data.frame(
      Dependent = p,
      Variable = int_var,
      P_Value = coef_int[idx_int, 4]
    )
    
    # Store in temp list
    temp_results[[paste0(v, "_stand")]] <- df_stand
    temp_results[[paste0(v, "_int")]] <- df_int
  }
  
  # Combine results for this target marker
  p_value_list[[p]] <- do.call(rbind, temp_results)
}

# 3. Combine list into a single dataframe
p_value_df <- do.call(rbind, p_value_list)
rownames(p_value_df) <- NULL # Clean up row names

# --- NEW FIX: Strip backticks that lm() automatically adds to variables with spaces ---
p_value_df$Variable <- gsub("`", "", p_value_df$Variable)

# --- Filter and Transform Data for 4-Bar Grouping ---
# Isolate only anthropometric main effects and their interactions
# Note: 'mvpa' main effect is intentionally excluded from the plot per your instructions
df_plot <- p_value_df[p_value_df$Variable %in% c(cols_anthro, cols_interaction), ]

# Extract the base variable name (e.g., "waist" from "delta waist" or "waist_x_mvpa")
df_plot$Base_Variable <- gsub("^delta\\s+", "", df_plot$Variable)
df_plot$Base_Variable <- gsub("_x_mvpa$", "", df_plot$Base_Variable)
df_plot$Base_Variable <- toupper(df_plot$Base_Variable)

# Clean the Target Marker name (P16, P21)
df_plot$Target <- toupper(gsub("^delta\\s+", "", df_plot$Dependent))

# Label the Term Type as requested
df_plot$Effect_Type <- ifelse(grepl("_x_mvpa$", df_plot$Variable), "Interaction", "Standalone")

# Create the distinct 4-category group for plotting
df_plot$Bar_Group <- paste(df_plot$Target, df_plot$Effect_Type)

# Enforce the specific factor ordering you requested
df_plot$Bar_Group <- factor(df_plot$Bar_Group, 
                            levels = c("P16 Standalone", "P16 Interaction", 
                                       "P21 Standalone", "P21 Interaction"))

# 4. Plotting the P-Values using ggplot2
p_val_plot <- ggplot(df_plot, aes(x = Base_Variable, y = P_Value, fill = Bar_Group)) +
  geom_bar(stat = "identity", width = 0.75, position = position_dodge(width = 0.75), color = "black", alpha = 0.8) +
  geom_hline(yintercept = 0.05, linetype = "dashed", color = "red", linewidth = 1) +
  scale_fill_brewer(palette = "Paired", name = "Model Term") +
  labs(
    title = "Significance of Anthropometric Predictors & MVPA Interactions",
    subtitle = "Comparing Main Effects (Standalone) and Interactions across P16 and P21",
    x = "Base Anthropometric Variable",
    y = "P-Value"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    axis.text.x = element_text(face = "bold", size = 11),
    axis.text.y = element_text(size = 9),
    legend.position = "bottom",
    legend.title = element_text(face = "bold")
  )

# Display the plot
print(p_val_plot)


   #########
  ##    ###
        ##
       ##
      ##
    ####


## Box and whisker for control/MVPA groups
delta$mvpa_group <- factor(delta$mvpa, levels = c(0, 1), labels = c("Control", "Intervention"))
all_vars <- c(cols_senescence, cols_anthro, cols_bio)

for (var in all_vars) {
  ## Cleaning
  if (!var %in% names(delta)) next
  plot_data <- delta %>% filter(!is.na(.data[[var]]) & !is.na(mvpa_group))
  
  if (nrow(plot_data) > 2 && length(unique(plot_data$mvpa_group)) > 1) {
    
    ## Calculate ANOVA
    formula_str <- paste0("`", var, "` ~ mvpa_group")
    aov_res <- aov(as.formula(formula_str), data = plot_data)
    
    pval <- summary(aov_res)[[1]][["Pr(>F)"]][1]
    p_label <- ifelse(pval < 0.001, "ANOVA p < 0.001", sprintf("ANOVA p = %.4f", pval))
    clean_var_name <- gsub("^delta\\s+", "", var)
    
    ## Generate plot
    box_plot <- ggplot(plot_data, aes(x = mvpa_group, y = .data[[var]], fill = mvpa_group)) +
      geom_boxplot(alpha = 0.7, outlier.shape = 21, outlier.fill = "black") +
      scale_fill_manual(values = c("#A6CEE3", "#1F78B4")) +
      labs(
        title = paste("Distribution of", clean_var_name, "by MVPA"),
        subtitle = p_label,
        x = NULL,
        y = var,
      ) +
      theme_minimal() +
      theme(
        plot.title = element_text(face = "bold", size = 14),
        plot.subtitle = element_text(face = "italic", color = ifelse(pval < 0.05, "red", "black")),
        axis.title.y = element_text(face = "bold", size = 12),
        axis.text.x = element_text(face = "bold", size = 12),
        axis.text.y = element_text(face = "bold", size = 10),
        legend.position = "none"
      )
    print(box_plot)
    
    ## Export plots
    ##file_name <- paste0("boxplot_MVPA_", gsub(" ", "_", clean_var_name), ".png")
    ##ggsave(filename = file_name, plot = box_plot, width = 1600, height = 2400, units = "px")
    ##cat(paste("Exported:", file_name, "\n"))
  }
}