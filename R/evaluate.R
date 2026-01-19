#' Evaluate Data Utility
#' 
#' Compares Minor Allele Frequency (MAF) and Linkage Disequilibrium (LD)
#' between real and synthetic datasets.
#' 
#' @param real An \code{AGenData} object containing real data.
#' @param synthetic An \code{AGenData} object containing synthetic data.
#' @return A list containing correlation metrics and a ggplot object.
#' @export
evaluateUtility <- function(real, synthetic) {
  
  real_mat <- assay(real)
  syn_mat <- assay(synthetic)
  
  # 1. Compare Minor Allele Frequencies
  calc_maf <- function(mat) {
    colMeans(mat, na.rm = TRUE) / 2
  }
  
  real_maf <- calc_maf(real_mat)
  syn_maf <- calc_maf(syn_mat)
  
  maf_corr <- cor(real_maf, syn_maf)
  
  plot_df <- data.frame(Real = real_maf, Synthetic = syn_maf)
  maf_plot <- ggplot(plot_df, aes(x = Real, y = Synthetic)) +
    geom_point(alpha = 0.5, color = "steelblue") +
    geom_smooth(method = "lm", color = "red", se = FALSE) +
    labs(title = "MAF Correlation",
         subtitle = paste("Correlation:", round(maf_corr, 4)),
         x = "Real MAF", y = "Synthetic MAF") +
    theme_minimal()
  
  # 2. Compare LD (R^2)
  # Sampling subset for speed
  n_snps <- ncol(real_mat)
  sample_snps <- sample(1:n_snps, min(100, n_snps))
  
  calc_ld <- function(mat, idx) {
    cor(mat[, idx], use = "pairwise.complete.obs")^2
  }
  
  real_ld <- calc_ld(real_mat, sample_snps)
  syn_ld <- calc_ld(syn_mat, sample_snps)
  
  # Extract upper triangle values
  get_upper_tri <- function(m) {
    m[upper.tri(m)]
  }
  
  ld_real_vals <- get_upper_tri(real_ld)
  ld_syn_vals <- get_upper_tri(syn_ld)
  
  ld_mae <- mean(abs(ld_real_vals - ld_syn_vals), na.rm = TRUE)
  
  # Print Report
  cat("AGen Utility Report:\n")
  cat(paste0("- MAF Correlation: ", round(maf_corr, 4), "\n"))
  cat(paste0("- LD Mean Absolute Error: ", round(ld_mae, 4), "\n"))
  
  # Return invisibly for scripting
  return(list(
    maf_correlation = maf_corr,
    ld_mae = ld_mae,
    maf_plot = maf_plot
  ))
}
