#' AGen Package Use Case: Generating Synthetic Genetic Data
#'
#' This script demonstrates how to use AGen package to train a GAN on real genetic data,
#' generate synthetic genetic variants, and evaluate the utility of the synthetic data.
#'
#' Prerequisites:
#' - AGen package installed and loaded
#' - Real genetic data in matrix format (samples x SNPs, values 0,1,2 for genotypes)
#' - Required R packages: SummarizedExperiment, ggplot2
#'
#' For this example, we'll simulate realistic genetic data to represent "actual" data.

# Load required packages
library(AGen)
library(SummarizedExperiment)
library(ggplot2)

# Step 1: Prepare Real Genetic Data
# In practice, load your actual genetic data here. For this example, we'll simulate realistic data.

set.seed(123) # For reproducibility

# Simulate genetic data: 1000 samples, 500 SNPs
n_samples <- 1000
n_snps <- 500

# Simulate genotypes (0,1,2) with realistic MAF distribution
simulate_genotypes <- function(n_samples, n_snps) {
    # Create MAF values (minor allele frequencies) - realistic distribution
    mafs <- rbeta(n_snps, 1.5, 3) # Beta distribution for MAF

    # Simulate genotypes for each SNP
    geno_mat <- matrix(0, nrow = n_samples, ncol = n_snps)

    for (i in 1:n_snps) {
        maf <- mafs[i]
        # Simulate genotypes based on MAF (Hardy-Weinberg equilibrium approximation)
        probs <- c((1 - maf)^2, 2 * maf * (1 - maf), maf^2)
        geno_mat[, i] <- sample(0:2, n_samples, prob = probs, replace = TRUE)
    }

    return(geno_mat)
}

# Generate realistic genetic data
real_geno_data <- simulate_genotypes(n_samples, n_snps)

# Create row and column names
rownames(real_geno_data) <- paste0("Sample_", 1:n_samples)
colnames(real_geno_data) <- paste0("SNP_", 1:n_snps)

# Create AGenData object
real_agendata <- SummarizedExperiment(assays = list(counts = real_geno_data))
real_agendata <- new("AGenData", real_agendata)

cat("Real genetic data prepared:\n")
cat("- Samples:", n_samples, "\n")
cat("- SNPs:", n_snps, "\n")
cat("- Data dimensions:", dim(assay(real_agendata)), "\n\n")

# Step 2: Train the GAN Model
cat("Training AGen model with full GAN backend...\n")
cat("Note: This uses C++ backend with real backpropagation for optimal results\n\n")

# Set parameters - optimized for better MAF correlation
latent_dim <- 100
epochs <- 2000 # More epochs for better convergence (1000-5000 recommended)
batch_size <- 64
lr <- 0.0002 # Standard GAN learning rate

cat("Training parameters:\n")
cat("- Latent dimension:", latent_dim, "\n")
cat("- Epochs:", epochs, "\n")
cat("- Batch size:", batch_size, "\n")
cat("- Learning rate:", lr, "\n\n")

# Train the model
trained_model <- trainAGen(
    object = real_agendata,
    latent_dim = latent_dim,
    epochs = epochs,
    batch_size = batch_size,
    lr = lr,
    verbose = 1
)

cat("Model training completed!\n\n")

# Step 3: Generate Synthetic Genetic Data
cat("Generating synthetic genetic data...\n")

n_synthetic <- 500 # Generate 500 synthetic samples

synthetic_agendata <- simulateSD(trained_model, n = n_synthetic)

cat("Synthetic data generated:\n")
cat("- Synthetic samples:", n_synthetic, "\n")
cat("- Data dimensions:", dim(assay(synthetic_agendata)), "\n\n")

# Step 4: Evaluate Utility of Synthetic Data
cat("Evaluating utility of synthetic data...\n")

evaluation_results <- evaluateUtility(real_agendata, synthetic_agendata)

cat("Evaluation completed!\n")
cat("Results summary:\n")
cat("- MAF Correlation:", round(evaluation_results$maf_correlation, 4), "\n")
cat("- LD Mean Absolute Error:", round(evaluation_results$ld_mean_absolute_error, 4), "\n")

# Interpretation guidelines:
# - MAF Correlation > 0.9: Excellent (synthetic data preserves allele frequencies)
# - MAF Correlation 0.7-0.9: Good (suitable for most analyses)
# - MAF Correlation < 0.7: Poor (may need more training or architectural improvements)
# - LD MAE < 0.05: Excellent (linkage patterns well preserved)
# - LD MAE 0.05-0.1: Good (acceptable for most applications)

if (evaluation_results$maf_correlation > 0.9) {
    cat("\n✓ Excellent results! Synthetic data maintains high statistical fidelity.\n")
} else if (evaluation_results$maf_correlation > 0.7) {
    cat("\n✓ Good results. Consider increasing epochs for further improvement.\n")
} else {
    cat("\n⚠ Results need improvement. Try:\n")
    cat("  - Increasing epochs (3000-5000)\n")
    cat("  - Adjusting learning rate (0.0001-0.0005)\n")
    cat("  - Increasing latent_dim (128-256)\n")
}

# The evaluation function also prints a MAF correlation plot
# Higher MAF correlation and lower LD MAE indicate better synthetic data quality

# Optional: Save synthetic data
# write.csv(assay(synthetic_agendata), "synthetic_genetic_data.csv")

cat("\nUse case completed successfully!\n")
cat("The synthetic data in 'synthetic_agendata' can now be used for downstream analyses,\n")
cat("such as association studies, while preserving privacy of the original data.\n")
