#' Simulate Synthetic Genetic Data
#'
#' Generates new, synthetic genotype data from a trained AGenModel.
#'
#' @param model A trained \code{AGenModel} object.
#' @param n Number of synthetic samples to generate.
#' @return An \code{AGenData} object containing synthetic genotypes.
#' @export
#' @examples
#' # synthetic <- simulateSD(model, n = 500)
setGeneric("simulateSD", function(model, n = 100) standardGeneric("simulateSD"))

#' @describeIn simulate Generate using C++ backend
setMethod("simulateSD", "AGenModel", function(model, n = 100) {
    # Generate Noise
    noise <- matrix(rnorm(n * model@params$latent_dim), nrow = n, ncol = model@params$latent_dim)

    # Call C++ generation
    prob_mat <- generate_cpp(noise, model@weights)

    # Decode to 0,1,2
    syn_mat <- .decode_genotype_cpp(prob_mat)

    # Row/Col names
    rownames(syn_mat) <- paste0("SYN_", 1:n)
    colnames(syn_mat) <- paste0("SNP_", 1:ncol(syn_mat))

    # Return Object
    se <- SummarizedExperiment(assays = list(counts = syn_mat))
    new("AGenData", se)
})
