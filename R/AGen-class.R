#' AGenModel
#'
#' An S4 class representing a trained GAN model.
#' @slot weights A list of matrices containing the neural network weights.
#' @slot params A list of hyperparameters (latent_dim, n_snps).
#' @export
setClass("AGenModel",
    slots = c(
        weights = "list",
        params = "list"
    )
)

#' AGenData
#'
#' An S4 class extending SummarizedExperiment for Genetic Data.
#' @slot assay Matrix of genotypes (Samples x SNPs).
#' @export
setClass("AGenData",
    contains = "SummarizedExperiment"
)

#' Class AGenData
#'
#' Extends SummarizedExperiment to hold genetic data and metadata.
#'
#' @export
setClass(
    "AGenData",
    contains = "SummarizedExperiment"
)
