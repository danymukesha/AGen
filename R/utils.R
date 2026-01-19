#' Prepare Data for C++ GAN
#'
#' Converts genotypes (0,1,2) to a flattened binary probability matrix
#' compatible with the C++ engine.
#'
#' @param geno_mat A matrix of integers 0, 1, 2.
#' @return A numeric matrix with 3 columns per SNP.
#' @keywords internal
.prepare_data_cpp <- function(geno_mat) {
    # Impute NAs
    geno_mat[is.na(geno_mat)] <- 1

    n <- nrow(geno_mat)
    p <- ncol(geno_mat)

    # Output: N x (P*3)
    # Encoding: [Prob_AA, Prob_AB, Prob_BB]
    output <- matrix(0, nrow = n, ncol = p * 3)

    for (i in 1:p) {
        col_start <- (i - 1) * 3 + 1
        col_end <- (i - 1) * 3 + 3

        # Homozygous Reference (0)
        output[geno_mat[, i] == 0, col_start] <- 1
        # Heterozygous (1)
        output[geno_mat[, i] == 1, col_start + 1] <- 1
        # Homozygous Alternate (2)
        output[geno_mat[, i] == 2, col_start + 2] <- 1
    }

    return(output)
}

#' Decode C++ Probabilities to Genotypes
#'
#' Takes the raw probability output from the C++ GAN and samples
#' discrete genotypes (0, 1, 2).
#'
#' @param prob_mat Matrix N x (P*3).
#' @return Matrix N x P of genotypes.
#' @keywords internal
.decode_genotype_cpp <- function(prob_mat) {
    n <- nrow(prob_mat)
    p <- ncol(prob_mat) / 3

    geno_vec <- integer(n * p)

    for (i in 1:p) {
        idxs <- ((i - 1) * 3 + 1):((i - 1) * 3 + 3)
        # Normalize to ensure valid probability distribution
        block <- prob_mat[, idxs]
        block_norm <- block / rowSums(block)

        # Argmax sampling (Deterministic generation)
        max_idx <- apply(block_norm, 1, which.max) - 1
        geno_vec[((i - 1) * n + 1):(i * n)] <- max_idx
    }

    return(matrix(geno_vec, nrow = n, ncol = p))
}
