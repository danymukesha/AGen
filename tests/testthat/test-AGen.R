test_that("AGen package loads", {
    expect_true(requireNamespace("AGen", quietly = TRUE))
})

test_that("C++ training runs", {
    skip_on_cran()
    set.seed(123)
    # Create tiny dummy data
    data <- matrix(rbinom(20 * 10, 2, 0.5), nrow = 20)
    agData <- new("AGenData", SummarizedExperiment(assays = list(counts = data)))

    # Run extremely short training just to check compilation/linking
    model <- trainAGen(agData, epochs = 1, batch_size = 10)

    expect_is(model, "AGenModel")
    expect_true("g1_W" %in% names(model@weights))
})

test_that("Synthetic generation works", {
    skip_on_cran()
    # Use a mock model list
    mock_weights <- list(
        g1_W = matrix(rnorm(100 * 10), 10, 100),
        g1_b = matrix(0, 1, 10),
        g2_W = matrix(rnorm(10 * 30), 10, 30),
        g2_b = matrix(0, 1, 30),
        n_features = 30,
        latent_dim = 100
    )

    model <- new("AGenModel", weights = mock_weights, params = list(latent_dim = 100, n_snps = 10))

    syn <- simulateSD(model, n = 5)
    expect_is(syn, "AGenData")
    expect_equal(nrow(assay(syn)), 5)
    expect_equal(ncol(assay(syn)), 10)
})
