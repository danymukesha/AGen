#' Train the Adversarial Genetics Model
#' 
#' Trains a GAN on provided genetic data using a high-performance C++ backend.
#' 
#' @param object An \code{AGenData} object containing real genotype data.
#' @param latent_dim Integer dimension of the noise vector (default 100).
#' @param epochs Number of training epochs (default 200).
#' @param batch_size Batch size for gradient descent (default 64).
#' @param lr Learning rate (default 0.0002).
#' @return An \code{AGenModel} object.
#' @export
#' @examples
#' # data <- matrix(rbinom(100*50, 2, 0.3), ncol=50)
#' # agData <- new("AGenData", SummarizedExperiment(assays=list(counts=data)))
#' # model <- trainAGen(agData, epochs=10)
setGeneric("trainAGen", function(object, latent_dim = 100, epochs = 200, batch_size = 64, lr = 0.0002) standardGeneric("trainAGen"))

#' @describeIn trainAGen Train model using C++ backend
setMethod("trainAGen", "AGenData", function(object, latent_dim = 100, epochs = 200, batch_size = 64, lr = 0.0002) {
  
  # Extract assay
  assay_data <- assay(object)
  
  # Preprocess
  X_train <- .prepare_data_cpp(assay_data)
  
  # Call C++ function
  cat("Initializing C++ Backend...\n")
  weights <- train_gan_cpp(
    X_real = X_train, 
    latent_dim = latent_dim, 
    epochs = epochs, 
    batch_size = batch_size, 
    lr = lr, 
    verbose = 1
  )
  
  cat("Training Complete.\n")
  
  # Construct model object
  new("AGenModel",
      weights = weights,
      params = list(latent_dim = latent_dim, n_snps = ncol(assay_data)))
})
