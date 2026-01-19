#include <Rcpp.h>

using namespace Rcpp;

// This file is needed to trigger the linker correctly for RcppArmadillo

// [[Rcpp::export]]
double cpp_test() {
    return 1.0;
}
