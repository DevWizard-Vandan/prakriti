#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;

  // Register standard dialects used by Prakriti IR pipelines
  registry.insert<mlir::func::FuncDialect,
                  mlir::arith::ArithDialect,
                  mlir::tensor::TensorDialect>();

  // Register Prakriti Physics-Native Experimental Dialect (`prk_exp`)
  registry.insert<mlir::prakriti::PrakritiDialect>();

  // Register Prakriti Transformation & Verification Passes
  mlir::prakriti::registerPrakritiPasses();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Prakriti Physics-Native MLIR Optimizer Driver\n",
                        registry));
}
