#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  mlir::registerAllDialects(registry);
  mlir::registerAllPasses();

  // Register Prakriti Physics-Native Experimental Dialect (`prk_exp`)
  registry.insert<mlir::prakriti::PrakritiDialect>();

  // Register Prakriti Transformation & Verification Passes
  mlir::prakriti::registerPrakritiPasses();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Prakriti Physics-Native MLIR Optimizer Driver\n",
                        registry));
}
