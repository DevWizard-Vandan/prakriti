#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h"
#include "mlir/IR/DialectImplementation.h"
#include "llvm/ADT/TypeSwitch.h"

using namespace mlir;
using namespace mlir::prakriti;

#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.cpp.inc"

void PrakritiDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.cpp.inc"
      >();
  addTypes<
#define GET_TYPEDEF_LIST
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.cpp.inc"
      >();
}
