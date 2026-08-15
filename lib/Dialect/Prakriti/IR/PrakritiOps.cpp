#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"

using namespace mlir;
using namespace mlir::prakriti;

//===----------------------------------------------------------------------===//
// MapOp
//===----------------------------------------------------------------------===//

LogicalResult MapOp::verifySymbolUses(SymbolTableCollection &symbolTable) {
  auto deviceOp =
      symbolTable.lookupNearestSymbolFrom<DeviceOp>(*this, getDeviceAttr());
  if (!deviceOp)
    return emitOpError(
               "'device' attribute must reference a valid prk_exp.device symbol: ")
           << getDevice();
  return success();
}

#define GET_OP_CLASSES
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.cpp.inc"
