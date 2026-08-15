#ifndef PRAKRITI_DIALECT_PRAKRITIOPS_H
#define PRAKRITI_DIALECT_PRAKRITIOPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h"

#define GET_OP_CLASSES
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.h.inc"

#endif // PRAKRITI_DIALECT_PRAKRITIOPS_H
