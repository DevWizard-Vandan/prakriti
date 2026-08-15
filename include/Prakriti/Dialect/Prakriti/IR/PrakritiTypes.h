#ifndef PRAKRITI_DIALECT_PRAKRITITYPES_H
#define PRAKRITI_DIALECT_PRAKRITITYPES_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/TypeSupport.h"
#include "mlir/IR/Types.h"

namespace mlir::prakriti {

inline void printPrakritiDimensionList(AsmPrinter &printer, ArrayRef<int64_t> shape) {
  for (int64_t dim : shape) {
    if (ShapedType::isDynamic(dim))
      printer << "?x";
    else
      printer << dim << "x";
  }
}

inline ParseResult parsePrakritiDimensionList(AsmParser &parser, SmallVectorImpl<int64_t> &shape) {
  if (failed(parser.parseDimensionList(shape, /*allowDynamic=*/true, /*withTrailingX=*/true)))
    return failure();
  return success();
}

} // namespace mlir::prakriti

#define GET_TYPEDEF_CLASSES
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h.inc"

#endif // PRAKRITI_DIALECT_PRAKRITITYPES_H
