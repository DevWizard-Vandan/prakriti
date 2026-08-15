add_mlir_dialect_library(MLIRPrakritiDialect
  PrakritiDialect.cpp
  PrakritiOps.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Prakriti/Dialect/Prakriti/IR

  DEPENDS
  MLIRPrakritiOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRInferTypeOpInterface
  MLIRControlFlowInterfaces
  MLIRSideEffectInterfaces
  MLIRSupport
)
