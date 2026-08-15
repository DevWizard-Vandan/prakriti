add_mlir_dialect_library(MLIRPrakritiTransforms
  PhysicsConstraintVerifier.cpp
  PhysicsAutoMapper.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/Prakriti/Dialect/Prakriti/Transforms

  DEPENDS
  MLIRPrakritiPassIncGen
  MLIRPrakritiOpsIncGen

  LINK_LIBS PUBLIC
  MLIRPrakritiDialect
  MLIRPass
  MLIRIR
  MLIRSupport
  MLIRFuncDialect
)
