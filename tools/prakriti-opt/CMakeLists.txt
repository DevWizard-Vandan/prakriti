get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

add_llvm_executable(prakriti-opt
  prakriti-opt.cpp
)

llvm_update_compile_flags(prakriti-opt)

target_link_libraries(prakriti-opt
  PRIVATE
  MLIRPrakritiDialect
  MLIRPrakritiTransforms
  MLIRArithDialect
  MLIRFuncDialect
  MLIRTensorDialect
  MLIROptLib
  MLIRIR
  MLIRSupport
  MLIRParser
  MLIRPass
  ${dialect_libs}
  ${conversion_libs}
)

mlir_check_all_link_libraries(prakriti-opt)
