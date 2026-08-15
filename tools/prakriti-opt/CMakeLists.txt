get_property(dialect_libs GLOBAL PROPERTY MLIR_DIALECT_LIBS)
get_property(conversion_libs GLOBAL PROPERTY MLIR_CONVERSION_LIBS)

add_llvm_executable(prakriti-opt
  prakriti-opt.cpp
)

llvm_update_compile_flags(prakriti-opt)

if(MINGW)
  target_link_options(prakriti-opt PRIVATE "-Wl,--allow-multiple-definition")
endif()

target_link_libraries(prakriti-opt
  PRIVATE
  MLIRPrakritiDialect
  MLIRPrakritiTransforms
  MLIRFuncDialect
  MLIRArithDialect
  MLIRTensorDialect
  MLIRMlirOptMain
  MLIROptLib
  MLIRIR
  MLIRSupport
  MLIRParser
  MLIRPass
  ${dialect_libs}
  ${conversion_libs}
)

mlir_check_all_link_libraries(prakriti-opt)
