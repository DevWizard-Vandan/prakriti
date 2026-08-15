set(LLVM_TARGET_DEFINITIONS Passes.td)
mlir_tablegen(Passes.h.inc -gen-pass-decls -name Prakriti)
add_public_tablegen_target(MLIRPrakritiPassIncGen)
add_dependencies(mlir-headers MLIRPrakritiPassIncGen)
