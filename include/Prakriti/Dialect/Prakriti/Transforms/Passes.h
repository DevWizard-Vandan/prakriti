#ifndef PRAKRITI_TRANSFORMS_PASSES_H
#define PRAKRITI_TRANSFORMS_PASSES_H

#include "mlir/Pass/Pass.h"
#include <memory>

namespace mlir {
class ModuleOp;

namespace prakriti {

/// Creates a pass that verifies physical feasibility constraints across all mappings.
std::unique_ptr<Pass> createPhysicsConstraintVerifierPass();

/// Creates a pass that automatically maps unmapped compute operations to optimal physical devices.
std::unique_ptr<Pass> createPhysicsAutoMapperPass();

#define GEN_PASS_DECL_PHYSICSCONSTRAINTVERIFIER
#define GEN_PASS_DECL_PHYSICSAUTOMAPPER
#define GEN_PASS_REGISTRATION
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h.inc"

} // namespace prakriti
} // namespace mlir

#endif // PRAKRITI_TRANSFORMS_PASSES_H
