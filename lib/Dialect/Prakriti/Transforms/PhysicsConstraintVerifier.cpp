#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h"
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
namespace prakriti {

#define GEN_PASS_DEF_PHYSICSCONSTRAINTVERIFIER
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h.inc"

namespace {

struct PhysicsConstraintVerifierPass
    : public impl::PhysicsConstraintVerifierBase<PhysicsConstraintVerifierPass> {
  using impl::PhysicsConstraintVerifierBase<
      PhysicsConstraintVerifierPass>::PhysicsConstraintVerifierBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SymbolTableCollection symbolTable;
    bool hasFeasibilityViolation = false;

    // Walk all MapOp operations in the module
    module.walk([&](MapOp mapOp) {
      // 1. Trace upwards to find the enclosing prk_exp.workload operation
      auto workloadOp = mapOp->getParentOfType<WorkloadOp>();
      if (!workloadOp) {
        mapOp.emitOpError(
            "Physical Feasibility Violation: Operation is not enclosed within "
            "a 'prk_exp.workload' scope specifying physical bounds.");
        hasFeasibilityViolation = true;
        return;
      }

      double noiseTolerance = workloadOp.getNoiseTolerance().convertToDouble();
      double latencyBounds = workloadOp.getLatencyBounds().convertToDouble();

      // 2. Resolve the target physical device symbol
      auto deviceOp = symbolTable.lookupNearestSymbolFrom<DeviceOp>(
          mapOp, mapOp.getDeviceAttr());
      if (!deviceOp) {
        mapOp.emitOpError()
            << "Physical Feasibility Violation: Target device symbol '@"
            << mapOp.getDevice() << "' could not be resolved.";
        hasFeasibilityViolation = true;
        return;
      }

      StringRef deviceName = deviceOp.getSymName();

      // 3. Verify Latency Constraint: Device Latency vs Workload Latency Bounds
      if (deviceOp.getLatencyPerOpNs().has_value()) {
        double deviceLatency = deviceOp.getLatencyPerOpNs()->convertToDouble();
        if (deviceLatency > latencyBounds) {
          mapOp.emitOpError()
              << "Physical Feasibility Violation: Target device '@"
              << deviceName << "' latency (" << deviceLatency
              << " ns) exceeds workload latency_bounds (" << latencyBounds
              << " ns).";
          hasFeasibilityViolation = true;
        }
      }

      // 4. Verify Noise / Error Tolerance Constraint
      if (deviceOp.getNoiseFloor().has_value()) {
        double deviceNoise = deviceOp.getNoiseFloor()->convertToDouble();
        if (deviceNoise > noiseTolerance) {
          mapOp.emitOpError()
              << "Physical Feasibility Violation: Target device '@"
              << deviceName << "' noise floor (" << deviceNoise
              << ") exceeds workload noise_tolerance (" << noiseTolerance
              << ").";
          hasFeasibilityViolation = true;
        }
      }
    });

    if (hasFeasibilityViolation)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createPhysicsConstraintVerifierPass() {
  return std::make_unique<PhysicsConstraintVerifierPass>();
}

} // namespace prakriti
} // namespace mlir
