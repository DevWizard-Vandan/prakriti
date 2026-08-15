#include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiOps.h"
#include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.h"
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/Pass.h"
#include <limits>
#include <vector>

namespace mlir {
namespace prakriti {

#define GEN_PASS_DEF_PHYSICSAUTOMAPPER
#include "Prakriti/Dialect/Prakriti/Transforms/Passes.h.inc"

namespace {

struct PhysicalDeviceProfile {
  DeviceOp deviceOp;
  StringRef name;
  double latencyNs;
  double noiseFloor;
  double energyFj;
};

struct PhysicsAutoMapperPass
    : public impl::PhysicsAutoMapperBase<PhysicsAutoMapperPass> {
  using impl::PhysicsAutoMapperBase<
      PhysicsAutoMapperPass>::PhysicsAutoMapperBase;

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *context = module.getContext();

    // Step A: Build the Physical Hardware Device Catalog
    std::vector<PhysicalDeviceProfile> deviceCatalog;
    module.walk([&](DeviceOp deviceOp) {
      PhysicalDeviceProfile profile;
      profile.deviceOp = deviceOp;
      profile.name = deviceOp.getSymName();
      profile.latencyNs = deviceOp.getLatencyPerOpNs().has_value()
                              ? deviceOp.getLatencyPerOpNs()->convertToDouble()
                              : 0.0;
      profile.noiseFloor = deviceOp.getNoiseFloor().has_value()
                               ? deviceOp.getNoiseFloor()->convertToDouble()
                               : 0.0;
      profile.energyFj = deviceOp.getEnergyPerMacFj().has_value()
                             ? deviceOp.getEnergyPerMacFj()->convertToDouble()
                             : 0.0;
      deviceCatalog.push_back(profile);
    });

    if (deviceCatalog.empty()) {
      module.emitWarning(
          "PhysicsAutoMapper: No 'prk_exp.device' operations found in the module.");
      return;
    }

    // Step B: Discover and collect unmapped prk_exp.compute operations
    SmallVector<ComputeOp> unmappedOps;
    module.walk([&](ComputeOp computeOp) {
      unmappedOps.push_back(computeOp);
    });

    bool hasMappingFailure = false;
    const double energyWeight = 1.0; // Thermodynamic cost weight for PoC

    // Step C & D: Filter, Evaluate Cost Function, and Rewrite
    for (ComputeOp computeOp : unmappedOps) {
      auto workloadOp = computeOp->getParentOfType<WorkloadOp>();
      if (!workloadOp) {
        computeOp.emitOpError(
            "Auto-mapping failure: ComputeOp is not enclosed within a 'prk_exp.workload' scope.");
        hasMappingFailure = true;
        continue;
      }

      double noiseTolerance = workloadOp.getNoiseTolerance().convertToDouble();
      double latencyBounds = workloadOp.getLatencyBounds().convertToDouble();

      // Filter devices and compute objective score
      const PhysicalDeviceProfile *optimalDevice = nullptr;
      double minCostScore = std::numeric_limits<double>::infinity();

      for (const auto &dev : deviceCatalog) {
        // Filter i: Noise resilience check
        if (dev.noiseFloor > noiseTolerance)
          continue;

        // Filter ii: Latency bounds check
        if (dev.latencyNs > latencyBounds)
          continue;

        // Calculate thermodynamic & temporal cost: Cost = T_latency + alpha * E_energy
        double costScore = dev.latencyNs + (dev.energyFj * energyWeight);

        if (costScore < minCostScore) {
          minCostScore = costScore;
          optimalDevice = &dev;
        }
      }

      if (!optimalDevice) {
        computeOp.emitOpError(
            "PhysicsAutoMapper: No hardware device satisfies physical constraints (noise_tolerance: ")
            << noiseTolerance << ", latency_bounds: " << latencyBounds << " ns).";
        hasMappingFailure = true;
        continue;
      }

      // Step D: Transform ComputeOp into MapOp targeting optimal physical device
      OpBuilder builder(computeOp);
      auto deviceSymbolRef = FlatSymbolRefAttr::get(context, optimalDevice->name);

      auto mapOp = builder.create<MapOp>(
          computeOp.getLoc(), computeOp.getResultTypes(), deviceSymbolRef,
          computeOp.getInputs(), computeOp.getComputeParamsAttr());

      // Move or construct inner execution region
      if (!computeOp.getBody().empty()) {
        mapOp.getBody().takeBody(computeOp.getBody());
      } else {
        Block *block = builder.createBlock(&mapOp.getBody());
        for (Type inputType : computeOp.getInputs().getTypes())
          block->addArgument(inputType, computeOp.getLoc());
        builder.setInsertionPointToEnd(block);
        builder.create<YieldOp>(computeOp.getLoc(), ValueRange(block->getArguments()));
      }

      computeOp.replaceAllUsesWith(mapOp.getResults());
      computeOp.erase();
    }

    if (hasMappingFailure)
      signalPassFailure();
  }
};

} // namespace

std::unique_ptr<Pass> createPhysicsAutoMapperPass() {
  return std::make_unique<PhysicsAutoMapperPass>();
}

} // namespace prakriti
} // namespace mlir
