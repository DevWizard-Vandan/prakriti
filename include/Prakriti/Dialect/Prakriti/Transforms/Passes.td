#ifndef PRAKRITI_PASSES_TD
#define PRAKRITI_PASSES_TD

include "mlir/Pass/PassBase.td"

def PhysicsConstraintVerifier : Pass<"prakriti-verify-constraints", "mlir::ModuleOp"> {
  let summary = "Verify physical feasibility of mapped workloads against target hardware capabilities";
  let description = [{
    The `prakriti-verify-constraints` pass statically checks that every `prk_exp.map`
    operation respects the physical constraints and budgets defined by its enclosing
    `prk_exp.workload`.

    Specifically, it verifies:
    1. Latency Constraint: Target device `latency_per_op_ns` must not exceed workload `latency_bounds`.
    2. Noise/Error Constraint: Target device `noise_floor` / error proxy must not exceed workload `noise_tolerance`.
    3. Energy Budget Constraint (optional): Cumulative or per-op energy must not exceed workload `energy_budget_uj`.

    If any physical invariant is violated, compilation fails with an actionable diagnostic.
  }];

  let constructor = "mlir::prakriti::createPhysicsConstraintVerifierPass()";
  let dependentDialects = [
    "::mlir::prakriti::PrakritiDialect",
    "::mlir::func::FuncDialect"
  ];
}

def PhysicsAutoMapper : Pass<"prakriti-auto-map", "mlir::ModuleOp"> {
  let summary = "Automatically assigns unmapped prk_exp.compute ops to the most thermodynamically and temporally optimal device based on physical capabilities";
  let description = [{
    The `prakriti-auto-map` pass evaluates available hardware backends (`prk_exp.device`),
    filters out backends violating parent workload constraints (`noise_tolerance`, `latency_bounds`),
    and schedules unmapped `prk_exp.compute` payloads to the cost-optimal physical device
    by minimizing a joint latency and thermodynamic energy objective function.
  }];

  let constructor = "mlir::prakriti::createPhysicsAutoMapperPass()";
  let dependentDialects = [
    "::mlir::prakriti::PrakritiDialect",
    "::mlir::func::FuncDialect"
  ];
}

#endif // PRAKRITI_PASSES_TD
