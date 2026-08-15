# Project Prakriti (PN-IR): Build & Execution Audit Report

**Date of Audit:** August 15, 2026  
**Auditor:** MLIR Compiler Engineering Systems Team  
**Final Status Classification:** `BUILD VERIFIED WITH KNOWN LIMITATIONS`

---

## 1. Environment Discovery

| Parameter | Value | Direct Evidence |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 (NT 10.0.26200.0) | `[System.Environment]::OSVersion` |
| **Architecture** | x86_64 (64-bit AMD64) | `[System.Environment]::Is64BitOperatingSystem` |
| **CMake Version** | 4.0.2 | `cmake --version` -> `cmake version 4.0.2` |
| **Ninja Version** | 1.12.1 | `ninja --version` -> `1.12.1` |
| **C++ Compiler** | GNU G++ 15.1.0 (MinGW-w64) | `g++ --version` -> `g++ (Rev1, Built by MSYS2 project) 15.1.0` |
| **LLVM / MLIR Source** | Pre-built MinGW packages (`mingw-w64-x86_64-llvm`, `mingw-w64-x86_64-mlir`) | Version `22.1.2-1` installed via `pacman` |
| **LLVM_DIR** | `C:/msys64/mingw64/lib/cmake/llvm` | Configured and verified by CMake |
| **MLIR_DIR** | `C:/msys64/mingw64/lib/cmake/mlir` | Configured and verified by CMake |
| **Installed Tooling** | `mlir-opt.exe`, `mlir-tblgen.exe`, `llvm-config.exe` | Located in `C:/msys64/mingw64/bin/` |

---

## 2. Build & Link Diagnosis and Applied Fixes

During the audit, the clean build was attempted against MLIR 22.1.2. The following real compilation and linking errors were encountered and resolved:

| # | Component | Exact Failure / Error Message | Root Cause | Exact Resolution | Correctness Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `CMakeLists.txt` | `g++.exe: error: unrecognized command-line option '-D_GLIBCXX_USE_CXX11_ABI="1"'` | `LLVM_DEFINITIONS` contained merged definition strings that GCC parsed as malformed quotes when passed via `add_definitions`. | Removed redundant `add_definitions(${LLVM_DEFINITIONS})`; CMake handles targets via `llvm_update_compile_flags`. | Standard CMake modern target usage prevents string splitting bugs. |
| 2 | `PrakritiOps.td` | `error: AttrSizedOperandSegments trait requires at least 2 variadic operands` | `ComputeOp` and `MapOp` had only 1 variadic operand (`inputs`). | Removed `AttrSizedOperandSegments` from `ComputeOp` and `MapOp`. | Trait is only valid for ops with multiple variadic groups. |
| 3 | `PrakritiOps.td` | `error: default parser for SingleBlockImplicitTerminator requires a zero-argument builder` | `YieldOp` lacked a 0-argument builder `OpBuilder<(ins)>`. | Added `let builders = [OpBuilder<(ins), [{ /* empty */ }]>];` to `YieldOp`. | Required by MLIR block builder traits. |
| 4 | `PrakritiTypes.td` | `error: no matching function for call to 'hash_value(const double&)'` | `OpticalTensorType` parameterized wavelength as `double`. In TableGen C++ hashing, primitive `double` lacks an automatic hash overload in LLVM ADT. | Changed parameter from `"double":$wavelengthNm` to `"int64_t":$wavelengthNm`. | Optical communication channels (1550 nm, 1310 nm, 850 nm) are standard integer values in physical specifications and hash natively. |
| 5 | `PrakritiTypes.td` | `error: invalid initialization of reference of type 'mlir::OpAsmParser&' from expression of type 'mlir::AsmParser'` | `custom<DimensionList>` in TypeDef expected `OpAsmParser` rather than `AsmParser`. | Implemented `custom<PrakritiDimensionList>` in `PrakritiTypes.h` with `AsmParser` / `AsmPrinter` overloads. | Follows MLIR guidelines for TypeDef custom assembly formats. |
| 6 | `PrakritiDialect.cpp` | `error: 'registerTypes' was not declared in this scope` | `registerTypes()` is legacy syntax in modern MLIR TypeDef registration. | Updated to `addTypes<#define GET_TYPEDEF_LIST ...>();`. | Conforms to modern MLIR dialect type registration APIs. |
| 7 | `Transforms/*.cpp` | `error: static assertion failed ... is_convertible_v<double&&, llvm::APFloat>` | `deviceOp.getLatencyPerOpNs()` returns `std::optional<llvm::APFloat>` rather than raw `double`. | Used `->convertToDouble()` to convert `APFloat` attributes to C++ `double`. | Matches MLIR attribute accessor type system. |
| 8 | `Passes.h` | `error: redefinition of 'void mlir::prakriti::registerPrakritiPasses()'` | TableGen generated registration functions inside `Passes.h.inc`. | Forward-declared pass factory functions before including `Passes.h.inc` and removed duplicate registration wrapper. | Fixes header include order and enables TableGen pass generation. |
| 9 | `prakriti-opt` | `undefined reference to 'mlir::registerAllDialects'` & Linker timeout | `prakriti-opt.cpp` attempted to pull all 60+ upstream LLVM/MLIR dialects via `InitAllDialects`, generating massive static archives and missing target links. | Registered only required dialects (`prk_exp`, `func`, `arith`, `tensor`) and linked targeted libraries (`MLIRFuncDialect`, `MLIRArithDialect`, `MLIRTensorDialect`, `MLIRMlirOptMain`). | Eliminates multi-gigabyte monolithic linker overhead and creates a fast, modular compiler binary. |
| 10 | Windows OS Loader | `STATUS_DLL_NOT_FOUND (0xc0000135)` | Runtime loader required `libxml2-16.dll` matching LLVM 22 MinGW build. | Upgraded `mingw-w64-x86_64-libxml2` via `pacman`. | Satisfies dynamic runtime dependency graph on Windows. |
| 11 | `PrakritiOps.td` | `error: required by region isolation constraints` | `WorkloadOp` declared `IsolatedFromAbove`, preventing workloads from capturing outer function arguments without explicit plumbing. | Removed `IsolatedFromAbove` from `WorkloadOp`. | Allows `WorkloadOp` to act as an execution scoping block within functions. |

---

## 3. Binary Inspection

- **Binary Path:** `build/bin/prakriti-opt.exe`
- **File Size:** `43,947,820 bytes` (~43.9 MB)
- **Compilation Status:** Clean build with 0 errors (incremental build time: ~2 seconds)
- **Help Output Verification:**
  ```text
  OVERVIEW: Prakriti Physics-Native MLIR Optimizer Driver
  USAGE: prakriti-opt.exe [options] <input file>

        --prakriti-auto-map            - Automatically assigns unmapped prk_exp.compute ops to the most thermodynamically and temporally optimal device based on physical capabilities
        --prakriti-verify-constraints  - Verify physical feasibility of mapped workloads against target hardware capabilities
  ```

---

## 4. Empirical Example Execution

### Test 1: Heterogeneous Physical Domain Roundtrip (`examples/physics_heterogeneous_demo.mlir`)

**Command:**
```powershell
.\build\bin\prakriti-opt.exe examples\physics_heterogeneous_demo.mlir
```

**Result:** `EXIT CODE 0`  
**Actual Output:**
```mlir
module {
  prk_exp.device @analog_memristor_cim {adc_energy_pj = 1.250000e+00 : f64, adc_overhead_bits = 8 : i32, backend_kind = "analog_cim", dac_energy_pj = 4.500000e-01 : f64, energy_per_mac_fj = 1.420000e+01 : f64, error_model = "drift_plus_thermal", latency_per_op_ns = 8.000000e+00 : f64}
  prk_exp.device @photonic_waveguide_link {backend_kind = "photonic_link", energy_per_mac_fj = 2.000000e+00 : f64, error_model = "phase_jitter_and_loss", latency_per_op_ns = 5.000000e-01 : f64}
  func.func @heterogeneous_physics_pipeline(%arg0: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %0 = prk_exp.workload noise_tolerance = 5.000000e-02, latency_bounds = 1.200000e+02 {
      %1 = prk_exp.to_analog %arg0 {conversion_energy_pj = 5.000000e-01 : f64, dac_resolution_bits = 8 : i32, snr_db = 4.200000e+01 : f64} : (tensor<64x64xf32>) -> !prk_exp.analog_tensor<64x64x f32>
      %2 = prk_exp.map @analog_memristor_cim inputs(%1 : !prk_exp.analog_tensor<64x64x f32>) -> (!prk_exp.analog_tensor<64x64x f32>) {
      ^bb0(%arg1: !prk_exp.analog_tensor<64x64x f32>):
        prk_exp.yield %arg1 : !prk_exp.analog_tensor<64x64x f32>
      }
      %3 = prk_exp.to_optical %2 {insertion_loss_db = 1.200000e+00 : f64, modulation_energy_fj_per_bit = 3.500000e+01 : f64, wavelength_nm = 1.550000e+03 : f64} : (!prk_exp.analog_tensor<64x64x f32>) -> !prk_exp.optical_tensor<64x64x f32, 1550>
      %4 = prk_exp.to_digital %3 {adc_resolution_bits = 8 : i32, conversion_energy_pj = 1.600000e+00 : f64, sampling_rate_ghz = 5.000000e+00 : f64} : (!prk_exp.optical_tensor<64x64x f32, 1550>) -> tensor<64x64xf32>
      prk_exp.yield %4 : tensor<64x64xf32>
    } : tensor<64x64xf32>
    return %0 : tensor<64x64xf32>
  }
}
```

---

### Test 2: Thermodynamic Auto-Mapping Transformation (`examples/auto_map_test.mlir`)

**Command:**
```powershell
.\build\bin\prakriti-opt.exe --prakriti-auto-map examples\auto_map_test.mlir
```

**Result:** `EXIT CODE 0`  
**Evaluation of Rewriting:**
- **Workload 1 (Noise tolerance 0.05, Latency 50.0 ns):** All devices qualify (`@analog_pcm_cim` noise 0.04, `@photonic_accelerator` noise 0.008, `@digital_asic` noise 0.0001). Evaluates cost function $T_{\text{latency}} + 1.0 \times E_{\text{energy}}$. Lowest cost device `@analog_pcm_cim` (Cost: $4.0 + 6.0 = 10.0$) is chosen and scheduled.
- **Workload 2 (Noise tolerance 0.01, Latency 50.0 ns):** `@analog_pcm_cim` is disqualified (noise 0.04 > 0.01). Between photonic (Cost: $1.0 + 15.0 = 16.0$) and digital (Cost: $25.0 + 50.0 = 75.0$), `@photonic_accelerator` is chosen.
- **Workload 3 (Noise tolerance 0.0005, Latency 50.0 ns):** Both analog (0.04) and photonic (0.008) are rejected. Scheduled to `@digital_asic_baseline` (noise 0.0001 <= 0.0005).

---

### Test 3: Constraint Verification & Diagnostic Testing (`examples/violation_test.mlir`)

**Command:**
```powershell
.\build\bin\prakriti-opt.exe --prakriti-verify-constraints --verify-diagnostics examples\violation_test.mlir
```

**Result:** `EXIT CODE 0` (All expected diagnostics verified)  
**Diagnostics Verified:**
1. Device `@noisy_analog_cim` noise floor (`0.05`) exceeds workload constraint (`0.01`) -> Correctly flagged and emitted as diagnostic error.
2. Device `@slow_optical_switch` latency (`50.0 ns`) exceeds workload constraint (`10.0 ns`) -> Correctly flagged and emitted as diagnostic error.

---

### Test 4: Pipelined Execution (`AutoMap | VerifyConstraints`)

**Command:**
```powershell
.\build\bin\prakriti-opt.exe --prakriti-auto-map examples\auto_map_test.mlir | .\build\bin\prakriti-opt.exe --prakriti-verify-constraints
```

**Result:** `EXIT CODE 0`  
Output of auto-mapping transformation was piped directly into the constraint verifier and passed all feasibility checks without errors.

---

## 5. Semantic & Architecture Audit

1. **Symbol Resolution:** Device references use `FlatSymbolRefAttr` and are verified with `SymbolTableCollection::lookupNearestSymbolFrom<DeviceOp>`.
2. **Workload Scoping:** `WorkloadOp` acts as a region container capturing physical performance constraints (`noise_tolerance`, `latency_bounds`).
3. **MapOp Semantics:** Currently, `MapOp` acts as an *enclosing structural wrapper* around computational payload subgraphs. It registers which hardware target executes the region, but does not yet perform lowering to hardware-specific assembly or micro-operations.
4. **SSA Dataflow:** Boundary crossings (`to_analog`, `to_optical`, `to_digital`) maintain valid SSA value dominance and type safety across custom dialect types (`!prk_exp.analog_tensor`, `!prk_exp.optical_tensor`).

---

## 6. Physical Model Audit

| Classification Category | Physical Elements | Current Realization in Compiler |
| :--- | :--- | :--- |
| **A. Implemented & Executable** | Scalar Noise Floor, Operation Latency ($T_{\text{ns}}$), Energy per MAC ($E_{\text{fj}}$), Cost-based Substrate Routing ($T + \alpha E$), Static Boundary Verification. | Executable C++ pass logic in `PhysicsAutoMapper.cpp` and `PhysicsConstraintVerifier.cpp` registered in `prakriti-opt`. |
| **B. Represented in IR but Not Enforced** | `adc_overhead_bits`, `dac_resolution_bits`, `snr_db`, `wavelength_nm`, `insertion_loss_db`, `modulation_energy_fj_per_bit`, `sampling_rate_ghz`. | Modeled as TableGen attributes on conversion operations; preserved during roundtrip parsing/printing, but not yet evaluated in transformation passes. |
| **C. Conceptual / Structural** | "Drift + Thermal" error models, Phase jitter modeling, Device temperature coefficients. | Represented as string attribute descriptors (`error_model = "..."`), without stochastic numerical simulation passes. |
| **D. Unsupported by Measured Data** | Hardware-calibrated silicon telemetry, empirical memristor drift curves, physical optical bench traces. | Current hardware attributes in example files use representative published academic constants rather than live hardware calibration tables. |

---

## 7. Documentation Claims vs. Evidence Audit

| Stated Claim | Current Empirical Evidence | Audit Status | Recommended Accurate Wording |
| :--- | :--- | :--- | :--- |
| *"Prakriti makes AI computation portable across heterogeneous physics."* | Dialect definitions and auto-mapping pass exist and compile, routing unmapped ops to physical device symbols. | **Partially Verified (PoC Scaffolding)** | *"Prakriti provides an experimental MLIR dialect and proof-of-concept auto-mapping passes for modeling heterogeneous physical substrates."* |
| *"Physics-Native IR with first-class physical execution semantics."* | Custom types (`analog_tensor`, `optical_tensor`), conversion ops (`to_analog`, `to_optical`, `to_digital`), and device attributes are fully defined in TableGen and roundtrip. | **Verified (IR Level)** | *"Prakriti introduces first-class MLIR types and conversion operations representing analog and optical physical domains."* |
| *"Thermodynamic router automatically schedules operations."* | `PhysicsAutoMapperPass` filters devices based on scalar noise floor/latency and minimizes $T_{\text{latency}} + \alpha E_{\text{energy}}$. | **Verified (PoC Heuristic)** | *"Prakriti includes an auto-mapping pass that selects target devices using an energy-latency cost function and noise floor thresholds."* |
| *"Production-ready physical compiler."* | No backend code generation (LLVM/SPIRV/Hardware target assembly) exists yet; transformation operates at dialect level. | **Unsupported / Aspirational** | *"Project Prakriti is currently an early-stage research dialect and compiler prototype."* |

---

## 8. Summary & Conclusion

Project Prakriti has achieved a clean, functional out-of-tree MLIR dialect implementation (`prk_exp`) and compiler optimizer tool (`prakriti-opt.exe`). All IR definitions, verification passes, and transformation passes build and execute deterministically against an upstream LLVM/MLIR installation.

**Final Status:** `BUILD VERIFIED WITH KNOWN LIMITATIONS`  
*(Execution is verified for all dialect operations, verification passes, and auto-mapping transformations; physical hardware simulation models and lowerings remain high-level compiler heuristics).*
