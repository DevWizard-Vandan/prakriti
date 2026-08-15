# Project Prakriti (PN-IR)
### *Physics-Native Intermediate Representation for Heterogeneous AI Acceleration*

[![MLIR](https://img.shields.io/badge/MLIR-LLVM-blue.svg)](https://mlir.llvm.org/)
[![C++17](https://img.shields.io/badge/Standard-C%2B%2B17-green.svg)](https://isocpp.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](https://opensource.org/licenses/Apache-2.0)
[![Build](https://img.shields.io/badge/Build-CMake%20%7C%20Ninja-orange.svg)](https://cmake.org/)

---

## 🌌 Overview

**Project Prakriti** (प्रकृति) is an open-source, out-of-tree **MLIR (Multi-Level Intermediate Representation)** dialect that breaks the thermodynamic wall of traditional silicon computing. 

Current AI compilers (such as XLA, TVM, and Triton) treat computing hardware as purely digital Turing abstractions, viewing physical properties—such as noise, latency, thermal dissipation, ADC/DAC conversion overhead, and optical modulation—as hardware-specific afterthoughts.

**Prakriti flips this paradigm.** It introduces **physical execution semantics as first-class invariants** directly inside the compiler intermediate representation. It dynamically routes AI tensor workloads across heterogeneous computing physics:
- **Digital ASICs & NPUs** (High precision, zero noise, high energy)
- **Analog Compute-in-Memory (CiM)** (Memristor / PCM / ReRAM crossbars; ultra-fast, low-energy, stochastic noise)
- **Photonic Interconnects & Tensor Cores** (Lightwave matrix multipliers, Mach-Zehnder Modulators, speed-of-light propagation)

---

## 🏛 Core Architecture

```
                  [Unmapped AI Compute: prk_exp.compute]
                                    |
                                    v
                    +-------------------------------+
                    |     PhysicsAutoMapperPass     |
                    |     (--prakriti-auto-map)     |
                    +---------------+---------------+
                                    |
                     Evaluates Hardware Catalog &
                     Minimizes: Cost = T + alpha * E
                                    |
                                    v
                   [Mapped IR: prk_exp.map @device]
                                    |
                                    v
                +---------------------------------------+
                |    PhysicsConstraintVerifierPass      |
                |    (--prakriti-verify-constraints)    |
                +-------------------+-------------------+
                                    |
               Physical Feasibility Validated?
                       /                \
                     YES                 NO
                     /                     \
        [Deploy to Substrates]     [Emit Verification Error]
```

### 1. The Dialect Grammar (`prk_exp`)
* **`prk_exp.workload`**: Region-holding operation encapsulating an AI subgraph with physical constraints (`noise_tolerance`, `latency_bounds`, `energy_budget_uj`).
* **`prk_exp.device`**: Hardware substrate declaration exposing physical profiles (`latency_per_op_ns`, `noise_floor`, `energy_per_mac_fj`, `adc_overhead_bits`).
* **`prk_exp.compute`**: Unmapped ML payload (e.g. GEMM, Conv, Attention) awaiting optimal physical scheduling.
* **`prk_exp.map`**: Binding of computation to a target device symbol with static constraint checking.
* **First-Class Domain Boundary Ops**:
  * **`prk_exp.to_analog`**: Digital $\to$ Analog crossing (DAC quantization, SNR penalty, noise injection).
  * **`prk_exp.to_digital`**: Analog/Optical $\to$ Digital sampling (ADC resolution, sampling rate).
  * **`prk_exp.to_optical`**: Electrical $\to$ Photonic modulation ($\lambda$ in nm, insertion loss in dB, modulation energy).

### 2. Physical Transformations & Passes
* **`--prakriti-verify-constraints`**: Statically asserts that no mapped device violates its parent workload's latency or noise bounds.
* **`--prakriti-auto-map`**: Dynamically analyzes the device catalog, filters out incapable hardware, and automatically schedules unmapped compute operations to the cost-optimal physical substrate.

---

## 📁 Repository Layout

```
prakriti/
├── CMakeLists.txt                                      # Root CMake configuration
├── docs/
│   └── manifesto.md                                    # Foundational Technical Whitepaper
├── examples/
│   ├── physics_heterogeneous_demo.mlir                 # Heterogeneous pipeline demo
│   ├── violation_test.mlir                             # Compiler constraint rejection test
│   └── auto_map_test.mlir                              # Automated scheduling benchmark test
├── include/
│   └── Prakriti/
│       └── Dialect/
│           └── Prakriti/
│               ├── IR/                                 # TableGen dialect, types, and ops
│               └── Transforms/                         # TableGen pass declarations
├── lib/
│   └── Dialect/
│       └── Prakriti/
│           ├── IR/                                     # Dialect & op C++ implementations
│           └── Transforms/                             # PhysicsConstraintVerifier & PhysicsAutoMapper
└── tools/
    └── prakriti-opt/                                   # Standalone MLIR optimizer tool
```

---

## 🚀 Building Project Prakriti

### Prerequisites
- LLVM / MLIR (built with CMake and Ninja)
- Modern C++17 compiler (GCC 9+, Clang 10+, or MSVC 2019+)
- CMake 3.20+

### Build Steps

```bash
# Clone the repository
git clone https://github.com/your-username/prakriti.git
cd prakriti

# Create build directory
mkdir build && cd build

# Configure with CMake (point to your MLIR installation)
cmake -G Ninja .. \
  -DMLIR_DIR=/path/to/llvm-project/build/lib/cmake/mlir \
  -DLLVM_DIR=/path/to/llvm-project/build/lib/cmake/llvm \
  -DCMAKE_BUILD_TYPE=Release

# Build the optimizer driver
ninja prakriti-opt
```

---

## 🧪 Running the Demos

### 1. Automated Physical Scheduling (`--prakriti-auto-map`)

Watch the compiler automatically evaluate 3 physical backends (Analog PCM, Photonic Accelerator, Digital ASIC) and route noise-tolerant operations to analog memristors to save energy:

```bash
./bin/prakriti-opt --prakriti-auto-map ../examples/auto_map_test.mlir
```

### 2. Static Physical Constraint Verification (`--prakriti-verify-constraints`)

Verify that the compiler rejects mappings that violate physical noise or latency bounds:

```bash
./bin/prakriti-opt --prakriti-verify-constraints --verify-diagnostics ../examples/violation_test.mlir
```

### 3. Full Heterogeneous Physical Pipeline

Parse and optimize a multi-domain pipeline with first-class DAC/ADC/EO boundary transitions:

```bash
./bin/prakriti-opt ../examples/physics_heterogeneous_demo.mlir
```

---

## 🔬 Implementation Status & Research Roadmap

For full verification logs and build reproducibility details, see the [Build & Execution Audit Report](docs/build-audit.md).

| Component | Status | Details |
| :--- | :--- | :--- |
| **`prk_exp` Dialect & Physical Types** | **Implemented (Verified)** | First-class physical types (`!prk_exp.analog_tensor`, `!prk_exp.optical_tensor`) and boundary conversion operations. |
| **`PhysicsAutoMapperPass`** | **Implemented (Verified)** | Dynamic heuristic cost-function minimization ($T_{\text{latency}} + \alpha E_{\text{energy}}$) and hardware catalog filtering. |
| **`PhysicsConstraintVerifierPass`** | **Implemented (Verified)** | Static assertion pass ensuring mapped workloads comply with target device noise floors and latency bounds. |
| **Domain Boundary Cost Penalties** | *Modeled / Illustrative* | Attributes parsed on conversion ops; active conversion penalty scheduling in development. |
| **Hardware Microcode Lowering** | *Future Research* | Lowering `MapOp` execution regions to physical silicon driver intrinsics and micro-operations. |
| **Stochastic Hardware Noise Simulation** | *Future Research* | Monte Carlo / numerical error injection passes during compiler optimization. |

---

## 📜 Foundational Manifesto

For the full theoretical formulation, mathematical proofs, and architectural philosophy, read the [Foundational Technical Whitepaper](docs/manifesto.md).

---

## ⚖️ License

Project Prakriti is released under the Apache 2.0 License with LLVM Exceptions. See [LICENSE](LICENSE) for details.
