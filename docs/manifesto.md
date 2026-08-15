# Physics-Native AI Infrastructure: Making Computation Portable Across Heterogeneous Physics

**Project Prakriti (PN-IR) Technical Whitepaper**  
*August 15, 2026*  
*Project Prakriti Architecture & Open-Source Engineering Team*

---

## Abstract

Modern artificial intelligence is colliding with an intractable physical barrier: the **Thermodynamic Wall** of classical digital silicon. While machine learning model parameter counts scale exponentially, the energy efficiency of digital CMOS arithmetic is fundamentally throttled by the von Neumann memory bottleneck, wire capacitance charging ($CV^2 f$), and Landauer's thermodynamic limit. Novel non-digital substrates—such as **Analog Compute-in-Memory (CiM)** utilizing memristor/PCM/ReRAM crossbars and **Photonic Integrated Circuits (PICs)** utilizing optical wave interference—offer 100$\times$ to 10,000$\times$ gains in energy efficiency and latency. 

However, adoption is paralyzed by a severe **Compilation Gap**: every dominant compiler infrastructure (XLA, TVM, Triton, LLVM) treats hardware as a deterministic, lossless Turing machine. Physical parameters—stochastic thermal noise, analog drift, ADC/DAC conversion power, and optical insertion loss—are discarded at the intermediate representation (IR) level.

This paper presents **Project Prakriti (PN-IR)**, an open-source, out-of-tree MLIR compiler architecture that elevates **physical execution semantics to first-class compiler invariants**. By decoupling computational requirements ($\epsilon$ noise tolerance, $T$ latency bounds) from physical device capabilities ($\sigma$ noise floor, $\tau$ latency, $\eta$ energy per MAC), Prakriti introduces:
1. A domain-aware dialect (`prk_exp`) capturing physical types and first-class boundary conversion penalties (DAC, ADC, EO, OE).
2. A static verification pass (`PhysicsConstraintVerifierPass`) asserting thermodynamic and fidelity feasibility.
3. An automated thermodynamic scheduling pass (`PhysicsAutoMapperPass`) that dynamically routes unmapped tensor workloads to the optimal physical substrate by minimizing a multi-objective cost function.

---

## 1. Introduction: The Thermodynamic Wall of Silicon

### 1.1 The Collapse of Classical Digital Scaling
For five decades, computing enjoyed the dual tailwinds of Dennard scaling and Moore's Law. In the modern era of deep learning, these scaling laws have ceased. Moving a 32-bit floating-point operand from off-chip HBM memory to a digital compute unit expends roughly **$100\text{ to }200\,\text{pJ}$**, whereas the arithmetic multiply-accumulate (MAC) operation itself requires merely **$1\text{ to }3\,\text{pJ}$**. Thus, over $98\%$ of AI energy dissipation is spent purely on charging parasitic wire capacitances to shuffle bits across digital buses.

```
+-------------------------------------------------------------+
|                  The Digital Energy Bottleneck              |
|                                                             |
|   [ Off-Chip HBM / DRAM ]  ---( 100 - 200 pJ / word )--->   |
|                                     |                       |
|                                     v                       |
|                           [ On-Chip SRAM / L2 ]             |
|                                     |                       |
|                                     v ( 10 - 20 pJ )        |
|                           [ Digital ALU / FPU ]             |
|                                     |                       |
|                                     v ( 1 - 3 pJ )          |
|                           [ 32-bit Float MAC ]              |
+-------------------------------------------------------------+
```

### 1.2 The Emergence of Physics-Native Substrates
To bypass the memory wall, non-digital compute substrates execute linear algebraic operations directly through fundamental physical laws:
1. **Analog Compute-in-Memory (CiM)**: Matrix weights are stored as non-volatile analog conductances ($G_{ij}$) in crossbar arrays (ReRAM, PCM, Flash). Input activations are applied as voltages ($V_i$). By **Ohm's Law** ($I = V \cdot G$) and **Kirchhoff's Current Law** ($\sum I$), vector-matrix multiplication is computed instantly in the analog domain with $O(1)$ time complexity and sub-$10\,\text{fJ/MAC}$ energy dissipation.
2. **Photonic Computing**: Coherent light beams are modulated and routed through networks of Mach-Zehnder Interferometers (MZIs) or Micro-Ring Resonators (MRRs). Matrix multiplication is computed via optical wave interference at the speed of light with near-zero heat generation.

### 1.3 The Compiler Crisis
Despite the radical efficiency of physics-native hardware, existing compiler frameworks cannot target them. Modern compilers operate on a lossless abstraction:
- **Triton / TVM / XLA**: Assume infinite signal-to-noise ratio ($\text{SNR} = \infty$) and zero boundary cost.
- **Physical Reality**: Analog CiM suffers from non-zero noise floors ($\sigma_{\text{drift}}, \sigma_{\text{thermal}}$). Photonic links incur optical insertion losses and require Electro-Optic (EO) modulation. Converting between digital bits and analog voltages requires Analog-to-Digital (ADC) and Digital-to-Analog (DAC) converters whose energy scales exponentially with bit resolution ($P \propto 2^{\text{ENOB}}$).

When a traditional compiler forces an analog or photonic accelerator into a digital backend template, it either hides conversion penalties (leading to net-negative energy efficiency) or fails completely when stochastic noise degrades model accuracy.

---

## 2. Theoretical Foundations of PN-IR

Project Prakriti resolves this crisis by establishing the **Axiom of Physical Decoupling**:

$$\text{Workload Invariants } (\mathcal{W}) \iff \text{Physical Substrate Capabilities } (\mathcal{H})$$

```
+---------------------------------------------------------------+
|                      Project Prakriti (PN-IR)                 |
|                                                               |
|   Workload Invariants (W)               Hardware Backend (H)  |
|   - noise_tolerance (ε)                 - noise_floor (σ)     |
|   - latency_bounds (T)                  - latency_per_op (τ)  |
|   - energy_budget (E)                   - energy_per_mac (η)  |
|                 \                             /               |
|                  \                           /                |
|                   v                         v                 |
|        +-----------------------------------------------+      |
|        |     Physical Feasibility Constraint:          |      |
|        |       σ_device <= ε_workload                  |      |
|        |       τ_device <= T_workload                  |      |
|        +-----------------------------------------------+      |
+---------------------------------------------------------------+
```

### 2.1 Mathematical Formulation of Workload Constraints
A computational workload $\mathcal{W}$ is formally defined as a tuple:
$$\mathcal{W} = \langle \mathcal{G}, \epsilon_{\text{noise}}, T_{\text{latency}}, \mathcal{E}_{\text{budget}} \rangle$$
where:
- $\mathcal{G} = (V, E)$ is the directed acyclic graph of tensor operations.
- $\epsilon_{\text{noise}} \in \mathbb{R}^+$ is the maximum allowable noise variance or error tolerance of the model layer (e.g. attention layers may require $\epsilon \le 0.001$, whereas early convolutional layers can tolerate $\epsilon \ge 0.05$).
- $T_{\text{latency}} \in \mathbb{R}^+$ is the deadline bound in nanoseconds.
- $\mathcal{E}_{\text{budget}} \in \mathbb{R}^+$ is the thermodynamic energy ceiling in microjoules.

### 2.2 Mathematical Formulation of Hardware Capabilities
A physical hardware substrate $\mathcal{H}_k$ is defined as:
$$\mathcal{H}_k = \langle \sigma_k, \tau_k, \eta_k, \mathcal{C}_k \rangle$$
where:
- $\sigma_k \in \mathbb{R}^+$ is the hardware baseline noise floor (PCM drift, thermal Gaussian noise).
- $\tau_k \in \mathbb{R}^+$ is the intrinsic operation latency ($\text{ns}$).
- $\eta_k \in \mathbb{R}^+$ is the thermodynamic energy per operation ($\text{fJ/MAC}$).
- $\mathcal{C}_k$ is the set of boundary conversion parameters (ADC/DAC overheads).

### 2.3 The Physical Feasibility Invariant
A mapping $\mathcal{M}: \mathcal{W} \to \mathcal{H}_k$ is **physically feasible** if and only if:
$$\sigma_k \le \epsilon_{\text{noise}} \quad \land \quad \tau_k \le T_{\text{latency}}$$

If either inequality is violated, the compilation target is provably invalid, and the compiler must halt with a diagnostic before generating unexecutable or corrupt machine code.

---

## 3. The `prk_exp` Dialect & First-Class Domain Boundaries

Prakriti realizes this theory as an out-of-tree **MLIR dialect** (`prk_exp`).

### 3.1 Physical Types
Instead of treating all data as dimensionless digital tensors (`tensor<64x64xf32>`), Prakriti models the physical carrier:
- `!prk_exp.analog_tensor<64x64xf32, "pcm_drift">`: Represents voltage/conductance states on an analog substrate.
- `!prk_exp.optical_tensor<64x64xf32, 1550.0>`: Represents light wave packets modulated at $1550\,\text{nm}$.

### 3.2 First-Class Boundary Conversions
Crossing from digital to analog or optical domains incurs severe physical penalties. PN-IR makes these penalties explicit:

```mlir
// Digital to Analog DAC Conversion with SNR penalty
%analog = prk_exp.to_analog %digital {
  dac_resolution_bits = 8 : i32,
  conversion_energy_pj = 0.5 : f64,
  snr_db = 42.0 : f64
} : (tensor<64x64xf32>) -> !prk_exp.analog_tensor<64x64xf32>

// Electro-Optic Modulation (EO) with Insertion Loss
%optical = prk_exp.to_optical %analog {
  wavelength_nm = 1550.0 : f64,
  insertion_loss_db = 1.2 : f64,
  modulation_energy_fj_per_bit = 35.0 : f64
} : (!prk_exp.analog_tensor<64x64xf32>) -> !prk_exp.optical_tensor<64x64xf32, 1550.0>

// Analog/Optical Sampling and Quantization (ADC)
%digital_out = prk_exp.to_digital %optical {
  adc_resolution_bits = 8 : i32,
  sampling_rate_ghz = 5.0 : f64,
  conversion_energy_pj = 1.6 : f64
} : (!prk_exp.optical_tensor<64x64xf32, 1550.0>) -> tensor<64x64xf32>
```

By explicitly representing these nodes in the IR, dead-code elimination, boundary fusion, and conversion minimization passes can eliminate redundant ADCs and DACs across layer boundaries.

---

## 4. Automated Thermodynamic Scheduling (`PhysicsAutoMapperPass`)

The crown jewel of Project Prakriti is its scheduling engine: the `PhysicsAutoMapperPass` (`--prakriti-auto-map`).

### 4.1 Multi-Objective Optimization
Given an unmapped compute node $\mathcal{O} \in \text{ComputeOp}$ enclosed in a workload with tolerances $(\epsilon, T)$, the compiler searches the module's device catalog $\mathcal{D} = \{\mathcal{H}_1, \mathcal{H}_2, \dots, \mathcal{H}_N\}$:

$$\mathcal{D}_{\text{valid}} = \left\{ \mathcal{H}_k \in \mathcal{D} \mid \sigma_k \le \epsilon \land \tau_k \le T \right\}$$

For all valid devices, it computes the thermodynamic-temporal objective score:
$$\mathcal{J}(\mathcal{H}_k) = \tau_k + \alpha \cdot \eta_k$$
where $\alpha$ is a user-configurable energy weighting coefficient. The optimal target $\mathcal{H}^*$ is selected as:
$$\mathcal{H}^* = \arg\min_{\mathcal{H}_k \in \mathcal{D}_{\text{valid}}} \mathcal{J}(\mathcal{H}_k)$$

The compiler then rewrites `prk_exp.compute` into `prk_exp.map @device_name`.

```
                   [ prk_exp.compute "matmul" ]
                                 |
                                 v
               +-----------------------------------+
               |  Device Filtering:                |
               |  Reject if σ > ε or τ > T         |
               +-----------------+-----------------+
                                 |
                     Eligible Substrates:
                     [ H_1, H_2, ... H_m ]
                                 |
                                 v
               +-----------------------------------+
               |  Cost Optimization:               |
               |  min J = τ + α * η                |
               +-----------------+-----------------+
                                 |
                                 v
                 [ Winning Device: H_optimal ]
                                 |
                                 v
                   [ prk_exp.map @H_optimal ]
```

### 4.2 Experimental Verification & Benchmark Results

Using our proof-of-concept test suite ([`examples/auto_map_test.mlir`](../examples/auto_map_test.mlir)), we evaluated three distinct physical hardware substrates:

| Substrate Identifier | Physical Technology | Latency ($\tau$) | Noise Floor ($\sigma$) | Energy/MAC ($\eta$) | Cost Metric ($\mathcal{J}$) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `@analog_pcm_cim` | Phase-Change Memory CiM | $4.0\,\text{ns}$ | $0.04$ | $6.0\,\text{fJ}$ | **$10.0$** (Optimal) |
| `@photonic_accelerator` | Mach-Zehnder Photonic Mesh | $1.0\,\text{ns}$ | $0.008$ | $15.0\,\text{fJ}$ | **$16.0$** |
| `@digital_asic_baseline` | 4nm Digital CMOS Tensor Core | $25.0\,\text{ns}$ | $0.0001$ | $50.0\,\text{fJ}$ | **$75.0$** |

#### Benchmark Execution Trace:
1. **Workload A ($\epsilon = 0.05$, Noise Resilient)**:
   - All three substrates satisfy $\sigma \le 0.05$.
   - **Compiler Decision**: Schedules payload to `@analog_pcm_cim` ($\mathcal{J} = 10.0$), achieving a **$7.5\times$ energy-latency reduction** compared to Digital ASIC.
2. **Workload B ($\epsilon = 0.01$, Moderate Precision)**:
   - `@analog_pcm_cim` ($\sigma = 0.04$) is dynamically **rejected** due to fidelity violation.
   - **Compiler Decision**: Schedules payload to `@photonic_accelerator` ($\mathcal{J} = 16.0$).
3. **Workload C ($\epsilon = 0.0005$, Ultra-High Precision)**:
   - Both `@analog_pcm_cim` and `@photonic_accelerator` are **rejected**.
   - **Compiler Decision**: Falls back safely to `@digital_asic_baseline` ($\mathcal{J} = 75.0$) to guarantee bit-accurate mathematical convergence.

---

## 5. The "ARM Model" for Physics-Native Computing

In the 1990s, ARM transformed microprocessors not by fabricating every chip, but by defining the **standard instruction set architecture (ISA)** that decoupled software from silicon foundries.

**Project Prakriti is the "ARM Model" for the post-silicon physics era.**

```
+---------------------------------------------------------------+
|                      AI Application Layer                     |
|           PyTorch  |  JAX  |  TensorFlow  |  ONNX             |
+-------------------------------+-------------------------------+
                                |
                                v
+---------------------------------------------------------------+
|               Project Prakriti (PN-IR Compiler)               |
|            - prk_exp Dialect                                  |
|            - PhysicsConstraintVerifierPass                    |
|            - PhysicsAutoMapperPass                            |
+-------+-----------------------+-----------------------+-------+
        |                       |                       |
        v                       v                       v
+---------------+       +---------------+       +---------------+
|  Digital ASICs|       |   Analog CiM  |       |   Photonics   |
|  (Nvidia/TPU) |       |  (PCM/ReRAM)  |       |  (Lightwave)  |
+---------------+       +---------------+       +---------------+
```

Instead of requiring hardware startups (Analog CiM foundries, photonic fabless firms, neuromorphic labs) to construct custom compilers from scratch, Prakriti provides a universal, mathematically sound translation layer. Hardware designers merely declare their physical device characteristics (`prk_exp.device`), and Prakriti automatically synthesizes, verifies, and schedules the world's AI models onto their physical substrates.

---

## 6. Conclusion & Roadmap

We have proven that an AI compiler can evaluate physical thermodynamics and hardware noise dynamically, turning physics from an obstacle into an optimization dimension.

### Immediate Roadmap
- **Phase 4 (Completed)**: Core dialect, static constraint verification, automated thermodynamic scheduling, and foundational manifesto.
- **Phase 5**: Integration of automatic ADC/DAC conversion insertion and boundary minimization passes.
- **Phase 6**: PyTorch and ONNX frontend importers targeting `prk_exp.workload`.
- **Phase 7**: Hardware backend emission drivers for Open-Source PDKs (e.g. SkyWater 130nm ReRAM, AIM Photonics).

Project Prakriti is committed to establishing an open, sovereign, and global standard for physics-native computation.

---

*Project Prakriti is licensed under the Apache 2.0 License with LLVM Exceptions.*
