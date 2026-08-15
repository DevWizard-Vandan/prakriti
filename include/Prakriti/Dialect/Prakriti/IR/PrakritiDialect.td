#ifndef PRAKRITI_DIALECT_TD
#define PRAKRITI_DIALECT_TD

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// Prakriti Experimental (PN-IR) Dialect Definition
//===----------------------------------------------------------------------===//

def Prakriti_Dialect : Dialect {
  let name = "prk_exp";
  let summary = "Prakriti Experimental (Physics-Native Intermediate Representation) Dialect";
  let description = [{
    Project Prakriti introduces Physics-Native Intermediate Representation (PN-IR),
    a compiler infrastructure designed to make AI workloads portable across
    heterogeneous computing physics:
    - Digital ASICs, TPUs, GPUs
    - Analog Compute-in-Memory (CiM: Memristor crossbars, PCM, ReRAM, Flash)
    - Photonic Interconnects, Mach-Zehnder Modulators, and Optical Meshes

    Physical execution semantics (thermal noise, ADC/DAC overhead, optical insertion
    loss, energy-per-MAC, latency bounds) are treated as first-class constraints in the IR.
  }];

  let cppNamespace = "::mlir::prakriti";

  let useDefaultTypePrinterParser = 1;
  let useDefaultAttributePrinterParser = 0;
  let hasConstantMaterializer = 0;
}

#endif // PRAKRITI_DIALECT_TD
