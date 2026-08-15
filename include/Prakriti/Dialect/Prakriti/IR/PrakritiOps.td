#ifndef PRAKRITI_OPS_TD
#define PRAKRITI_OPS_TD

include "mlir/IR/OpBase.td"
include "mlir/IR/SymbolInterfaces.td"
include "mlir/IR/RegionKindInterface.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.td"
include "Prakriti/Dialect/Prakriti/IR/PrakritiTypes.td"

//===----------------------------------------------------------------------===//
// Base Prakriti Op Definition
//===----------------------------------------------------------------------===//

class Prakriti_Op<string mnemonic, list<Trait> traits = []> :
    Op<Prakriti_Dialect, mnemonic, traits>;

//===----------------------------------------------------------------------===//
// YieldOp
//===----------------------------------------------------------------------===//

def Prakriti_YieldOp : Prakriti_Op<"yield", [
    Pure,
    ReturnLike,
    Terminator,
    ParentOneOf<["WorkloadOp", "MapOp", "ComputeOp"]>
]> {
  let summary = "Terminator for Prakriti region-holding operations";
  let description = [{
    The `prk_exp.yield` yields values out of a `prk_exp.workload`, `prk_exp.map`, or `prk_exp.compute` region.
  }];

  let arguments = (ins Variadic<AnyType>:$results);
  let assemblyFormat = "($results^ `:` type($results))? attr-dict";
}

//===----------------------------------------------------------------------===//
// ComputeOp
//===----------------------------------------------------------------------===//

def Prakriti_ComputeOp : Prakriti_Op<"compute", [
    AttrSizedOperandSegments,
    SingleBlockImplicitTerminator<"::mlir::prakriti::YieldOp">
]> {
  let summary = "Represents an unmapped computational workload payload";
  let description = [{
    The `prk_exp.compute` op represents an unmapped computational payload (e.g. GEMM,
    Conv2D, Attention) before physical target scheduling.
    During the `prakriti-auto-map` pass, this operation is analyzed and rewritten into
    a `prk_exp.map` targeting the optimal physical backend substrate.

    Example:
    ```mlir
    %out = prk_exp.compute "matmul" (%arg0, %arg1) : (tensor<64x64xf32>, tensor<64x64xf32>) -> (tensor<64x64xf32>) {
    ^bb0(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>):
      %c = arith.mulf %a, %b : tensor<64x64xf32>
      prk_exp.yield %c : tensor<64x64xf32>
    }
    ```
  }];

  let arguments = (ins
    StrAttr:$workload_type,
    Variadic<AnyType>:$inputs,
    OptionalAttr<DictionaryAttr>:$compute_params
  );

  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region AnyRegion:$body);

  let assemblyFormat = [{
    $workload_type
    (`(` $inputs^ `)` `:` `(` type($inputs) `)`)?
    (`->` `(` type($outputs)^ `)`)?
    ($body)?
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// WorkloadOp
//===----------------------------------------------------------------------===//

def Prakriti_WorkloadOp : Prakriti_Op<"workload", [
    IsolatedFromAbove,
    SingleBlockImplicitTerminator<"::mlir::prakriti::YieldOp">
]> {
  let summary = "Region-holding operation representing a subgraph of computation with physical requirements";
  let description = [{
    The `prk_exp.workload` operation encapsulates a subgraph of AI computation and annotates
    it with physical performance/fidelity bounds and requirements (such as maximum permissible
    noise tolerance, latency budgets, and power envelopes).

    Example:
    ```mlir
    %res = prk_exp.workload noise_tolerance = 0.02 : f64, latency_bounds = 150.0 : f64 {
      %0 = arith.constant dense<1.0> : tensor<64x64xf32>
      prk_exp.yield %0 : tensor<64x64xf32>
    } : tensor<64x64xf32>
    ```
  }];

  let arguments = (ins
    F64Attr:$noise_tolerance,
    F64Attr:$latency_bounds,
    OptionalAttr<F64Attr>:$energy_budget_uj,
    OptionalAttr<StrAttr>:$workload_id
  );

  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);

  let assemblyFormat = [{
    (`noise_tolerance` `=` $noise_tolerance^)?
    (`latency_bounds` `=` $latency_bounds^)?
    (`energy_budget` `=` $energy_budget_uj^)?
    (`id` `=` $workload_id^)?
    attr-dict-with-keyword
    $body (`:` type($results)^)?
  }];
}

//===----------------------------------------------------------------------===//
// DeviceOp
//===----------------------------------------------------------------------===//

def Prakriti_DeviceOp : Prakriti_Op<"device", [
    Symbol
]> {
  let summary = "Represents a hardware backend's physical capabilities, error models, and energy profiles";
  let description = [{
    The `prk_exp.device` operation declares a physical target hardware backend (e.g., Analog CiM
    accelerator, Photonic interconnect matrix, Digital NPU) and exposes its physical properties
    and conversion penalties.

    Example:
    ```mlir
    prk_exp.device @analog_memristor_cim {
      backend_kind = "analog_cim",
      adc_overhead_bits = 8 : i32,
      adc_energy_pj = 1.2 : f64,
      dac_energy_pj = 0.4 : f64,
      energy_per_mac_fj = 15.0 : f64,
      error_model = "drift_plus_thermal",
      latency_per_op_ns = 12.5 : f64
    }
    ```
  }];

  let arguments = (ins
    SymbolNameAttr:$sym_name,
    StrAttr:$backend_kind,
    OptionalAttr<I32Attr>:$adc_overhead_bits,
    OptionalAttr<F64Attr>:$adc_energy_pj,
    OptionalAttr<F64Attr>:$dac_energy_pj,
    OptionalAttr<F64Attr>:$energy_per_mac_fj,
    OptionalAttr<StrAttr>:$error_model,
    OptionalAttr<F64Attr>:$noise_floor,
    OptionalAttr<F64Attr>:$latency_per_op_ns
  );

  let assemblyFormat = [{
    $sym_name
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// MapOp
//===----------------------------------------------------------------------===//

def Prakriti_MapOp : Prakriti_Op<"map", [
    AttrSizedOperandSegments,
    DeclareOpInterfaceMethods<SymbolUserOpInterface>,
    SingleBlockImplicitTerminator<"::mlir::prakriti::YieldOp">
]> {
  let summary = "Explicitly targets an operation/subgraph to a physical DeviceOp with constraint enforcement";
  let description = [{
    The `prk_exp.map` operation explicitly maps a computational operation or region to a
    target `prk_exp.device`. The compiler verifies that the physical properties of the target
    backend satisfy the constraints of the enclosed computation.

    Example:
    ```mlir
    %out = prk_exp.map @analog_memristor_cim inputs(%in : tensor<64x64xf32>) -> (tensor<64x64xf32>) {
    ^bb0(%arg0: tensor<64x64xf32>):
      prk_exp.yield %arg0 : tensor<64x64xf32>
    }
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$device,
    Variadic<AnyType>:$inputs,
    OptionalAttr<DictionaryAttr>:$mapping_attributes
  );

  let results = (outs Variadic<AnyType>:$outputs);
  let regions = (region AnyRegion:$body);

  let assemblyFormat = [{
    $device
    (`inputs` `(` $inputs `\)` `:` `(` type($inputs) `\)`)?
    (`->` `(` type($outputs)^ `)`)?
    ($body)?
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// First-Class Physical Domain Conversion Operations
//===----------------------------------------------------------------------===//

def Prakriti_ToAnalogOp : Prakriti_Op<"to_analog", [Pure]> {
  let summary = "Converts digital tensor/signal to analog domain, modeling DAC and noise penalties";
  let description = [{
    The `prk_exp.to_analog` operation models the physical boundary crossing from digital bits
    to analog signals (e.g. DAC quantization, sampling jitter, and thermal noise injection).

    Example:
    ```mlir
    %analog = prk_exp.to_analog %digital {
      dac_resolution_bits = 8 : i32,
      conversion_energy_pj = 0.5 : f64,
      snr_db = 45.0 : f64
    } : (tensor<64x64xf32>) -> !prk_exp.analog_tensor<64x64xf32>
    ```
  }];

  let arguments = (ins
    AnyType:$input,
    OptionalAttr<I32Attr>:$dac_resolution_bits,
    OptionalAttr<F64Attr>:$conversion_energy_pj,
    OptionalAttr<F64Attr>:$snr_db
  );

  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, $output)
  }];
}

def Prakriti_ToDigitalOp : Prakriti_Op<"to_digital", [Pure]> {
  let summary = "Converts analog or photonic domain signal to digital domain, modeling ADC/sampler penalties";
  let description = [{
    The `prk_exp.to_digital` operation models physical sampling, quantization, and digitization
    from analog conductances or photodetector currents into digital representations (ADC/OE).

    Example:
    ```mlir
    %digital = prk_exp.to_digital %analog {
      adc_resolution_bits = 8 : i32,
      sampling_rate_ghz = 5.0 : f64,
      conversion_energy_pj = 1.4 : f64
    } : (!prk_exp.analog_tensor<64x64xf32>) -> tensor<64x64xf32>
    ```
  }];

  let arguments = (ins
    AnyType:$input,
    OptionalAttr<I32Attr>:$adc_resolution_bits,
    OptionalAttr<F64Attr>:$sampling_rate_ghz,
    OptionalAttr<F64Attr>:$conversion_energy_pj
  );

  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, $output)
  }];
}

def Prakriti_ToOpticalOp : Prakriti_Op<"to_optical", [Pure]> {
  let summary = "Converts electrical/digital/analog signal to optical domain via electro-optic modulation";
  let description = [{
    The `prk_exp.to_optical` operation models domain crossing into the photonic substrate
    (e.g., driving a Mach-Zehnder Modulator (MZM) or Micro-Ring Resonator (MRR)).
    It parameterizes carrier wavelength, optical insertion loss, and modulation energy.

    Example:
    ```mlir
    %optical = prk_exp.to_optical %analog {
      wavelength_nm = 1550.0 : f64,
      insertion_loss_db = 1.5 : f64,
      modulation_energy_fj_per_bit = 40.0 : f64
    } : (!prk_exp.analog_tensor<64x64xf32>) -> !prk_exp.optical_tensor<64x64xf32, 1550.0>
    ```
  }];

  let arguments = (ins
    AnyType:$input,
    OptionalAttr<F64Attr>:$wavelength_nm,
    OptionalAttr<F64Attr>:$insertion_loss_db,
    OptionalAttr<F64Attr>:$modulation_energy_fj_per_bit
  );

  let results = (outs AnyType:$output);

  let assemblyFormat = [{
    $input attr-dict `:` functional-type($input, $output)
  }];
}

#endif // PRAKRITI_OPS_TD
