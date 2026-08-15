#ifndef PRAKRITI_TYPES_TD
#define PRAKRITI_TYPES_TD

include "mlir/IR/AttrTypeBase.td"
include "Prakriti/Dialect/Prakriti/IR/PrakritiDialect.td"

//===----------------------------------------------------------------------===//
// Base Type Definition
//===----------------------------------------------------------------------===//

class Prakriti_Type<string name, string typeMnemonic, list<Trait> traits = []>
    : TypeDef<Prakriti_Dialect, name, traits> {
  let mnemonic = typeMnemonic;
}

//===----------------------------------------------------------------------===//
// Analog Tensor Type
//===----------------------------------------------------------------------===//

def Prakriti_AnalogTensorType : Prakriti_Type<"AnalogTensor", "analog_tensor"> {
  let summary = "Represents a multi-dimensional array residing in an analog physical domain";
  let description = [{
    The `!prk_exp.analog_tensor` type models analog signals, crossbar conductances,
    and accumulated charge/current values within an analog Compute-in-Memory (CiM) substrate.
    It encapsulates dimensions, base precision, and an optional physical noise profile.

    Syntax:
    ```
    !prk_exp.analog_tensor<4x16xf32, "gaussian_thermal">
    !prk_exp.analog_tensor<64x64xf32>
    ```
  }];

  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "Type":$elementType,
    OptionalParameter<"StringAttr">:$noiseProfile
  );

  let assemblyFormat = [{
    `<` custom<PrakritiDimensionList>($shape) $elementType (`,` $noiseProfile^)? `>`
  }];
}

//===----------------------------------------------------------------------===//
// Optical Tensor Type
//===----------------------------------------------------------------------===//

def Prakriti_OpticalTensorType : Prakriti_Type<"OpticalTensor", "optical_tensor"> {
  let summary = "Represents an optical/photonic beam signal carrying tensor data";
  let description = [{
    The `!prk_exp.optical_tensor` type models coherent or incoherent optical signals
    propagating through photonic waveguides, WDM channels, or optical matrix multipliers.
    It parameterizes carrier wavelength (in nanometers) and tensor dimensions.

    Syntax:
    ```
    !prk_exp.optical_tensor<32x32xf32, 1550>
    ```
  }];

  let parameters = (ins
    ArrayRefParameter<"int64_t">:$shape,
    "Type":$elementType,
    "int64_t":$wavelengthNm
  );

  let assemblyFormat = [{
    `<` custom<PrakritiDimensionList>($shape) $elementType `,` $wavelengthNm `>`
  }];
}

#endif // PRAKRITI_TYPES_TD
