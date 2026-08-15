// Project Prakriti (PN-IR: Physics-Native Intermediate Representation)
// Proof-of-concept demonstration of prk_exp dialect operations

module {
  // 1. Declare Physical Target Hardware Backend: Analog Compute-in-Memory (CiM)
  prk_exp.device @analog_memristor_cim {
    backend_kind = "analog_cim",
    adc_overhead_bits = 8 : i32,
    adc_energy_pj = 1.25 : f64,
    dac_energy_pj = 0.45 : f64,
    energy_per_mac_fj = 14.2 : f64,
    error_model = "drift_plus_thermal",
    latency_per_op_ns = 8.0 : f64
  }

  // 2. Declare Photonic Interconnect Target Backend
  prk_exp.device @photonic_waveguide_link {
    backend_kind = "photonic_link",
    energy_per_mac_fj = 2.0 : f64,
    error_model = "phase_jitter_and_loss",
    latency_per_op_ns = 0.5 : f64
  }

  // 3. Workload with physical resilience and latency constraints
  func.func @heterogeneous_physics_pipeline(%digital_in: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %out = prk_exp.workload noise_tolerance = 0.05 : f64, latency_bounds = 120.0 : f64 {
      // Step A: Cross digital -> analog domain (DAC + noise introduction)
      %analog_tensor = prk_exp.to_analog %digital_in {
        dac_resolution_bits = 8 : i32,
        conversion_energy_pj = 0.5 : f64,
        snr_db = 42.0 : f64
      } : (tensor<64x64xf32>) -> !prk_exp.analog_tensor<64x64xf32>

      // Step B: Map execution to Analog CiM hardware backend
      %cim_res = prk_exp.map @analog_memristor_cim inputs(%analog_tensor : !prk_exp.analog_tensor<64x64xf32>) -> (!prk_exp.analog_tensor<64x64xf32>) {
      ^bb0(%arg: !prk_exp.analog_tensor<64x64xf32>):
        prk_exp.yield %arg : !prk_exp.analog_tensor<64x64xf32>
      }

      // Step C: Transmit across photonic link (EO conversion)
      %optical_beam = prk_exp.to_optical %cim_res {
        wavelength_nm = 1550.0 : f64,
        insertion_loss_db = 1.2 : f64,
        modulation_energy_fj_per_bit = 35.0 : f64
      } : (!prk_exp.analog_tensor<64x64xf32>) -> !prk_exp.optical_tensor<64x64xf32, 1550.0>

      // Step D: Digitize final result (ADC conversion + quantization)
      %digital_out = prk_exp.to_digital %optical_beam {
        adc_resolution_bits = 8 : i32,
        sampling_rate_ghz = 5.0 : f64,
        conversion_energy_pj = 1.6 : f64
      } : (!prk_exp.optical_tensor<64x64xf32, 1550.0>) -> tensor<64x64xf32>

      prk_exp.yield %digital_out : tensor<64x64xf32>
    } : tensor<64x64xf32>

    return %out : tensor<64x64xf32>
  }
}
