// RUN: prakriti-opt --prakriti-verify-constraints --verify-diagnostics %s
//
// Test: Purposeful Physical Constraint Violations
// 1. Noise Floor Violation: Target device @noisy_analog_cim has noise_floor = 0.05,
//    which violates the workload's strict noise_tolerance = 0.01.
// 2. Latency Violation: Target device @slow_optical_switch has latency_per_op_ns = 50.0,
//    which violates the workload's tight latency_bounds = 10.0.

module {
  // Device 1: High noise analog substrate
  prk_exp.device @noisy_analog_cim {
    backend_kind = "analog_cim",
    adc_overhead_bits = 6 : i32,
    adc_energy_pj = 0.8 : f64,
    dac_energy_pj = 0.3 : f64,
    energy_per_mac_fj = 10.0 : f64,
    error_model = "drift_heavy_pcm",
    noise_floor = 0.05 : f64,
    latency_per_op_ns = 4.0 : f64
  }

  // Device 2: High latency optical matrix router
  prk_exp.device @slow_optical_switch {
    backend_kind = "photonic_link",
    energy_per_mac_fj = 1.5 : f64,
    error_model = "thermal_drift",
    noise_floor = 0.001 : f64,
    latency_per_op_ns = 50.0 : f64
  }

  // Workload with strict noise resilience constraint: noise_tolerance = 0.01
  func.func @test_noise_violation(%arg0: !prk_exp.analog_tensor<64x64xf32>) -> !prk_exp.analog_tensor<64x64xf32> {
    %res = prk_exp.workload noise_tolerance = 0.01, latency_bounds = 100.0 {
      // Mapping to @noisy_analog_cim fails constraint verifier:
      // expected-error @+1 {{Physical Feasibility Violation: Target device '@noisy_analog_cim' noise floor (5.000000e-02) exceeds workload noise_tolerance (1.000000e-02).}}
      %out = prk_exp.map @noisy_analog_cim inputs(%arg0 : !prk_exp.analog_tensor<64x64xf32>) -> (!prk_exp.analog_tensor<64x64xf32>) {
      ^bb0(%x: !prk_exp.analog_tensor<64x64xf32>):
        prk_exp.yield %x : !prk_exp.analog_tensor<64x64xf32>
      }
      prk_exp.yield %out : !prk_exp.analog_tensor<64x64xf32>
    } : !prk_exp.analog_tensor<64x64xf32>
    return %res : !prk_exp.analog_tensor<64x64xf32>
  }

  // Workload with strict latency constraint: latency_bounds = 10.0 ns
  func.func @test_latency_violation(%arg0: !prk_exp.analog_tensor<32x32xf32>) -> !prk_exp.analog_tensor<32x32xf32> {
    %res = prk_exp.workload noise_tolerance = 0.1, latency_bounds = 10.0 {
      // Mapping to @slow_optical_switch fails constraint verifier:
      // expected-error @+1 {{Physical Feasibility Violation: Target device '@slow_optical_switch' latency (5.000000e+01 ns) exceeds workload latency_bounds (1.000000e+01 ns).}}
      %out = prk_exp.map @slow_optical_switch inputs(%arg0 : !prk_exp.analog_tensor<32x32xf32>) -> (!prk_exp.analog_tensor<32x32xf32>) {
      ^bb0(%x: !prk_exp.analog_tensor<32x32xf32>):
        prk_exp.yield %x : !prk_exp.analog_tensor<32x32xf32>
      }
      prk_exp.yield %out : !prk_exp.analog_tensor<32x32xf32>
    } : !prk_exp.analog_tensor<32x32xf32>
    return %res : !prk_exp.analog_tensor<32x32xf32>
  }
}
