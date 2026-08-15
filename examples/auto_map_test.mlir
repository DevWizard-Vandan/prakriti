// RUN: prakriti-opt --prakriti-auto-map %s | FileCheck %s
//
// Project Prakriti (PN-IR: Physics-Native Intermediate Representation)
// Test: PhysicsAutoMapperPass Automated Physical Substrate Scheduling

module {
  //===========================================================================
  // Physical Target Substrate Catalog
  //===========================================================================

  // Device 1: Ultra-fast, low-energy, but noisy Analog Phase-Change Memory CiM
  // Cost = Latency (4.0) + Energy (6.0) = 10.0
  prk_exp.device @analog_pcm_cim {
    backend_kind = "analog_cim",
    adc_overhead_bits = 8 : i32,
    noise_floor = 0.04 : f64,
    energy_per_mac_fj = 6.0 : f64,
    latency_per_op_ns = 4.0 : f64
  }

  // Device 2: High-speed, low-noise Photonic Tensor Processor
  // Cost = Latency (1.0) + Energy (15.0) = 16.0
  prk_exp.device @photonic_accelerator {
    backend_kind = "photonic_link",
    noise_floor = 0.008 : f64,
    energy_per_mac_fj = 15.0 : f64,
    latency_per_op_ns = 1.0 : f64
  }

  // Device 3: Ultra-clean, zero-noise, but slower and high-energy Digital ASIC
  // Cost = Latency (25.0) + Energy (50.0) = 75.0
  prk_exp.device @digital_asic_baseline {
    backend_kind = "digital_asic",
    noise_floor = 0.0001 : f64,
    energy_per_mac_fj = 50.0 : f64,
    latency_per_op_ns = 25.0 : f64
  }

  //===========================================================================
  // Test Case 1: Noise-tolerant AI Workload
  // Constraints: noise_tolerance = 0.05, latency_bounds = 50.0
  // All devices qualify -> Optimal Winner: @analog_pcm_cim (Cost = 10.0)
  //===========================================================================
  // CHECK-LABEL: func.func @schedule_noise_tolerant_workload
  // CHECK: prk_exp.workload
  // CHECK: prk_exp.map @analog_pcm_cim
  func.func @schedule_noise_tolerant_workload(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %res = prk_exp.workload noise_tolerance = 0.05 : f64, latency_bounds = 50.0 : f64 {
      // Unmapped generic compute payload:
      %out = prk_exp.compute "matmul" (%arg0, %arg1) : (tensor<64x64xf32>, tensor<64x64xf32>) -> (tensor<64x64xf32>) {
      ^bb0(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>):
        %c = arith.mulf %a, %b : tensor<64x64xf32>
        prk_exp.yield %c : tensor<64x64xf32>
      }
      prk_exp.yield %out : tensor<64x64xf32>
    } : tensor<64x64xf32>
    return %res : tensor<64x64xf32>
  }

  //===========================================================================
  // Test Case 2: Moderate-precision AI Workload
  // Constraints: noise_tolerance = 0.01, latency_bounds = 50.0
  // @analog_pcm_cim (0.04) is REJECTED.
  // Remaining: @photonic_accelerator (Cost 16.0) vs @digital_asic_baseline (Cost 75.0)
  // Optimal Winner: @photonic_accelerator
  //===========================================================================
  // CHECK-LABEL: func.func @schedule_moderate_precision_workload
  // CHECK: prk_exp.workload
  // CHECK: prk_exp.map @photonic_accelerator
  func.func @schedule_moderate_precision_workload(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %res = prk_exp.workload noise_tolerance = 0.01 : f64, latency_bounds = 50.0 : f64 {
      // Unmapped generic compute payload:
      %out = prk_exp.compute "matmul" (%arg0, %arg1) : (tensor<64x64xf32>, tensor<64x64xf32>) -> (tensor<64x64xf32>) {
      ^bb0(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>):
        %c = arith.mulf %a, %b : tensor<64x64xf32>
        prk_exp.yield %c : tensor<64x64xf32>
      }
      prk_exp.yield %out : tensor<64x64xf32>
    } : tensor<64x64xf32>
    return %res : tensor<64x64xf32>
  }

  //===========================================================================
  // Test Case 3: Ultra-strict High-precision Workload
  // Constraints: noise_tolerance = 0.0005, latency_bounds = 50.0
  // @analog_pcm_cim (0.04) and @photonic_accelerator (0.008) are REJECTED.
  // Remaining: @digital_asic_baseline (noise 0.0001 <= 0.0005)
  // Optimal Winner: @digital_asic_baseline
  //===========================================================================
  // CHECK-LABEL: func.func @schedule_high_precision_workload
  // CHECK: prk_exp.workload
  // CHECK: prk_exp.map @digital_asic_baseline
  func.func @schedule_high_precision_workload(%arg0: tensor<64x64xf32>, %arg1: tensor<64x64xf32>) -> tensor<64x64xf32> {
    %res = prk_exp.workload noise_tolerance = 0.0005 : f64, latency_bounds = 50.0 : f64 {
      // Unmapped generic compute payload:
      %out = prk_exp.compute "matmul" (%arg0, %arg1) : (tensor<64x64xf32>, tensor<64x64xf32>) -> (tensor<64x64xf32>) {
      ^bb0(%a: tensor<64x64xf32>, %b: tensor<64x64xf32>):
        %c = arith.mulf %a, %b : tensor<64x64xf32>
        prk_exp.yield %c : tensor<64x64xf32>
      }
      prk_exp.yield %out : tensor<64x64xf32>
    } : tensor<64x64xf32>
    return %res : tensor<64x64xf32>
  }
}
