/**
 * @file kernel_policy.h
 * @brief Per-family/model kernel selection policy.
 *
 * Centralizes the capability decisions that used to be scattered across process-global
 * environment checks. Explicit user switches (--a8 / ROCMINFER_RDNA2_DOT4 / NO_* env vars)
 * always win over family defaults.
 */
#pragma once

#include "families/registry.h"

namespace rocminfer {

/// Inputs used to select kernels once per runtime instance.
struct KernelPolicyInputs {
    families::FamilyKind family = families::FamilyKind::unknown;
    bool explicit_a8 = false;       // EngineOptions::linear_policy == AllowA8
    bool env_dot4 = false;          // ROCMINFER_RDNA2_DOT4
    bool env_no_dense_a8 = false;   // ROCMINFER_RDNA2_NO_DENSE_A8
    bool env_no_moe_i8 = false;     // ROCMINFER_RDNA2_NO_MOE_I8
    bool env_force_moe_i8 = false;  // ROCMINFER_RDNA2_FORCE_MOE_I8
    bool env_a8_x2 = false;         // ROCMINFER_RDNA2_A8_X2
    bool env_no_a8_x2 = false;      // ROCMINFER_RDNA2_NO_A8_X2
    bool dense_q8_only = false;     // every large dense matrix in this artifact is Q8_0
};

/// Selected kernel routes for the current model.
struct KernelPolicy {
    bool dense_a8_dot4 = false; ///< dense projections may use int8 activation + V_DOT4
    bool moe_a8_dot4 = false;   ///< routed-expert grouped paths may use int8/V_DOT4
    bool a8_x2 = false;         ///< two-term activation decomposition (more exact, slower)
    bool q8_tiled = true;       ///< Q8_0 tiled i8 prefill kernels enabled by default
    const char* dense_route = "a16-fp32";
    const char* moe_route = "fp32";
};

/// @brief Select the dense/MoE activation and attention kernel route for one artifact.
/// @return Policy with explicit environment/CLI overrides already applied.
[[nodiscard]] inline KernelPolicy select_kernel_policy(const KernelPolicyInputs& in) {
    KernelPolicy p;
    const bool dot4_opt_in = in.explicit_a8 || in.env_dot4;
    // Llama/dense Q8_0 artifacts have verified ID parity with the i8 DOT4 prefill route
    // on the RX 6700 XT and beat the FP32 tile path; select it by default for that class.
    // Other families/quant mixes stay opt-in until they have their own parity evidence.
    const bool dense_q8_default =
        in.family == families::FamilyKind::dense && in.dense_q8_only;
    p.dense_a8_dot4 = !in.env_no_dense_a8 && (dot4_opt_in || dense_q8_default);

    const bool moe_i8_family =
        !in.env_no_moe_i8 &&
        (in.family != families::FamilyKind::qwen4exp || in.env_force_moe_i8);
    p.moe_a8_dot4 = p.dense_a8_dot4 && moe_i8_family;

    p.a8_x2 = in.env_a8_x2 ||
              ((in.family == families::FamilyKind::laguna ||
                in.family == families::FamilyKind::gemma4) &&
               !in.env_no_a8_x2);
    p.q8_tiled = true; // Q8_0 tiled dispatch gate is enforced in matmul_i8_tiled_dense_f32

    p.dense_route = p.dense_a8_dot4
                        ? (dense_q8_default && !dot4_opt_in ? "a8-dot4-q8-family" : "a8-dot4")
                        : "a16-fp32";
    p.moe_route = p.moe_a8_dot4 ? (p.a8_x2 ? "i8-dot4-x2" : "i8-dot4") : "fp32";
    return p;
}

} // namespace rocminfer
