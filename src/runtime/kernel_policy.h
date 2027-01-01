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

/// @brief Default prefill chunk when the caller leaves `EngineOptions::prefill_chunk` at
///        0 (auto), selected per model family.
/// @param family Model family resolved from the GGUF architecture string.
/// @return Chunk size in tokens.
///
/// Qwen4 streams its whole 34.7 GB expert set per prefill chunk. A 2048-token chunk
/// halves the number of full expert passes for typical long prompts. Measured on Task A
/// (Qwen3.8-Flash-Next, 3864 tokens, KV INT8, default policy, three runs each):
/// chunk 1024 median 108.9 tok/s prefill / 22.68 decode; chunk 2048 median 137.8 /
/// 21.26; chunk 4096 median 129.1 / 21.08; all produced the same greedy IDs.
inline int default_prefill_chunk(families::FamilyKind family) {
    return (family == families::FamilyKind::qwen4exp ||
            family == families::FamilyKind::qwen35moe)
               ? 2048
               : 1024;
}

/// Inputs used to select kernels once per runtime instance.
struct KernelPolicyInputs {
    families::FamilyKind family = families::FamilyKind::unknown;
    bool explicit_a8 = false;       // EngineOptions::linear_policy == AllowA8
    bool env_dot4 = false;          // ROCMINFER_RDNA2_DOT4
    bool env_no_dense_a8 = false;   // ROCMINFER_RDNA2_NO_DENSE_A8
    bool env_no_moe_i8 = false;     // ROCMINFER_RDNA2_NO_MOE_I8
    bool env_force_moe_i8 = false;  // ROCMINFER_RDNA2_FORCE_MOE_I8
    bool env_moe_a8 = false;        // ROCMINFER_RDNA2_MOE_A8 (MoE A8 without dense A8)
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
    // Dense routes with verified family defaults:
    //  - dense Q8_0 artifacts (e.g. Llama-3.2-1B Q8_0) have verified ID parity with the
    //    i8 DOT4 prefill route and beat the FP32 tile path.
    //  - qwen35 dense artifacts (e.g. Qwen3.5-9B Q4_K_M) use the sdot4 tiled A8 route.
    //    Measured on Qwen3.5-9B: p28 141.3 -> 307.5 tok/s (tile2 path) and p333
    //    336.5 -> 798.6 tok/s (tile64 path) with identical greedy IDs over 64 tokens.
    //  - deepseek2 dense projections use A8 while routed experts stay A16. Measured on
    //    DeepSeek-Coder-V2-Lite Q4_K_M p333: dense-only A8 718.9 tok/s vs 615.1 with MLA
    //    head-sharing alone (566.2 pre-change), decode 48.73 vs 48.68, identical greedy
    //    IDs. MoE A8 is rejected for this family: it was slower (430.9 tok/s) and changed
    //    the 16-token IDs at token 12.
    //  - qwen35moe (Qwen3.5-35B-A3B MXFP4/Q6_K) uses A8 for both dense and grouped MoE.
    //    Measured on Qwen3.5-35B-A3B-UD-Q4_K_XL p512 (FATE, warmup=1): default A16 320.5
    //    tok/s; MoE A8 433.6; dense+MoE A8 482.6, identical greedy IDs over 16 tokens.
    //    Traced device time for the MoE kernels drops 151.6->93.1 ms gate/up and
    //    53.9->35.7 ms down with LDS-tiled MXFP4 A8. Opt out with
    //    ROCMINFER_RDNA2_NO_DENSE_A8 or ROCMINFER_RDNA2_NO_MOE_I8.
    // Other families and MoE A8 remain opt-in until their own parity evidence exists.
    const bool dense_family_default = in.family == families::FamilyKind::dense;
    const bool dense_q35_default = in.family == families::FamilyKind::qwen35;
    const bool dense_q35moe_default = in.family == families::FamilyKind::qwen35moe;
    const bool dense_ds2_default = in.family == families::FamilyKind::deepseek2;
    const bool dense_gemma4_default = in.family == families::FamilyKind::gemma4;
    p.dense_a8_dot4 = !in.env_no_dense_a8 &&
                       (dot4_opt_in || dense_family_default || dense_q35_default ||
                        dense_q35moe_default || dense_ds2_default ||
                        dense_gemma4_default);

    const bool moe_i8_family =
        !in.env_no_moe_i8 &&
        (in.family != families::FamilyKind::qwen4exp || in.env_force_moe_i8 ||
         in.env_moe_a8);
    p.moe_a8_dot4 = (p.dense_a8_dot4 || in.env_moe_a8) && !in.env_no_dense_a8 &&
                     moe_i8_family;
    // Keep MoE A8 opt-in when the dense default (not the user) enabled A8, except
    // families with parity-verified tiled INT8 grouped MoE kernels (qwen35moe, deepseek2).
    // gemma4 keeps FP32 MoE by default so greedy IDs match baseline (a8_x2 has no tiled path).
    const bool moe_i8_default = dense_q35moe_default || dense_ds2_default;
    if (!dot4_opt_in && !in.env_moe_a8 && in.family != families::FamilyKind::dense &&
        !moe_i8_default)
        p.moe_a8_dot4 = false;

    p.a8_x2 = in.env_a8_x2 ||
              ((in.family == families::FamilyKind::laguna ||
                in.family == families::FamilyKind::gemma4) &&
               !in.env_no_a8_x2);
    p.q8_tiled = true; // Q8_0 tiled dispatch gate is enforced in matmul_i8_tiled_dense_f32

    const char* default_route =
        (dense_family_default && in.dense_q8_only) ? "a8-dot4-q8-family"
         : dense_family_default ? "a8-dot4-dense-family"
         : dense_q35_default ? "a8-dot4-q35-family"
         : dense_q35moe_default ? "a8-dot4-q35moe-family"
         : dense_ds2_default ? "a8-dot4-ds2-family"
         : dense_gemma4_default ? "a8-dot4-gemma4-family"
         : "a8-dot4";
    p.dense_route = p.dense_a8_dot4 ? (dot4_opt_in ? "a8-dot4" : default_route)
                                      : "a16-fp32";
    p.moe_route = p.moe_a8_dot4 ? (p.a8_x2 ? "i8-dot4-x2" : "i8-dot4") : "fp32";
    return p;
}

} // namespace rocminfer
