// KernelPolicy selection contract: family defaults, explicit overrides, and the
// per-family auto prefill chunk.
#include "runtime/kernel_policy.h"

#include <cstdio>
#include <string>

using rocminfer::KernelPolicy;
using rocminfer::KernelPolicyInputs;
using rocminfer::default_prefill_chunk;
using rocminfer::select_kernel_policy;
using rocminfer::families::FamilyKind;

namespace {
int failures = 0;
void expect(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}
} // namespace

int main() {
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::dense;
        in.dense_q8_only = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.moe_a8_dot4, "dense Q8_0 defaults to A8");
        expect(std::string(p.dense_route) == "a8-dot4-q8-family",
               "dense Q8_0 route label");
        expect(default_prefill_chunk(FamilyKind::dense) == 1024, "dense auto chunk 1024");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::dense;
        in.dense_q8_only = true;
        in.env_no_dense_a8 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(!p.dense_a8_dot4 && !p.moe_a8_dot4, "NO_DENSE_A8 overrides default");
        expect(std::string(p.dense_route) == "a16-fp32", "disabled route label");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen35;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4, "qwen35 dense defaults to A8");
        expect(!p.moe_a8_dot4, "qwen35 default does not enable MoE A8");
        expect(std::string(p.dense_route) == "a8-dot4-q35-family",
               "qwen35 route label");
        expect(default_prefill_chunk(FamilyKind::qwen35) == 1024, "qwen35 auto chunk 1024");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen35;
        in.env_dot4 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.moe_a8_dot4, "qwen35 explicit DOT4 enables A8");
        expect(std::string(p.dense_route) == "a8-dot4", "explicit route label");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::deepseek2;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.moe_a8_dot4,
               "deepseek2 defaults to dense A8 and tiled MoE A8");
        expect(std::string(p.dense_route) == "a8-dot4-ds2-family",
               "deepseek2 route label");
        in.env_no_moe_i8 = true;
        const KernelPolicy p_nomoe = select_kernel_policy(in);
        expect(p_nomoe.dense_a8_dot4 && !p_nomoe.moe_a8_dot4,
               "deepseek2 NO_MOE_I8 disables MoE A8 while keeping dense A8");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::gemma4;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && !p.moe_a8_dot4,
               "gemma4 defaults to dense A8 with FP32 MoE");
        expect(std::string(p.dense_route) == "a8-dot4-gemma4-family",
               "gemma4 route label");
        in.env_no_dense_a8 = true;
        const KernelPolicy p_no = select_kernel_policy(in);
        expect(!p_no.dense_a8_dot4 && !p_no.moe_a8_dot4,
               "gemma4 NO_DENSE_A8 disables dense and MoE A8");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::deepseek2;
        in.env_no_dense_a8 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(!p.dense_a8_dot4 && !p.moe_a8_dot4,
               "deepseek2 NO_DENSE_A8 overrides default");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen35moe;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.moe_a8_dot4,
               "qwen35moe defaults to dense A8 and MoE A8");
        expect(std::string(p.dense_route) == "a8-dot4-q35moe-family",
               "qwen35moe default route");
        in.env_no_dense_a8 = true;
        const KernelPolicy p_no = select_kernel_policy(in);
        expect(!p_no.dense_a8_dot4 && !p_no.moe_a8_dot4,
               "qwen35moe NO_DENSE_A8 disables dense and MoE A8");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen35moe;
        in.env_dot4 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.moe_a8_dot4, "qwen35moe explicit DOT4 enables A8+MoE A8");
        expect(std::string(p.dense_route) == "a8-dot4", "qwen35moe explicit route label");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen4exp;
        const KernelPolicy p = select_kernel_policy(in);
        expect(!p.dense_a8_dot4 && !p.moe_a8_dot4, "qwen4exp defaults to A16");
        expect(std::string(p.dense_route) == "a16-fp32", "qwen4exp default route");
        expect(default_prefill_chunk(FamilyKind::qwen4exp) == 2048,
               "qwen4exp auto chunk 2048");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen4exp;
        in.env_dot4 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && !p.moe_a8_dot4,
               "qwen4exp explicit DOT4 keeps MoE A8 opt-in");
        in.env_force_moe_i8 = true;
        const KernelPolicy p2 = select_kernel_policy(in);
        expect(p2.moe_a8_dot4, "qwen4exp FORCE_MOE_I8 enables MoE A8 under DOT4");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen4exp;
        in.env_moe_a8 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(!p.dense_a8_dot4 && p.moe_a8_dot4,
               "MOE_A8 enables MoE A8 alone without dense A8");
        expect(std::string(p.dense_route) == "a16-fp32" &&
                   std::string(p.moe_route) == "i8-dot4",
               "MOE_A8 route labels");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::qwen3moe;
        in.env_moe_a8 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(!p.dense_a8_dot4 && p.moe_a8_dot4,
               "qwen3moe MOE_A8 opts into MoE A8 alone");
    }
    {
        KernelPolicyInputs in;
        in.family = FamilyKind::gemma4;
        in.env_dot4 = true;
        const KernelPolicy p = select_kernel_policy(in);
        expect(p.dense_a8_dot4 && p.a8_x2, "gemma4 DOT4 keeps a8_x2 default");
        in.env_no_a8_x2 = true;
        const KernelPolicy p2 = select_kernel_policy(in);
        expect(!p2.a8_x2, "gemma4 NO_A8_X2 disables x2");
    }
    if (failures == 0) std::printf("kernel policy PASS\n");
    return failures == 0 ? 0 : 1;
}
