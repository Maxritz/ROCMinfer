#!/bin/bash
# Build + run every CMake-registered host-runnable test of RocmInfer with
# GCC 12 on a machine without ROCm (see tools/hostbuild/README.md).
#
# GPU-only targets cannot produce meaningful results here and are reported as
# GPU-ONLY, not failures:
#   * .hip kernel probes: ops_rdna2_gemv_probe, ops_rdna2_wgp_local_scmu
#   * device-kernel oracles: quant_coverage, q8_tiled, attention_oracles,
#     grouped_moe_oracles, matmul_oracles, batch_invariance (they call the
#     ops::ggml device dispatch entry points that only exist in ggml_ops.hip)
#   * pure_rocm (source scan, runs via cmake -P on any machine)
cd /home/user/ROCMinfer || exit 1
INC="-Iinclude -Isrc -Ithird_party -Ithird_party/xgrammar/include -Ithird_party/xgrammar/cpp -Ithird_party/xgrammar/3rdparty/picojson -Ithird_party/xgrammar/3rdparty/dlpack/include -Ithird_party/utf8proc -Ithird_party/llama-jinja -Ithird_party/vulkan-headers/include -Ithird_party/libmdbx -Itools/hostbuild"
DEF="-D_CRT_SECURE_NO_WARNINGS -D__HIP_PLATFORM_AMD__=1 -DROCMINFER_ROCM_ROOT_STRING=\"x\" -DUTF8PROC_STATIC"
INC=$(eval echo $INC); DEF=$(eval echo $DEF)

CORE="src/core/device.cpp src/core/trace.cpp src/core/vulkan/vk_loader.cpp src/core/vulkan/vk_device.cpp src/core/vulkan/vk_mem.cpp src/core/vulkan/vk_stream.cpp src/core/vulkan/vk_pipeline.cpp src/core/vulkan/vk_runtime.cpp src/core/vulkan/vk_ops.cpp tools/hostbuild/hip/hip_stubs.cpp tools/hostbuild/hip/trace_probe_host.cpp"
OPS="src/ops/types.cpp src/ops/q8_hsaco.cpp"
ADAPTIVE="src/adaptive/adaptive.cpp src/adaptive/routing_store.cpp /tmp/hostbuild/mdbx.o"
ART="src/artifact/gguf.cpp src/artifact/mapped_file.cpp"
MOE="src/moe/expert_layout.cpp src/moe/expert_residency.cpp src/moe/expert_store.cpp src/moe/llru_policy.cpp src/moe/moe_group_plan.cpp src/moe/moe_grouped_exec.cpp src/moe/moe_logical_cache.cpp src/moe/moe_prefill_driver.cpp src/moe/prefill_stager.cpp src/moe/tiered_weight_cache.cpp"
MOEFULL="$MOE $CORE $ART tools/hostbuild/hip/ops_gpu_stubs.cpp"
TEXTLIB="src/text/tokenizer.cpp src/text/gguf_tokenizer.cpp src/text/unicode.cpp src/text/json.cpp src/text/json_input.cpp src/text/jinja.cpp src/text/engine_jinja.cpp src/text/chat.cpp"
GRAMMARLIB="$TEXTLIB src/text/json_schema.cpp src/text/schema_composition.cpp src/text/schema_types.cpp src/text/grammar.cpp"
XG="/tmp/xgobj/*.o"
JINJA="third_party/llama-jinja/jinja/*.cpp"

mkdir -p /tmp/hostbin
pass=0; fail=0
run() { # name, sources...
  local name="$1"; shift
  if [ ! -x "/tmp/hostbin/$name" ]; then
    if ! g++ -std=c++20 -O1 $INC $DEF -o "/tmp/hostbin/$name" "$@" $XG -pthread -ldl 2>"/tmp/hostbuild/link_$name.log"; then
      echo "BUILD_FAIL $name"; grep -m3 "error:" "/tmp/hostbuild/link_$name.log" | head -3
      fail=$((fail+1)); return
    fi
  fi
  out=$(ROCMINFER_CPU_BACKEND=1 ROCMINFER_TEST_GGUF=artifacts/fixtures/synthetic_gpt2.gguf "/tmp/hostbin/$name" artifacts/fixtures/synthetic_gpt2.gguf 2>&1); rc=$?
  if [ $rc -eq 0 ]; then echo "PASS $name :: $(echo "$out" | tail -1 | cut -c1-90)"; pass=$((pass+1))
  else echo "FAIL($rc) $name :: $(echo "$out" | tail -2 | tr '\n' ' ' | cut -c1-160)"; fail=$((fail+1)); fi
}

gpu_only() { echo "GPU-ONLY $1 :: $2"; }

run t_trace    tests/core/test_trace.cpp $CORE
run t_gguf     tests/artifact/test_gguf.cpp $ART
run t_map      tests/artifact/test_mapped_file.cpp src/artifact/mapped_file.cpp
run t_tok      tests/text/test_tokenizer.cpp $TEXTLIB $ART $JINJA third_party/utf8proc/utf8proc.c
run t_tokfp    tests/text/test_tokenizer_fast_path.cpp $TEXTLIB $ART $JINJA third_party/utf8proc/utf8proc.c
run t_uni      tests/text/test_unicode.cpp src/text/unicode.cpp third_party/utf8proc/utf8proc.c
run t_jinja    tests/text/test_jinja.cpp src/text/jinja.cpp src/text/unicode.cpp src/text/json.cpp src/text/json_input.cpp third_party/utf8proc/utf8proc.c $JINJA
run t_chat     tests/text/test_chat_template.cpp $TEXTLIB $ART $JINJA third_party/utf8proc/utf8proc.c
run t_grammar  tests/text/test_grammar.cpp $GRAMMARLIB $ART $JINJA third_party/utf8proc/utf8proc.c
run t_adaptive tests/adaptive/test_adaptive.cpp $ADAPTIVE
run t_riscv    tests/adaptive/test_riscv.cpp src/adaptive/riscv/riscv.cpp
run t_types    tests/ops/test_types.cpp $OPS $CORE $ART
run t_kpol     tests/ops/test_kernel_policy.cpp $OPS $CORE
run t_tdec     tests/ops/test_trellis_decode.cpp
run t_mstream  tests/moe/test_moe_streaming.cpp $MOEFULL
gpu_only moe_tiered_cache   "direct hipMemcpy slot verification; runs on a ROCm machine"

gpu_only core_device        "device-kernel smoke test (fill kernel + HIP memcpy; runs on a ROCm machine)"
gpu_only ops_quant_coverage   "device-kernel oracle (ops::ggml dispatch lives in ggml_ops.hip)"
gpu_only ops_q8_tiled         "device-kernel oracle (matmul_i8_dense_f32 lives in ggml_ops.hip)"
gpu_only ops_attention_oracles "device-kernel oracle (attention dispatch lives in ggml_ops.hip)"
gpu_only ops_grouped_moe_oracles "device-kernel oracle (grouped MoE dispatch lives in ggml_ops.hip)"
gpu_only ops_matmul_oracles   "device-kernel oracle (matmul dispatch lives in ggml_ops.hip)"
gpu_only ops_batch_invariance "device-kernel oracle (matmul dispatch lives in ggml_ops.hip)"
gpu_only ops_rdna2_gemv_probe ".hip kernel probe"
gpu_only ops_rdna2_wgp_local_scmu ".hip kernel probe"
gpu_only pure_rocm            "cmake -P source scan"
echo "----"
echo "host pass=$pass host fail=$fail (9 GPU-only targets listed above run on a ROCm machine)"
