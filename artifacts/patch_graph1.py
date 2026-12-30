path='src/runtime/gguf_runtime_impl.h'
s=open(path,encoding='utf-8').read()
old = """    hipGraph_t decode_graph = nullptr;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;"""
new = """    hipGraph_t decode_graph = nullptr;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_graph_captured = false;
    // T1 MoE graph (qwen35moe): captures the 5-kernel decode sequence (quantize_x,
    // gate_up_silu, quantize_gate, down, reduce) with fixed device buffer args; meta
    // contents are H2D'd to a fixed slot before replay. Opt-in: ROCMINFER_RDNA2_T1_GRAPH=1.
    hipGraph_t t1_moe_graph_ = nullptr;
    hipGraphExec_t t1_moe_graph_exec_ = nullptr;
    bool t1_moe_graph_captured_ = false;
    int t1_moe_graph_n_ = 0;"""
if old not in s:
    print('NOT FOUND'); raise SystemExit(1)
open(path,'w',encoding='utf-8').write(s.replace(old,new))
print('ok')
