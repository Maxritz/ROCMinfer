path='src/runtime/gguf_runtime_impl.h'
s=open(path,encoding='utf-8').read()
old = """                            const std::int32_t expert_key = (l << 10) | e;
                            cache->note_expert(expert_key, 1.0f);
                            record_route_count(l, e, 1u);
                            // Resolve the expert base once (acquire does VRAM/host lookup + stamp)."""
new = """                            const std::int32_t expert_key = (l << 10) | e;
                            cache->note_expert(expert_key, 1.0f);
                            // record_route_count omitted in T1 hot path (stats-only; saves host prep).
                            // Resolve the expert base once (acquire does VRAM/host lookup + stamp)."""
if old not in s:
    print('NOT FOUND')
    raise SystemExit(1)
open(path,'w',encoding='utf-8').write(s.replace(old,new))
print('ok')
