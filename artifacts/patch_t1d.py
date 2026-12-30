path='src/runtime/gguf_runtime_impl.h'
s=open(path,encoding='utf-8').read()
old = """                        for (int i = 0; i < n_e; ++i) {
                            const int e = sort_e[i];
                            const std::uint64_t eoff = std::uint64_t(e);
                            const std::int32_t expert_key = (l << 10) | e;
                            cache->note_expert(expert_key, 1.0f);
                            record_route_count(l, e, 1u);
                            // Resolve the expert base once (acquire does VRAM/host lookup + stamp).
                            // gate/up/down slices are contiguous in the same expert slot:
                            // gate@0, up@gate_slice, down@gate_slice+up_slice.
                            const void* wg = cache->acquire(
                                *w.ffn_gate_exps, eoff * gate_slice,
                                static_cast<std::uint32_t>(gate_slice), false, expert_key);
                            if (!wg) { all_ok = false; break; }
                            const auto* base = static_cast<const std::uint8_t*>(wg);
                            const void* wu = base + gate_slice;
                            const void* wd = base + gate_slice + up_slice;
                            cache->pin_expert(expert_key);
                            wg_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wg));
                            wu_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wu));
                            wd_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wd));
                            cnt_p[i] = 1;
                            off_p[i] = i;
                            wts_p[i] = r_w[sort_j[i]];
                            tr_p[i] = i;
                            gw_bytes += gate_slice + up_slice;
                            down_bytes += down_slice;
                        }"""
new = """                        for (int i = 0; i < n_e; ++i) {
                            const int e = sort_e[i];
                            const std::uint64_t eoff = std::uint64_t(e);
                            const std::int32_t expert_key = (l << 10) | e;
                            // Resolve the expert base once (acquire does VRAM/host lookup + stamp).
                            // gate/up/down slices are contiguous in the same expert slot:
                            // gate@0, up@gate_slice, down@gate_slice+up_slice.
                            const void* wg = cache->acquire(
                                *w.ffn_gate_exps, eoff * gate_slice,
                                static_cast<std::uint32_t>(gate_slice), false, expert_key);
                            if (!wg) { all_ok = false; break; }
                            const auto* base = static_cast<const std::uint8_t*>(wg);
                            const void* wu = base + gate_slice;
                            const void* wd = base + gate_slice + up_slice;
                            wg_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wg));
                            wu_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wu));
                            wd_p[i] = static_cast<std::uint64_t>(
                                reinterpret_cast<std::uintptr_t>(wd));
                            cnt_p[i] = 1;
                            off_p[i] = i;
                            wts_p[i] = r_w[sort_j[i]];
                            tr_p[i] = i;
                            gw_bytes += gate_slice + up_slice;
                            down_bytes += down_slice;
                        }
                        // Bookkeeping after pointer resolution (host-side, off critical GPU-feed path).
                        for (int i = 0; i < n_e; ++i) {
                            const std::int32_t expert_key = (l << 10) | sort_e[i];
                            cache->note_expert(expert_key, 1.0f);
                            record_route_count(l, sort_e[i], 1u);
                            cache->pin_expert(expert_key);
                        }"""
if old not in s:
    print('NOT FOUND'); raise SystemExit(1)
open(path,'w',encoding='utf-8').write(s.replace(old,new))
print('ok')
