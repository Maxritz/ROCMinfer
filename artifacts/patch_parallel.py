path='src/runtime/gguf_runtime_impl.h'
s=open(path,encoding='utf-8').read()
old = """            if (alloc_host(need, host_dst, dev_dst)) {
                files_.read_at(t.part, t.file_offset, host_dst, t.nbytes);
                if (need > t.nbytes)
                    std::memset(host_dst + t.nbytes, 0, static_cast<std::size_t>(need - t.nbytes));
                pinned_tensors_.emplace(tkey, PinnedEntry{t.nbytes, dev_dst});
                pinned_bytes_ += t.nbytes;
                dense_host_used_ += need;
                return true;
            }"""
new = """            if (alloc_host(need, host_dst, dev_dst)) {
                // Parallel tensor read: split into chunks to saturate NVMe/IO.
                const std::uint64_t chunk = 4ull << 20;
                const int nthreads = (t.nbytes > chunk) ? 4 : 1;
                if (nthreads == 1) {
                    files_.read_at(t.part, t.file_offset, host_dst, t.nbytes);
                } else {
                    std::vector<std::thread> th;
                    th.reserve(nthreads);
                    std::atomic<int> err{0};
                    std::string emsg;
                    std::mutex emu;
                    std::atomic<std::uint64_t> next{0};
                    for (int ti = 0; ti < nthreads; ++ti) {
                        th.emplace_back([&]() {
                            try {
                                for (;;) {
                                    const std::uint64_t off = next.fetch_add(chunk);
                                    if (off >= t.nbytes) break;
                                    const std::uint64_t len = std::min(chunk, t.nbytes - off);
                                    files_.read_at(t.part, t.file_offset + off, host_dst + off, len);
                                }
                            } catch (const std::exception& e) {
                                std::lock_guard<std::mutex> lk(emu); emsg = e.what(); err = 1;
                            }
                        });
                    }
                    for (auto& t0 : th) t0.join();
                    if (err) throw std::runtime_error(emsg);
                }
                if (need > t.nbytes)
                    std::memset(host_dst + t.nbytes, 0, static_cast<std::size_t>(need - t.nbytes));
                pinned_tensors_.emplace(tkey, PinnedEntry{t.nbytes, dev_dst});
                pinned_bytes_ += t.nbytes;
                dense_host_used_ += need;
                return true;
            }"""
if old not in s:
    print('NOT FOUND'); raise SystemExit(1)
open(path,'w',encoding='utf-8').write(s.replace(old,new))
print('ok')
