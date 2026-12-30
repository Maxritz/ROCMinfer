path='src/runtime/gguf_runtime_impl.h'
s=open(path,encoding='utf-8').read()
old = """        std::uint64_t done = 0;
        while (done < t.nbytes) {
            const std::uint64_t chunk = std::min(stage_bytes, t.nbytes - done);
            files_.read_at(t.part, t.file_offset + done, stage.data(), chunk);
            if (cpu_backend_enabled()) {
                std::memcpy(dst + done, stage.data(), static_cast<std::size_t>(chunk));
            } else {
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst + done, stage.data(), static_cast<std::size_t>(chunk),
                                                hipMemcpyHostToDevice, stream_.handle()));
                stream_.synchronize();
            }
            done += chunk;
        }"""
new = """        std::uint64_t done = 0;
        while (done < t.nbytes) {
            const std::uint64_t chunk = std::min(stage_bytes, t.nbytes - done);
            // Parallel chunk read to saturate NVMe.
            const int nread = (chunk > (4ull << 20)) ? 4 : 1;
            if (nread == 1) {
                files_.read_at(t.part, t.file_offset + done, stage.data(), chunk);
            } else {
                std::vector<std::thread> rth;
                rth.reserve(nread);
                std::atomic<std::uint64_t> roff{0};
                const std::uint64_t rchunk = 4ull << 20;
                std::atomic<int> rerr{0};
                std::string remsg;
                std::mutex remu;
                for (int ti = 0; ti < nread; ++ti) {
                    rth.emplace_back([&]() {
                        try {
                            for (;;) {
                                const std::uint64_t o = roff.fetch_add(rchunk);
                                if (o >= chunk) break;
                                const std::uint64_t ln = std::min(rchunk, chunk - o);
                                files_.read_at(t.part, t.file_offset + done + o,
                                               static_cast<std::uint8_t*>(stage.data()) + o, ln);
                            }
                        } catch (const std::exception& e) {
                            std::lock_guard<std::mutex> lk(remu); remsg = e.what(); rerr = 1;
                        }
                    });
                }
                for (auto& th : rth) th.join();
                if (rerr) throw std::runtime_error(remsg);
            }
            if (cpu_backend_enabled()) {
                std::memcpy(dst + done, stage.data(), static_cast<std::size_t>(chunk));
            } else {
                ROCMINFER_HIP_CHECK(hipMemcpyAsync(dst + done, stage.data(), static_cast<std::size_t>(chunk),
                                                hipMemcpyHostToDevice, stream_.handle()));
                stream_.synchronize();
            }
            done += chunk;
        }"""
if old not in s:
    print('NOT FOUND'); raise SystemExit(1)
open(path,'w',encoding='utf-8').write(s.replace(old,new))
print('ok')
