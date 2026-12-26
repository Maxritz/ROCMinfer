# RDNA2 engine flowchart (as-built)

Scope: the ROCmInfer RDNA2 runtime on the RX 6700 XT (gfx1031, 12 GB, 322 GB/s
measured). This is the flow the 2026-12 audit traced through
`src/rdna2/{runtime,ops,artifact}`; the register (TODO.md) holds the measured
verdicts behind each optimisation label.

```mermaid
flowchart TD
  A["GGUF artifact<br/>mmap shards"] --> B["GgufFile parse + bind<br/>artifact/gguf.cpp"]
  B --> C["configure(): plan<br/>KV estimate, VRAM/host envelope<br/>gguf_runtime.cpp:6595+"]
  C --> D{"weights"}
  D -->|dense hot| E["pinned VRAM"]
  D -->|routed experts| F["WeightCache<br/>VRAM slots + host slabs + disk ring"]
  C --> G["KV cache<br/>BF16/ROT4/INT8, paged or flat"]
  E --> H["prefill chunks<br/>tile kernels"]
  F --> H
  G --> H
  H --> I["decode round<br/>route -> acquire -> grouped MoE -> attn -> head"]
  I --> J["spec loop<br/>MTP / DFlash2 / lookup"]
  J --> I
  I --> K["sample -> token ring"]
  F -.->|"H2D copies (serialized on WDDM)"| I
  G -.->|"KV re-read every step"| I

  X1["OPT: IQ decode instr. path<br/>75-90 -> 128+ GB/s"] -.-> F
  X2["OPT: A4 sdot8 prefill<br/>8.59x MAC ceiling"] -.-> H
  X3["OPT: hfma2 norms/softmax<br/>2.44x"] -.-> I
  X4["OPT: MTP adaptive drafts<br/>peers 0.77-0.87 accept"] -.-> J
  X5["OPT: multi-seq decode<br/>BROKEN: wrong first token"] -.-> I
  X6["OPT: ROT4 KV<br/>128K decode +43%"] -.-> G
```

Reading the flow:

- **Load** (`artifact`) parses the GGUF framing and binds logical parameters;
  nothing is repacked at runtime beyond the explicit policies.
- **Plan** (`configure`) sizes the KV state for `max_context` and subtracts it
  from the VRAM envelope before the weight cache is created.
- **Weights** split into pinned dense VRAM and the three-tier expert cache
  (VRAM slots, pinned host slabs, disk ring). Misses copy over H2D - the
  measured serialization point on WDDM.
- **Prefill** runs chunked multi-token rows through the tile kernels.
- **Decode** runs one round per token: route, acquire experts, grouped MoE,
  attention, head, sample; the spec loop may draft and verify extra rows.
- **KV** is re-read by every attention layer each step, so its size trades
  directly against the expert cache at long context.
