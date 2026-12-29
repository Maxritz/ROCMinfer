#!/usr/bin/env python3
"""Wire-or-delete surgery for gguf_runtime_impl.h (stub audit 2026-12-29), v2.

v2 fix: brace matching now ignores braces inside comments, string and char
literals (v1 over-deleted the forward() phase-tracking region because a struct
comment contained an unmatched '{').
"""
import re, shutil

PATH = "src/runtime/gguf_runtime_impl.h"

DEAD_MEMBERS = set("""
arcquant_ atflash_ attsvd_ belt_ bitcos_ bitmtp_ boletree_ bpesafety_ breadthkv_
cacpu_ cascade_slo_ dart_ drafterkvfree_ dropbydrop_ earlystop_ expertflow_
fidelityq_ gatesight_ graphtok_ hostgate_ isomoe_ kvbuffer_ kvvq_ llminflash_
lumotree_ masa_ maxscore_routing_ multialloc_ myla_ numa_ ostinato_ pageweaver_
polyq_ quilt_ resolve_ sage_ seed_ slq_ speculate_experts_ spin_ tempokv_ tierkv_
tmac_ tokenhealing_ unionsparse_ veclut_ vlcq_ anchor_kv_ qevict_ nvme_tier_
lowram_ attn_predictor_ tree_ising_ ssdllama_ teller_ layerscope_ cecar_
spec_prefetch_ least_stale_ tideway_ transition_dispatch_ oasis_ mira_ cascadeltu_
restorekv_ pykvcache_ exagemm_ moespeq_ dloop_ gamma_ duorate_ rotaryquant_ w4a4_
strataflux_ hbq_
""".split())

DEAD_NAMED_STRUCTS = {"NvmePagedTier", "LowRamValueCache", "PreAttentionPredictor",
                      "TreeIsingSidecar"}

HELPER_SIGS = [
    "inline bool maxscore_routing_enabled() {",
    "[[nodiscard]] int select_weight_bits(int layer) const {",
    "[[nodiscard]] bool use_bitpacked_gemv(int k) const {",
    "[[nodiscard]] bool use_ternary_lut() const",
    "[[nodiscard]] bool expert_in_hot_tier(int expert) const {",
    "[[nodiscard]] bool should_restore_kv(int pos) {",
    "[[nodiscard]] bool use_async_kv_io() const {",
    "[[nodiscard]] bool use_ssd_native_schedule() const {",
    "[[nodiscard]] int teller_predict_next(int layer, int token) const {",
    "[[nodiscard]] int expert_cache_lookup(int expert_id) {",
    "[[nodiscard]] int select_attention_resident_window(int current_pos) const {",
    "[[nodiscard]] bool should_attend_position(int query_pos, int key_pos, int seq_len) const {",
    "[[nodiscard]] int select_spec_horizon() const {",
    "[[nodiscard]] bool should_verify_spec() {",
    "[[nodiscard]] bool keep_history(int layer, int pos) const {",
    "[[nodiscard]] bool should_attend(int query_pos, int key_pos, int seq_len) const {",
]

with open(PATH) as f:
    lines = f.readlines()

pat = re.compile(r'\b(' + '|'.join(re.escape(m) for m in DEAD_MEMBERS) + r')\b')

# ── build comment/string-stripped copy (same line count) ────────────────────
def strip_code(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == '"':
            i += 1
            while i < n and s[i] != '"':
                i += 2 if s[i] == '\\' else 1
            i += 1
            out.append('""')
        elif c == "'":
            i += 1
            while i < n and s[i] != "'":
                i += 2 if s[i] == '\\' else 1
            i += 1
            out.append("''")
        elif s.startswith('//', i):
            break
        else:
            out.append(c)
            i += 1
    return ''.join(out)

stripped = [strip_code(ln) for ln in lines]

# multiline /* */ comments: blank out their braces
in_block = False
for i, ln in enumerate(lines):
    if in_block:
        stripped[i] = stripped[i].replace('{', ' ').replace('}', ' ')
        if '*/' in ln:
            in_block = False
        continue
    # handle /* ... */ on one line, or opening /* (possibly after code)
    pos = 0
    while True:
        o = stripped[i].find('/*', pos)
        if o == -1:
            break
        e = stripped[i].find('*/', o + 2)
        if e == -1:
            in_block = True
            stripped[i] = stripped[i][:o]
            break
        stripped[i] = stripped[i][:o] + stripped[i][e + 2:]
        pos = o

def find_span(start_idx):
    """Brace-match from start_idx using stripped lines; return (open, close)."""
    depth, opened = 0, False
    for i in range(start_idx, len(stripped)):
        for ch in stripped[i]:
            if ch == '{':
                depth += 1
                opened = True
            elif ch == '}':
                depth -= 1
                if opened and depth == 0:
                    return (start_idx, i)
    raise RuntimeError(f"unbalanced braces from line {start_idx+1}")

kill = set()

# ── 1. env-parse blocks mentioning dead members ─────────────────────────────
env_opener = re.compile(r'^\s*if \(const char\* \w+ = std::getenv\("ROCMINFER_')
i = 0
while i < len(lines):
    if env_opener.match(lines[i]):
        s, e = find_span(i)
        block = "".join(lines[s:e+1])
        if any(re.search(r'\b%s\b' % re.escape(m), block) for m in DEAD_MEMBERS):
            kill.update(range(s, e + 1))
        i = e + 1
    else:
        i += 1

# ── 2. struct spans ──────────────────────────────────────────────────────────
struct_open = re.compile(r'^(\s*)struct\s+(\w+)\s*\{')
member_close = re.compile(r'^\s*\}\s*(\w+);\s*$')
i = 0
while i < len(lines):
    m = struct_open.match(lines[i])
    if m:
        s, e = find_span(i)
        cm = member_close.match(lines[e])
        member = cm.group(1) if cm else None
        if (member in DEAD_MEMBERS) or (m.group(2) in DEAD_NAMED_STRUCTS):
            u = s - 1
            while u >= 0 and lines[u].lstrip().startswith('//'):
                u -= 1
            s = u + 1
            kill.update(range(s, e + 1))
        i = e + 1
    else:
        i += 1

# ── 3. dead helper functions ─────────────────────────────────────────────────
for sig in HELPER_SIGS:
    hits = [i for i, ln in enumerate(lines) if sig in ln and i not in kill]
    for i in hits[:1]:
        s, e = find_span(i)
        u = s - 1
        while u >= 0 and lines[u].lstrip().startswith('//'):
            u -= 1
        s = u + 1
        kill.update(range(s, e + 1))

# ── 4. explicit blocks ───────────────────────────────────────────────────────
def delete_block_with_banner(banner_marker, opener_marker):
    """Delete banner+comments above, then the brace-matched block at opener."""
    for i, ln in enumerate(lines):
        if opener_marker in ln and i not in kill:
            s, e = find_span(i)
            u = s - 1
            while u >= 0 and lines[u].lstrip().startswith('//'):
                u -= 1
            kill.update(range(u + 1, e + 1))
            return
    raise RuntimeError(f"opener not found: {opener_marker!r}")

def delete_pair(first_marker, second_marker):
    """Delete exactly one opener line + the following statement line."""
    for i, ln in enumerate(lines):
        if first_marker in ln and i not in kill and (i + 1) < len(lines) \
                and second_marker in lines[i + 1]:
            kill.update((i, i + 1))
            return
    raise RuntimeError(f"pair not found: {first_marker!r}")

# linear() log-only weight-bits policy block
delete_block_with_banner("WIRED: select_weight_bits", "if (policy_bits > 0")
# SSD-LLaMA observe block
delete_block_with_banner("WIRED: SSD-LLaMA", "if (ssdllama_.enabled) {")
# LeastStale banner + call
for i, ln in enumerate(lines):
    if "WIRED: LeastStale advance_step" in ln:
        kill.update((i, i + 1, i + 2))
        break
else:
    raise RuntimeError("LeastStale banner not found")
# phase-region pairs (disagg_quant_ pairs are KEPT)
delete_pair("if (transition_dispatch_.enabled)",
            "transition_dispatch_.set_phase(TransitionDispatchState::Phase::DecodeSteady);")
delete_pair("if (tideway_.enabled)", "tideway_.set_phase(true);")
delete_pair("if (transition_dispatch_.enabled)",
            "transition_dispatch_.set_phase(TransitionDispatchState::Phase::Prefill);")
delete_pair("if (tideway_.enabled)", "tideway_.set_phase(false);")

# ── 4.5. if-guards whose guard mentions a dead member ────────────────────────
# The guard can never be true (its enabled flag is only set by the deleted env
# parse), so the whole block or statement is dead and is removed intact — no
# orphaned closing braces are left behind.
i = 0
while i < len(lines):
    ln = lines[i]
    if i not in kill and re.match(r'^\s*if \(', ln) and pat.search(ln):
        if '{' in stripped[i]:
            s, e = find_span(i)
        else:
            # brace-less guard: statement on the same line or the next line(s)
            if stripped[i].rstrip().endswith(';'):
                s, e = i, i
            else:
                e = i + 1
                while e < len(lines) and not stripped[e].rstrip().endswith(';'):
                    e += 1
                s = i
        u = s - 1
        while u >= 0 and lines[u].lstrip().startswith('//'):
            u -= 1
        kill.update(range(u + 1, e + 1))
        i = e + 1
    else:
        i += 1

# ── 5. any remaining line that references a dead member ─────────────────────
pat = re.compile(r'\b(' + '|'.join(re.escape(m) for m in DEAD_MEMBERS) + r')\b')
for i, ln in enumerate(lines):
    if i not in kill and pat.search(ln):
        kill.add(i)

new = [ln for i, ln in enumerate(lines) if i not in kill]

# ── 6. collapse 2+ consecutive blank lines to one ────────────────────────────
out, blank = [], 0
for ln in new:
    if ln.strip() == '':
        blank += 1
        if blank <= 1:
            out.append(ln)
    else:
        blank = 0
        out.append(ln)

shutil.copy(PATH, PATH + ".bak")
with open(PATH, "w") as f:
    f.writelines(out)

# ── verification ─────────────────────────────────────────────────────────────
dead_left = [ln for ln in out if pat.search(ln)]
def depth(seq):
    st = [strip_code(x) for x in seq]
    d = 0
    for x in st:
        d += x.count('{') - x.count('}')
    return d
print(f"deleted {len(kill)} lines; {len(lines)} -> {len(out)}")
print(f"dead-member refs remaining: {len(dead_left)}")
for ln in dead_left[:8]:
    print("  ", ln.rstrip()[:120])
print("brace depth edited:", depth(out), "(.bak:", depth(lines), ")")
