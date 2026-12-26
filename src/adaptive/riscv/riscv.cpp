#include "riscv.h"
#include <cstring>
#include <vector>

namespace rocminfer::adaptive::riscv {
namespace {

constexpr int kRegs = 32;
constexpr int kDefaultMemBytes = 16 * 1024 * 1024; // 16 MiB scratch RAM (tests only)

inline int sxt12(uint32_t v) {
    return (int32_t)(v << 20) >> 20;
}

// J-type immediate: imm[20|10:1|11|19:12], sign-extended, byte offset.
inline int j_imm(uint32_t w) {
    uint32_t v = ((w >> 31) & 1u) << 20;    // imm[20]
    v |= ((w >> 12) & 0xFFu) << 12;         // imm[19:12]
    v |= ((w >> 20) & 1u) << 11;            // imm[11]
    v |= ((w >> 21) & 0x3FFu) << 1;         // imm[10:1]
    return (int32_t)(v << 11) >> 11;
}

// S-type immediate: imm[11:5] = inst[31:25], imm[4:0] = inst[11:7].
inline int s_imm(uint32_t w) {
    uint32_t v = ((w >> 25) & 0x7Fu) << 5;
    v |= (w >> 7) & 0x1Fu;
    return sxt12(v);
}

// B-type immediate: imm[12|10:5|4:1|11], sign-extended, byte offset.
inline int b_imm(uint32_t w) {
    uint32_t v = ((w >> 31) & 1u) << 12;   // imm[12]
    v |= ((w >> 7) & 1u) << 11;            // imm[11]
    v |= ((w >> 25) & 0x3Fu) << 5;         // imm[10:5]
    v |= ((w >> 8) & 0xFu) << 1;           // imm[4:1]
    return (int32_t)(v << 19) >> 19;
}

struct Machine {
    const std::uint32_t* code;
    int n;
    std::vector<uint8_t> mem;
    std::vector<int> regs;
    int pc; // byte address

    Machine(const std::uint32_t* c, int count, int mem_bytes = kDefaultMemBytes)
        : code(c), n(count), mem((mem_bytes > 0) ? mem_bytes : kDefaultMemBytes, 0),
          regs(kRegs, 0), pc(0) {}
};

inline int load_word(const Machine& m, int addr) {
    if (addr < 0) return 0;
    size_t a = (size_t)addr;
    if (a + 4 > m.mem.size()) return 0;
    int v = 0;
    std::memcpy(&v, m.mem.data() + a, 4);
    return v;
}

inline void store_word(Machine& m, int addr, int v) {
    if (addr < 0) return;
    size_t a = (size_t)addr;
    if (a + 4 > m.mem.size()) return;
    std::memcpy(m.mem.data() + a, &v, 4);
}

// 1 = instruction executed, 0 = clean halt (pc ran past the program), -1 = invalid.
int step(Machine& m) {
    if (m.pc < 0) return -1;
    const int idx = m.pc >> 2;
    if (idx < 0 || idx >= m.n) return 0; // halt (run off end)
    uint32_t w = m.code[idx];
    const int next_pc = m.pc + 4;
    const uint32_t opcode = w & 0x7F;
    const int rd = int((w >> 7) & 31);
    const int funct3 = int((w >> 12) & 7);
    const int rs1 = int((w >> 15) & 31);
    const int rs2 = int((w >> 20) & 31);
    const uint32_t funct7 = w >> 25;
    m.pc = next_pc;
    switch (opcode) {
    case 0x13: { // ADDI
        if (funct3 != 0) return -1;
        int32_t imm = sxt12(w >> 20);
        int64_t v = int64_t(m.regs[rs1]) + imm;
        if (v < INT32_MIN || v > INT32_MAX) return -1;
        if (rd != 0) m.regs[rd] = int(v);
        break;
    }
    case 0x33: { // register operations
        int a = m.regs[rs1];
        int b = m.regs[rs2];
        int r = 0;
        bool known = true;
        switch (funct3) {
        case 0: // ADD / SUB / MUL
            if (funct7 == 0x00u) r = a + b;
            else if (funct7 == 0x20u) r = a - b;
            else if (funct7 == 0x01u) r = int(int64_t(a) * b);
            else known = false;
            break;
        case 1: // SLL
            if (funct7 == 0x00u) r = int((uint32_t)a << (b & 31));
            else known = false;
            break;
        case 2: // SLT
            if (funct7 == 0x00u) r = (a < b) ? 1 : 0;
            else known = false;
            break;
        case 3: // SLTU
            if (funct7 == 0x00u) r = ((uint32_t)a < (uint32_t)b) ? 1 : 0;
            else known = false;
            break;
        case 4: // XOR / DIV
            if (funct7 == 0x00u) r = a ^ b;
            else if (funct7 == 0x01u) {
                if (b == 0) r = -1;
                else if (a == INT32_MIN && b == -1) r = INT32_MIN;
                else r = a / b;
            } else known = false;
            break;
        case 5: // SRL / SRA / DIVU
            if (funct7 == 0x00u) r = int((uint32_t)a >> (b & 31));
            else if (funct7 == 0x20u) r = a >> (b & 31);
            else if (funct7 == 0x01u) {
                if (b == 0) r = -1;
                else r = int((uint32_t)a / (uint32_t)b);
            } else known = false;
            break;
        case 6: // OR
            if (funct7 == 0x00u) r = a | b;
            else known = false;
            break;
        case 7: // AND
            if (funct7 == 0x00u) r = a & b;
            else known = false;
            break;
        default:
            known = false;
            break;
        }
        if (!known) return -1;
        if (rd != 0) m.regs[rd] = r;
        break;
    }
    case 0x03: { // LW (funct3 == 2)
        if (funct3 != 2) return -1;
        int addr = m.regs[rs1] + sxt12(w >> 20);
        if (rd != 0) m.regs[rd] = load_word(m, addr);
        break;
    }
    case 0x23: { // SW (funct3 == 2)
        if (funct3 != 2) return -1;
        int addr = m.regs[rs1] + s_imm(w);
        store_word(m, addr, m.regs[rs2]);
        break;
    }
    case 0x63: { // branches
        int a = m.regs[rs1], b = m.regs[rs2];
        bool take;
        switch (funct3) {
        case 0: take = (a == b); break;
        case 1: take = (a != b); break;
        case 4: take = ((int32_t)a < (int32_t)b); break;
        case 5: take = ((int32_t)a >= (int32_t)b); break;
        case 6: take = ((uint32_t)a < (uint32_t)b); break;
        case 7: take = ((uint32_t)a >= (uint32_t)b); break;
        default: return -1;
        }
        if (take) m.pc = next_pc - 4 + b_imm(w);
        break;
    }
    case 0x6F: { // JAL
        if (rd != 0) m.regs[rd] = next_pc;
        m.pc = next_pc - 4 + j_imm(w);
        break;
    }
    case 0x67: { // JALR
        int target = m.regs[rs1] + sxt12(w >> 20);
        if (rd != 0) m.regs[rd] = next_pc;
        m.pc = target;
        break;
    }
    case 0x00: break; // NOP
    default:
        return -1;
    }
    return 1;
}

bool execute(const std::uint32_t* code, int n, int mem_bytes, std::vector<int>& out,
             bool full) {
    Machine m(code, n, mem_bytes);
    int r = 1;
    while (r == 1) r = step(m);
    if (full) out = m.regs;
    else out.assign(m.regs.begin() + 1, m.regs.end());
    return r == 0; // true only on clean halt; invalid instruction returns false
}

} // namespace

bool run(const std::uint32_t* code, int n, std::vector<int>& regs, int mem_bytes) {
    return execute(code, n, mem_bytes, regs, false);
}

bool run_full(const std::uint32_t* code, int n, std::vector<int>& regs_full, int mem_bytes) {
    return execute(code, n, mem_bytes, regs_full, true);
}

} // namespace rocminfer::adaptive::riscv
