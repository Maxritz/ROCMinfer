#include "adaptive/riscv/riscv.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
// R-type: funct7 at bits 31:25, rs2 at 24:20, rs1 at 19:15, funct3 at 14:12, rd at 11:7.
uint32_t rtype(int rd, int rs1, int rs2, int funct3, uint32_t funct7) {
    return ((uint32_t(rd)) << 7) | ((uint32_t(rs1)) << 15) | ((uint32_t(rs2)) << 20)
        | ((uint32_t(funct3)) << 12) | ((funct7 & 0x7Fu) << 25) | 0x33u;
}
uint32_t addi(int rd, int rs1, int32_t imm) {
    return ((uint32_t(rd)) << 7) | ((uint32_t(rs1)) << 15) | ((uint32_t(imm) & 0xFFF) << 20)
        | (0u << 12) | 0x13u;
}
uint32_t lw(int rt, int rs1, int32_t imm) {
    return ((uint32_t(rt)) << 7) | ((uint32_t(rs1)) << 15) | ((uint32_t(imm) & 0xFFF) << 20)
        | (2u << 12) | 0x03u;
}
uint32_t sw(int rs2, int rs1, int32_t imm) {
    uint32_t w = ((uint32_t(rs2)) << 20) | ((uint32_t(rs1)) << 15) | (2u << 12) | 0x23u;
    uint32_t simm = (uint32_t)(imm) & 0xFFF;
    w |= ((simm >> 5) & 0x7Fu) << 25; // imm[11:5]
    w |= (simm & 0x1Fu) << 7;          // imm[4:0]
    return w;
}
uint32_t branch(int funct3, int rs1, int rs2, int32_t off) {
    uint32_t w = 0x63u | ((uint32_t(funct3)) << 12) | ((uint32_t(rs1)) << 15) | ((uint32_t(rs2)) << 20);
    uint32_t simm = (uint32_t)(off) & 0x1FFF;
    if ((simm >> 12) & 1u) w |= (1u << 31);
    w |= ((simm >> 5) & 0x3Fu) << 25;
    w |= ((simm >> 1) & 0xFu) << 8;
    w |= ((simm >> 7) & 0x3u) << 6;
    return w;
}
uint32_t jal(int rd, int32_t off) {
    uint32_t w = 0x6Fu | ((uint32_t(rd) & 0x1Fu) << 7);
    uint32_t u = (uint32_t)off;
    w |= ((u >> 20) & 1u) << 31;        // imm[20]
    w |= ((u >> 1) & 0x3FFu) << 21;     // imm[10:1]
    w |= ((u >> 11) & 1u) << 20;        // imm[11]
    w |= ((u >> 12) & 0xFFu) << 12;     // imm[19:12]
    return w;
}
uint32_t jalr(int rd, int rs1, int32_t off) {
    uint32_t w = (0x67u) | ((uint32_t(rs1)) << 15) | ((uint32_t(rd)) << 7);
    w |= ((uint32_t)(off) & 0xFFF) << 20;
    return w;
}
} // namespace

struct Vec {
    const char* name;
    std::vector<uint32_t> code;
    std::vector<int> expect; // x0..x31; missing entries default to 0
};

static void run_vec(const Vec& v) {
    std::vector<int> regs;
    bool ok = rocminfer::adaptive::riscv::run_full(v.code.data(), (int)v.code.size(), regs);
    if (!ok) {
        std::printf("FAIL %s: run failed\n", v.name);
        std::exit(1);
    }
    for (int i = 0; i < 32; ++i) {
        int want = (i < (int)v.expect.size()) ? v.expect[i] : 0;
        if (regs[i] != want) {
            std::printf("FAIL %s: x%d=%d want %d\n", v.name, i, regs[i], want);
            std::exit(1);
        }
    }
    std::printf("PASS %s\n", v.name);
}

static Vec make_vec(const char* name, std::vector<uint32_t> code, std::vector<int> expect) {
    Vec v;
    v.name = name;
    v.code = code;
    v.expect = expect;
    return v;
}

int main() {
    // NOP first (opcode 0x00, word 0).
    const uint32_t NOPW = 0x00000000;

    // ALU vector: x5=7, x6=3, then every supported R-type op.
    {
        std::vector<uint32_t> code = {NOPW,
            addi(5, 0, 7),
            addi(6, 0, 3),
            rtype(7, 5, 6, 0, 0x00),   // add  x7 = 7+3 = 10
            rtype(8, 5, 6, 0, 0x20),   // sub  x8 = 7-3 = 4
            rtype(9, 5, 6, 1, 0x00),   // sll  x9 = 7<<3 = 56
            rtype(10, 6, 5, 2, 0x00),  // slt  x10 = (3<7) = 1
            rtype(11, 6, 5, 3, 0x00),  // sltu x11 = 1
            rtype(12, 5, 6, 4, 0x00),  // xor  x12 = 7^3 = 4
            rtype(13, 5, 6, 5, 0x00),  // srl  x13 = 7>>3 = 0
            rtype(14, 5, 6, 5, 0x20),  // sra  x14 = 0
            rtype(15, 5, 6, 6, 0x00),  // or   x15 = 7|3 = 7
            rtype(16, 5, 6, 7, 0x00),  // and  x16 = 7&3 = 3
            rtype(17, 5, 6, 0, 0x01),  // mul  x17 = 21
            rtype(18, 5, 6, 4, 0x01),  // div  x18 = 7/3 = 2
            rtype(19, 5, 6, 5, 0x01),  // divu x19 = 2
            addi(20, 0, -1)};         // ADDI with negative immediate
        std::vector<int> expect(32, 0);
        expect[5] = 7; expect[6] = 3;
        expect[7] = 10; expect[8] = 4; expect[9] = 56;
        expect[10] = 1; expect[11] = 1; expect[12] = 4;
        expect[13] = 0; expect[14] = 0; expect[15] = 7;
        expect[16] = 3; expect[17] = 21; expect[18] = 2; expect[19] = 2;
        expect[20] = -1;
        run_vec(make_vec("alu-basic", code, expect));
    }

    // ALU vector: negative dividend, truncation toward zero, shifts.
    {
        std::vector<uint32_t> code = {
            addi(5, 0, -7),
            addi(6, 0, 2),
            rtype(7, 5, 6, 4, 0x01),   // div  x7 = -7/2 = -3 (truncate toward zero)
            rtype(8, 5, 6, 5, 0x01),   // divu x8 = 4294967289/2 = 2147483644
            rtype(9, 5, 6, 0, 0x01),   // mul  x9 = -14
            rtype(10, 5, 6, 0, 0x20), // sub  x10 = -7-2 = -9
            addi(11, 0, -16),
            rtype(12, 11, 6, 5, 0x20),// sra  x12 = -16>>2 = -4
            rtype(13, 11, 6, 5, 0x00)};// srl  x13 = (uint32)-16 >> 2 = 1073741820
        std::vector<int> expect(32, 0);
        expect[5] = -7; expect[6] = 2;
        expect[7] = -3; expect[8] = 2147483644;
        expect[9] = -14; expect[10] = -9;
        expect[11] = -16; expect[12] = -4; expect[13] = 1073741820;
        run_vec(make_vec("alu-negative", code, expect));
    }

    // Memory vector: SW/LW with positive, negative and register-scaled offsets.
    {
        std::vector<uint32_t> code = {
            addi(5, 0, 42),
            sw(5, 0, 8),    // store x5 at addr 8
            lw(6, 0, 8),    // x6 = mem[8] = 42
            addi(7, 0, 100),
            sw(5, 7, -4),  // store x5 at addr 96
            lw(8, 7, -4),  // x8 = mem[96] = 42
            sw(5, 0, 16),
            lw(9, 0, 16)}; // x9 = mem[16] = 42
        std::vector<int> expect(32, 0);
        expect[5] = 42; expect[6] = 42; expect[7] = 100; expect[8] = 42; expect[9] = 42;
        run_vec(make_vec("mem-swlw", code, expect));
    }

    // Branch vector: each condition, taken and not taken.
    // Byte offsets: +8 skips the immediately following 4-byte instruction.
    {
        std::vector<uint32_t> code = {
            addi(5, 0, 5),
            addi(6, 0, 5),
            branch(0, 5, 6, 8),  // beq  x5,x6,+8  taken -> skip index 3
            addi(7, 0, 999),
            branch(4, 5, 6, 8),  // blt  x5,x6,+8  not taken (5<5 false)
            addi(8, 0, 999),
            branch(1, 5, 6, 8),  // bne  x5,x6,+8  not taken
            addi(9, 0, 999),
            branch(5, 5, 6, 8),  // bge  x5,x6,+8  taken -> skip index 9
            addi(10, 0, 999),
            branch(7, 5, 6, 8),  // bgeu x5,x6,+8  taken -> skip index 11
            addi(11, 0, 999),
            branch(6, 5, 6, 8),  // bltu x5,x6,+8  not taken (5<5 false)
            addi(12, 0, 999)};
        std::vector<int> expect(32, 0);
        expect[5] = 5; expect[6] = 5;
        expect[8] = 999; expect[9] = 999; expect[12] = 999;
        run_vec(make_vec("branch-conds", code, expect));
    }

    // JAL vector: x5 = return address (pc+4 = 4), jump skips index 1.
    {
        std::vector<uint32_t> code = {
            jal(5, 8),
            addi(6, 0, 999),
            addi(7, 0, 555)};
        std::vector<int> expect(32, 0);
        expect[5] = 4; expect[7] = 555;
        run_vec(make_vec("jal-link", code, expect));
    }

    // JALR vector: jump to byte address 12 (index 3) via x1; x5 = return address 8.
    {
        std::vector<uint32_t> code = {
            addi(1, 0, 12),
            jalr(5, 1, 0),
            addi(6, 0, 999),
            addi(7, 0, 555)};
        std::vector<int> expect(32, 0);
        expect[1] = 12; expect[5] = 8; expect[7] = 555;
        run_vec(make_vec("jalr-jump", code, expect));
    }
    // Signed vs unsigned compare/branch.
    {
        std::vector<uint32_t> code = {
            addi(5, 0, -1),          // x5 = -1 (0xFFFFFFFF)
            addi(6, 0, 1),           // x6 = 1
            rtype(7, 5, 6, 2, 0x00), // slt  x7 = (-1 < 1) = 1
            rtype(8, 5, 6, 3, 0x00), // sltu x8 = (0xFFFFFFFF < 1) = 0
            branch(6, 5, 6, 8),      // bltu -1 < 1 ? no (unsigned) -> fall through
            addi(9, 0, 111),
            branch(4, 5, 6, 8),      // blt  -1 < 1 ? yes (signed) -> skip
            addi(10, 0, 222),
            addi(11, 0, 333)};
        std::vector<int> expect(32, 0);
        expect[5] = -1; expect[6] = 1; expect[7] = 1; expect[8] = 0;
        expect[9] = 111; expect[11] = 333;
        run_vec(make_vec("signed-unsigned", code, expect));
    }
    return 0;
}
