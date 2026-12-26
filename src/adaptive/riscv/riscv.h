#pragma once
#include <cstdint>
#include <vector>

// Minimal RV32I reference interpreter (subset needed for deterministic golden-vector
// tests and trace processing). Executes a little-endian word program and returns the
// final register values. Not a numerical oracle and never on the inference path: it is
// an offline deterministic execution environment for test vectors.
// Supported ops: ADDI, ADD, SUB, MUL, DIV, DIVU, AND, OR, XOR, SLL, SRL,
// SRA, SLT, SLTU, LW, SW, BEQ, BNE, BLT, BGE, BLTU, BGEU, JAL, JALR, NOP.
// Unimplemented (rejected): MULH, MULHSU, MULHU, REM, REMU.
// Execution stops cleanly when pc runs past the program (HALT = run-off-end); an
// invalid instruction, unimplemented op or overflow makes run() return false.

namespace rocminfer::adaptive::riscv {

// Runs `code` (n little-endian 32-bit instructions) with x0 = 0 and x1..x31 = 0.
// Returns false on invalid instruction or overflow; true on a clean halt.
// `regs` holds x1..x31. `mem_bytes` is the scratch RAM available to LW/SW.
bool run(const std::uint32_t* code, int n, std::vector<int>& regs, int mem_bytes = 16 * 1024 * 1024);

// Same, but returns the full register file x0..x31.
bool run_full(const std::uint32_t* code, int n, std::vector<int>& regs_full, int mem_bytes = 16 * 1024 * 1024);

} // namespace rocminfer::adaptive::riscv