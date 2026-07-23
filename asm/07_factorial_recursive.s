# 07_factorial_recursive.s - recursive factorial (jal/jalr, stack frames)
# Exercises control hazards from function call/return, not just loops.
    li  a0, 10
    jal ra, fact
    j   end
fact:
    addi sp, sp, -8
    sw  ra, 0(sp)
    sw  a0, 4(sp)
    li  t0, 2
    blt a0, t0, base
    addi a0, a0, -1
    jal ra, fact
    lw  t1, 4(sp)
    mul a0, a0, t1
    j   fret
base:
    li  a0, 1
fret:
    lw  ra, 0(sp)
    addi sp, sp, 8
    jalr x0, ra, 0
end:
