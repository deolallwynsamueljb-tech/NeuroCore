# 08_popcount.s - bit-population count over 64 words (ALU/branch dominated)
    li  t0, 0
    li  a0, 64
    li  s0, 0
    li  s1, 0
ploop:
    bge s0, a0, pdone
    slli t1, s0, 2
    add t2, t0, t1
    lw  t3, 0(t2)
    li  t4, 0
bloop:
    li  t5, 32
    bge t4, t5, bnext
    srl t6, t3, t4
    andi t6, t6, 1
    add s1, s1, t6
    addi t4, t4, 1
    j bloop
bnext:
    addi s0, s0, 1
    j ploop
pdone:
