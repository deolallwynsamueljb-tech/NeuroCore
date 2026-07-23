# 06_memcpy_checksum.s - copy 128 words and accumulate a running checksum
# Maximises unified-memory structural pressure (load + store every iteration)
    li  t0, 0
    li  t1, 1024
    li  a0, 128
    li  s0, 0
    li  s1, 0
cloop:
    bge s0, a0, cdone
    slli t2, s0, 2
    add t3, t0, t2
    lw  t4, 0(t3)
    add t5, t1, t2
    sw  t4, 0(t5)
    add s1, s1, t4
    xor s1, s1, t4
    addi s0, s0, 1
    j cloop
cdone:
