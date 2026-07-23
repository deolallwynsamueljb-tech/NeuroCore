# 05_gcd_euclid.s - subtractive Euclid GCD over 20 value pairs
    li  s0, 0
    li  a0, 20
gloop:
    bge s0, a0, gdone
    slli t0, s0, 2
    lw  t1, 0(t0)
    andi t1, t1, 255
    addi t1, t1, 1
    lw  t2, 64(t0)
    andi t2, t2, 255
    addi t2, t2, 1
euclid:
    beq t1, t2, gfound
    blt t1, t2, gswap
    sub t1, t1, t2
    j euclid
gswap:
    sub t2, t2, t1
    j euclid
gfound:
    addi s0, s0, 1
    j gloop
gdone:
