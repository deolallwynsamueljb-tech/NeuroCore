# 03_dot_product.s - 64-element integer dot product (load-use dominated)
    li  t0, 0
    li  t1, 512
    li  a0, 64
    li  s0, 0
    li  s1, 0
dloop:
    bge s0, a0, ddone
    slli t2, s0, 2
    add t3, t0, t2
    lw  t4, 0(t3)
    add t5, t1, t2
    lw  t6, 0(t5)
    mul s2, t4, t6
    add s1, s1, s2
    addi s0, s0, 1
    j dloop
ddone:
