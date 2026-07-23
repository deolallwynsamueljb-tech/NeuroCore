# 04_matmul.s - 6x6 integer matrix multiply, triple nested loop
    li  t0, 6
    li  s0, 0
    li  a0, 6
mi:
    bge s0, a0, mdone
    li  s1, 0
mj:
    bge s1, a0, mi_next
    li  s2, 0
    li  s3, 0
mk:
    bge s2, a0, mstore
    li  t0, 6
    mul t1, s0, t0
    add t1, t1, s2
    slli t1, t1, 2
    lw  t2, 0(t1)
    mul t3, s2, t0
    add t3, t3, s1
    slli t3, t3, 2
    addi t3, t3, 256
    lw  t4, 0(t3)
    mul t5, t2, t4
    add s3, s3, t5
    addi s2, s2, 1
    j mk
mstore:
    li  t0, 6
    mul t1, s0, t0
    add t1, t1, s1
    slli t1, t1, 2
    addi t1, t1, 512
    sw  s3, 0(t1)
    addi s1, s1, 1
    j mj
mi_next:
    addi s0, s0, 1
    j mi
mdone:
