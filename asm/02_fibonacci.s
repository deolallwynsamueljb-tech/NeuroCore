# 02_fibonacci.s - iterative Fibonacci, results stored to memory
    li  t0, 0
    li  t1, 1
    li  s0, 0
    li  a0, 40
floop:
    bge s0, a0, fdone
    add t2, t0, t1
    mv  t0, t1
    mv  t1, t2
    slli t3, s0, 2
    addi t3, t3, 2048
    sw  t1, 0(t3)
    addi s0, s0, 1
    j floop
fdone:
