# 01_bubble_sort.s - in-place bubble sort of 16 words at address 0
# Dense load-use and RAW dependencies; branch-heavy inner loop.
    li  t0, 0
    li  a0, 16
    li  s0, 0
outer:
    bge s0, a0, done
    li  s1, 0
    sub t1, a0, s0
    addi t1, t1, -1
inner:
    bge s1, t1, next_i
    slli t2, s1, 2
    add t3, t0, t2
    lw  t4, 0(t3)
    lw  t5, 4(t3)
    bge t5, t4, no_swap
    sw  t5, 0(t3)
    sw  t4, 4(t3)
no_swap:
    addi s1, s1, 1
    j inner
next_i:
    addi s0, s0, 1
    j outer
done:
