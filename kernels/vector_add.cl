// vector_add.cl - Simple vector addition kernel
// Demonstrates basic OpenCL kernel syntax with __kernel, __global, and get_global_id

__kernel void vector_add(
    __global const float* A,
    __global const float* B,
    __global float* C,
    const unsigned int count)
{
    int gid = get_global_id(0);
    if (gid < count) {
        C[gid] = A[gid] + B[gid];
    }
}

__kernel void vector_scale(
    __global float* data,
    const float scalar,
    const unsigned int count)
{
    int gid = get_global_id(0);
    if (gid < count) {
        data[gid] *= scalar;
    }
}
