kernel void unary(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = -x[i];
}

kernel void add_one(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = x[i] + 1.0f;
}

kernel void transform(global const float *x, global float *y, uint n) {
    uint i = get_global_id(0);
    if (i < n) y[i] = 2.0f * x[i] - 1.0f;
}

kernel void reduce_fp32(global const float *x, global float *y, uint n) {
    if (get_global_id(0)) return;
    float sum = 0;
    for (uint i = 0; i < n; ++i) sum += x[i];
    y[0] = sum;
}
