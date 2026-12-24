// 64 x 128 WG, GM=8 grouped traversal. B is one contiguous reconstructed
// slice, while the output row stride remains the full projection width.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128,1,1)))
kernel void int8_gemm(global const short8 *a, global const int8 *weights,
    global const float *scale, global float *y, uint M, uint N, uint K,
    uint width, float unit) {
    local short8 stage[2][8*4*16];
    uint id = get_group_id(0), cols = width/128;
    uint first = id/(8*cols)*8, height = min(8u, (M+63)/64-first);
    uint sg = get_local_id(0)/16, lane = get_sub_group_local_id();
    uint row = (first + id%(8*cols)%height)*64;
    uint col = id%(8*cols)/height*128 + sg%4*32 + lane;
    uint start = row + sg/4*32;
    int8 dot[2][4] = {0};
    uint src = min(row/8 + sg, (M-1)/8);
    short8 ahead[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        ahead[i] = a[(src*(K/32)+i)*16+lane];
    #pragma unroll 1
    for (uint g = 0; g < K/32; g += 4) {
        local short8 *block = stage[(g/4)%2];

        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            block[(sg*4+i)*16+lane] = ahead[i];
        #pragma unroll
        for (uint i = 0; i < 4; ++i)
            ahead[i] = a[(src*(K/32)+min(g+4,K/32-4)+i)*16+lane];
        barrier(CLK_LOCAL_MEM_FENCE);
        #pragma unroll
        for (uint k = 0; k < 4; ++k) {
            short8 frag[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t)
                frag[t] = block[((sg/4*4+t)*4+k)*16+lane];
            #pragma unroll
            for (uint j = 0; j < 2; ++j) {
                int8 b = weights[((col/16+j)*(K/32)+g+k)*16+lane];
                #pragma unroll
                for (uint t = 0; t < 4; ++t)
                    dot[j][t] = intel_sub_group_i8_i8_matrix_mad_k32(frag[t], b, dot[j][t]);
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < 32; ++i)
        if (start+i < M) {
            float s = unit * scale[start+i];
            y[(start+i)*N+col] = (float)dot[0][i/8][i%8]*s;
            y[(start+i)*N+col+16] = (float)dot[1][i/8][i%8]*s;
        }
}
