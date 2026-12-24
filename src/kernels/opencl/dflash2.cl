#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "spec_round.clh"
#include "common.h"
#define H 6656
#define RING 2080

// One subgroup per contiguous group. Emit the same [N/16,G,8,16,uint4]
// layout as repack_qat, with zero offset correction for symmetric weights.
SIMD16 kernel void quantize_drafter_bf16_to_s4(global const ushort *src, global uchar *w,
        global half *scales, global ushort *corr, uint groups) {
    uint idx = get_global_id(0)/16, lane = get_sub_group_local_id();
    uint n = idx/groups, tile = n/16*groups + idx%groups;
    src += idx*256;
    float peak = 0;
    for (uint i=lane; i<256; i+=16) peak = fmax(peak, fabs(bf(src[i])));
    float scale = sub_group_reduce_max(peak)/7.f;
    if (!lane) {
        scales[tile*16+n%16] = convert_half_rte(scale);
        corr[tile*16+n%16] = 0;
    }
    for (uint i=0; i<8; ++i) {
        float2 x = as_float2(convert_uint2(vload2(i*16+lane,src)) << 16);
        int2 q = scale > 0 ? convert_int2_sat_rte(x/scale) : (int2)0;
        w[((tile*8+i)*16+n%16)*16+lane] = (q.x & 15) | ((q.y & 15)<<4);
    }
}

// BF16 drafter only. Pack one group per subgroup as eight K32 DPAS
// operands in [N/16, groups, 8, 16, 32] order. Keep FP32 scales.
SIMD16 kernel void dflash_pack_s8(global const ushort *src, global char *w,
        global float *scales, uint groups) {
    uint idx = get_global_id(0)/16, lane = get_sub_group_local_id();
    uint n = idx/groups, tile = n/16*groups + idx%groups;
    src += idx*256;
    float peak = 0;
    int invalid = 0;
    for (uint i=lane; i<256; i+=16) {
        float x = bf(src[i]);
        peak = fmax(peak, fabs(x));
        invalid |= isnan(x);
    }
    peak = sub_group_reduce_max(peak);
    // Preserve nonfinite group scales instead of silently packing bad weights.
    float scale = sub_group_any(invalid) ? NAN : peak/127.f;
    if (!lane) scales[tile*16+n%16] = scale;
    for (uint i=0; i<8; ++i) {
        float2 x = as_float2(convert_uint2(vload2(i*16+lane,src)) << 16);
        char2 q = scale > 0 && isfinite(scale) ? convert_char2_sat_rte(x/scale) : (char2)0;
        vstore2(q, ((tile*8+i)*16+n%16)*16+lane, w);
    }
}

// Reuse the QAT activation packer. One subgroup projects up to 32 rows in
// 8-row tiles, with a shared weight load for every tile (qat_gemv.cl shape).
// tiles is a literal at each instantiation, so the tile loops fully unroll;
// partial tiles alias their activation scales to the last row, as before.
__attribute__((always_inline))
inline void dflash_linear_s8_impl(global const short8 *a, global const int8 *w,
        global const float *sa, global const float *sw, global float *y,
        uint rows, uint groups, uint tiles) {
    uint col=get_global_id(0), lane=get_sub_group_local_id();
    uint base=col/16*groups;
    float8 acc[4]={0};
    #pragma unroll 1
    for (uint g=0; g<groups; ++g) {
        float ws=sw[(base+g)*16+lane];
        // Share each row's metadata across all output columns in this
        // subgroup; each half covers 16 rows, clamped to the last row.
        float asc[2];
        #pragma unroll
        for (uint h=0; h<(tiles+1)/2; ++h)
            asc[h]=sa[min(h*16+lane,rows-1)*groups+g];
        int8 dot[4]={0};
        #pragma unroll 8
        for (uint k=0; k<8; ++k) {
            int8 b=w[((base+g)*8+k)*16+lane];
            #pragma unroll
            for (uint t=0; t<tiles; ++t)
                // Partial last tile: alias unused tiles to tile 0, whose
                // activation buffer is the only one allocated (legacy rule).
                dot[t]=intel_sub_group_i8_i8_matrix_mad_k32(
                    a[((((t*8<rows)?t:0)*groups+g)*8+k)*16+lane],b,dot[t]);
        }
        #pragma unroll
        for (uint t=0; t<tiles; ++t)
            #pragma unroll
            for (uint r=0; r<8; ++r)
                acc[t][r]+=(float)dot[t][r]*(ws*sub_group_broadcast(asc[t/2],(t%2)*8+r));
    }
    #pragma unroll
    for (uint t=0; t<tiles; ++t)
        #pragma unroll
        for (uint r=0; r<8; ++r)
            if (t*8+r<rows) y[(t*8+r)*get_global_size(0)+col]=acc[t][r];
}
#define DFLASH_LINEAR_S8(T) \
    SIMD16 kernel void dflash_linear_s8_##T(global const short8 *a, global const int8 *w, \
            global const float *sa, global const float *sw, global float *y, \
            uint rows, uint groups) { \
        dflash_linear_s8_impl(a,w,sa,sw,y,rows,groups,T); \
    }
DFLASH_LINEAR_S8(1)
DFLASH_LINEAR_S8(2)
DFLASH_LINEAR_S8(4)
// Legacy two-tile entry, retained for the captured round and contract gates.
SIMD16 kernel void dflash_linear_s8(global const short8 *a, global const int8 *w,
        global const float *sa, global const float *sw, global float *y,
        uint rows, uint groups) {
    dflash_linear_s8_impl(a,w,sa,sw,y,rows,groups,2);
}

inline void dflash_concat_taps_bf16_impl(global const ushort *a, global const ushort *b,
        global const ushort *c, global const ushort *d, global const ushort *e,
        global const uchar *path, global ushort *out) {
    uint i=get_global_id(0), r=i/H, j=path[r]*H+i%H;
    out += r*5*H+i%H;
    out[0]=a[j]; out[H]=b[j]; out[2*H]=c[j]; out[3*H]=d[j]; out[4*H]=e[j];
}
SIMD16 kernel void dflash_concat_taps_bf16(global const ushort *a, global const ushort *b,
        global const ushort *c, global const ushort *d, global const ushort *e,
        global const uchar *path, global ushort *out) {
    dflash_concat_taps_bf16_impl(a,b,c,d,e,path,out);
}
SIMD16 kernel void dflash_concat_taps_round(global const ushort *a, global const ushort *b, global const ushort *c,
        global const ushort *d, global const ushort *e, global const DeviceRoundResult *rr, global ushort *out) {
    uint i=get_global_id(0), r=i/H;
    if (r>=rr->keep) {
        out+=r*5*H+i%H;
        out[0]=out[H]=out[2*H]=out[3*H]=out[4*H]=0;
        return;
    }
    dflash_concat_taps_bf16_impl(a,b,c,d,e,rr->path,out);
}

// Prepare and finish share a projection of the normalized sublayer input.
// Only the dynamic coefficients vary by token, both taps use row t's weights.
SIMD16 kernel void dflash_grouped_conv(global const ushort *x, global const float *dyn,
        global const ushort *base, global ushort *out, uint phase, uint slot_rows) {
    uint i=get_global_id(0), t=i/H, c=i%H;
    dyn += t*1664+phase*832+c/16;
    base += phase*2*H+c;
    float y=(bf(base[0])+dyn[0])*bf(x[i]);
    // Row slot_rows starts a new slot in a paired launch and must never
    // read the previous slot's last row.
    if (t%slot_rows) y += (bf(base[H])+dyn[416])*bf(x[i-H]);
    out[i]=round_bf(y);
}

// Stream-ordered BF16 row copy. Device-to-device AppendMemoryCopy in the
// same list can execute after later kernels (copy engine), which would
// read overwritten scratch; a compute kernel keeps list order.
SIMD16 kernel void dflash_copy_bf16(global const ushort *x, global ushort *y) {
    uint i=get_global_id(0);
    y[i]=x[i];
}
SIMD16 kernel void dflash_cast(global const float *x, global ushort *y) {
    uint i=get_global_id(0);
    y[i]=round_bf(x[i]);
}

// Paired/batched kernels take typed ring pointer arguments directly:
// integer->pointer casts from kernel args fault or misdirect on some
// allocations on BMG-G31 (verified), typed args are exact and graph-safe.
// Exact FP32 powf(500000.f, -(float)j/64.f) for j = 0..63, precomputed so
// no per-element pow runs on the hot path (0-ULP vs host powf).
constant float draft_inv_freq[64] = {
    1.0f,0.8146172165870667f,0.6636012196540833f,0.5405809879302979f,0.44036659598350525f,0.3587302267551422f,0.2922278344631195f,0.2380538135766983f,0.1939227432012558f,0.1579728126525879f,0.12868736684322357f,0.10483095049858093f,0.08539710193872452f,0.06956595182418823f,0.05666962265968323f,0.046164050698280334f,0.03760603070259094f,0.030634520575404167f,0.02495540864765644f,0.020329106599092484f,0.016560440883040428f,0.013490419834852219f,0.010989528149366379f,0.008952259086072445f,0.007292664609849453f,0.005940730217844248f,0.00483942124992609f,0.003942275885492563f,0.0032114461064338684f,0.002616099314764142f,0.002131119603291154f,0.0017360467463731766f,0.0014142135623842478f,0.0011520427651703358f,0.0009384738514199853f,0.0007644969737157226f,0.0006227724370546639f,0.0005073211505077779f,0.0004132725589442998f,0.00033665893715806305f,0.00027424818836152554f,0.00022340728901326656f,0.00018199143232777715f,0.00014825335529167205f,0.00012076973507646471f,9.838111145654693e-05f,8.014294871827587e-05f,6.528582889586687e-05f,5.3182957344688475e-05f,4.332375465310179e-05f,3.529227615217678e-05f,2.874969686672557e-05f,2.34199997066753e-05f,1.907833393488545e-05f,1.5541540051344782e-05f,1.2660406355280429e-05f,1.0313385246263351e-05f,8.401461855100933e-06f,6.843975370429689e-06f,5.575220257014735e-06f,4.541670477919979e-06f,3.6997230381530244e-06f,3.01385807688348e-06f,2.4551407022954663e-06f};

// Learned Q/K RMSNorm followed by half-split RoPE. Query and KV launches
// differ in pitch and destination. V is unrotated. pitch==0 means the
// dense heads*128 row stride; a stacked qkv row passes its full pitch.
inline void dflash_rope_impl(global const float *x, global const float *v,
        global const ushort *weight, global ushort *out, uint pos, uint heads, uint pitch) {
    uint i=get_global_id(0)/16, lane=get_sub_group_local_id(), p=pos+i/heads;
    uint stride=pitch ? pitch : heads*128;
    x += (i/heads)*stride+(i%heads)*128;
    float sum=0;
    for (uint j=lane;j<128;j+=16) sum += x[j]*x[j];
    float inv=rsqrt(sub_group_reduce_add(sum)/128.f+1e-5f);
    uint dst=heads==8 ? p%RING*2048+(i%8)*128 : i*128;
    for (uint j=lane;j<64;j+=16) {
        float angle=(float)p*draft_inv_freq[j];
        float cs, sn=sincos(angle,&cs);
        float a=x[j]*inv*bf(weight[j]), b=x[j+64]*inv*bf(weight[j+64]);
        out[dst+j]=round_bf(a*cs-b*sn);
        out[dst+j+64]=round_bf(a*sn+b*cs);
        if (heads==8) {
            global const float *vv=v+(i/8)*stride+(i%8)*128;
            out[dst+1024+j]=round_bf(vv[j]);
            out[dst+1088+j]=round_bf(vv[j+64]);
        }
    }
}
SIMD16 kernel void dflash_rope(global const float *x, global const float *v,
        global const ushort *weight, global ushort *out, uint pos, uint heads, uint pitch) {
    dflash_rope_impl(x,v,weight,out,pos,heads,pitch);
}
SIMD16 kernel void dflash_rope_round(global const float *x, global const float *v, global const ushort *weight,
        global ushort *out, global const DeviceRoundState *rs, global const DeviceRoundResult *rr, uint heads) {
    if (rr && get_group_id(0)/heads >= rr->keep) return;
    dflash_rope_impl(x,v,weight,out,(uint)rs->pos,heads,0);
}
// Paired variant: slot s=(i/heads)/16 supplies its own ring and position,
// so slot 1's row 16 rotates at slot 1's pos into slot 1's ring.
SIMD16 kernel void dflash_rope_pair(global const float *x, global const float *v,
        global const ushort *weight, global ushort *out, global ushort *ring0, global ushort *ring1,
        uint pos0, uint pos1, uint heads, uint pitch) {
    uint i=get_global_id(0)/16, s=(i/heads)/16;
    if (heads==8) {
        // Rebase the ring destination onto the slot's own ring buffer.
        uint lane=get_sub_group_local_id(), p=(s?pos1:pos0)+(i/8)%16;
        uint stride=pitch ? pitch : heads*128;
        global const float *src=x+(i/8)*stride+(i%8)*128;
        global ushort *dst=(s?ring1:ring0)+p%RING*2048+(i%8)*128;
        float sum=0;
        for (uint j=lane;j<128;j+=16) sum += src[j]*src[j];
        float inv=rsqrt(sub_group_reduce_add(sum)/128.f+1e-5f);
        for (uint j=lane;j<64;j+=16) {
            float angle=(float)p*draft_inv_freq[j];
            float cs, sn=sincos(angle,&cs);
            float a=src[j]*inv*bf(weight[j]), b=src[j+64]*inv*bf(weight[j+64]);
            dst[j]=round_bf(a*cs-b*sn);
            dst[j+64]=round_bf(a*sn+b*cs);
            global const float *vv=v+(i/8)*stride+(i%8)*128;
            dst[1024+j]=round_bf(vv[j]);
            dst[1088+j]=round_bf(vv[j+64]);
        }
        return;
    }
    dflash_rope_impl(x,v,weight,out,(s?pos1:pos0)-s*16,heads,pitch);
}

// Active keys occupy the 16 free slots after the committed prefix. Applying
// the left bound per query retains the entire noncausal block, even at wrap.
inline void dflash_attn_noncausal_impl(global const ushort *q, global const ushort *kv,
        global ushort *out, uint pos) {
    uint i=get_global_id(0)/16, lane=get_sub_group_local_id();
    uint first=max(pos+i/32,2047u)-2047;
    float m=-INFINITY, z=0, a[8]={0}, query[8];
    for (uint j=0;j<8;++j) query[j]=bf(q[i*128+j*16+lane]);
    for (uint p=first;p<pos+16;++p) {
        global const ushort *k=kv+p%RING*2048+(i%32/4)*128+lane;
        float s=0;
        for (uint j=0;j<8;++j) s+=query[j]*bf(k[j*16]);
        s=sub_group_reduce_add(s)*0.08838834764831844f;
        float next=fmax(m,s), alpha=exp(m-next), beta=exp(s-next);
        z=z*alpha+beta;
        for (uint j=0;j<8;++j) a[j]=a[j]*alpha+beta*bf(k[1024+j*16]);
        m=next;
    }
    for (uint j=0;j<8;++j) out[i*128+j*16+lane]=round_bf(a[j]/z);
}
SIMD16 kernel void dflash_attn_noncausal(global const ushort *q, global const ushort *kv,
        global ushort *out, uint pos) {
    dflash_attn_noncausal_impl(q,kv,out,pos);
}
SIMD16 kernel void dflash_attn_noncausal_round(global const ushort *q, global const ushort *kv,
        global ushort *out, global const DeviceRoundState *rs) {
    dflash_attn_noncausal_impl(q,kv,out,(uint)rs->pos);
}
// Paired variant: slot s=row/16 attends only over its own ring window.
SIMD16 kernel void dflash_attn_noncausal_pair(global const ushort *q, global ushort *out,
        global const ushort *ring0, global const ushort *ring1, uint pos0, uint pos1) {
    uint i=get_global_id(0)/16, lane=get_sub_group_local_id();
    uint s=(i/32)/16, pos=(s?pos1:pos0)+(i/32)%16;
    global const ushort *kv=s?ring1:ring0;
    uint first=max(pos,2047u)-2047;
    float m=-INFINITY, z=0, a[8]={0}, query[8];
    for (uint j=0;j<8;++j) query[j]=bf(q[i*128+j*16+lane]);
    for (uint p=first;p<pos-(i/32)%16+16;++p) {
        global const ushort *k=kv+p%RING*2048+(i%32/4)*128+lane;
        float sc=0;
        for (uint j=0;j<8;++j) sc+=query[j]*bf(k[j*16]);
        sc=sub_group_reduce_add(sc)*0.08838834764831844f;
        float next=fmax(m,sc), alpha=exp(m-next), beta=exp(sc-next);
        z=z*alpha+beta;
        for (uint j=0;j<8;++j) a[j]=a[j]*alpha+beta*bf(k[1024+j*16]);
        m=next;
    }
    for (uint j=0;j<8;++j) out[i*128+j*16+lane]=round_bf(a[j]/z);
}

// Track 3A-3: DBlaze-P8 BF16 XMX DPAS noncausal draft attention.
// WG = 64 (4 SIMD16 subgroups, rg = sg = 0..3). All 4 subgroups share KV head kh
// and split part, loading one 16-key K/V tile into SLM and computing 4 query rows
// x 4 Q heads each: lane l owns (row = sg*4 + l/4, q_head = kh*4 + l%4).
#define DFLASH_MAD intel_sub_group_bf16_bf16_matrix_mad_k16
inline void dflash_attn_dpas_splitkv_impl(global const ushort *q, global const ushort *ring0,
        global const ushort *ring1, global float *partial, uint pos0, uint pos1, uint splits,
        local ushort *s_q, local short *s_k, local short *s_v) {
    uint wid=get_group_id(0), part=wid%splits, kh=(wid/splits)%8u, slot=wid/(splits*8u);
    uint tid=get_local_id(0), sg=tid/16u, l=tid%16u;
    uint pos_s=slot ? pos1 : pos0;
    global const ushort *ring=slot ? ring1 : ring0;
    uint right=pos_s+16u, first_min=max(pos_s,2047u)-2047u;
    uint total_tiles=(right-first_min+15u)/16u;
    uint per_split=(total_tiles+splits-1u)/splits;
    uint t_begin=first_min+part*per_split*16u;
    uint t_end=min(right,t_begin+per_split*16u);
    uint r_local=sg*4u+(l>>2), q_head=kh*4u+(l&3u), out_row=slot*16u+r_local;
    size_t rec=(((size_t)out_row*splits+part)*32u+q_head)*130u;
    if (t_begin>=t_end) {
        // Uniform across WG: publish zero-mass sentinel and skip barriers.
        partial[rec+129]=0.0f;
        return;
    }
    // Q stays in SLM (16 KiB) so only acc[16] (128 GRF) + peak/sum persist in registers.
    global const ushort *qp=q+(size_t)(slot*16u+r_local)*4096u+q_head*128u;
    #pragma unroll
    for (uint i=0;i<8;++i) vstore16(vload16(0,qp+i*16u),0,&s_q[(sg*8u+i)*256u+l*16u]);
    float8 acc[16];
    #pragma unroll
    for (uint i=0;i<16;++i) acc[i]=0.0f;
    float peak=-INFINITY, sum=0.0f;
    #pragma unroll 1
    for (uint t0=t_begin;t0<t_end;t0+=16u) {
        uint key=tid/4u, d0=(tid%4u)*32u, p=t0+key;
        int ok=(p>=first_min && p<right);
        global const ushort *krow=ring+(size_t)(ok ? (p%RING) : 0u)*2048u+kh*128u;
        global const ushort *vrow=krow+1024u;
        #pragma unroll
        for (uint e=0;e<32;++e) {
            uint d=d0+e;
            ushort kv=ok ? krow[d] : (ushort)0;
            ushort vv=ok ? vrow[d] : (ushort)0;
            s_k[(d>>4)*256u+(key>>3)*128u+(d&15u)*8u+(key&7u)]=(short)kv;
            s_v[(d>>3)*128u+key*8u+(d&7u)]=(short)vv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float16 score=0.0f;
        #pragma unroll
        for (uint i=0;i<8;++i) {
            int8 qf=as_int8(vload16(0,&s_q[(sg*8u+i)*256u+l*16u]));
            score.lo=DFLASH_MAD(vload8(0,s_k+i*256u+l*8u),qf,score.lo);
            score.hi=DFLASH_MAD(vload8(0,s_k+i*256u+128u+l*8u),qf,score.hi);
        }
        score*=0.08838834764831844f;
        uint first_l=max(pos_s+r_local,2047u)-2047u;
        // WG-uniform fringe condition: explicit per-lane mask before reading s_v.
        if (t0<first_min+16u && pos_s+15u>2047u) {
            bool any_nan=false;
            float next=peak;
            #pragma unroll
            for (uint j=0;j<16;++j) {
                uint pk=t0+j;
                if (pk<first_l || pk>=right) score[j]=-INFINITY;
                else if (isnan(score[j])) any_nan=true;
                next=fmax(next,score[j]);
            }
            if (any_nan || isnan(peak)) {
                peak=NAN;
                sum=NAN;
                #pragma unroll
                for (uint i=0;i<16;++i) acc[i]=(float8)NAN;
            } else {
                float scale=(next>-INFINITY) ? exp(peak-next) : 1.0f;
                float ref_p=(next>-INFINITY) ? next : 0.0f;
                #pragma unroll
                for (uint i=0;i<16;++i) acc[i]*=scale;
                sum*=scale;
                peak=next;
                // Compact outer loop keeps fringe code tiny and 0-spill.
                #pragma unroll 1
                for (uint j=0;j<16;++j) {
                    uint pk=t0+j;
                    if (pk>=first_l && pk<right) { // guard BEFORE touching s_v
                        float pr=exp(score[j]-ref_p);
                        sum+=pr;
                        float w=bf(round_bf(pr));
                        #pragma unroll
                        for (uint i=0;i<16;++i) {
                            float8 vv=as_float8(convert_uint8(as_ushort8(vload8(0,&s_v[i*128u+j*8u])))<<16);
                            acc[i]=fma((float8)(w),vv,acc[i]);
                        }
                    }
                }
                if (next==-INFINITY && first_l<min(t0+16u,right)) sum=-0.0f;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            continue;
        }
        // Interior: ok() zeroes V outside [first_min,right) uniformly for all rows.
        bool any_nan=false;
        float next=peak;
        #pragma unroll
        for (uint j=0;j<16;++j) {
            uint pk=t0+j;
            if (pk<first_l || pk>=right) score[j]=-INFINITY;
            else if (isnan(score[j])) any_nan=true;
            next=fmax(next,score[j]);
        }
        ushort16 weights;
        float scale=1.0f;
        if (!any_nan && !isnan(peak) && next>-INFINITY) {
            scale=exp(peak-next);
            sum*=scale;
            peak=next;
            #pragma unroll
            for (uint j=0;j<16;++j) {
                float pr=exp(score[j]-peak);
                sum+=pr;
                weights[j]=round_bf(pr);
            }
        } else {
            #pragma unroll
            for (uint j=0;j<16;++j) weights[j]=0;
            if (any_nan || isnan(peak)) {
                scale=NAN; // poisons acc through DPAS operand C without branching DPAS
                sum=NAN;
                peak=NAN;
            } else if (first_l<min(t0+16u,right)) {
                // Active all-(-Inf) interior tile: weights=0 DPAS computes 0*V+acc per channel.
                sum=-0.0f;
            }
        }
        // Unconditional interior DPAS: subgroup- and lane-uniform by construction.
        #pragma unroll
        for (uint i=0;i<16;++i)
            acc[i]=DFLASH_MAD(vload8(0,s_v+i*128u+l*8u),as_int8(weights),acc[i]*scale);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    // Scalar unrolled stores: BMG-G31 IGC vstore8 on DPAS accumulators can mis-store lanes.
    #pragma unroll
    for (uint i=0;i<16;++i)
        #pragma unroll
        for (uint m=0;m<8;++m) partial[rec+i*8u+m]=acc[i][m];
    partial[rec+128]=peak;
    partial[rec+129]=sum;
}
#define DFLASH_DPA_SLM \
    local ushort s_q[4*8*256]; \
    local short s_k[2048]; \
    local short s_v[2048];
__attribute__((reqd_work_group_size(64,1,1)))
SIMD16 kernel void dflash_attn_dpas_splitkv(global const ushort *q, global const ushort *kv,
        global float *partial, uint pos, uint splits) {
    DFLASH_DPA_SLM
    dflash_attn_dpas_splitkv_impl(q,kv,kv,partial,pos,pos,splits,s_q,s_k,s_v);
}
__attribute__((reqd_work_group_size(64,1,1)))
SIMD16 kernel void dflash_attn_dpas_round(global const ushort *q, global const ushort *kv,
        global float *partial, global const DeviceRoundState *rs, uint splits) {
    DFLASH_DPA_SLM
    uint pos=(uint)rs->pos;
    dflash_attn_dpas_splitkv_impl(q,kv,kv,partial,pos,pos,splits,s_q,s_k,s_v);
}
__attribute__((reqd_work_group_size(64,1,1)))
SIMD16 kernel void dflash_attn_dpas_pair(global const ushort *q, global float *partial,
        global const ushort *ring0, global const ushort *ring1, uint pos0, uint pos1, uint splits) {
    DFLASH_DPA_SLM
    dflash_attn_dpas_splitkv_impl(q,ring0,ring1,partial,pos0,pos1,splits,s_q,s_k,s_v);
}
// Fold non-empty partial states per (out_row, q_head) in ascending part order.
SIMD16 kernel void dflash_attn_dpas_merge(global const float *partial, global ushort *out,
        uint splits, uint out_rows) {
    uint idx=get_group_id(0), out_row=idx/32u, q_head=idx%32u, l=get_local_id(0);
    (void)out_rows;
    float m=-INFINITY, z=0, a[8]={0};
    #pragma unroll 1
    for (uint p=0;p<splits;++p) {
        global const float *r=partial+(((size_t)out_row*splits+p)*32u+q_head)*130u;
        float w=r[129];
        uint wu=as_uint(w);
        if (wu!=0u) {
            if (wu==0x80000000u) {
                // Active all-(-Inf) split: fold per-channel 0*V NaNs without disturbing finite m/z.
                #pragma unroll
                for (uint j=0;j<8;++j) a[j]=fma(0.0f,r[j*16u+l],a[j]);
            } else {
                float pm=r[128], nm=fmax(m,pm);
                float alpha=exp(m-nm), beta=exp(pm-nm);
                z=z*alpha+w*beta;
                #pragma unroll
                for (uint j=0;j<8;++j) a[j]=a[j]*alpha+beta*r[j*16u+l];
                m=nm;
            }
        }
    }
    for (uint j=0;j<8;++j) out[idx*128u+j*16u+l]=round_bf(a[j]/z);
}

// One stacked commit writes every layer's K/V for one row from the single
// [rows,10240] commit_kv projection: layer chunk is K(1024) then V(1024),
// rotated with that layer's kn into that layer's ring at the row position.
inline void dflash_rope_commit_row(global const float *src, global const ushort *weight,
        global ushort *dst, uint p) {
    uint lane=get_sub_group_local_id();
    float sum=0;
    for (uint j=lane;j<128;j+=16) sum += src[j]*src[j];
    float inv=rsqrt(sub_group_reduce_add(sum)/128.f+1e-5f);
    for (uint j=lane;j<64;j+=16) {
        float angle=(float)p*draft_inv_freq[j];
        float cs, sn=sincos(angle,&cs);
        float a=src[j]*inv*bf(weight[j]), b=src[j+64]*inv*bf(weight[j+64]);
        dst[j]=round_bf(a*cs-b*sn);
        dst[j+64]=round_bf(a*sn+b*cs);
        dst[1024+j]=round_bf(src[1024+j]);
        dst[1088+j]=round_bf(src[1088+j]);
    }
}
inline global const ushort *dflash_kn(uint layer, global const ushort *k0,
        global const ushort *k1, global const ushort *k2, global const ushort *k3,
        global const ushort *k4) {
    return layer==0 ? k0 : layer==1 ? k1 : layer==2 ? k2 : layer==3 ? k3 : k4;
}
SIMD16 kernel void dflash_rope_commit_all5(global const float *src,
        global const ushort *k0, global const ushort *k1, global const ushort *k2,
        global const ushort *k3, global const ushort *k4, global ushort *r0, global ushort *r1,
        global ushort *r2, global ushort *r3, global ushort *r4, uint pos) {
    uint i=get_global_id(0)/16, r=i/40, layer=i/8%5;
    global ushort *dst=(layer==0?r0:layer==1?r1:layer==2?r2:layer==3?r3:r4)
        +(pos+r)%RING*2048+(i%8)*128;
    dflash_rope_commit_row(src+r*10240+layer*2048+(i%8)*128,
                           dflash_kn(layer,k0,k1,k2,k3,k4), dst, pos+r);
}
SIMD16 kernel void dflash_rope_commit_all5_round(global const float *src,
        global const ushort *k0, global const ushort *k1, global const ushort *k2,
        global const ushort *k3, global const ushort *k4, global ushort *r0, global ushort *r1,
        global ushort *r2, global ushort *r3, global ushort *r4,
        global const DeviceRoundState *rs, global const DeviceRoundResult *rr) {
    uint i=get_global_id(0)/16, r=i/40, layer=i/8%5;
    if (r>=rr->keep) return;
    uint pos=(uint)rs->pos;
    global ushort *dst=(layer==0?r0:layer==1?r1:layer==2?r2:layer==3?r3:r4)
        +(pos+r)%RING*2048+(i%8)*128;
    dflash_rope_commit_row(src+r*10240+layer*2048+(i%8)*128,
                           dflash_kn(layer,k0,k1,k2,k3,k4), dst, pos+r);
}
// Batched commit: row r scatters to its owner's ring at its owner's
// absolute position; rings is a [slots][5] typed pointer table per call.
inline global ushort *dflash_batch_ring(uint idx, global ushort *r00, global ushort *r01,
        global ushort *r02, global ushort *r03, global ushort *r04, global ushort *r10,
        global ushort *r11, global ushort *r12, global ushort *r13, global ushort *r14,
        global ushort *r20, global ushort *r21, global ushort *r22, global ushort *r23,
        global ushort *r24, global ushort *r30, global ushort *r31, global ushort *r32,
        global ushort *r33, global ushort *r34) {
    return idx==0?r00:idx==1?r01:idx==2?r02:idx==3?r03:idx==4?r04:idx==5?r10:idx==6?r11:
           idx==7?r12:idx==8?r13:idx==9?r14:idx==10?r20:idx==11?r21:idx==12?r22:idx==13?r23:
           idx==14?r24:idx==15?r30:idx==16?r31:idx==17?r32:idx==18?r33:r34;
}
SIMD16 kernel void dflash_rope_commit_batch(global const float *src,
        global const ushort *k0, global const ushort *k1, global const ushort *k2,
        global const ushort *k3, global const ushort *k4, global ushort *r00, global ushort *r01,
        global ushort *r02, global ushort *r03, global ushort *r04, global ushort *r10,
        global ushort *r11, global ushort *r12, global ushort *r13, global ushort *r14,
        global ushort *r20, global ushort *r21, global ushort *r22, global ushort *r23,
        global ushort *r24, global ushort *r30, global ushort *r31, global ushort *r32,
        global ushort *r33, global ushort *r34, global const uchar *owner,
        global const uint *poss) {
    uint i=get_global_id(0)/16, r=i/40, layer=i/8%5, o=owner[r], p=poss[r];
    global ushort *dst=dflash_batch_ring(o*5+layer,r00,r01,r02,r03,r04,r10,r11,r12,r13,r14,r20,
        r21,r22,r23,r24,r30,r31,r32,r33,r34)+p%RING*2048+(i%8)*128;
    dflash_rope_commit_row(src+r*10240+layer*2048+(i%8)*128,
                           dflash_kn(layer,k0,k1,k2,k3,k4), dst, p);
}


// Depth 1 uses the anchor as its only predecessor. Other depths use
// the previous depth's 16 candidates. No vocabulary-sized scratch.
// row_off is the Candidate row of depth 1 (pitch on the legacy 16-row
// layout, the slot's packed offset for reachable rows 1..max_depth).
// hp_off is the hp row of depth 1 (256 legacy, slot_off*256 packed), so
// depth d reads hp[hp_off+(d-1)*256+j] and top[row_off+(d-1)*pitch+...].
inline void dflash_bigram_score_impl(global const Candidate *top, uint pitch, int anchor,
        global const float *hp, global const ushort *pred, global const ushort *succ,
        global float *scores, uint row_off, uint hp_off) {
    uint i=get_global_id(0)/16, lane=get_sub_group_local_id(), depth=i/256+1;
    uint parent=i/16%16;
    int u=depth==1 ? anchor : top[row_off+(depth-2)*pitch+parent].id;
    Candidate child=top[row_off+(depth-1)*pitch+i%16];
    float sum=0;
    for (uint j=lane;j<256;j+=16)
        sum+=bf(pred[u*256+j])*hp[hp_off+(depth-1)*256+j]*bf(succ[child.id*256+j]);
    sum=sub_group_reduce_add(sum);
    if (!lane) scores[i]=child.value+sum;
}
SIMD16 kernel void dflash_bigram_score(global const Candidate *top, uint pitch, int anchor,
        global const float *hp, global const ushort *pred, global const ushort *succ,
        global float *scores, uint row_off, uint hp_off) {
    dflash_bigram_score_impl(top,pitch,anchor,hp,pred,succ,scores,row_off,hp_off);
}
SIMD16 kernel void dflash_bigram_score_round(global const Candidate *top, uint pitch, global const DeviceRoundState *rs,
        global const float *hp, global const ushort *pred, global const ushort *succ, global float *scores) {
    dflash_bigram_score_impl(top,pitch,rs->anchor,hp,pred,succ,scores,pitch,256);
}

// One workgroup of 16. Each lane owns one candidate column of the
// frontier. Ties go to the earliest parent, then the lowest column.
inline void dflash_build_wide_tree_impl(global const Candidate *top, uint pitch,
        global const float *scores, int anchor, uint width, uint ze, float temp, float beta,
        ulong seed, ulong req, ulong pos, global int *plan, uint row_off,
        local double *frontier, local uint *depth, local uint *column, local uint *children) {
    uint lane=get_local_id(0);
    uint dep=0, col=0;
    double weight=0;
    for (uint n=0;n<width;++n) {
        if (!lane) { depth[n]=dep; column[n]=col; children[n]=0; }
        double lp=-INFINITY;
        if (dep<15) {
            double s=scores[(dep*16+col)*16+lane];
            if (ze) {
                double mx=sub_group_reduce_max(s);
                double q=exp(s-mx);
                q/=sub_group_reduce_add(q);
                double u=uniform01(seed,req,pos+dep+1,top[row_off+dep*pitch+lane].id);
                s=beta==0 ? 0.0 : beta*log(u)/q;
            } else s/=temp;
            double centered=s-sub_group_reduce_max(s);
            lp=centered-log(sub_group_reduce_add(exp(centered)));
        }
        frontier[n*16+lane]=weight+lp;
        double best=-INFINITY;
        uint index=~0u;
        for (uint p=0;p<=n;++p) {
            double v=frontier[p*16+lane];
            if (v>best) { best=v; index=p*16+lane; }
        }
        weight=sub_group_reduce_max(best);
        uint pick=sub_group_reduce_min(best==weight ? index : ~0u);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (pick==~0u) { if (!lane) plan[0]=-2; return; }
        col=pick%16;
        dep=depth[pick/16]+1;
        if (lane==col) frontier[pick]=-INFINITY;
        if (!lane) children[pick/16]|=1u<<(n+1);
    }
    if (!lane) {
        depth[width]=dep; column[width]=col; children[width]=0;
        local uint *stack=column; // replace candidate columns only after saving tokens
        for (uint i=1;i<=width;++i) depth[i]=top[row_off+(depth[i]-1)*pitch+column[i]].id;
        uint node=0, row=0;
        int parent=-1;
        for (;;) {
            stack[row]=node;
            plan[row]=parent;
            plan[32+row]=node ? depth[node] : anchor;
            plan[64+row]=parent<0 ? 0 : plan[64+parent]+1;
            plan[96+row]=(parent<0 ? 0 : plan[96+parent]) | (1u<<row);
            parent=row++;
            while (!children[node] && parent>=0) {
                parent=plan[parent];
                if (parent>=0) node=stack[parent];
            }
            if (parent<0) break;
            node=ctz(children[node]);
            children[stack[parent]] &= ~(1u<<node);
        }
    }
}
SIMD16 kernel void dflash_build_wide_tree(global const Candidate *top, uint pitch,
        global const float *scores, int anchor, uint width, uint ze, float temp, float beta,
        ulong seed, ulong req, ulong pos, global int *plan, uint row_off) {
    local double frontier[32*16];
    local uint depth[32], column[32], children[32];
    dflash_build_wide_tree_impl(top,pitch,scores,anchor,width,ze,temp,beta,seed,req,pos,plan,row_off,frontier,depth,column,children);
}
SIMD16 kernel void dflash_build_wide_tree_round(global const Candidate *top, uint pitch,
        global const float *scores, global const DeviceRoundState *rs, global int *plan) {
    local double frontier[32*16];
    local uint depth[32], column[32], children[32];
    dflash_build_wide_tree_impl(top,pitch,scores,rs->anchor,rs->width,rs->scoring_mode,
        rs->tree_temp,rs->ze_beta,rs->seed,rs->request_id,rs->pos,plan,pitch,frontier,depth,column,children);
}

// The drafter was trained with raw head logits (multiplier 1, no softcap).
// Target scaling here would flatten the unary scores relative to the bigram term.
// Each workgroup merges up to 256 sorted runs. In stage one, a lane
// owns four vocabulary entries. In stage two, a lane owns one tile.
inline ulong token_key(Candidate x) {
    if (x.id==INT_MAX) return 0;
    uint u=x.value==0 ? 0 : as_uint(x.value);
    uint rank=isnan(x.value) ? 1 : (u>>31 ? ~u : u^0x80000000u);
    return ((ulong)rank<<32) | (uint)~x.id;
}
SIMD16 kernel void dflash_topk16(global const float *logits, global Candidate *partial,
        global Candidate *out, uint pitch, uint merge) {
    local ulong winners[16];
    uint i=get_local_id(0), group=get_group_id(0), lane=i%16;
    const Candidate empty={0,INT_MAX};
    Candidate c[4]={empty,empty,empty,empty};
    uint index=(group*198+i)*16;
    if (merge) {
        if (i<198) c[0]=partial[index];
    } else {
        for (uint j=0;j<4;++j) {
            uint id=group%198*1024+i+j*256;
            if (id<202048) {
                float x=logits[group/198*pitch+id];
                c[j]=(Candidate){x,(int)id};
            }
        }
    }
    #pragma unroll 1
    for (uint rank=0;rank<16;++rank) {
        ulong best=token_key(c[0]);
        for (uint j=1;j<4;++j) best=max(best,token_key(c[j]));
        ulong sub=sub_group_reduce_max(best);
        if (!lane) winners[i/16]=sub;
        barrier(CLK_LOCAL_MEM_FENCE);
        ulong pick=sub_group_reduce_max(winners[lane]);
        barrier(CLK_LOCAL_MEM_FENCE);
        if (best==pick) {
            if (merge) {
                out[group*16+rank]=c[0];
                if (rank<15) c[0]=partial[++index];
            } else {
                for (uint j=0;j<4;++j) if (token_key(c[j])==pick) {
                    partial[group*16+rank]=c[j];
                    c[j]=empty;
                }
            }
        }
    }
}

// Track 3A-1: certified N1 top-16 (K=16, r=4, max floor(15/4)=3 repairs/row)
// using 32-bit (rank, ~id) reductions instead of 64-bit ulong reductions.
// Same strict total order as token_key(): rank_key(x.value,x.id) == (token_key(x)>>32).
// Keep signed id tie-break here (ids are non-negative or INT_MAX in these kernels).
inline bool doutranks16(Candidate a, Candidate b) {
    uint ka=rank_key(a.value,a.id), kb=rank_key(b.value,b.id);
    return ka>kb || (ka==kb && a.id<b.id);
}
// Layout inside partial (B2*198*16 Candidates; rows <= 32):
//   top5: partial[(row*198 + t)*5 + j]            (j=0..4)
//   meta: (global uint*)(partial + rows*198*5) + row*4  (0..2 tile ids, 3 = count<=3)
//   repaired: partial + rows*198*5 + rows*2        ((row*3 + slot)*16 + rank, 16 runs)
SIMD16 kernel void dflash_topk16_cert_s1(global const float *logits, global Candidate *partial,
                                        uint pitch) {
    local uint2 winners[16];
    uint i=get_local_id(0), group=get_group_id(0);
    const Candidate empty={0,INT_MAX};
    Candidate c[4]={empty,empty,empty,empty};
    uint base=(group%198u)*1024u+i;
    #pragma unroll
    for (uint j=0;j<4;++j) {
        uint id=base+j*256u;
        if (id<202048u) c[j]=(Candidate){logits[(group/198u)*pitch+id],(int)id};
    }
    #pragma unroll 1
    for (uint rank=0;rank<5;++rank) {
        Candidate t=c[0];
        #pragma unroll
        for (uint j=1;j<4;++j) if (rank_key(c[j].value,c[j].id)>rank_key(t.value,t.id)) t=c[j];
        uint id=rank_winner(t.value,t.id,winners);
        if (t.id==(int)id) partial[group*5+rank]=t;
        else if (id==(uint)INT_MAX && !i) partial[group*5+rank]=empty;
        #pragma unroll
        for (uint j=0;j<4;++j) if (c[j].id==(int)id) c[j]=empty;
    }
}
SIMD16 kernel void dflash_topk16_cert_merge1(global Candidate *partial, global Candidate *out) {
    local uint2 winners[16];
    local uint s_flag[256];
    local Candidate s_theta;
    uint row=get_group_id(0), rows=get_num_groups(0), i=get_local_id(0);
    global Candidate *p_row=partial+(row*198u)*5u;
    const Candidate empty={0,INT_MAX};
    Candidate t=i<198u ? p_row[i*5u] : empty;
    uint consumed=0;
    #pragma unroll 1
    for (uint rank=0;rank<16u;++rank) {
        uint id=rank_winner(t.value,t.id,winners);
        if (t.id==(int)id) {
            Candidate won=t;
            out[row*16u+rank]=won;
            if (rank==15u) s_theta=won;
            if (++consumed<4u) t=p_row[i*5u+consumed];
            else t=empty;
        } else if (id==(uint)INT_MAX && !i) {
            out[row*16u+rank]=empty;
            if (rank==15u) s_theta=empty;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    Candidate th=s_theta;
    s_flag[i]=(i<198u && doutranks16(p_row[i*5u+4u],th)) ? 1u : 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    global uint *meta=(global uint *)(partial+rows*198u*5u)+row*4u;
    if (!i) {
        uint pos=0;
        for (uint j=0;j<256;++j) {
            if (s_flag[j]) {
                if (pos<3u) meta[pos]=j;
                ++pos;
            }
        }
        meta[3]=pos<3u ? pos : 3u;
    }
}
SIMD16 kernel void dflash_topk16_cert_repair(global const float *logits, global Candidate *partial,
                                            uint pitch) {
    local uint2 winners[16];
    uint slot=get_group_id(0)%3u, row=get_group_id(0)/3u, rows=get_num_groups(0)/3u;
    uint i=get_local_id(0);
    global const uint *meta=(global const uint *)(partial+rows*198u*5u)+row*4u;
    uint count=meta[3];
    if (slot>=count) return;
    uint t_idx=meta[slot];
    global Candidate *rep=partial+rows*198u*5u+rows*2u+(row*3u+slot)*16u;
    const Candidate empty={0,INT_MAX};
    Candidate c[4]={empty,empty,empty,empty};
    uint base=t_idx*1024u+i;
    #pragma unroll
    for (uint j=0;j<4;++j) {
        uint id=base+j*256u;
        if (id<202048u) c[j]=(Candidate){logits[row*pitch+id],(int)id};
    }
    #pragma unroll 1
    for (uint rank=0;rank<16u;++rank) {
        Candidate t=c[0];
        #pragma unroll
        for (uint j=1;j<4;++j) if (rank_key(c[j].value,c[j].id)>rank_key(t.value,t.id)) t=c[j];
        uint id=rank_winner(t.value,t.id,winners);
        if (t.id==(int)id) rep[rank]=t;
        else if (id==(uint)INT_MAX && !i) rep[rank]=empty;
        #pragma unroll
        for (uint j=0;j<4;++j) if (c[j].id==(int)id) c[j]=empty;
    }
}
SIMD16 kernel void dflash_topk16_cert_merge2(global const Candidate *partial, global Candidate *out) {
    local uint2 winners[16];
    uint row=get_group_id(0), rows=get_num_groups(0), i=get_local_id(0);
    global const uint *meta=(global const uint *)(partial+rows*198u*5u)+row*4u;
    uint count=meta[3];
    if (!count) return;
    global const Candidate *repaired=partial+rows*198u*5u+rows*2u;
    const Candidate empty={0,INT_MAX};
    int my_slot=-1;
    if (i<198u) {
        for (uint s=0;s<count;++s) if (meta[s]==i) { my_slot=(int)s; break; }
    }
    global const Candidate *run=partial;
    uint len=0;
    if (my_slot>=0) {
        run=repaired+(row*3u+(uint)my_slot)*16u;
        len=16;
    } else if (i<198u) {
        run=partial+(row*198u+i)*5u;
        len=4;
    }
    Candidate t=i<198u ? run[0] : empty;
    uint consumed=0;
    #pragma unroll 1
    for (uint rank=0;rank<16u;++rank) {
        uint id=rank_winner(t.value,t.id,winners);
        if (t.id==(int)id) {
            out[row*16u+rank]=t;
            if (++consumed<len) t=run[consumed];
            else t=empty;
        } else if (id==(uint)INT_MAX && !i) {
            out[row*16u+rank]=empty;
        }
    }
}
// Track 4A (S1-A): depth-1 anchor-conditioned tile-candidate rescue.
// Depth 1's predecessor token is known (anchor / rs->anchor), so every tile's
// top-16 unary candidates are rescored by cond = raw + dot(w, succ[id]) and the
// best 16 conditioned candidates across all 198 tiles are selected. Merge
// writes {raw_unary_logit, id} back into top's depth-1 row so bigram_score and
// build_wide_tree run unchanged with zero double-addition. Depths 2..15 keep
// certified dflash_topk16_cert candidates untouched.
typedef struct { uint logit_row[4], hp_row[4], top_row[4]; int anchor[4]; } D1Job;

inline void dflash_d1_cond_s1_impl(global const float *lrow, global const float *hrow,
        global const ushort *pred, global const ushort *succ, int anchor, global Candidate *out,
        local float *w, local Candidate *s_condc, local float *s_raw, local uint *s_id,
        local uint2 *winners, uint tile) {
    uint i = get_local_id(0), lane = get_sub_group_local_id();
    const Candidate empty = {0, INT_MAX};
    w[i] = bf(pred[(uint)anchor * 256u + i]) * hrow[i];
    const uint base = tile * 1024u;
    Candidate c[4];
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        uint id = base + i + j * 256u;
        c[j] = id < 202048u ? (Candidate){lrow[id], (int)id} : empty;
    }
    // Stage 1: exact unary top-16 of the tile using 32-bit rank_winner (token_key order).
    #pragma unroll 1
    for (uint rank = 0; rank < 16u; ++rank) {
        Candidate t = c[0];
        #pragma unroll
        for (uint j = 1; j < 4u; ++j)
            if (doutranks16(c[j], t)) t = c[j];
        uint id = rank_winner(t.value, t.id, winners);
        if (id != (uint)INT_MAX && t.id == (int)id) {
            s_raw[rank] = t.value;
            s_id[rank] = (uint)t.id;
        }
        #pragma unroll
        for (uint j = 0; j < 4u; ++j)
            if (c[j].id == (int)id) c[j] = empty;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    // 16 subgroups (one per tile winner) score dot(w, succ[cid]) in parallel.
    uint sg = get_sub_group_id();
    uint cid = s_id[sg];
    float sum = 0.f;
    if (cid < 202048u) {
        global const ushort *srow = succ + (size_t)cid * 256u;
        for (uint j = lane; j < 256u; j += 16u)
            sum += w[j] * bf(srow[j]);
    }
    sum = sub_group_reduce_add(sum);
    if (!lane)
        s_condc[sg] = (Candidate){s_raw[sg] + sum, (int)cid};
    barrier(CLK_LOCAL_MEM_FENCE);
    // Sort the tile's 16 conditioned candidates descending by cond_score.
    Candidate t = i < 16u ? s_condc[i] : empty;
    #pragma unroll 1
    for (uint rank = 0; rank < 16u; ++rank) {
        uint id = rank_winner(t.value, t.id, winners);
        if (i < 16u && id != (uint)INT_MAX && t.id == (int)id) {
            out[rank] = t;
            out[16u + rank] = (Candidate){s_raw[i], (int)id};
            t = empty;
        } else if (i == 0u && id == (uint)INT_MAX) {
            out[rank] = empty;
            out[16u + rank] = empty;
        }
    }
}

SIMD16 kernel void dflash_d1_cond_s1(global const float *logits, global const float *hp,
        global const ushort *pred, global const ushort *succ, D1Job job, uint pitch,
        global Candidate *part) {
    local float w[256];
    local Candidate s_condc[16];
    local float s_raw[16];
    local uint s_id[16];
    local uint2 winners[16];
    uint g = get_group_id(0), s = g / 198u, tile = g % 198u;
    uint logit_row, hp_row;
    int anchor;
    if (s == 0u) { logit_row = job.logit_row[0]; hp_row = job.hp_row[0]; anchor = job.anchor[0]; }
    else if (s == 1u) { logit_row = job.logit_row[1]; hp_row = job.hp_row[1]; anchor = job.anchor[1]; }
    else if (s == 2u) { logit_row = job.logit_row[2]; hp_row = job.hp_row[2]; anchor = job.anchor[2]; }
    else { logit_row = job.logit_row[3]; hp_row = job.hp_row[3]; anchor = job.anchor[3]; }
    global Candidate *out = part + ((size_t)s * 198u + tile) * 32u;
    dflash_d1_cond_s1_impl(logits + (size_t)logit_row * pitch, hp + (size_t)hp_row * 256u,
                           pred, succ, anchor, out, w, s_condc, s_raw, s_id, winners, tile);
}

SIMD16 kernel void dflash_d1_cond_s1_round(global const float *logits, global const float *hp,
        global const ushort *pred, global const ushort *succ, global const DeviceRoundState *rs,
        uint pitch, global Candidate *part) {
    local float w[256];
    local Candidate s_condc[16];
    local float s_raw[16];
    local uint s_id[16];
    local uint2 winners[16];
    uint tile = get_group_id(0);
    // record_propose (proj_off=0) holds depth 1 at row 1 of logits/hp/top.
    global Candidate *out = part + (size_t)tile * 32u;
    dflash_d1_cond_s1_impl(logits + (size_t)pitch, hp + 256u, pred, succ, rs->anchor, out,
                           w, s_condc, s_raw, s_id, winners, tile);
}

SIMD16 kernel void dflash_d1_cond_merge(global const Candidate *part, global Candidate *top,
                                       D1Job job) {
    local uint2 winners[16];
    uint s = get_group_id(0), i = get_local_id(0);
    uint top_row;
    if (s == 0u) top_row = job.top_row[0];
    else if (s == 1u) top_row = job.top_row[1];
    else if (s == 2u) top_row = job.top_row[2];
    else top_row = job.top_row[3];
    global const Candidate *tile_part = part + (size_t)s * 198u * 32u;
    global Candidate *dst = top + (size_t)top_row * 16u;
    const Candidate empty = {0, INT_MAX};
    global const Candidate *cond_run = tile_part + i * 32u;
    global const Candidate *raw_run = tile_part + i * 32u + 16u;
    Candidate t = i < 198u ? cond_run[0] : empty;
    uint consumed = 0;
    #pragma unroll 1
    for (uint rank = 0; rank < 16u; ++rank) {
        uint id = rank_winner(t.value, t.id, winners);
        if (i < 198u && id != (uint)INT_MAX && t.id == (int)id) {
            dst[rank] = raw_run[consumed];
            if (++consumed < 16u) t = cond_run[consumed];
            else t = empty;
        } else if (i == 0u && id == (uint)INT_MAX) {
            dst[rank] = empty;
        }
    }
}
