#include "spec_round.clh"
#pragma OPENCL FP_CONTRACT OFF

typedef struct {
    int token_ids[32];
    uint pos, m, tree_mode, split_k;
    uchar depths[32];
    char parent[32];
    uint anc_mask[32];
} StepState;

inline void add_row(global StepState *st, uint i, uint p, int token) {
    st->parent[i]=p;
    st->token_ids[i]=token;
    st->depths[i]=st->depths[p]+1;
    st->anc_mask[i]=st->anc_mask[p] | (1u<<i);
}

// Mirror SuffixCache::merge. The explicit DFS stack lives in SLM to
// avoid dynamic indexing of private arrays (scratch spills).
SIMD16 kernel void dflash_tree_to_step_state(global const int *plan,
        global const DeviceRoundState *rs, global StepState *st) {
    local uint old[32], row[32], next[32];
    if (get_local_id(0)) return;
    uint m=rs->m;
    st->pos=(uint)rs->pos;
    st->m=m;
    st->tree_mode=1;
    st->split_k=rs->split_k;
    for (uint i=0;i<32;++i) {
        st->token_ids[i]=0;
        st->parent[i]=i ? 0 : -1;
        st->depths[i]=0;
        st->anc_mask[i]=1u | (1u<<i);
    }
    if (plan[0]==-2) return;

    uint count=min(rs->copy_count,min(15u,m-1)), shared=0, parent=0, protect=1;
    while (shared<count) {
        uint i=parent+1;
        while (i<m && (plan[i]!=(int)parent || plan[32+i]!=rs->copy_tokens[shared])) ++i;
        if (i==m) break;
        parent=i;
        protect|=1u<<i;
        ++shared;
    }
    if (shared==count) {
        for (uint i=0;i<m;++i) {
            st->parent[i]=plan[i];
            st->token_ids[i]=plan[32+i];
            st->depths[i]=plan[64+i];
            st->anc_mask[i]=plan[96+i];
        }
        return;
    }
    uint left=count-shared, drop=0;
    for (uint i=m-1;left;--i) {
        if (!(protect & (1u<<i))) {
            drop|=1u<<i;
            --left;
        }
    }
    st->token_ids[0]=plan[32];
    uint depth=0, size=1;
    old[0]=row[0]=0;
    next[0]=1;
    for (;;) {
        uint p=old[depth], r=row[depth], i=next[depth];
        while (i<m && (plan[i]!=(int)p || (drop & (1u<<i)))) ++i;
        if (i<m) {
            next[depth++]=i+1;
            old[depth]=i;
            row[depth]=size;
            next[depth]=i+1;
            add_row(st,size++,r,plan[32+i]);
        } else {
            if (p==parent) {
                for (uint j=shared;j<count;++j) {
                    add_row(st,size,r,rs->copy_tokens[j]);
                    r=size++;
                }
            }
            if (!depth) break;
            --depth;
        }
    }
}

// One SIMD16 subgroup. Preserve the CPU's ordered FP64 nucleus sums and
// use vocabulary IDs (never top-k ranks) for both RNG and score ties.
SIMD16 kernel void dflash_verify_tree(global const StepState *st, global const int *plan,
        global const Candidate *top, global const DeviceRoundState *rs, global DeviceRoundResult *out) {
    local double logits[64], probs[64];
    local int ids[64];
    uint lane=get_local_id(0), node=0, keep=0, eos=0, err=plan[0]==-2 ? 2 : 0;
    if (!lane) {
        for (uint i=0;i<32;++i) {
            out->path[i]=0;
            out->emitted[i]=0;
        }
    }
    while (!err) {
        global const Candidate *row=top+node*64;
        int token=row[0].id;
        if (rs->temperature>0) {
            uint k=rs->top_k;
            int bad=0;
            for (uint i=lane;i<k;i+=16) {
                Candidate c=row[i];
                bad |= isnan(c.value);
                logits[i]=(double)c.value/(double)rs->temperature;
                ids[i]=c.id;
            }
            if (sub_group_any(bad)) { err=1; break; }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (rs->top_p<1.0) {
                if (!lane) {
                    // The head already ranks candidates. Repair any reversed ties.
                    for (uint i=1;i<k;++i) {
                        int id=ids[i];
                        uint j=i;
                        while (j && logits[j-1]==logits[i] && ids[j-1]>id) {
                            ids[j]=ids[j-1];
                            --j;
                        }
                        ids[j]=id;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                for (uint i=lane;i<k;i+=16) probs[i]=exp(logits[i]-logits[0]);
                barrier(CLK_LOCAL_MEM_FENCE);
                if (!lane) {
                    double sum=0.0, cum=0.0;
                    for (uint i=0;i<k;++i) sum+=probs[i];
                    uint n=0;
                    do { cum+=probs[n++]; } while (n<k && cum<rs->top_p*sum);
                    k=n;
                }
                k=sub_group_broadcast(k,0u);
            }
            double best=-INFINITY;
            int id=INT_MAX;
            for (uint i=lane;i<k;i+=16) {
                double u=uniform01(rs->seed,rs->request_id,rs->pos+keep+1,ids[i]);
                double score=logits[i]-log(-log(u));
                if (score>best || (score==best && ids[i]<id)) {
                    best=score;
                    id=ids[i];
                }
            }
            double mx=sub_group_reduce_max(best);
            token=sub_group_reduce_min(best==mx ? id : INT_MAX);
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (!lane) {
            out->path[keep]=node;
            out->emitted[keep]=token;
        }
        ++keep;
        eos=token==200001 || token==200008;
        if (eos || keep>=rs->remaining) break;
        uint child=node+1;
        if (!lane)
            while (child<st->m && (st->parent[child]!=(int)node || st->token_ids[child]!=token)) ++child;
        child=sub_group_broadcast(child,0u);
        if (child==st->m) break;
        node=child;
    }
    if (!lane) {
        out->keep=err ? 0 : keep;
        out->eos=err ? 0 : eos;
        out->err=err;
        out->needs_compact=!err && keep && node!=keep-1;
    }
}

// Each lane walks disjoint words in path order. Increasing source indices
// cannot be overwritten by an earlier destination, including at SWA wrap.
SIMD16 kernel void kv_compact_all(global const ulong *layer_ptrs, global const DeviceRoundState *rs,
        global const DeviceRoundResult *rr, uint global_slot_words) {
    if (!rr->needs_compact) return;
    uint layer=get_group_id(0), lane=get_local_id(0), sliding=layer%4!=3;
    uint words=sliding ? 256u : global_slot_words, pos=(uint)rs->pos;
    global uint *kv=(global uint *)(uintptr_t)layer_ptrs[layer];
    for (uint r=0;r<rr->keep;++r) {
        uint from=pos+rr->path[r], to=pos+r;
        if (sliding) { from%=2080; to%=2080; }
        for (uint j=lane;j<words;j+=16) kv[to*words+j]=kv[from*words+j];
    }
}
