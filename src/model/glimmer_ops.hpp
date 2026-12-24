#pragma once

#include "ce/quant_backend.hpp"
#include "core/scratch.hpp"
#include "xpu/ze_device.hpp"

namespace ce {
// Device pointers, canonical Glimmer widths. Record on a borrowed in-order
// list. One recorder per thread. All modules/kernels are created up front.
class GlimmerOps {
    using List = ze::ze_command_list_handle_t;
    using BF = uint16_t;
    using Half = uint16_t;

  public:
    explicit GlimmerOps(std::shared_ptr<ze::ZeContext>);
    ~GlimmerOps();

    void embed_gather_bf16(List, uint32_t rows, const BF *table, const int32_t *ids, BF *out,
                           bool apply_embed_norm, uint32_t vocab = 202048);
    void embed_gather_qat_g256(List, uint32_t rows, const uint8_t *codes, const Half *scale,
                               const Half *offset, const int32_t *ids, BF *out, bool apply_embed_norm,
                               uint32_t vocab = 202048);
    void rmsnorm_scaleless(List, uint32_t rows, const BF *x, BF *out, uint32_t width);
    // Pass FP32 1+w for centered sites and raw w for FinalNorm.
    void rmsnorm_weighted(List, uint32_t rows, const BF *x, const float *weight, BF *out, NormSite);
    void rmsnorm_weighted_qat(List, const BF *x, const float *weight, const RotatedAct &out, NormSite);
    void add_residual_bf16(List, uint32_t rows, BF *residual, const BF *x);
    void post_norm_res_pre_norm(List, uint32_t rows, const float *x, BF *residual, const float *post,
                                const float *pre, BF *out);
    // Bind outputs with QatLinearBackend::bind_input or Exl3LinearBackend::bind_input.
    void post_norm_res_pre_norm_qat(List, const float *x, BF *residual, const float *post, const float *pre,
                                    const RotatedAct &out);
    // A null mask skips unrotation. Otherwise supply four words, set bit = -1.
    // Pitches are in FP32 elements. Fused QAT matrices interleave the input
    // projections by row. Attention and both BF16 outputs are always dense.
    void attn_gate_apply(List, uint32_t rows, const float *attn, const float *gate, const uint32_t *mask,
                         BF *out, uint32_t gate_pitch = 4096);
    void attn_gate_qat_prequant(List, const float *attn, const float *gate, const uint32_t *mask,
                                const RotatedAct &out, uint32_t gate_pitch = 4096);
    void swiglu_bf16(List, uint32_t rows, const float *gate, const float *up, BF *out,
                     uint32_t pitch = 19968);
    void swiglu_qat_prequant(List, const float *gate, const float *up, const RotatedAct &out,
                              uint32_t pitch = 19968);
    // Wide QAT prefill (m > batch) fused seam + prequant; bit-identical to the
    // BF16 seam followed by standalone qat_quant_g256_prefill.
    void attn_gate_qat_prequant_prefill(List, const float *attn, const float *gate,
                                       const RotatedAct &out, uint32_t gate_pitch = 4096);
    void swiglu_qat_prequant_prefill(List, const float *gate, const float *up, const RotatedAct &out,
                                    uint32_t pitch = 19968);
    void norm_rot_in_a8(List, const BF *x, const float *pre, const Half *suh, RotatedAct &out);
    void rot_out_swiglu_rot_in_a8(List, const float *gate, const float *up, const Half *svh_g,
                                  const Half *svh_u, const Half *suh_down, RotatedAct &out);
    void bf16_linear(List, uint32_t rows, const BF *x, const BF *weight, float *out, uint32_t k,
                     uint32_t pitch, uint32_t columns);
    void logit_softcap_fp32(List, uint32_t rows, const float *logits, float *out, uint32_t pitch = 202048);
    // partial and out correspond to ScratchPlanner::head. Rank zero is argmax.
    void logit_softcap_topk64(List, uint32_t rows, const float *logits, TopToken *partial, TopToken *out,
                              uint32_t vocab = 202048, uint32_t pitch = 202048);
    // Greedy rank 1 only; writes out[row*64+0] keeping the 64-stride TopToken slot.
    void logit_softcap_top1(List, uint32_t rows, const float *logits, TopToken *partial, TopToken *out,
                            uint32_t vocab = 202048, uint32_t pitch = 202048);
    // Certified N1 top-64: exact same `out` as logit_softcap_topk64, 5-entry first pass + repair.
    void logit_softcap_topk64_cert(List, uint32_t rows, const float *logits, TopToken *partial,
                                   TopToken *out, uint32_t vocab = 202048, uint32_t pitch = 202048);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace ce
