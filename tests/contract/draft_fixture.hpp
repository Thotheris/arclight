#pragma once
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <unistd.h>

namespace ce::contract {
// A sparse all-zero BF16 draft exercises the real loader, packers and all
// five layers without bundling a checkpoint or storing 5 GiB of weights.
struct DraftFixture {
    std::filesystem::path root;
    DraftFixture() {
        auto name = (std::filesystem::temp_directory_path() / "ce-draft-XXXXXX").string();
        if (!mkdtemp(name.data()))
            throw std::runtime_error("draft fixture directory");
        root = name;
        std::ofstream(root / "config.json") << R"({
            "architectures":["DFlash2DraftModel"],"hidden_size":6656,"intermediate_size":19968,
            "num_hidden_layers":5,"vocab_size":202048,"num_attention_heads":32,"head_dim":128,
            "num_key_value_heads":8,"is_causal":false,"sliding_window":2048,"use_sliding_window":true,
            "rope_parameters":{"rope_theta":500000},"rms_norm_eps":1e-5,"hidden_act":"silu",
            "dflash_config":{"conv_group_size":16,"conv_kernel_size":2,"selector_rank":256,
            "block_size":16,"selector_top_k":16,"mask_token_id":201818,"target_layer_ids":[1,13,25,37,49]}})";
        std::ostringstream json;
        uint64_t bytes = 0;
        auto tensor = [&](const std::string &key, std::initializer_list<unsigned> dims) {
            json << (bytes ? ',' : '{') << '"' << key << R"(":{"dtype":"BF16","shape":[)";
            uint64_t n = 2;
            for (auto i = dims.begin(); i != dims.end(); ++i) {
                if (i != dims.begin())
                    json << ',';
                json << *i;
                n *= *i;
            }
            json << R"(],"data_offsets":[)" << bytes << ',' << bytes + n << "]}";
            bytes += n;
        };
        constexpr unsigned h = 6656;
        tensor("norm.weight", {h});
        tensor("hidden_norm.weight", {h});
        tensor("fc.weight", {h, 5 * h});
        tensor("candidate_selector.hidden_projection.weight", {256, h});
        tensor("candidate_selector.predecessor_codebook", {202048, 256});
        tensor("candidate_selector.successor_codebook", {202048, 256});
        for (unsigned i = 0; i < 5; ++i) {
            auto l = "layers." + std::to_string(i) + ".";
            auto a = l + "self_attn.";
            tensor(l + "input_layernorm.weight", {h});
            tensor(l + "post_attention_layernorm.weight", {h});
            tensor(a + "q_norm.weight", {128});
            tensor(a + "k_norm.weight", {128});
            tensor(a + "q_proj.weight", {4096, h});
            tensor(a + "k_proj.weight", {1024, h});
            tensor(a + "v_proj.weight", {1024, h});
            tensor(a + "o_proj.weight", {h, 4096});
            tensor(l + "mlp.gate_proj.weight", {19968, h});
            tensor(l + "mlp.up_proj.weight", {19968, h});
            tensor(l + "mlp.down_proj.weight", {h, 19968});
            for (auto c : {"attention_conv.", "mlp_conv."}) {
                tensor(l + c + "base_kernel", {2, 2, h});
                tensor(l + c + "kernel_projection.weight", {h / 4, h});
            }
        }
        json << '}';
        const auto header = json.str();
        uint64_t size = header.size();
        std::ofstream out(root / "model.safetensors", std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.write(reinterpret_cast<const char *>(&size), sizeof(size));
        out << header;
        out.seekp(bytes - 1, std::ios::cur);
        out.put(0);
    }
    ~DraftFixture() {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
    DraftFixture(const DraftFixture &) = delete;
};
} // namespace ce::contract
