#include "telemetry/autobrane.hpp"

#if CE_ENABLE_TELEMETRY == 1
#include "core/blake3.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>

namespace ce {
namespace {
// CEAB v1, little-endian u32s: magic, version, concept count, layer count,
// length-prefixed model and labels, then (layer, count, dim, FP32 rows)*,
// followed by BLAKE3-256 of all preceding bytes. No native struct padding.
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);
constexpr uint32_t magic = 0x42414543, version = 1;

void require(bool ok, std::string_view message, ErrorCode code = ErrorCode::ShapeMismatch) {
    if (!ok)
        throw Error::make(code, "Autobrane", message);
}

void validate(const AutobraneBank &bank) {
    require(!bank.layers.empty() && bank.layers.size() <= UINT32_MAX && bank.concept_labels.size() >= 2 &&
                bank.concept_labels.size() <= UINT32_MAX,
            "invalid layer or concept count");
    require(bank.reference_model_id.size() <= UINT32_MAX, "model id too long");
    std::set<std::string_view> labels;
    for (const auto &label : bank.concept_labels)
        require(label.size() <= UINT32_MAX && labels.insert(label).second, "invalid or duplicate concept");
    std::set<uint32_t> ids;
    for (const auto &l : bank.layers) {
        require(ids.insert(l.layer).second, "duplicate layer");
        require(l.count == bank.concept_labels.size() && l.dim && l.dim == bank.layers.front().dim &&
                    uint64_t(l.count) * l.dim == l.vectors.size(),
                "invalid layer shape");
    }
}

struct Reader {
    std::span<const uint8_t> bytes;
    const uint8_t *take(size_t n) {
        require(n <= bytes.size(), "truncated bank", ErrorCode::IntegrityError);
        auto p = bytes.data();
        bytes = bytes.subspan(n);
        return p;
    }
    uint32_t u32() {
        uint32_t x;
        std::memcpy(&x, take(sizeof(x)), sizeof(x));
        return x;
    }
    std::string str() {
        auto n = u32();
        return {reinterpret_cast<const char *>(take(n)), n};
    }
};

using Matrix = std::vector<double>;

double dot(const float *x, const float *y, size_t d) {
    double sum = 0;
    for (size_t i = 0; i < d; ++i)
        sum += double(x[i]) * y[i];
    return sum;
}

double cosine(double xy, double xx, double yy) {
    if (!xx || !yy)
        return double(!xx && !yy);
    // Divide in two steps so xx * yy cannot overflow or underflow double.
    return std::clamp((xy / std::sqrt(xx)) / std::sqrt(yy), -1.0, 1.0);
}

Matrix gram(const AutobraneLayerBank &l) {
    size_t n = l.count;
    Matrix g(n * n);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j)
            g[i * n + j] = g[j * n + i] =
                dot(l.vectors.data() + i * l.dim, l.vectors.data() + j * l.dim, l.dim);
    return g;
}

void center(Matrix &g, size_t n) {
    Matrix means(n);
    for (size_t i = 0; i < n; ++i)
        means[i] = std::accumulate(g.data() + i * n, g.data() + (i + 1) * n, 0.0) / n;
    double grand = std::accumulate(means.begin(), means.end(), 0.0) / n;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j <= i; ++j)
            g[i * n + j] = g[j * n + i] = (g[i * n + j] - means[i]) + (grand - means[j]);
}

// Cyclic symmetric Jacobi. The singular values of the centered activations
// are the square roots of their Gram eigenvalues. Ignore numerical nulls.
double effective_rank(Matrix &g, size_t n) {
    double scale = 0;
    for (size_t i = 0; i < n; ++i)
        scale = std::max(scale, g[i * n + i]);
    if (!scale)
        return 0;
    const double eps = scale * std::numeric_limits<double>::epsilon();
    for (unsigned sweep = 0;; ++sweep) {
        require(sweep < 100, "Jacobi did not converge", ErrorCode::InternalError);
        bool changed = false;
        for (size_t p = 0; p < n; ++p) {
            for (size_t q = p + 1; q < n; ++q) {
                double pq = g[p * n + q];
                if (std::abs(pq) <= eps)
                    continue;
                changed = true;
                double tau = (g[q * n + q] - g[p * n + p]) / (2 * pq);
                double t = std::copysign(1.0, tau) / (std::abs(tau) + std::hypot(1.0, tau));
                double c = 1 / std::sqrt(1 + t * t), s = t * c;
                g[p * n + p] -= t * pq;
                g[q * n + q] += t * pq;
                g[p * n + q] = g[q * n + p] = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (i == p || i == q)
                        continue;
                    double x = g[p * n + i], y = g[q * n + i];
                    g[p * n + i] = g[i * n + p] = c * x - s * y;
                    g[q * n + i] = g[i * n + q] = s * x + c * y;
                }
            }
        }
        if (!changed)
            break;
    }
    double total = 0, entropy = 0;
    for (size_t i = 0; i < n; ++i) {
        double &v = g[i * n + i];
        v = v > eps * n ? std::sqrt(v) : 0;
        total += v;
    }
    if (!total)
        return 0;
    for (size_t i = 0; i < n; ++i) {
        double p = g[i * n + i] / total;
        if (p > 0)
            entropy -= p * std::log(p);
    }
    return std::exp(entropy);
}

LayerDriftMetrics measure(const AutobraneLayerBank &a, const AutobraneLayerBank &b, size_t k) {
    LayerDriftMetrics m;
    m.layer = a.layer;
    for (auto l : {&a, &b})
        m.non_finite_count +=
            std::count_if(l->vectors.begin(), l->vectors.end(), [](float v) { return !std::isfinite(v); });
    if (m.non_finite_count) {
        double nan = std::numeric_limits<double>::quiet_NaN();
        return {a.layer, nan, nan, nan, nan, nan, nan, nan, nan, m.non_finite_count};
    }

    const size_t n = a.count;
    require(n <= Matrix().max_size() / n, "Gram matrix too large", ErrorCode::OutOfMemory);
    Matrix x = gram(a), y = gram(b);
    using Neighbor = std::pair<double, size_t>;
    std::vector<Neighbor> left(n - 1), right(n - 1);
    std::vector<bool> selected(n);
    m.min_cosine_sim = 1;
    for (size_t i = 0; i < n; ++i) {
        double ab = dot(a.vectors.data() + i * a.dim, b.vectors.data() + i * b.dim, a.dim);
        double sim = cosine(ab, x[i * n + i], y[i * n + i]);
        m.mean_cosine_sim += sim;
        m.min_cosine_sim = std::min(m.min_cosine_sim, sim);
        for (size_t j = 0, pos = 0; j < n; ++j) {
            if (i == j)
                continue;
            double u = cosine(x[i * n + j], x[i * n + i], x[j * n + j]);
            double v = cosine(y[i * n + j], y[i * n + i], y[j * n + j]);
            if (i < j) {
                m.delta_ij_mean_abs += std::abs(u - v);
                m.delta_ij_rms += (u - v) * (u - v);
            }
            // Lexicographic order puts the lowest index first on equal cosine.
            left[pos] = {-u, j};
            right[pos++] = {-v, j};
        }
        std::partial_sort(left.begin(), left.begin() + k, left.end());
        std::partial_sort(right.begin(), right.begin() + k, right.end());
        std::fill(selected.begin(), selected.end(), false);
        for (size_t j = 0; j < k; ++j)
            selected[left[j].second] = true;
        for (size_t j = 0; j < k; ++j)
            m.mnn_at_k += selected[right[j].second];
    }
    double pairs = double(n) * (n - 1) / 2;
    m.mean_cosine_sim /= n;
    m.delta_ij_mean_abs /= pairs;
    m.delta_ij_rms = std::sqrt(m.delta_ij_rms / pairs);
    m.mnn_at_k /= double(n) * k;

    center(x, n);
    center(y, n);
    auto max_abs = [](const Matrix &matrix) {
        double scale = 0;
        for (double v : matrix)
            scale = std::max(scale, std::abs(v));
        return scale;
    };
    // Normalize each centered matrix before squaring so extreme finite
    // activations cannot overflow or underflow the Frobenius norms.
    const double sx = max_abs(x), sy = max_abs(y);
    double xx = 0, xy = 0, yy = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        double a = sx ? x[i] / sx : 0.0;
        double b = sy ? y[i] / sy : 0.0;
        xx += a * a;
        xy += a * b;
        yy += b * b;
    }
    m.linear_cka = cosine(xy, xx, yy);
    m.ref_effective_rank = effective_rank(x, n);
    m.cand_effective_rank = effective_rank(y, n);
    return m;
}
} // namespace

Result<void> save_autobrane_bank(const std::filesystem::path &path, const AutobraneBank &bank) try {
    validate(bank);
    std::ofstream file(path, std::ios::binary);
    Blake3Hasher hash;
    auto write = [&](const void *p, size_t n) {
        hash.update({static_cast<const uint8_t *>(p), n});
        file.write(static_cast<const char *>(p), n);
    };
    auto number = [&](uint32_t v) { write(&v, sizeof(v)); };
    auto str = [&](const std::string &s) {
        number(s.size());
        write(s.data(), s.size());
    };
    number(magic);
    number(version);
    number(bank.concept_labels.size());
    number(bank.layers.size());
    str(bank.reference_model_id);
    for (const auto &label : bank.concept_labels)
        str(label);
    for (const auto &l : bank.layers) {
        number(l.layer);
        number(l.count);
        number(l.dim);
        write(l.vectors.data(), l.vectors.size() * sizeof(float));
    }
    auto digest = hash.finalize();
    file.write(reinterpret_cast<const char *>(digest.data()), digest.size());
    file.close();
    require(bool(file), "cannot write bank", ErrorCode::IoError);
    return {};
} catch (const Error &e) {
    return e;
}

Result<AutobraneBank> load_autobrane_bank(const std::filesystem::path &path) try {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    auto len = file.tellg();
    require(len >= 0, "cannot open bank", ErrorCode::IoError);
    Blake3Digest digest;
    require(size_t(len) >= digest.size(), "missing digest", ErrorCode::IntegrityError);
    std::vector<uint8_t> data(size_t(len) - digest.size());
    file.seekg(0);
    file.read(reinterpret_cast<char *>(data.data()), data.size());
    file.read(reinterpret_cast<char *>(digest.data()), digest.size());
    require(file && blake3_hash(data) == digest, "BLAKE3 mismatch", ErrorCode::IntegrityError);
    Reader r{data};
    require(r.u32() == magic, "invalid CEAB magic", ErrorCode::UnsupportedFormat);
    require(r.u32() == version, "unknown CEAB version", ErrorCode::UnsupportedVersion);
    auto count = r.u32(), layers = r.u32();
    AutobraneBank bank;
    bank.reference_model_id = r.str();
    require(count >= 2 && count <= r.bytes.size() / 4, "invalid concept count");
    for (uint32_t i = 0; i < count; ++i)
        bank.concept_labels.push_back(r.str());
    require(layers && layers <= r.bytes.size() / 12, "invalid layer count");
    for (uint32_t i = 0; i < layers; ++i) {
        AutobraneLayerBank l{r.u32(), r.u32(), r.u32(), {}};
        uint64_t elements = uint64_t(l.count) * l.dim;
        require(l.count == count && l.dim && elements <= r.bytes.size() / sizeof(float), "invalid row shape");
        l.vectors.resize(elements);
        auto bytes = elements * sizeof(float);
        std::memcpy(l.vectors.data(), r.take(bytes), bytes);
        bank.layers.push_back(std::move(l));
    }
    require(r.bytes.empty(), "unexpected trailing data", ErrorCode::IntegrityError);
    validate(bank);
    return bank;
} catch (const Error &e) {
    return e;
} catch (const std::bad_alloc &) {
    return Error::make(ErrorCode::OutOfMemory, "Autobrane", "cannot allocate bank");
}

Result<AutobraneReport> compare_against_frozen_bank(const AutobraneBank &ref, const AutobraneBank &candidate,
                                                    uint32_t mnn_k) try {
    validate(ref);
    validate(candidate);
    require(mnn_k > 0, "mNN k must be positive", ErrorCode::InvalidArgument);
    require(ref.concept_labels == candidate.concept_labels && ref.layers.size() == candidate.layers.size(),
            "mismatched concepts or layer count");
    AutobraneReport report;
    report.mnn_k = std::min(mnn_k, ref.layers.front().count - 1);
    for (const auto &l : ref.layers) {
        auto it = std::find_if(candidate.layers.begin(), candidate.layers.end(),
                               [&](const auto &c) { return c.layer == l.layer; });
        require(it != candidate.layers.end() && l.dim == it->dim, "mismatched layer or width");
        report.layers.push_back(measure(l, *it, report.mnn_k));
    }
    return report;
} catch (const Error &e) {
    return e;
} catch (const std::bad_alloc &) {
    return Error::make(ErrorCode::OutOfMemory, "Autobrane", "cannot allocate comparison");
}

std::string autobrane_report_to_json(const AutobraneReport &report) {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << R"({"mnn_k":)" << report.mnn_k << R"(,"layers":[)";
    auto field = [&](const char *name, double value) {
        out << ",\"" << name << "\":";
        if (std::isfinite(value))
            out << value;
        else
            out << "null";
    };
    bool first = true;
    for (const auto &m : report.layers) {
        if (!first)
            out << ',';
        first = false;
        out << R"({"layer":)" << m.layer;
        field("delta_ij_mean_abs", m.delta_ij_mean_abs);
        field("delta_ij_rms", m.delta_ij_rms);
        field("mnn_at_k", m.mnn_at_k);
        field("linear_cka", m.linear_cka);
        field("ref_effective_rank", m.ref_effective_rank);
        field("cand_effective_rank", m.cand_effective_rank);
        field("mean_cosine_sim", m.mean_cosine_sim);
        field("min_cosine_sim", m.min_cosine_sim);
        out << R"(,"non_finite_count":)" << m.non_finite_count << '}';
    }
    out << "]}";
    return out.str();
}
} // namespace ce
#endif
