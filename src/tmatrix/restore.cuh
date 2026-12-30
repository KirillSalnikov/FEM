#pragma once
#include "solve.cuh"

namespace eik::tm {
// FEM-T1's one-line header contains only numbers and literal ASCII tags.
// Recognize the format emitted by save(), never guess a different layout.
class Stored {
    std::map<std::string, std::string> fields;
    [[noreturn]] static void bad() { throw std::runtime_error("invalid FEM-T1 header or dimensions"); }
    static void require(bool test) {
        if (!test) bad();
    }
    const std::string& field(const char* key) const {
        auto it = fields.find(key);
        if (it == fields.end()) bad();
        return it->second;
    }

  public:
    int bytes = 0;
    explicit Stored(std::istream& in) {
        char line[8192];
        if (!in.getline(line, sizeof(line)) || in.eof()) bad();
        std::string h(line);
        require(h.size() + 1 == size_t(in.gcount()));
        size_t pos = 0;
        auto get = [&](char c) {
            require(pos < h.size() && h[pos] == c);
            ++pos;
        };
        auto token = [&]() {
            size_t begin = pos;
            while (pos < h.size() && ((h[pos] >= 'a' && h[pos] <= 'z') || (h[pos] >= 'A' && h[pos] <= 'Z') ||
                                      (h[pos] >= '0' && h[pos] <= '9') || h[pos] == '_' || h[pos] == '-' ||
                                      h[pos] == '+' || h[pos] == '.'))
                ++pos;
            require(pos > begin);
            return h.substr(begin, pos - begin);
        };
        get('{');
        for (;;) {
            get('"');
            auto key = token();
            get('"');
            get(':');
            require(pos < h.size());
            bool quoted = h[pos] == '"';
            if (quoted) get('"');
            auto value = token();
            if (quoted) {
                get('"');
                value = '"' + value + '"';
            } else
                number(value);
            require(fields.emplace(key, value).second);
            require(pos < h.size());
            if (h[pos] == '}') break;
            get(',');
        }
        get('}');
        require(pos == h.size() && field("format") == "\"FEM-T1\"");
        bytes = integer(field("coefficient_bytes"), 8, 16);
        require(bytes == 8 || bytes == 16);
    }
    Plan setup(Config& c, uintmax_t len) const {
        c.sizes.assign(1, number(field("ka")));
        c.lambda = number(field("wavelength_um"));
        c.n = number(field("index"));
        c.kappa = fields.count("kappa") ? number(field("kappa")) : 0.;
        require(c.kappa >= 0. && std::isfinite(c.kappa * c.kappa * c.kappa * c.kappa));
        if (c.kappa > 0.) {
            const auto& mode = field("absorption");
            require(mode == "\"centroid\"" || mode == "\"integrated\"");
            c.centroidAbsorption = mode == "\"centroid\"";
        }
        require(c.sizes.front() > 0 && c.lambda > 0 && c.n > 0);
        c.tm.lin = integer(field("lin"), 1, 2048);
        c.tm.lout = integer(field("lout"), 1, 512);
        c.tm.nt = integer(field("nt"), 1, 1000000);
        c.tm.nphi = integer(field("nphi"), 1, 1000000);
        c.tm.nout = integer(field("nout"), 1, 1000000);
        c.mixed = !c.cpu && (c.precision == "mixed" || (c.precision == "auto" && bytes == 8));
        int rot = integer(field("rotations"), 1, 64);
        bool h = integer(field("horizontal"), 0, 1), v = integer(field("vertical"), 0, 1);
        c.domain.mirror = h || v;
        Plan plan(c, 1., rot, h, v);
        plan.check(true);
        size_t bands = size_t(plan.bandCount), ids = size(plan.rin), coeff = size_t(plan.count) * bytes;
        require(number(field("bands")) == bands && number(field("ids")) == ids &&
                number(field("stored_coefficients")) == plan.count && number(field("value_bytes")) == coeff &&
                number(field("incidences")) == int64_t(plan.ni) * plan.ph &&
                number(field("detectors")) == 2LL * plan.no * plan.no &&
                number(field("mean_bands")) == plan.channels() && number(field("mean_polar")) == plan.polar);
        require(len == bands * sizeof(Band) + ids * sizeof(int) + coeff);
        return plan;
    }
};
// Reconstruct all index arrays from the verified orders and symmetry. Compare
// them in chunks so no offset from the file is used for device addressing.
template <class T> void match(std::istream& in, const std::vector<T>& expected) {
    size_t n = expected.size() * sizeof(T);
    auto src = reinterpret_cast<const char*>(expected.data());
    std::vector<char> buf(std::min<size_t>(1 << 20, n));
    for (size_t pos = 0; pos < n;) {
        size_t count = std::min(n - pos, buf.size());
        if (!in.read(buf.data(), count) || std::memcmp(src + pos, buf.data(), count))
            throw std::runtime_error("invalid FEM-T1 band or mode index");
        pos += count;
    }
}
// Read the packed coefficients once. In particular do not promote the
// whole matrix on the host just to copy it back to a float device buffer.
template <class T, class S> struct CheckedCast {
    const Complex<S>* src;
    Complex<T>* dst;
    int* invalid;
    T limit;
    EHD void operator()(int i) const {
        auto a = src[i];
        if (!(fabs(a.r) <= limit && fabs(a.i) <= limit)) {
            add(invalid);
            return;
        }
        if constexpr (!std::is_same_v<T, S>) dst[i] = {T(a.r), T(a.i)};
    }
};
template <class T, class S> void readBlocks(std::istream& in, Matrix<T>& m) {
    constexpr bool convert = !std::is_same_v<T, S>;
    auto& d = m.device;
    int block = std::min(1 << 19, m.value.size);
    std::vector<Complex<S>> disk(!d.cpu || convert ? block : 0);
    Buffer<Complex<S>> input(d, !d.cpu && convert ? block : 0);
    Buffer<int> invalid(d, 1);
    invalid.clear();
    for (int pos = 0; pos < m.value.size;) {
        int n = std::min(block, m.value.size - pos);
        auto dst = m.value.p + pos;
        auto src = disk.data();
        if constexpr (!convert)
            if (d.cpu) src = dst;
        if (!in.read(reinterpret_cast<char*>(src), n * sizeof(Complex<S>)))
            throw std::runtime_error("truncated FEM-T1 matrix");
#ifdef __CUDACC__
        if (!d.cpu) {
            auto tmp = input.p;
            if constexpr (!convert) tmp = dst;
            CUDA_OK(cudaMemcpy(tmp, src, n * sizeof(Complex<S>), cudaMemcpyHostToDevice));
            src = tmp;
        }
#endif
        d.run(n, CheckedCast<T, S>{src, dst, invalid.p, std::numeric_limits<T>::max()});
        pos += n;
    }
    if (invalid.one()) throw std::runtime_error("nonfinite or unrepresentable FEM-T1 coefficient");
    if (in.peek() != std::char_traits<char>::eof()) throw std::runtime_error("trailing FEM-T1 payload");
}
template <class T, class Output>
int replay(std::istream& in, const Config& c, const Plan& plan, int bytes, Clock::time_point start) {
    Device d(c.cpu);
    Output out(c);
    auto init = ms(start);
    auto read = Clock::now();
    Matrix<T> m(d, plan);
    match(in, m.layout.bands);
    match(in, m.layout.columns);
    if (bytes == 8)
        readBlocks<T, float>(in, m);
    else
        readBlocks<T, double>(in, m);
    d.sync();
    double readMs = ms(read);
    Timing t;
    average(m, c, t, out.sums);
    out.write();
    std::cout << std::setprecision(17) << "{\"backend\":\"" << (d.cpu ? "cpu" : "cuda")
              << "\",\"format\":\"FEM-T1\",";
    plan.report(std::cout);
    if (c.kappa > 0.)
        std::cout << ",\"absorption\":\"" << (c.centroidAbsorption ? "centroid" : "integrated") << "\"";
    std::cout << ",\"loaded\":1,\"constructed\":0,\"averaged\":1,\"saved\":0,\"ka\":" << c.sizes.front()
              << ",\"wavelength_um\":" << c.lambda << ",\"index\":" << c.n << ",\"kappa\":" << c.kappa
              << ",\"coefficient_bytes\":" << bytes << ",\"working_coefficient_bytes\":" << sizeof(Complex<T>)
              << ",\"dimensionless\":" << int(c.dimensionless) << ",\"theta_points\":" << c.theta.size()
              << ",\"mean_slab\":" << t.meanSlab << ",\"peak_buffers_MiB\":" << double(d.peak) / 1048576.
              << ",\"startup_ms\":" << init << ",\"load_ms\":" << readMs << ",\"mean_ms\":" << t.mean
              << ",\"total_ms\":" << ms(start) << "}\n";
    return 0;
}
template <class Output> int reaverage(Config c, Clock::time_point start) {
    namespace fs = std::filesystem;
    int one = 1;
    if (*reinterpret_cast<char*>(&one) != 1) throw std::runtime_error("FEM-T1 requires little endian");
    auto path = c.tm.source;
    if (!fs::is_regular_file(path)) throw std::invalid_argument("T-matrix file not found");
    if (fs::exists(c.output) && fs::equivalent(path, c.output))
        throw std::invalid_argument("CSV cannot replace its source T-matrix");
    std::ifstream in(path, std::ios::binary);
    Stored source(in);
    auto len = fs::file_size(path);
    auto offset = static_cast<uintmax_t>(in.tellg());
    if (len < offset) throw std::runtime_error("incomplete FEM-T1 header");
    Plan plan = source.setup(c, len - offset);
    if (c.mixed) return replay<float, Output>(in, c, plan, source.bytes, start);
    return replay<double, Output>(in, c, plan, source.bytes, start);
}
} // namespace eik::tm
