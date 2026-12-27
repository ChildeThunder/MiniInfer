#include "mini_infer/cuda_head.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace mini_infer;
namespace {
using Vec = std::vector<float>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Result { Vec z, p; };

Result run(int m, int k, int n, const Vec& x, const Vec& w, const Vec& bias) {
    CudaStream stream;
    // Cover a full extra tile of rows plus the final partial row of columns.
    const std::size_t count = std::size_t(m) * n;
    const auto padded = count + 16 * (n + 16);
    DeviceBuffer dx(x.size()*sizeof(float)), dw(w.size()*sizeof(float)), db(bias.size()*sizeof(float));
    DeviceBuffer dz(padded*sizeof(float)), dp(padded*sizeof(float));
    Result out{Vec(padded), Vec(padded)};
    const Vec guard(padded, -12345.75f);
    auto copy = [&](void* dst, const void* src, std::size_t bytes, cudaMemcpyKind dir) {
        check_cuda(cudaMemcpyAsync(dst, src, bytes, dir, stream.get()), "test copy");
    };
    copy(dx.data(), x.data(), dx.bytes(), cudaMemcpyHostToDevice);
    copy(dw.data(), w.data(), dw.bytes(), cudaMemcpyHostToDevice);
    copy(db.data(), bias.data(), db.bytes(), cudaMemcpyHostToDevice);
    copy(dz.data(), guard.data(), dz.bytes(), cudaMemcpyHostToDevice);
    copy(dp.data(), guard.data(), dp.bytes(), cudaMemcpyHostToDevice);
    launch_classifier(dx, dw, db, dz, dp, m, k, n, stream.get());
    copy(out.z.data(), dz.data(), dz.bytes(), cudaMemcpyDeviceToHost);
    copy(out.p.data(), dp.data(), dp.bytes(), cudaMemcpyDeviceToHost);
    check_cuda(cudaStreamSynchronize(stream.get()), "classifier execution");
    for (std::size_t i = count; i < padded; ++i)
        require(out.z[i] == guard[i] && out.p[i] == guard[i], "write past active output");
    out.z.resize(count);
    out.p.resize(count);
    return out;
}

void verify(int m, int k, int n, const Vec& x, const Vec& w, const Vec& bias) {
    const auto out = run(m, k, n, x, w, bias);
    double max_z_error = 0, max_p_error = 0;
    std::vector<double> ref(n);
    for (int i = 0; i < m; ++i) {
        for (int c = 0; c < n; ++c) {
            double dot = 0;
            for (int j = 0; j < k; ++j)
                dot += double(x[i*k+j]) * w[c*k+j];
            ref[c] = dot + bias[c];
            const double error = std::abs(out.z[i*n+c] - ref[c]);
            require(error <= 1e-5 + 1e-4 * std::abs(ref[c]), "logit mismatch");
            max_z_error = std::max(max_z_error, error);
        }
        const auto peak = *std::max_element(ref.begin(), ref.end());
        double denom = 0, sum = 0;
        for (double v : ref) denom += std::exp(v - peak);
        for (int c = 0; c < n; ++c) {
            const double expected = std::exp(ref[c] - peak) / denom;
            const float prob = out.p[i*n+c];
            const double error = std::abs(prob - expected);
            require(prob >= 0 && prob <= 1 && error <= 1e-6 + 1e-4 * expected,
                    "probability mismatch");
            max_p_error = std::max(max_p_error, error);
            sum += prob;
        }
        require(std::abs(sum - 1.0) <= 1e-5, "probability row sum");
    }
    std::cout << "M=" << m << " K=" << k << " N=" << n
              << " max_abs_z=" << max_z_error << " max_abs_p=" << max_p_error << '\n';
}

void invalid_inputs() {
    CudaStream s;
    DeviceBuffer x(24), w(48), b(16), z(32), p(32), tiny(4);
    auto reject = [&](int m, int k, int n, DeviceBuffer& a, DeviceBuffer& weights,
                      DeviceBuffer& bias, DeviceBuffer& logits, DeviceBuffer& prob) {
        try {
            launch_classifier(a, weights, bias, logits, prob, m, k, n, s.get());
        } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("expected invalid_argument");
    };
    reject(0,3,4,x,w,b,z,p);
    reject(2,-1,4,x,w,b,z,p);
    reject(2,3,0,x,w,b,z,p);
    reject(65535*16+1,3,4,x,w,b,z,p);
    reject(2,3,4,tiny,w,b,z,p);
    reject(2,3,4,x,tiny,b,z,p);
    reject(2,3,4,x,w,tiny,z,p);
    reject(2,3,4,x,w,b,tiny,p);
    reject(2,3,4,x,w,b,z,tiny);
    reject(2,3,4,x,w,b,z,z);
    reject(2,3,4,x,w,b,w,p);
    reject(2,3,4,x,w,b,z,w);
    std::cout << "12 invalid dimensions/capacities/aliases rejected\n";
}
} // namespace

int main() try {
    invalid_inputs();
    verify(1,3,2,{1,2,3},{1,0,-1,2,1,0},{0.5f,-1});
    verify(1,1,1,{2},{3},{-6});
    verify(3,1,1000,Vec(3),Vec(1000),Vec(1000)); // uniform across all 63 tiles
    verify(2,1,4,{1,-1},{10000,9999,0,-10000},Vec(4));
    auto values = [](int count, int seed) {
        Vec v(count);
        for (int i = 0; i < count; ++i)
            v[i] = ((i*seed + (i/13)*7) % 97 - 48) / 97.f;
        return v;
    };
    auto test = [&](int m, int k, int n) {
        verify(m,k,n,values(m*k,17),values(n*k,23),values(n,31));
    };
    test(3,19,1000);
    test(16,16,16);
    test(17,33,257); // generic operator, independent of TensorRT profile
    test(16,512,1000);
    std::cout << "CUDA classifier correctness and Z/P guard regions PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "CUDA classifier test failed: " << e.what() << '\n';
    return 1;
}
