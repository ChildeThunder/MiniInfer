#include "mini_infer/tensor.hpp"
#include <iostream>
#include <limits>
#include <stdexcept>
using namespace mini_infer;
void require(bool ok) { if (!ok) throw std::runtime_error("Test assertion failed"); }
template<class E, class F> void expect_error(F f) {
    try { f(); } catch (const E&) { return; }
    throw std::runtime_error("Expected error not raised");
}
int main() {
    require(tensor_numel({1,3,224,224}) == 150528);
    require(tensor_numel({1,1000}) == 1000);
    require(tensor_numel({4,128,768}) == 393216);
    require(tensor_numel({}) == 1);
    require(tensor_bytes({1,3,224,224}) == 602112);
    expect_error<std::invalid_argument>([] { tensor_numel({-1,3}); });
    expect_error<std::invalid_argument>([] { tensor_numel({1,0}); });
    expect_error<std::overflow_error>([] { tensor_numel({std::numeric_limits<std::int64_t>::max(), 3}); });
    expect_error<std::overflow_error>([] { tensor_bytes({std::numeric_limits<std::int64_t>::max()}); });
    TensorDesc desc{"input", {-1,3,224,224}, DType::Float32, IOMode::Input, BatchProfile{1,4,16}};
    require(desc.accepts({1,3,224,224}) && desc.accepts({16,3,224,224}));
    require(!desc.accepts({0,3,224,224}) && !desc.accepts({17,3,224,224}));
    require(!desc.accepts({-1,3,224,224}) && !desc.accepts({2,1,224,224}));
    require(!desc.accepts({}) && !desc.accepts({2,3,224}));
    expect_error<std::invalid_argument>([&] { tensor_bytes(desc.shape); });
    TensorDesc fixed{"x", {1,3}, DType::Float32, IOMode::Input};
    require(fixed.accepts({1,3}) && !fixed.accepts({2,3}));
    std::cout << "Tensor tests PASS\n";
}
