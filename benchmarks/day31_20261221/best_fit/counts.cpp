// Exercise the real pool and the same aliasing constructor as infer_view(), without TensorRT.
#include "buffer_pool.hpp"
#include <iostream>
#include <memory>
#include <stdexcept>
using namespace mini_infer;
int main() {
    detail::BufferPool pool(HostMemory::Pinned);
    auto borrow = [&] {
        auto checkout = pool.acquire(602112, 4000);
        return std::shared_ptr<const float>(checkout.slot, checkout.slot->host_output.data());
    };
    auto resultA = borrow();
    std::weak_ptr<const float> observe = resultA; // Does not add a strong reference.
    auto check = [&](const char* stage, long expected) {
        std::cout << stage << " SlotA.use_count=" << observe.use_count() << '\n';
        if (observe.use_count() != expected) throw std::runtime_error(stage);
    };
    check("pool+A", 2);
    auto resultA_copy = resultA;
    check("pool+A+copy", 3);
    auto resultB = borrow();
    resultA.reset();
    check("pool+copy", 2);
    try {
        (void)borrow();
        throw std::runtime_error("C unexpectedly succeeded");
    } catch (const BufferPoolExhausted&) {
        std::cout << "C busy PASS\n";
    }
    resultA_copy.reset();
    check("pool", 1);
    auto resultC = borrow();
    check("pool+C", 2);
    if (observe.owner_before(resultC) || resultC.owner_before(observe))
        throw std::runtime_error("C got wrong slot");
    std::cout << "C reuses Slot A PASS\n";
    resultC.reset();
    resultB.reset();
    if (pool.acquire(602112, 4000).needs_binding)
        throw std::runtime_error("Equal capacity caused needless binding");
    std::cout << "Equal capacities keep binding PASS\n";
}
