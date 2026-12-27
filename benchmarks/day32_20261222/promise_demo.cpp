// C++17, CPU only. Explicit completion order, independent of thread scheduling.
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
using namespace std::chrono_literals;

int main() {
    std::promise<int> pA, pB;
    auto fA = pA.get_future();
    auto fB = pB.get_future();

    pB.set_value(202); // B completes first.
    if (fB.wait_for(0ms) != std::future_status::ready ||
        fA.wait_for(0ms) != std::future_status::timeout) return 1;
    std::cout << "B completed first: B ready, A pending\n";

    pA.set_value(101);
    const int a = fA.get(), b = fB.get();
    if (a != 101 || b != 202 || fA.valid() || fB.valid()) return 2;
    std::cout << "Read A then B: A=" << a << " B=" << b << "\n";

    std::promise<int> pC;
    auto fC = pC.get_future();
    try {
        throw std::runtime_error("simulated inference failure");
    } catch (...) {
        pC.set_exception(std::current_exception());
    }
    try {
        (void)fC.get();
        return 3;
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()) != "simulated inference failure") return 4;
        std::cout << "C.get() caught: " << e.what() << "\n";
    }
    std::cout << "Promise and future PASS\n";
}
