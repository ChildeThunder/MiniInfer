#include "request_queue.hpp"
#include <chrono>
#include <iostream>
#include <thread>

using namespace mini_infer;
using namespace std::chrono_literals;

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("request queue check failed");
}
}

int main() try {
    // No GPU or dispatcher: hold both queue positions deterministically.
    detail::RequestQueue queue(AsyncOptions{});
    Tensor input{{1}, {10}};
    auto a = queue.push(input);
    input.data[0] = 20;
    auto b = queue.push(input);
    const auto start = std::chrono::steady_clock::now();
    try {
        (void)queue.push(input);
        throw std::runtime_error("full queue accepted request");
    } catch (const QueueTimeout&) {}
    auto elapsed = std::chrono::steady_clock::now() - start;
    require(elapsed >= 5ms);
    std::cout << "full queue timeout " << std::chrono::duration<double,std::milli>(elapsed).count()
              << " ms PASS\n";

    auto first = queue.pop(), second = queue.pop();
    require(first && second && !queue.pop());
    second->result.set_value(std::move(second->input));
    require(b.get().data[0] == 20 && a.wait_for(0ms) == std::future_status::timeout);
    first->result.set_value(std::move(first->input));
    require(a.get().data[0] == 10);
    std::cout << "snapshot, FIFO dequeue, reverse completion PASS\n";

    for (bool close : {false,true}) {
        detail::RequestQueue one({1,1,3s});
        auto old = one.push(input);
        std::promise<void> entered;
        auto go = entered.get_future();
        auto producer = std::async(std::launch::async, [&] {
            entered.set_value();
            return one.push(input);
        });
        go.get();
        require(producer.wait_for(10ms) == std::future_status::timeout);
        if (close) one.close();
        else one.pop()->result.set_value(input);
        require(producer.wait_for(1s) == std::future_status::ready);
        if (close) {
            try {
                (void)producer.get();
                throw std::runtime_error("closed queue accepted a waiting producer");
            } catch (const QueueClosed&) {}
            one.pop()->result.set_value(input);
        } else {
            auto next = producer.get();
            one.pop()->result.set_value(input);
            require(next.get().data == input.data);
            one.close();
        }
        require(old.get().data == input.data && one.drained());
    }
    std::cout << "wake on dequeue and close PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
