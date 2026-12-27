#include <future>
#include <iostream>
#include <stdexcept>
using namespace std::chrono_literals;

int score(int x) {
    if (x < 0) throw std::invalid_argument("bad input");
    return x * 2;
}

int main() {
    // A function task. get_future() alone doesn't run the function.
    std::packaged_task<int(int)> task(score);
    auto f = task.get_future();
    if (f.wait_for(0ms) != std::future_status::timeout) return 1;
    task(21);
    auto value = f.get();
    if (value != 42) return 2;
    std::cout << "packaged_task returned " << value << '\n';

    // A manual completion. Submission and completion can be separate events.
    std::promise<int> completion;
    auto result = completion.get_future();
    try {
        completion.set_value(score(21));
    } catch (...) {
        completion.set_exception(std::current_exception());
    }
    if (result.get() != value) return 3;
    std::cout << "promise delivered " << value << '\n';

    std::packaged_task<int(int)> bad(score);
    auto failure = bad.get_future();
    bad(-1); // score's exception is stored automatically.
    try {
        (void)failure.get();
        return 4;
    } catch (const std::invalid_argument& e) {
        std::cout << "packaged_task: get rethrew " << e.what() << '\n';
    }
}
