#pragma once
#include <cuda_runtime_api.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <system_error>

namespace mini_infer::detail {
// 用对象的生存期管理 Linux 文件描述符。禁止复制，防止同一描述符被关闭两次。
class File {
public:
    explicit File(int fd) : fd_(fd) {
        if (fd < 0) throw std::system_error(errno, std::generic_category(), "create descriptor");
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() { ::close(fd_); }
    int get() const { return fd_; }
private:
    int fd_;
};

// 每个信号对应一个 eventfd，调度线程用 epoll 同时等它们。编号 0 用于新请求或关闭，
// 编号 1、2 等分别表示执行单元 0、1 等有完成通知。信号只负责唤醒，结果由请求自己保存。
class Signal {
public:
    Signal(int epoll_fd, uint32_t tag) : fd_(eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) {
        epoll_event ev{};
        ev.events = EPOLLIN;
        ev.data.u32 = tag;
        if (epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fd_.get(), &ev) < 0)
            throw std::system_error(errno, std::generic_category(), "epoll_ctl");
    }
    void wake() const noexcept {
        // EAGAIN 表示计数器已满，此时 fd 已经可读。
        while (eventfd_write(fd_.get(), 1) < 0 && errno == EINTR) {}
    }
    bool consume() const {
        // 一次读取可以合并多次唤醒。收到通知后还要检查队列或执行单元的实际状态。
        eventfd_t count;
        while (eventfd_read(fd_.get(), &count) < 0) {
            if (errno == EAGAIN) return false;
            if (errno != EINTR) throw std::system_error(errno, std::generic_category(), "eventfd_read");
        }
        return true;
    }
private:
    File fd_;
};

// CUDA 内部线程只发通知。禁止在这里调用 CUDA、等待工作完成或获取队列锁。
inline void CUDART_CB signal_done(void* data) noexcept {
    static_cast<Signal*>(data)->wake();
}

} // namespace mini_infer::detail
