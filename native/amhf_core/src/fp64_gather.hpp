#pragma once

#include "amhf_native_core.h"

#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <span>
#include <thread>
#include <vector>

struct amhf_fp64_gather_plan {
    explicit amhf_fp64_gather_plan(std::size_t workers) : workers_(workers) {
        threads_.reserve(workers_ - 1);
        for (std::size_t lane = 1; lane < workers_; ++lane) {
            threads_.emplace_back([this, lane](std::stop_token stop) { run(stop, lane); });
        }
    }

    void copy(std::span<const amhf_fp64_row> rows, std::size_t width, double *output) {
        const Batch batch{rows, width, output};
        if (threads_.empty() || rows.size() <= 1) {
            copy_rows(batch, 0, 1);
            return;
        }

        std::unique_lock lock(mutex_);
        batch_ = &batch;
        remaining_ = threads_.size();
        ++generation_;
        lock.unlock();
        ready_.notify_all();
        copy_rows(batch, 0, workers_);
        lock.lock();
        done_.wait(lock, [this] { return remaining_ == 0; });
        batch_ = nullptr;
    }

private:
    struct Batch {
        std::span<const amhf_fp64_row> rows;
        std::size_t width;
        double *output;
    };

    static void copy_rows(const Batch &batch, std::size_t lane, std::size_t workers) noexcept {
        const auto count = batch.rows.size();
        const auto width = batch.width;
        const auto block = count / workers;
        const auto remainder = count % workers;
        const auto start = lane * block + (lane < remainder ? lane : remainder);
        const auto end = start + block + (lane < remainder ? 1 : 0);
        for (auto row = start; row < end; ++row) {
            std::memcpy(batch.output + row * width, batch.rows[row].data, width * sizeof(double));
        }
    }

    void run(std::stop_token stop, std::size_t lane) {
        std::size_t seen = 0;
        std::unique_lock lock(mutex_);
        while (ready_.wait(lock, stop, [this, &seen] { return generation_ != seen; })) {
            seen = generation_;
            const auto &batch = *batch_;
            lock.unlock();
            copy_rows(batch, lane, workers_);
            lock.lock();
            if (--remaining_ == 0) {
                done_.notify_one();
            }
        }
    }

    const std::size_t workers_;
    std::mutex mutex_;
    std::condition_variable_any ready_;
    std::condition_variable done_;
    std::size_t generation_ = 0;
    std::size_t remaining_ = 0;
    const Batch *batch_ = nullptr;
    // jthread destructors stop and join before the referenced state is destroyed.
    std::vector<std::jthread> threads_;
};
