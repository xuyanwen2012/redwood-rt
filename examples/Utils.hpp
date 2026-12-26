#pragma once

#include <chrono>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "Redwood/Point.hpp"

// Fixed seed, so every run and every backend sees the same queries.
inline float MyRand(const float min, const float max) {
  static thread_local std::mt19937 generator(114514);  // NOLINT(cert-msc51-cpp)
  std::uniform_real_distribution<float> distribution(min, max);
  return distribution(generator);
}

inline Point4F RandPoint(const float min, const float max) {
  Point4F p;
  for (float& x : p.data) x = MyRand(min, max);
  return p;
}

template <typename Func>
float TimeTask(const std::string& task_name, Func&& f) {
  const auto t0 = std::chrono::steady_clock::now();
  std::forward<Func>(f)();
  const auto t1 = std::chrono::steady_clock::now();
  const auto seconds = std::chrono::duration<float>(t1 - t0).count();
  std::cout << task_name << ": " << seconds << " s" << std::endl;
  return seconds;
}

// Splits [0, num_tasks) into one contiguous range per thread and calls
// f(tid, begin, end) on each. The ranges cover every task, including when
// num_tasks is not a multiple of num_threads.
template <typename Func>
void ParallelRanges(const int num_threads, const int num_tasks, Func f) {
  const auto bound = [&](const int tid) {
    return static_cast<int>(static_cast<long long>(num_tasks) * tid /
                            num_threads);
  };

  std::vector<std::thread> threads;
  for (int tid = 1; tid < num_threads; ++tid) {
    threads.emplace_back([=] { f(tid, bound(tid), bound(tid + 1)); });
  }
  f(0, 0, bound(1));
  for (auto& t : threads) t.join();
}
