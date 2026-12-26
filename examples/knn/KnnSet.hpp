#pragma once

#include <algorithm>
#include <limits>

// The K smallest distances seen so far, sorted ascending. The layout is a plain
// array of K floats, because the backends' kernels update the same memory.
template <typename T, int K>
struct KnnSet {
  void Insert(const T value) {
    if (!(value < rank[K - 1])) return;
    int pos = K - 1;
    for (; pos > 0 && rank[pos - 1] > value; --pos) rank[pos] = rank[pos - 1];
    rank[pos] = value;
  }

  void Reset() { std::fill_n(rank, K, std::numeric_limits<T>::max()); }

  // Distance of the K-th nearest neighbor, which bounds the search.
  [[nodiscard]] T WorstDist() const { return rank[K - 1]; }

  T rank[K];
};
