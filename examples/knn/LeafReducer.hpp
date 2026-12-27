#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "KnnSet.hpp"
#include "Redwood.hpp"

// Each thread owns two batches and alternates between them: while the
// accelerator reduces one, the CPU traverses and fills the other.
constexpr int kNumStreams = 2;

// Collects the leaves that a batch of traversals is waiting for and hands them
// to the backend.
//
// Slot i of a batch belongs to one traversal for as long as its query runs. Its
// leaf request and its result set sit at the same index, so successive leaves
// of one query fold into the same result.
template <int K, typename Functor>
class LeafReducer {
 public:
  using ResultSet = KnnSet<float, K>;
  static_assert(sizeof(ResultSet) == K * sizeof(float),
                "the kernels see the result sets as one array of floats");

  // Marks a slot with no work in this pass. The kernels skip it.
  static constexpr int kNoLeaf = -1;

  // The backend must be initialized first: SYCL binds shared memory to the
  // context that redwood::Init() creates.
  LeafReducer(const Point4F* leaf_table, const int* leaf_sizes,
              const int leaf_max_size, const int num_threads,
              const int batch_size)
      : leaf_table_(leaf_table),
        leaf_sizes_(leaf_sizes),
        leaf_max_size_(leaf_max_size),
        batch_size_(batch_size),
        batches_(num_threads) {
    for (int tid = 0; tid < num_threads; ++tid) {
      for (int s = 0; s < kNumStreams; ++s) {
        Batch& batch = batches_[tid][s];
        batch.query.resize(batch_size);
        batch.leaf.assign(batch_size, kNoLeaf);
        batch.result.resize(batch_size);
        redwood::AttachStreamMem(tid, s, batch.query.data());
        redwood::AttachStreamMem(tid, s, batch.leaf.data());
        redwood::AttachStreamMem(tid, s, batch.result.data());
      }
    }
    // Attaching is asynchronous. It has to take effect before one thread
    // touches its batches while another one's kernel is running.
    redwood::DeviceSynchronize();
  }

  [[nodiscard]] int BatchSize() const { return batch_size_; }

  [[nodiscard]] ResultSet* Result(const int tid, const int stream_id,
                                  const int slot) {
    return &batches_[tid][stream_id].result[slot];
  }

  void ReduceLeafNode(const int tid, const int stream_id, const int slot,
                      const Point4F& query, const int leaf_id) {
    batches_[tid][stream_id].query[slot] = query;
    batches_[tid][stream_id].leaf[slot] = leaf_id;
  }

  void LaunchAsync(const int tid, const int stream_id) {
    Batch& batch = batches_[tid][stream_id];
    float* out = batch.result.data()->rank;
    if constexpr (K == 1) {
      redwood::NearestNeighborKernel(
          tid, stream_id, leaf_table_, leaf_max_size_, leaf_sizes_,
          batch.query.data(), batch.leaf.data(), batch_size_, out, Functor{});
    } else {
      redwood::KnnKernel<Point4F, K>(
          tid, stream_id, leaf_table_, leaf_max_size_, leaf_sizes_,
          batch.query.data(), batch.leaf.data(), batch_size_, out, Functor{});
    }
  }

  // Waits for the batch and clears its requests. The result sets are kept.
  void Wait(const int tid, const int stream_id) {
    redwood::DeviceStreamSynchronize(tid, stream_id);
    auto& leaf = batches_[tid][stream_id].leaf;
    std::fill(leaf.begin(), leaf.end(), kNoLeaf);
  }

 private:
  struct Batch {
    redwood::UsmVector<Point4F> query;
    redwood::UsmVector<int> leaf;
    redwood::UsmVector<ResultSet> result;
  };

  const Point4F* leaf_table_;
  const int* leaf_sizes_;
  const int leaf_max_size_;
  const int batch_size_;
  std::vector<std::array<Batch, kNumStreams>> batches_;
};
