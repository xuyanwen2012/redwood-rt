#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "Redwood.hpp"

// Each thread owns two batches and alternates between them: while the
// accelerator reduces one, the CPU traverses and fills the other.
constexpr int kNumStreams = 2;

// Collects (query, leaf) pairs and hands them to the backend in batches.
//
// Barnes-Hut is unguided: which nodes a query visits does not depend on the
// sums, so a traversal never waits. One query fills many slots, and the partial
// sum of each slot is added to its query once the batch is done.
template <typename Functor>
class LeafReducer {
 public:
  // The backend must be initialized first: SYCL binds shared memory to the
  // context that redwood::Init() creates.
  LeafReducer(const Point4F* leaf_table, const int* leaf_sizes,
              const int leaf_max_size, const int num_threads,
              const int batch_size)
      : leaf_table_(leaf_table),
        leaf_sizes_(leaf_sizes),
        leaf_max_size_(leaf_max_size),
        batch_size_(batch_size),
        threads_(num_threads) {
    for (int tid = 0; tid < num_threads; ++tid) {
      for (int s = 0; s < kNumStreams; ++s) {
        Batch& batch = threads_[tid].batches[s];
        batch.query.resize(batch_size);
        batch.leaf.resize(batch_size);
        batch.result.resize(batch_size);
        batch.query_id.resize(batch_size);
        redwood::AttachStreamMem(tid, s, batch.query.data());
        redwood::AttachStreamMem(tid, s, batch.leaf.data());
        redwood::AttachStreamMem(tid, s, batch.result.data());
      }
    }
    // Attaching is asynchronous. It has to take effect before one thread
    // touches its batches while another one's kernel is running.
    redwood::DeviceSynchronize();
  }

  // `sums` is indexed by query id. Each query must belong to one thread.
  void ReduceLeafNode(const int tid, const int query_id, const Point4F& query,
                      const int leaf_id, std::vector<double>& sums) {
    Thread& thread = threads_[tid];
    Batch& batch = thread.batches[thread.cur];
    batch.query[batch.size] = query;
    batch.leaf[batch.size] = leaf_id;
    batch.query_id[batch.size] = query_id;
    if (++batch.size == batch_size_) SwitchBatch(tid, sums);
  }

  // Reduces what is left in both batches.
  void Flush(const int tid, std::vector<double>& sums) {
    for (int s = 0; s < kNumStreams; ++s) SwitchBatch(tid, sums);
  }

 private:
  struct Batch {
    redwood::UsmVector<Point4F> query;
    redwood::UsmVector<int> leaf;
    redwood::UsmVector<float> result;
    std::vector<int> query_id;  // host only
    int size = 0;
  };

  struct Thread {
    std::array<Batch, kNumStreams> batches;
    int cur = 0;
  };

  // Launches the current batch, then waits for the other one and empties it.
  void SwitchBatch(const int tid, std::vector<double>& sums) {
    Thread& thread = threads_[tid];

    Batch& full = thread.batches[thread.cur];
    if (full.size > 0) {
      std::fill_n(full.result.begin(), full.size, 0.0f);
      redwood::BarnesKernel(tid, thread.cur, leaf_table_, leaf_max_size_,
                            leaf_sizes_, full.query.data(), full.leaf.data(),
                            full.size, full.result.data(), Functor{});
    }

    thread.cur = (thread.cur + 1) % kNumStreams;
    Batch& done = thread.batches[thread.cur];
    if (done.size > 0) {
      redwood::DeviceStreamSynchronize(tid, thread.cur);
      for (int i = 0; i < done.size; ++i) {
        sums[done.query_id[i]] += done.result[i];
      }
      done.size = 0;
    }
  }

  const Point4F* leaf_table_;
  const int* leaf_sizes_;
  const int leaf_max_size_;
  const int batch_size_;
  std::vector<Thread> threads_;
};
