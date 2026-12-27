#pragma once

#include <array>
#include <vector>

#include "../Utils.hpp"
#include "Executor.hpp"
#include "KdTree.hpp"
#include "KnnSet.hpp"
#include "LeafReducer.hpp"
#include "Redwood.hpp"

// Three ways to answer the same queries. Each returns K distances per query,
// nearest first, so results[q * K + k] is the k-th neighbor of query q.

// Compares against every point. The reference for the other two.
template <int K, typename Functor>
std::vector<float> BruteForce(const std::vector<Point4F>& points,
                              const std::vector<Point4F>& queries,
                              const int num_queries, const int num_threads) {
  std::vector<float> results(static_cast<std::size_t>(num_queries) * K);
  ParallelRanges(num_threads, num_queries, [&](int, int begin, int end) {
    for (int q = begin; q < end; ++q) {
      KnnSet<float, K> set;
      set.Reset();
      for (const auto& p : points) set.Insert(Functor{}(p, queries[q]));
      std::copy_n(set.rank, K, &results[static_cast<std::size_t>(q) * K]);
    }
  });
  return results;
}

// `offset` is how far the query lies outside the node's cell on each axis.
template <int K, typename Functor>
void TraverseRecursive(const kdt::Node* cur, const Point4F& query,
                       Point4F& offset, const Point4F* leaf_table,
                       const int leaf_max_size, KnnSet<float, K>& set) {
  constexpr Functor functor;

  if (cur->IsLeaf()) {
    const Point4F* row =
        leaf_table + static_cast<std::size_t>(cur->leaf_id) * leaf_max_size;
    const int size = cur->end - cur->begin;  // skip the padding
    for (int i = 0; i < size; ++i) set.Insert(functor(row[i], query));
    return;
  }

  set.Insert(functor(cur->point, query));

  const float split = cur->point.data[cur->axis];
  const float coord = query.data[cur->axis];
  const auto near = coord < split ? kdt::Dir::kLeft : kdt::Dir::kRight;
  TraverseRecursive<K, Functor>(cur->GetChild(near), query, offset, leaf_table,
                                leaf_max_size, set);

  // The distance to the splitting plane is cheaper to check than the distance
  // to the far cell, and rules out most of them.
  if (!(functor(coord, split) < set.WorstDist())) return;
  float& axis_offset = offset.data[cur->axis];
  const float old_offset = axis_offset;
  axis_offset = coord - split;
  if (functor(offset, Point4F{}) < set.WorstDist()) {
    TraverseRecursive<K, Functor>(cur->GetChild(kdt::FlipDir(near)), query,
                                  offset, leaf_table, leaf_max_size, set);
  }
  axis_offset = old_offset;
}

// The homogeneous baseline: plain recursion, no batching, no backend kernels.
template <int K, typename Functor>
std::vector<float> TraverseCpu(const kdt::KdTree& tree,
                               const Point4F* leaf_table,
                               const std::vector<Point4F>& queries,
                               const int num_threads) {
  const int num_queries = static_cast<int>(queries.size());
  std::vector<float> results(queries.size() * K);
  ParallelRanges(num_threads, num_queries, [&](int, int begin, int end) {
    for (int q = begin; q < end; ++q) {
      KnnSet<float, K> set;
      set.Reset();
      Point4F offset{};
      TraverseRecursive<K, Functor>(tree.Root(), queries[q], offset, leaf_table,
                                    tree.LeafMaxSize(), set);
      std::copy_n(set.rank, K, &results[static_cast<std::size_t>(q) * K]);
    }
  });
  return results;
}

// The heterogeneous version: CPU threads traverse, the backend reduces leaves.
template <int K, typename Functor>
std::vector<float> TraverseBatched(const kdt::KdTree& tree,
                                   LeafReducer<K, Functor>& reducer,
                                   const std::vector<Point4F>& queries,
                                   const int num_threads) {
  const int num_queries = static_cast<int>(queries.size());
  std::vector<float> results(queries.size() * K);

  ParallelRanges(num_threads, num_queries, [&](int tid, int next, int end) {
    std::array<std::vector<Executor<K, Functor>>, kNumStreams> executors;
    for (int s = 0; s < kNumStreams; ++s) {
      executors[s].reserve(reducer.BatchSize());
      for (int i = 0; i < reducer.BatchSize(); ++i) {
        executors[s].emplace_back(tree, reducer, tid, s, i);
      }
    }

    // Advances every executor to its next leaf. One that finishes takes the
    // next query, so slots stay full until the queries run out. Returns whether
    // any executor is waiting for a leaf.
    const auto fill = [&](const int stream_id) {
      bool any_waiting = false;
      for (auto& exe : executors[stream_id]) {
        if (!exe.Finished()) exe.Resume();
        while (exe.Finished() && next < end) {
          exe.StartQuery(queries[next],
                         &results[static_cast<std::size_t>(next) * K]);
          ++next;
        }
        any_waiting |= !exe.Finished();
      }
      return any_waiting;
    };

    std::array<bool, kNumStreams> in_flight{};
    int cur = 0;
    while (true) {
      in_flight[cur] = fill(cur);
      if (in_flight[cur]) reducer.LaunchAsync(tid, cur);

      cur = (cur + 1) % kNumStreams;
      if (in_flight[cur]) {
        reducer.Wait(tid, cur);
      } else if (!in_flight[(cur + 1) % kNumStreams]) {
        break;  // nothing running and no queries left
      }
    }
  });
  return results;
}
