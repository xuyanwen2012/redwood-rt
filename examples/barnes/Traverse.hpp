#pragma once

#include <cmath>
#include <vector>

#include "../Utils.hpp"
#include "LeafReducer.hpp"
#include "Octree.hpp"
#include "Redwood.hpp"

// Three ways to compute the same sums. Each returns, per query, the sum of
// Functor(body, query) over all bodies. The tree versions approximate it.

// Visits every body. The reference for the other two.
template <typename Functor>
std::vector<double> BruteForce(const std::vector<Point4F>& bodies,
                               const std::vector<Point4F>& queries,
                               const int num_queries, const int num_threads) {
  std::vector<double> sums(num_queries);
  ParallelRanges(num_threads, num_queries, [&](int, int begin, int end) {
    for (int q = begin; q < end; ++q) {
      double sum = 0;
      for (const auto& body : bodies) sum += Functor{}(body, queries[q]);
      sums[q] = sum;
    }
  });
  return sums;
}

// Whether a node is far enough away to stand in for the bodies below it.
inline bool IsFar(const oct::Node& node, const Point4F& query,
                  const float theta) {
  float dist_sqr = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const float d = node.center_of_mass.data[axis] - query.data[axis];
    dist_sqr += d * d;
  }
  return node.box.size < theta * std::sqrt(dist_sqr);
}

// Walks the tree for one query. Far nodes are added to `sum` right away, and
// `on_leaf` is called for each leaf that has to be summed body by body.
template <typename Functor, typename OnLeaf>
void Traverse(const oct::Node* cur, const Point4F& query, const float theta,
              double& sum, const OnLeaf& on_leaf) {
  if (cur->IsLeaf()) {
    on_leaf(*cur);
  } else if (IsFar(*cur, query, theta)) {
    sum += Functor{}(cur->center_of_mass, query);
  } else {
    for (const auto* child : cur->children) {
      if (child != nullptr) {
        Traverse<Functor>(child, query, theta, sum, on_leaf);
      }
    }
  }
}

// The homogeneous baseline: no batching, no backend kernels.
template <typename Functor>
std::vector<double> TraverseCpu(const oct::Octree& tree,
                                const Point4F* leaf_table,
                                const std::vector<Point4F>& queries,
                                const float theta, const int num_threads) {
  const int num_queries = static_cast<int>(queries.size());
  std::vector<double> sums(queries.size());
  ParallelRanges(num_threads, num_queries, [&](int, int begin, int end) {
    for (int q = begin; q < end; ++q) {
      double sum = 0;
      Traverse<Functor>(
          tree.Root(), queries[q], theta, sum, [&](const oct::Node& leaf) {
            const Point4F* row =
                leaf_table +
                static_cast<std::size_t>(leaf.leaf_id) * tree.LeafMaxSize();
            float leaf_sum = 0;
            for (std::size_t i = 0; i < leaf.bodies.size(); ++i) {
              leaf_sum += Functor{}(row[i], queries[q]);
            }
            sum += leaf_sum;
          });
      sums[q] = sum;
    }
  });
  return sums;
}

// The heterogeneous version: CPU threads traverse, the backend sums the leaves.
template <typename Functor>
std::vector<double> TraverseBatched(const oct::Octree& tree,
                                    LeafReducer<Functor>& reducer,
                                    const std::vector<Point4F>& queries,
                                    const float theta, const int num_threads) {
  const int num_queries = static_cast<int>(queries.size());
  std::vector<double> sums(queries.size());
  ParallelRanges(num_threads, num_queries, [&](int tid, int begin, int end) {
    for (int q = begin; q < end; ++q) {
      double far_sum = 0;
      Traverse<Functor>(tree.Root(), queries[q], theta, far_sum,
                        [&](const oct::Node& leaf) {
                          reducer.ReduceLeafNode(tid, q, queries[q],
                                                 leaf.leaf_id, sums);
                        });
      sums[q] += far_sum;
    }
    reducer.Flush(tid, sums);
  });
  return sums;
}
