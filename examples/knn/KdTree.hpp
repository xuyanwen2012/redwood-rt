#pragma once

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "Redwood/Point.hpp"

namespace kdt {

enum class Dir { kLeft = 0, kRight };

inline Dir FlipDir(const Dir dir) {
  return dir == Dir::kLeft ? Dir::kRight : Dir::kLeft;
}

struct Node {
  [[nodiscard]] bool IsLeaf() const { return left_child == nullptr; }

  [[nodiscard]] const Node* GetChild(const Dir dir) const {
    return dir == Dir::kLeft ? left_child : right_child;
  }

  const Node* left_child = nullptr;
  const Node* right_child = nullptr;

  // Leaf nodes: row in the leaf table, and the points [begin, end) of the
  // permutation that the row holds.
  int leaf_id = -1;
  int begin = 0;
  int end = 0;

  // Branch nodes: splitting axis and the splitting point itself, which belongs
  // to this node and to neither child.
  int axis = 0;
  Point4F point{};
};

struct Stats {
  int num_leaf_nodes = 0;
  int num_branch_nodes = 0;
  int max_depth = 0;
};

// A k-d tree split at the median. Branch nodes live on the host. The points of
// the leaf nodes go into a table with one fixed-size row per leaf, which the
// backends reduce over.
class KdTree {
 public:
  // Larger coordinates could be farther away than the padding.
  static constexpr float kMaxCoordinate = 1e15f;

  KdTree(const std::vector<Point4F>& points, const int leaf_max_size)
      : points_(points), leaf_max_size_(leaf_max_size) {
    if (points.empty()) throw std::invalid_argument("no input points");
    if (leaf_max_size < 1) {
      throw std::invalid_argument("leaf size must be at least 1");
    }

    for (const auto& p : points) {
      for (const float x : p.data) {
        if (!(std::abs(x) <= kMaxCoordinate)) {
          throw std::invalid_argument(
              "coordinate out of range or not a number");
        }
      }
    }

    index_.resize(points.size());
    std::iota(index_.begin(), index_.end(), 0);
    root_ = Build(0, static_cast<int>(points.size()), 0);
  }

  // Nodes point at each other, so the tree must stay where it is.
  KdTree(const KdTree&) = delete;
  KdTree& operator=(const KdTree&) = delete;

  [[nodiscard]] const Node* Root() const { return root_; }
  [[nodiscard]] const Stats& GetStats() const { return stats_; }
  [[nodiscard]] int LeafMaxSize() const { return leaf_max_size_; }
  [[nodiscard]] std::size_t LeafTableSize() const {
    return static_cast<std::size_t>(stats_.num_leaf_nodes) * leaf_max_size_;
  }

  // Fills a table of LeafTableSize() points. Rows of leaves that are not full
  // are padded with points that are too far away to be anyone's neighbor.
  void LoadLeafTable(Point4F* table) const {
    const Point4F padding{{kPadding, kPadding, kPadding, kPadding}};

    for (const Node& node : nodes_) {
      if (!node.IsLeaf()) continue;
      Point4F* row =
          table + static_cast<std::size_t>(node.leaf_id) * leaf_max_size_;
      for (int i = node.begin; i < node.end; ++i) *row++ = points_[index_[i]];
      std::fill_n(row, leaf_max_size_ - (node.end - node.begin), padding);
    }
  }

  // Fills an array with the number of points in each leaf's row.
  void LoadLeafSizes(int* sizes) const {
    for (const Node& node : nodes_) {
      if (node.IsLeaf()) sizes[node.leaf_id] = node.end - node.begin;
    }
  }

 private:
  // Its square still fits in a float.
  static constexpr float kPadding = 1e18f;

  const Node* Build(const int begin, const int end, const int depth) {
    Node& node = nodes_.emplace_back();
    stats_.max_depth = std::max(depth, stats_.max_depth);

    if (end - begin <= leaf_max_size_) {
      node.leaf_id = stats_.num_leaf_nodes++;
      node.begin = begin;
      node.end = end;
      return &node;
    }

    ++stats_.num_branch_nodes;
    const int axis = depth % 4;
    const int mid = begin + (end - begin - 1) / 2;
    std::nth_element(index_.begin() + begin, index_.begin() + mid,
                     index_.begin() + end, [&](const int a, const int b) {
                       return points_[a].data[axis] < points_[b].data[axis];
                     });

    node.axis = axis;
    node.point = points_[index_[mid]];
    node.left_child = Build(begin, mid, depth + 1);
    node.right_child = Build(mid + 1, end, depth + 1);
    return &node;
  }

  const std::vector<Point4F>& points_;
  const int leaf_max_size_;
  std::vector<int> index_;
  std::deque<Node> nodes_;  // a deque never moves its elements
  const Node* root_ = nullptr;
  Stats stats_;
};

}  // namespace kdt
