#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "Redwood/Point.hpp"

namespace oct {

// A body is a Point4F: x, y, z and its mass.
constexpr int kMass = 3;

struct BoundingBox {
  Point3F center;
  float size;  // edge length; the boxes are cubes
};

// The smallest cube that holds every body.
inline BoundingBox BoundingCube(const std::vector<Point4F>& bodies) {
  BoundingBox box{};
  for (int axis = 0; axis < 3; ++axis) {
    const auto [min, max] = std::minmax_element(
        bodies.begin(), bodies.end(), [axis](const auto& a, const auto& b) {
          return a.data[axis] < b.data[axis];
        });
    const float low = min->data[axis];
    const float high = max->data[axis];
    box.center.data[axis] = low + (high - low) / 2;
    box.size = std::max(box.size, high - low);
  }
  return box;
}

struct Node {
  [[nodiscard]] bool IsLeaf() const { return leaf_id >= 0; }

  BoundingBox box{};
  std::array<const Node*, 8> children{};  // null where an octant is empty

  // x, y, z of the center of mass and the total mass of the bodies below.
  Point4F center_of_mass{};

  // Leaf nodes: row in the leaf table, and the bodies that the row holds.
  int leaf_id = -1;
  std::vector<int> bodies;
};

struct Stats {
  int num_leaf_nodes = 0;
  int num_branch_nodes = 0;
  int max_depth = 0;
};

// Branch nodes live on the host. The bodies of the leaf nodes go into a table
// with one fixed-size row per leaf, which the backends reduce over.
class Octree {
 public:
  Octree(const std::vector<Point4F>& bodies, const int leaf_max_size)
      : bodies_(bodies), leaf_max_size_(leaf_max_size) {
    if (bodies.empty()) throw std::invalid_argument("no input bodies");
    if (leaf_max_size < 1) {
      throw std::invalid_argument("leaf size must be at least 1");
    }

    for (const auto& body : bodies) {
      for (const float x : body.data) {
        if (!std::isfinite(x)) throw std::invalid_argument("not a finite body");
      }
    }

    std::vector<int> index(bodies.size());
    std::iota(index.begin(), index.end(), 0);
    root_ = Build(BoundingCube(bodies), std::move(index), 0);
  }

  // Nodes point at each other, so the tree must stay where it is.
  Octree(const Octree&) = delete;
  Octree& operator=(const Octree&) = delete;

  [[nodiscard]] const Node* Root() const { return root_; }
  [[nodiscard]] const Stats& GetStats() const { return stats_; }
  [[nodiscard]] int LeafMaxSize() const { return leaf_max_size_; }
  [[nodiscard]] std::size_t LeafTableSize() const {
    return static_cast<std::size_t>(stats_.num_leaf_nodes) * leaf_max_size_;
  }

  // Fills a table of LeafTableSize() bodies. Rows of leaves that are not full
  // are padded with massless bodies, which contribute nothing.
  void LoadLeafTable(Point4F* table) const {
    for (const Node& node : nodes_) {
      if (!node.IsLeaf()) continue;
      Point4F* row =
          table + static_cast<std::size_t>(node.leaf_id) * leaf_max_size_;
      for (const int i : node.bodies) *row++ = bodies_[i];
      std::fill_n(row, leaf_max_size_ - node.bodies.size(), Point4F{});
    }
  }

  // Fills an array with the number of bodies in each leaf's row.
  void LoadLeafSizes(int* sizes) const {
    for (const Node& node : nodes_) {
      if (node.IsLeaf())
        sizes[node.leaf_id] = static_cast<int>(node.bodies.size());
    }
  }

 private:
  static constexpr int kMaxDepth = 64;

  const Node* Build(const BoundingBox box, std::vector<int> bodies,
                    const int depth) {
    if (depth > kMaxDepth) {
      throw std::runtime_error(
          "more bodies lie at almost the same position than fit in a leaf "
          "node");
    }

    Node& node = nodes_.emplace_back();
    node.box = box;
    stats_.max_depth = std::max(depth, stats_.max_depth);

    if (static_cast<int>(bodies.size()) <= leaf_max_size_) {
      node.leaf_id = stats_.num_leaf_nodes++;
      node.center_of_mass = CenterOfMass(
          bodies, [this](const int i) -> const Point4F& { return bodies_[i]; });
      node.bodies = std::move(bodies);
      return &node;
    }

    ++stats_.num_branch_nodes;

    // Bit k of the octant tells on which side of the center axis k is.
    std::array<std::vector<int>, 8> octants;
    for (const int i : bodies) {
      int octant = 0;
      for (int axis = 0; axis < 3; ++axis) {
        if (bodies_[i].data[axis] >= box.center.data[axis]) octant |= 1 << axis;
      }
      octants[octant].push_back(i);
    }
    bodies = {};

    std::vector<const Node*> children;
    for (int octant = 0; octant < 8; ++octant) {
      if (octants[octant].empty()) continue;
      BoundingBox child{box.center, box.size / 2};
      for (int axis = 0; axis < 3; ++axis) {
        const float offset = child.size / 2;
        child.center.data[axis] += (octant >> axis & 1) ? offset : -offset;
      }
      node.children[octant] =
          Build(child, std::move(octants[octant]), depth + 1);
      children.push_back(node.children[octant]);
    }

    node.center_of_mass =
        CenterOfMass(children, [](const Node* child) -> const Point4F& {
          return child->center_of_mass;
        });
    return &node;
  }

  template <typename Items, typename GetBody>
  static Point4F CenterOfMass(const Items& items, const GetBody& get) {
    double mass = 0;
    std::array<double, 3> weighted{};
    for (const auto& item : items) {
      const Point4F& body = get(item);
      mass += body.data[kMass];
      for (int axis = 0; axis < 3; ++axis) {
        weighted[axis] += double{body.data[axis]} * body.data[kMass];
      }
    }

    Point4F result{};
    result.data[kMass] = static_cast<float>(mass);
    if (mass > 0) {
      for (int axis = 0; axis < 3; ++axis) {
        result.data[axis] = static_cast<float>(weighted[axis] / mass);
      }
    }
    return result;
  }

  const std::vector<Point4F>& bodies_;
  const int leaf_max_size_;
  std::deque<Node> nodes_;  // a deque never moves its elements
  const Node* root_ = nullptr;
  Stats stats_;
};

}  // namespace oct
