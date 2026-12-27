// The octree: every node's box holds its bodies, its center of mass is right,
// and no body is lost.
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "../examples/barnes/Octree.hpp"

namespace {

std::vector<Point4F> RandBodies(const int n) {
  std::mt19937 rng(n);
  std::uniform_real_distribution<float> position(-50.f, 1500.f);
  std::uniform_real_distribution<float> mass(0.1f, 10.f);
  std::vector<Point4F> bodies(n);
  for (auto& b : bodies) {
    b = {{position(rng), position(rng), position(rng), mass(rng)}};
  }
  return bodies;
}

// Checks the subtree and appends the indices of its bodies to `out`.
void CheckNode(const oct::Node* node, const std::vector<Point4F>& bodies,
               std::vector<int>& out) {
  std::vector<int> below;
  if (node->IsLeaf()) {
    below = node->bodies;
  } else {
    for (const auto* child : node->children) {
      if (child == nullptr) continue;
      EXPECT_FLOAT_EQ(child->box.size, node->box.size / 2);
      CheckNode(child, bodies, below);
    }
  }

  double mass = 0;
  double weighted[3] = {};
  int outside = 0;
  for (const int i : below) {
    mass += bodies[i].data[3];
    for (int axis = 0; axis < 3; ++axis) {
      const float x = bodies[i].data[axis];
      weighted[axis] += double{x} * bodies[i].data[3];
      outside += std::abs(x - node->box.center.data[axis]) >
                 node->box.size / 2 + 1e-2f;
    }
  }
  EXPECT_EQ(outside, 0) << "coordinates outside the node's box";
  EXPECT_NEAR(node->center_of_mass.data[3], mass, 1e-4 * mass);
  for (int axis = 0; axis < 3; ++axis) {
    EXPECT_NEAR(node->center_of_mass.data[axis], weighted[axis] / mass, 1e-2);
  }
  out.insert(out.end(), below.begin(), below.end());
}

}  // namespace

TEST(Octree, NodesDescribeTheirBodies) {
  for (const int n : {1, 32, 33, 5000}) {
    SCOPED_TRACE(n);
    const auto bodies = RandBodies(n);
    const oct::Octree tree(bodies, 32);

    std::vector<int> found;
    CheckNode(tree.Root(), bodies, found);
    std::sort(found.begin(), found.end());
    std::vector<int> expected(n);
    std::iota(expected.begin(), expected.end(), 0);
    EXPECT_EQ(found, expected);
  }
}

TEST(Octree, PadsLeavesWithMasslessBodies) {
  const auto bodies = RandBodies(100);
  const oct::Octree tree(bodies, 32);
  std::vector<Point4F> table(tree.LeafTableSize(), Point4F{{1, 1, 1, 1}});
  tree.LoadLeafTable(table.data());

  double mass = 0;
  for (const auto& b : table) mass += b.data[3];
  double expected = 0;
  for (const auto& b : bodies) expected += b.data[3];
  EXPECT_NEAR(mass, expected, 1e-3);
}

TEST(Octree, LeafSizesCoverEveryBody) {
  const auto bodies = RandBodies(1000);
  const oct::Octree tree(bodies, 32);
  std::vector<int> sizes(tree.GetStats().num_leaf_nodes, -1);
  tree.LoadLeafSizes(sizes.data());

  int total = 0;
  for (const int size : sizes) {
    EXPECT_GT(size, 0);
    EXPECT_LE(size, 32);
    total += size;
  }
  EXPECT_EQ(total, 1000);
}

TEST(Octree, ReportsCoincidentBodies) {
  // They can never be split apart, which used to recurse forever.
  const std::vector<Point4F> same(33, Point4F{{1, 2, 3, 1}});
  EXPECT_THROW(oct::Octree(same, 32), std::runtime_error);
  EXPECT_NO_THROW(oct::Octree(same, 33));
}
