// The k-d tree and its leaf table: no point may be lost, duplicated or written
// outside the table, whatever the input size.
#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

#include "../examples/knn/KdTree.hpp"

namespace {

std::vector<Point4F> RandPoints(const int n) {
  std::mt19937 rng(n);
  std::uniform_real_distribution<float> d(0.f, 1024.f);
  std::vector<Point4F> points(n);
  for (auto& p : points) p = {{d(rng), d(rng), d(rng), d(rng)}};
  return points;
}

void Collect(const kdt::Node* node, const std::vector<Point4F>& table,
             const int leaf_max_size, std::vector<Point4F>& out) {
  if (node->IsLeaf()) {
    const int size = node->end - node->begin;
    ASSERT_LE(size, leaf_max_size);
    const auto row = table.begin() + node->leaf_id * leaf_max_size;
    out.insert(out.end(), row, row + size);
    for (int i = size; i < leaf_max_size; ++i) {
      for (const float x : row[i].data) EXPECT_GT(x, 1e17f) << "not padded";
    }
    return;
  }
  out.push_back(node->point);
  Collect(node->GetChild(kdt::Dir::kLeft), table, leaf_max_size, out);
  Collect(node->GetChild(kdt::Dir::kRight), table, leaf_max_size, out);
}

bool Less(const Point4F& a, const Point4F& b) {
  return std::lexicographical_compare(a.data, a.data + 4, b.data, b.data + 4);
}

}  // namespace

TEST(KdTree, HoldsEveryPointOnce) {
  // 33 and 67 end up with leaf + 1 points in a node, the case that used to
  // overflow the row.
  for (const int leaf : {1, 2, 32}) {
    for (const int n : {1, 2, 3, 31, 32, 33, 34, 66, 67, 68, 1000, 4351}) {
      SCOPED_TRACE(testing::Message() << "n " << n << ", leaf " << leaf);
      auto points = RandPoints(n);
      const kdt::KdTree tree(points, leaf);
      std::vector<Point4F> table(tree.LeafTableSize());
      tree.LoadLeafTable(table.data());

      std::vector<Point4F> found;
      Collect(tree.Root(), table, leaf, found);
      std::sort(found.begin(), found.end(), Less);
      std::sort(points.begin(), points.end(), Less);
      EXPECT_EQ(found, points);
    }
  }
}

TEST(KdTree, LeafSizesCoverEveryPointOutsideTheBranches) {
  const auto points = RandPoints(1000);
  const kdt::KdTree tree(points, 32);
  std::vector<int> sizes(tree.GetStats().num_leaf_nodes, -1);
  tree.LoadLeafSizes(sizes.data());

  int total = tree.GetStats().num_branch_nodes;
  for (const int size : sizes) {
    EXPECT_GE(size, 0);
    EXPECT_LE(size, 32);
    total += size;
  }
  EXPECT_EQ(total, 1000);
}

TEST(KdTree, NumbersLeavesFromZeroInEveryTree) {
  const auto points = RandPoints(100);
  for (int i = 0; i < 2; ++i) {
    const kdt::KdTree tree(points, 8);
    const kdt::Node* node = tree.Root();
    while (!node->IsLeaf()) node = node->GetChild(kdt::Dir::kLeft);
    EXPECT_EQ(node->leaf_id, 0);
  }
}

TEST(KdTree, RejectsBadInput) {
  const std::vector<Point4F> none;
  const auto points = RandPoints(4);
  EXPECT_THROW(kdt::KdTree(none, 32), std::invalid_argument);
  EXPECT_THROW(kdt::KdTree(points, 0), std::invalid_argument);

  // Farther away than the padding, and not a number.
  for (const float x : {2e18f, -2e18f, NAN}) {
    auto bad = points;
    bad[2].data[1] = x;
    EXPECT_THROW(kdt::KdTree(bad, 32), std::invalid_argument) << x;
  }
}
