// End-to-end NN and KNN: the traversals that examples/knn runs, on the linked
// backend, against brute force.
#include <gtest/gtest.h>

#include <random>
#include <vector>

#include "../examples/knn/Traverse.hpp"
#include "Functors/DistanceMetrics.hpp"

namespace {

struct Config {
  int num_points = 4000;
  int num_queries = 300;
  int leaf_size = 32;
  int batch_size = 32;
  int num_threads = 1;
};

std::vector<Point4F> RandPoints(const int n, const int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(0.f, 1024.f);
  std::vector<Point4F> points(n);
  for (auto& p : points) p = {{d(rng), d(rng), d(rng), d(rng)}};
  return points;
}

void ExpectClose(const std::vector<float>& got,
                 const std::vector<float>& expected) {
  ASSERT_EQ(got.size(), expected.size());
  int wrong = 0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    wrong += !(std::abs(got[i] - expected[i]) <= 1e-4f * (1 + expected[i]));
  }
  EXPECT_EQ(wrong, 0) << "of " << got.size() << " distances";
}

template <int K, typename Functor>
void Check(const Config& c) {
  SCOPED_TRACE(testing::Message()
               << "K " << K << ", points " << c.num_points << ", queries "
               << c.num_queries << ", leaf " << c.leaf_size << ", batch "
               << c.batch_size << ", threads " << c.num_threads);
  redwood::Init(c.num_threads);

  const auto points = RandPoints(c.num_points, 1);
  const auto queries = RandPoints(c.num_queries, 2);
  const auto expected =
      BruteForce<K, Functor>(points, queries, c.num_queries, 1);

  const kdt::KdTree tree(points, c.leaf_size);
  redwood::UsmVector<Point4F> leaf_table(tree.LeafTableSize());
  tree.LoadLeafTable(leaf_table.data());
  redwood::UsmVector<int> leaf_sizes(tree.GetStats().num_leaf_nodes);
  tree.LoadLeafSizes(leaf_sizes.data());

  ExpectClose(
      TraverseCpu<K, Functor>(tree, leaf_table.data(), queries, c.num_threads),
      expected);

  LeafReducer<K, Functor> reducer(leaf_table.data(), leaf_sizes.data(),
                                  c.leaf_size, c.num_threads, c.batch_size);
  ExpectClose(TraverseBatched(tree, reducer, queries, c.num_threads), expected);
}

template <typename Functor>
class KnnSearch : public testing::Test {};
using Metrics =
    testing::Types<dist::Euclidean, dist::Manhattan, dist::Chebyshev>;
TYPED_TEST_SUITE(KnnSearch, Metrics);

TYPED_TEST(KnnSearch, Nn) { Check<1, TypeParam>({}); }
TYPED_TEST(KnnSearch, Knn) { Check<32, TypeParam>({}); }

TEST(KnnSearchEdge, SizesThatFillALeafExactly) {
  for (const int n : {33, 67, 4300, 4351}) {
    Config c;
    c.num_points = n;
    Check<1, dist::Euclidean>(c);
    Check<32, dist::Euclidean>(c);
  }
}

TEST(KnnSearchEdge, ThreadsShareNoResults) {
  Config c;
  c.num_threads = 3;  // does not divide the 300 + 1 queries
  c.num_queries = 301;
  Check<1, dist::Euclidean>(c);
  Check<32, dist::Euclidean>(c);
}

TEST(KnnSearchEdge, FewerQueriesThanSlots) {
  Config c;
  c.batch_size = 256;
  for (const int m : {1, 255, 256, 257, 512, 513}) {
    c.num_queries = m;
    Check<1, dist::Euclidean>(c);
  }
}

TEST(KnnSearchEdge, FewerQueriesThanThreads) {
  Config c;
  c.num_threads = 4;
  c.num_queries = 2;
  Check<1, dist::Euclidean>(c);
}

TEST(KnnSearchEdge, BatchOfOne) {
  Config c;
  c.batch_size = 1;
  c.num_queries = 20;
  Check<32, dist::Euclidean>(c);
}

TEST(KnnSearchEdge, WholeTreeIsOneLeaf) {
  Config c;
  c.num_points = 40;
  c.leaf_size = 64;
  Check<1, dist::Euclidean>(c);
  Check<32, dist::Euclidean>(c);
}

}  // namespace
