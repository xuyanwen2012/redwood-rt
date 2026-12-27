// End-to-end Barnes-Hut: the traversals that examples/barnes runs, on the
// linked backend, against brute force.
#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "../examples/barnes/Traverse.hpp"
#include "Functors/DistanceMetrics.hpp"

namespace {

std::vector<Point4F> RandBodies(const int n, const float extent,
                                const int seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> position(0.f, extent);
  std::uniform_real_distribution<float> mass(0.1f, 10.f);
  std::vector<Point4F> bodies(n);
  for (auto& b : bodies) {
    b = {{position(rng), position(rng), position(rng), mass(rng)}};
  }
  return bodies;
}

double RelativeError(const std::vector<double>& got,
                     const std::vector<double>& expected) {
  double error = 0;
  double total = 0;
  for (std::size_t i = 0; i < expected.size(); ++i) {
    error += std::abs(got[i] - expected[i]);
    total += std::abs(expected[i]);
  }
  EXPECT_GT(total, 0);
  return error / total;
}

struct Errors {
  double cpu;      // CPU traversal against brute force
  double batched;  // batched traversal against brute force
  double between;  // batched against CPU
};

template <typename Functor>
Errors Measure(const float extent, const float theta, const int num_threads = 1,
               const int batch_size = 64, const int num_bodies = 20000) {
  redwood::Init(num_threads);
  const auto bodies = RandBodies(num_bodies, extent, 1);
  const auto queries = RandBodies(101, extent, 2);
  const int num_queries = static_cast<int>(queries.size());
  const auto expected = BruteForce<Functor>(bodies, queries, num_queries, 1);

  const oct::Octree tree(bodies, 32);
  redwood::UsmVector<Point4F> leaf_table(tree.LeafTableSize());
  tree.LoadLeafTable(leaf_table.data());
  redwood::UsmVector<int> leaf_sizes(tree.GetStats().num_leaf_nodes);
  tree.LoadLeafSizes(leaf_sizes.data());

  const auto cpu = TraverseCpu<Functor>(tree, leaf_table.data(), queries, theta,
                                        num_threads);
  LeafReducer<Functor> reducer(leaf_table.data(), leaf_sizes.data(), 32,
                               num_threads, batch_size);
  const auto batched =
      TraverseBatched(tree, reducer, queries, theta, num_threads);
  return {RelativeError(cpu, expected), RelativeError(batched, expected),
          RelativeError(batched, cpu)};
}

}  // namespace

TEST(Barnes, ThetaZeroIsExact) {
  const auto gravity = Measure<dist::Gravity>(1024, 0);
  EXPECT_LT(gravity.cpu, 1e-3);
  EXPECT_LT(gravity.batched, 1e-3);

  // These two act over a distance of about 0.1, so the bodies must be close.
  EXPECT_LT(Measure<dist::Gaussian>(1, 0).batched, 1e-3);
  EXPECT_LT(Measure<dist::TopHat>(1, 0).batched, 1e-3);
}

TEST(Barnes, ErrorShrinksWithTheta) {
  const auto coarse = Measure<dist::Gravity>(1024, 0.8f);
  const auto fine = Measure<dist::Gravity>(1024, 0.2f);
  EXPECT_LT(fine.batched, 0.01);
  EXPECT_LT(coarse.batched, 0.10);
  EXPECT_LT(fine.batched, coarse.batched);
}

TEST(Barnes, BackendMatchesCpu) {
  for (const int num_threads : {1, 3}) {
    for (const int batch_size : {1, 7, 1024}) {
      SCOPED_TRACE(testing::Message()
                   << num_threads << " threads, batch " << batch_size);
      const auto e =
          Measure<dist::Gravity>(1024, 0.5f, num_threads, batch_size);
      EXPECT_LT(e.between, 1e-3);
    }
  }
}

TEST(Barnes, ShortRangeInteractionsMatchCpu) {
  EXPECT_LT(Measure<dist::Gaussian>(1, 0.2f).between, 1e-3);
  EXPECT_LT(Measure<dist::TopHat>(1, 0.2f).between, 1e-3);
}

TEST(Barnes, WholeTreeIsOneLeaf) {
  EXPECT_LT(Measure<dist::Gravity>(1024, 0.5f, 1, 64, 20).batched, 1e-3);
}
