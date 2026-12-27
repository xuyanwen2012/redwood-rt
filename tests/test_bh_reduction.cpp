// Barnes-Hut leaf reduction: sum_j interaction(point_j, query) over a leaf.
//   1. GravityFunctorMatchesFormula - host check of dist::Gravity against a
//      double-precision reimplementation of the documented formula.
//   2. BarnesKernel<Point4F,F> through the redwood:: API vs a brute-force sum,
//      across interactions (Gravity/Gaussian/TopHat) and edge cases. Runs on
//      whichever backend is linked, so CPU == CUDA == SYCL == ground truth.
#include <gtest/gtest.h>

#include <cmath>
#include <random>

#include "Functors/DistanceMetrics.hpp"
#include "Redwood/Core.hpp"
#include "Redwood/Kernel.hpp"
#include "Redwood/Point.hpp"
#include "Redwood/Usm.hpp"

namespace {

Point4F RandBody(std::mt19937& rng, float extent = 1024.f) {
  std::uniform_real_distribution<float> pos(0.f, extent);
  std::uniform_real_distribution<float> mass(0.1f, 10.f);
  return Point4F{{pos(rng), pos(rng), pos(rng), mass(rng)}};
}

// Double-precision reimplementation of dist::Gravity (mass = first arg's [3]).
double GravityRef(const Point4F& a, const Point4F& b) {
  const double dx = double(a.data[0]) - b.data[0];
  const double dy = double(a.data[1]) - b.data[1];
  const double dz = double(a.data[2]) - b.data[2];
  const double dsq = dx * dx + dy * dy + dz * dz + 1e-9;
  const double inv = 1.0 / std::sqrt(dsq);
  const double inv3 = inv * inv * inv;
  const double wm = inv3 * double(a.data[3]);
  return dx * wm + dy * wm + dz * wm;
}

// Runs BarnesKernel and checks each slot's accumulated sum against a
// double-precision sum of the same functor (verifies the kernel's
// indexing/accumulation and that the interaction compiles in device code).
template <class F>
void CheckBarnesKernel(int num_active, int max_leaf, int num_leaves, F functor,
                       float extent = 1024.f, bool partly_filled = false) {
  redwood::Init(1);
  std::mt19937 rng(2718);

  const std::size_t lnt_n = std::size_t(num_leaves) * max_leaf;
  auto* lnt = redwood::UsmMalloc<Point4F>(lnt_n);
  for (std::size_t i = 0; i < lnt_n; ++i) lnt[i] = RandBody(rng, extent);

  redwood::UsmVector<int> sizes(num_leaves, max_leaf);
  if (partly_filled) {
    // Points past the end of a leaf would win if a kernel read them.
    std::uniform_int_distribution<int> size(0, max_leaf);
    for (auto& n : sizes) n = size(rng);
  }

  auto* q = redwood::UsmMalloc<Point4F>(num_active);
  auto* nidx = redwood::UsmMalloc<int>(num_active);
  auto* out = redwood::UsmMalloc<float>(num_active);
  std::uniform_int_distribution<int> pick(0, num_leaves - 1);
  for (int i = 0; i < num_active; ++i) {
    q[i] = RandBody(rng, extent);
    nidx[i] = pick(rng);
    out[i] = 0.f;
  }

  redwood::BarnesKernel(0, 0, lnt, max_leaf, sizes.data(), q, nidx, num_active,
                        out, functor);
  redwood::DeviceSynchronize();

  double total = 0.0;
  for (int i = 0; i < num_active; ++i) {
    const int leaf = nidx[i];
    double ref = 0.0;
    for (int j = 0; j < sizes[leaf]; ++j)
      ref += double(functor(lnt[leaf * max_leaf + j], q[i]));
    EXPECT_NEAR(out[i], ref, 1e-3 * (std::fabs(ref) + 1.0)) << "slot " << i;
    total += std::fabs(ref);
  }
  EXPECT_GT(total, 1.0) << "the interaction is zero everywhere";

  redwood::UsmFree(lnt);
  redwood::UsmFree(q);
  redwood::UsmFree(nidx);
  redwood::UsmFree(out);
}

}  // namespace

TEST(BhReduction, GravityFunctorMatchesFormula) {
  constexpr dist::Gravity functor;
  std::mt19937 rng(31415);
  for (int t = 0; t < 200; ++t) {
    const Point4F a = RandBody(rng), b = RandBody(rng);
    EXPECT_NEAR(functor(a, b), GravityRef(a, b),
                1e-4 * (std::fabs(GravityRef(a, b)) + 1.0));
  }
}

// Gaussian and TopHat act over a distance of about 0.1, so they need bodies
// that close together. At 1024 every interaction would be zero. Gravity needs
// it too: far-apart bodies give sums below the tolerance.
TEST(BhKernel, UsesTheMassOfTheBodyAndNotOfTheQuery) {
  redwood::Init(1);
  auto* body = redwood::UsmMalloc<Point4F>(1);
  auto* query = redwood::UsmMalloc<Point4F>(1);
  auto* leaf = redwood::UsmMalloc<int>(1);
  auto* out = redwood::UsmMalloc<float>(1);
  redwood::UsmVector<int> size(1, 1);
  body[0] = {{2, 0, 0, 12}};
  query[0] = {{0, 0, 0, 5}};
  leaf[0] = 0;
  out[0] = 0;
  redwood::BarnesKernel(0, 0, body, 1, size.data(), query, leaf, 1, out,
                        dist::Gravity{});
  redwood::DeviceSynchronize();
  EXPECT_NEAR(out[0], 3.f, 1e-5f);  // 12 / 2^2, towards the body
  redwood::UsmFree(body);
  redwood::UsmFree(query);
  redwood::UsmFree(leaf);
  redwood::UsmFree(out);
}

TEST(BhKernel, SkipsNegativeLeavesAndEmptyBatches) {
  redwood::Init(1);
  auto* body = redwood::UsmMalloc<Point4F>(1);
  auto* query = redwood::UsmMalloc<Point4F>(2);
  auto* leaf = redwood::UsmMalloc<int>(2);
  auto* out = redwood::UsmMalloc<float>(2);
  redwood::UsmVector<int> size(1, 1);
  body[0] = {{2, 0, 0, 12}};
  query[0] = query[1] = {{0, 0, 0, 1}};
  leaf[0] = -1;
  leaf[1] = 0;
  out[0] = out[1] = 7;
  redwood::BarnesKernel(0, 0, body, 1, size.data(), query, leaf, 0, out,
                        dist::Gravity{});
  redwood::BarnesKernel(0, 0, body, 1, size.data(), query, leaf, 2, out,
                        dist::Gravity{});
  redwood::DeviceSynchronize();
  EXPECT_FLOAT_EQ(out[0], 7);
  EXPECT_NEAR(out[1], 10, 1e-5f);
  redwood::UsmFree(body);
  redwood::UsmFree(query);
  redwood::UsmFree(leaf);
  redwood::UsmFree(out);
}

TEST(BhKernel, KeepsTheOrderWithinAStream) {
  // Both launches add to the same results, with no wait between them.
  redwood::Init(1);
  constexpr int kN = 20000, kLeaf = 256;
  redwood::UsmVector<Point4F> bodies(kLeaf, Point4F{{2, 0, 0, 4}});
  redwood::UsmVector<Point4F> queries(kN);
  redwood::UsmVector<int> leaf(kN);
  redwood::UsmVector<float> out(kN);
  redwood::UsmVector<int> size(1, kLeaf);
  constexpr int kLaunches = 8;
  for (int i = 0; i < kLaunches; ++i) {
    redwood::BarnesKernel(0, 0, bodies.data(), kLeaf, size.data(),
                          queries.data(), leaf.data(), kN, out.data(),
                          dist::Gravity{});
  }
  redwood::DeviceStreamSynchronize(0, 0);
  int wrong = 0;
  for (const float x : out) wrong += std::abs(x - kLaunches * kLeaf) > 0.1f;
  EXPECT_EQ(wrong, 0);
}

TEST(BhKernel, MemorySurvivesAnotherInit) {
  redwood::Init(1);
  redwood::UsmVector<Point4F> bodies(1, Point4F{{2, 0, 0, 4}});
  redwood::UsmVector<Point4F> query(1);
  redwood::UsmVector<int> leaf(1);
  redwood::UsmVector<float> out(1);
  redwood::UsmVector<int> size(1, 1);
  redwood::Init(2);
  redwood::BarnesKernel(1, 1, bodies.data(), 1, size.data(), query.data(),
                        leaf.data(), 1, out.data(), dist::Gravity{});
  redwood::DeviceStreamSynchronize(1, 1);
  EXPECT_NEAR(out[0], 1.f, 1e-5f);
}

TEST(BhKernel, Gravity) { CheckBarnesKernel(256, 64, 16, dist::Gravity{}, 1); }
TEST(BhKernel, Gaussian) {
  CheckBarnesKernel(256, 64, 16, dist::Gaussian{}, 1);
}
TEST(BhKernel, TopHat) { CheckBarnesKernel(256, 64, 16, dist::TopHat{}, 1); }

// Edge cases.
TEST(BhKernel, IgnoresTheRestOfAPartlyFilledLeaf) {
  CheckBarnesKernel(256, 100, 64, dist::Gravity{}, 1, /*partly_filled=*/true);
}
TEST(BhKernel, NumActiveNotMultipleOfBlock) {
  CheckBarnesKernel(1000, 64, 16, dist::Gravity{}, 1);
}
TEST(BhKernel, FoldsIntoExistingResult) {
  // BarnesKernel accumulates (+=); seed a base and confirm it is added to.
  redwood::Init(1);
  constexpr int kN = 128, kLeaf = 64, kLeaves = 8;
  constexpr dist::Gravity functor;
  std::mt19937 rng(99);
  auto* lnt = redwood::UsmMalloc<Point4F>(kLeaves * kLeaf);
  for (int i = 0; i < kLeaves * kLeaf; ++i) lnt[i] = RandBody(rng);
  redwood::UsmVector<int> sizes(kLeaves, kLeaf);
  auto* q = redwood::UsmMalloc<Point4F>(kN);
  auto* nidx = redwood::UsmMalloc<int>(kN);
  auto* out = redwood::UsmMalloc<float>(kN);
  std::uniform_int_distribution<int> pick(0, kLeaves - 1);
  for (int i = 0; i < kN; ++i) {
    q[i] = RandBody(rng);
    nidx[i] = pick(rng);
    out[i] = 100.f;
  }
  redwood::BarnesKernel(0, 0, lnt, kLeaf, sizes.data(), q, nidx, kN, out,
                        functor);
  redwood::DeviceSynchronize();
  for (int i = 0; i < kN; ++i) {
    double ref = 100.0;
    for (int j = 0; j < kLeaf; ++j)
      ref += double(functor(lnt[nidx[i] * kLeaf + j], q[i]));
    EXPECT_NEAR(out[i], ref, 1e-3 * (std::fabs(ref) + 1.0)) << "slot " << i;
  }
  redwood::UsmFree(lnt);
  redwood::UsmFree(q);
  redwood::UsmFree(nidx);
  redwood::UsmFree(out);
}
