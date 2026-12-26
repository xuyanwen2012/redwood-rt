#pragma once

#include <math.h>

#include "Redwood/Point.hpp"

#ifdef __CUDACC__
#define _REDWOOD_KERNEL __host__ __device__
#else
#define _REDWOOD_KERNEL
#endif  // #ifdef __CUDACC__

#ifndef SOFTENING
#define SOFTENING 1e-9f
#endif  // #ifndef SOFTENING

namespace dist {

constexpr float kPi = 3.14159265358979f;

// Distances, for NN and KNN. The two-point form compares points. The two-float
// form gives the distance to a splitting plane, which bounds the distance to
// every point behind it.

struct Euclidean {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    const auto dx = p.data[0] - q.data[0];
    const auto dy = p.data[1] - q.data[1];
    const auto dz = p.data[2] - q.data[2];
    const auto dw = p.data[3] - q.data[3];
    return sqrtf(dx * dx + dy * dy + dz * dz + dw * dw + SOFTENING);
  }

  _REDWOOD_KERNEL float operator()(const float a, const float b) const {
    const auto dx = a - b;
    return sqrtf(dx * dx + SOFTENING);
  }
};

struct Manhattan {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    return fabsf(p.data[0] - q.data[0]) + fabsf(p.data[1] - q.data[1]) +
           fabsf(p.data[2] - q.data[2]) + fabsf(p.data[3] - q.data[3]);
  }

  _REDWOOD_KERNEL float operator()(const float a, const float b) const {
    return fabsf(a - b);
  }
};

struct Chebyshev {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    const auto dx = fabsf(p.data[0] - q.data[0]);
    const auto dy = fabsf(p.data[1] - q.data[1]);
    const auto dz = fabsf(p.data[2] - q.data[2]);
    const auto dw = fabsf(p.data[3] - q.data[3]);
    auto tmp1 = fmaxf(dx, dy);
    auto tmp2 = fmaxf(dz, dw);
    return fmaxf(tmp1, tmp2);
  }

  _REDWOOD_KERNEL float operator()(const float a, const float b) const {
    return fabsf(a - b);
  }
};

// Interactions, for Barnes-Hut. The first argument is the body that acts, and
// its mass is data[3]. The second is the query point, whose data[3] is ignored.
// Each returns the sum of the three vector components.

struct Gravity {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    const auto dx = p.data[0] - q.data[0];
    const auto dy = p.data[1] - q.data[1];
    const auto dz = p.data[2] - q.data[2];
    const auto dist_sqr = dx * dx + dy * dy + dz * dz + SOFTENING;
    const auto inv_dist = 1.0f / sqrtf(dist_sqr);
    const auto inv_dist3 = inv_dist * inv_dist * inv_dist;
    const auto with_mass = inv_dist3 * p.data[3];
    return dx * with_mass + dy * with_mass + dz * with_mass;
  }
};

struct Gaussian {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    const auto dx = p.data[0] - q.data[0];
    const auto dy = p.data[1] - q.data[1];
    const auto dz = p.data[2] - q.data[2];
    const auto dist_sqr = dx * dx + dy * dy + dz * dz + SOFTENING;
    constexpr auto sigma_sqr = 0.1f * 0.1f;
    const auto factor = 1.0f / (sqrtf(2.0f * kPi) * sigma_sqr);
    const auto exponent = -dist_sqr / (2.0f * sigma_sqr);
    const auto with_mass = factor * expf(exponent) * p.data[3];
    return dx * with_mass + dy * with_mass + dz * with_mass;
  }
};

struct TopHat {
  _REDWOOD_KERNEL float operator()(const Point4F p, const Point4F q) const {
    const auto dx = p.data[0] - q.data[0];
    const auto dy = p.data[1] - q.data[1];
    const auto dz = p.data[2] - q.data[2];
    const auto dist_sqr = dx * dx + dy * dy + dz * dz + SOFTENING;
    constexpr auto r = 0.1f;
    constexpr auto factor = 3.0f / (4.0f * kPi * r * r * r);
    const auto with_mass = factor * (dist_sqr <= r * r ? p.data[3] : 0.0f);
    return dx * with_mass + dy * with_mass + dz * with_mass;
  }
};

}  // namespace dist
