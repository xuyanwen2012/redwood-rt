#include "Redwood/Kernel.hpp"

#include <limits>
#include <sycl/sycl.hpp>
#include <vector>

#include "Consts.hpp"
#include "Functors/DistanceMetrics.hpp"
#include "Redwood/Point.hpp"

extern std::vector<sycl::queue> g_queues;

namespace redwood {

// SYCL implementation of the nearest-neighbor leaf-node reduction, matching the
// unified redwood:: API (and the CPU/CUDA backends' semantics): one work-item
// per active query slot computes the min distance to its leaf's points and
// folds it into the running result. Submitted async to the stream's queue;
// the matching DeviceStreamSynchronize() waits on it.
template <typename T, typename Functor>
void NearestNeighborKernel(int tid, int stream_id, const T* u_lnt,
                           int max_leaf_size, const int* u_leaf_size,
                           const T* u_q, const int* u_node_idx, int num_active,
                           float* u_out, Functor functor) {
  if (num_active <= 0) return;
  g_queues[tid * kNumStreams + stream_id].submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(num_active), [=](sycl::id<1> idx) {
      const int i = static_cast<int>(idx[0]);
      const int leaf_id = u_node_idx[i];
      if (leaf_id < 0) return;
      const int size = u_leaf_size[leaf_id];
      const T* leaf = u_lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
      const T q = u_q[i];

      float my_min = std::numeric_limits<float>::max();
      for (int j = 0; j < size; ++j) {
        const float dist = functor(leaf[j], q);
        my_min = sycl::min(my_min, dist);
      }
      u_out[i] = sycl::min(u_out[i], my_min);
    });
  });
}

// Barnes-Hut leaf reduction: one work-item per active slot sums the leaf's
// interactions and folds the result into u_out[i].
template <typename T, typename Functor>
void BarnesKernel(int tid, int stream_id, const T* u_lnt, int max_leaf_size,
                  const int* u_leaf_size, const T* u_q, const int* u_node_idx,
                  int num_active, float* u_out, Functor functor) {
  if (num_active <= 0) return;
  g_queues[tid * kNumStreams + stream_id].submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(num_active), [=](sycl::id<1> idx) {
      const int i = static_cast<int>(idx[0]);
      const int leaf_id = u_node_idx[i];
      if (leaf_id < 0) return;
      const int size = u_leaf_size[leaf_id];
      const T* leaf = u_lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
      const T q = u_q[i];

      float my_sum = 0.0f;
      for (int j = 0; j < size; ++j) {
        my_sum += functor(leaf[j], q);
      }
      u_out[i] += my_sum;
    });
  });
}

// KNN leaf reduction: one work-item per active slot merges the leaf's distances
// into the running sorted K-nearest set at u_out + i*K.
template <typename T, int K, typename Functor>
void KnnKernel(int tid, int stream_id, const T* u_lnt, int max_leaf_size,
               const int* u_leaf_size, const T* u_q, const int* u_node_idx,
               int num_active, float* u_out, Functor functor) {
  if (num_active <= 0) return;
  g_queues[tid * kNumStreams + stream_id].submit([&](sycl::handler& h) {
    h.parallel_for(sycl::range<1>(num_active), [=](sycl::id<1> idx) {
      const int i = static_cast<int>(idx[0]);
      const int leaf_id = u_node_idx[i];
      if (leaf_id < 0) return;
      const int size = u_leaf_size[leaf_id];
      const T* leaf = u_lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
      const T q = u_q[i];
      float* rank = u_out + i * K;

      for (int j = 0; j < size; ++j) {
        const float dist = functor(leaf[j], q);
        if (dist < rank[K - 1]) {
          int pos = K - 1;
          while (pos > 0 && rank[pos - 1] > dist) {
            rank[pos] = rank[pos - 1];
            --pos;
          }
          rank[pos] = dist;
        }
      }
    });
  });
}

// Match the explicit instantiation list of the other backends.
template void NearestNeighborKernel<Point4F, dist::Euclidean>(
    int tid, int stream_id, const Point4F* u_lnt, int max_leaf_size,
    const int* u_leaf_size, const Point4F* u_q, const int* u_node_idx,
    int num_active, float* u_out, dist::Euclidean functor);

template void BarnesKernel<Point4F, dist::Gravity>(
    int tid, int stream_id, const Point4F* u_lnt, int max_leaf_size,
    const int* u_leaf_size, const Point4F* u_q, const int* u_node_idx,
    int num_active, float* u_out, dist::Gravity functor);

template void KnnKernel<Point4F, 32, dist::Euclidean>(
    int tid, int stream_id, const Point4F* u_lnt, int max_leaf_size,
    const int* u_leaf_size, const Point4F* u_q, const int* u_node_idx,
    int num_active, float* u_out, dist::Euclidean functor);

// Additional distance metrics (NN/KNN) and interactions (BH) from the paper.
template void NearestNeighborKernel<Point4F, dist::Manhattan>(
    int, int, const Point4F*, int, const int*, const Point4F*, const int*, int,
    float*, dist::Manhattan);
template void NearestNeighborKernel<Point4F, dist::Chebyshev>(
    int, int, const Point4F*, int, const int*, const Point4F*, const int*, int,
    float*, dist::Chebyshev);
template void KnnKernel<Point4F, 32, dist::Manhattan>(int, int, const Point4F*,
                                                      int, const int*,
                                                      const Point4F*,
                                                      const int*, int, float*,
                                                      dist::Manhattan);
template void KnnKernel<Point4F, 32, dist::Chebyshev>(int, int, const Point4F*,
                                                      int, const int*,
                                                      const Point4F*,
                                                      const int*, int, float*,
                                                      dist::Chebyshev);
template void BarnesKernel<Point4F, dist::Gaussian>(int, int, const Point4F*,
                                                    int, const int*,
                                                    const Point4F*, const int*,
                                                    int, float*,
                                                    dist::Gaussian);
template void BarnesKernel<Point4F, dist::TopHat>(int, int, const Point4F*, int,
                                                  const int*, const Point4F*,
                                                  const int*, int, float*,
                                                  dist::TopHat);

}  // namespace redwood
