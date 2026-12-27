#include <limits>
#include <vector>

#include "CudaUtils.cuh"
#include "Functors/DistanceMetrics.hpp"
#include "Redwood/Kernel.hpp"
#include "Redwood/Point.hpp"

namespace redwood {

extern std::vector<cudaStream_t> streams;

////////////////////////////////////////////////////////////////////////////////
// Device kernels for the leaf reductions
//
// One warp per slot: its 32 lanes share the points of one leaf, so they read
// consecutive memory. A block holds only a few slots, so even a small batch is
// spread over many blocks and can use every SM. The results match the CPU and
// SYCL backends, so the same tests validate all three.
////////////////////////////////////////////////////////////////////////////////

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 8;
constexpr int kBlockSize = kWarpSize * kWarpsPerBlock;

// Blocks needed to give each slot a warp.
constexpr int GridSize(const int num_active) {
  return (num_active + kWarpsPerBlock - 1) / kWarpsPerBlock;
}

__device__ __forceinline__ int SlotOfThisWarp() {
  return blockIdx.x * kWarpsPerBlock + threadIdx.x / kWarpSize;
}

__device__ __forceinline__ int LaneOfThisThread() {
  return threadIdx.x % kWarpSize;
}

// Combines the values of all lanes. Only lane 0 gets the result.
template <typename Op>
__device__ __forceinline__ float WarpReduce(float value, const Op op) {
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value = op(value, __shfl_down_sync(0xffffffffu, value, offset));
  }
  return value;
}

template <typename T, typename Functor>
__global__ void BarnesKernelImpl(const T* lnt, const int* leaf_size, const T* q,
                                 const int* node_idx, float* out,
                                 int num_active, int max_leaf_size,
                                 Functor functor) {
  const int i = SlotOfThisWarp();
  if (i >= num_active) return;
  const int leaf_id = node_idx[i];
  if (leaf_id < 0) return;
  const int size = leaf_size[leaf_id];
  const T* leaf = lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
  const T qi = q[i];
  const int lane = LaneOfThisThread();

  float my_sum = 0.0f;
  for (int j = lane; j < size; j += kWarpSize) my_sum += functor(leaf[j], qi);

  const float sum =
      WarpReduce(my_sum, [](const float a, const float b) { return a + b; });
  if (lane == 0) out[i] += sum;
}

// The K nearest distances are spread over the warp: lane t holds rank t.
template <typename T, int K, typename Functor>
__global__ void KnnKernelImpl(const T* lnt, const int* leaf_size, const T* q,
                              const int* node_idx, float* out, int num_active,
                              int max_leaf_size, Functor functor) {
  static_assert(K <= kWarpSize, "each lane holds one of the K distances");
  constexpr unsigned kAllLanes = 0xffffffffu;
  constexpr float kFar = std::numeric_limits<float>::max();

  const int i = SlotOfThisWarp();
  if (i >= num_active) return;
  const int leaf_id = node_idx[i];
  if (leaf_id < 0) return;
  const int size = leaf_size[leaf_id];
  const T* leaf = lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
  const T qi = q[i];
  const int lane = LaneOfThisThread();

  float rank = lane < K ? out[i * K + lane] : kFar;
  float worst = __shfl_sync(kAllLanes, rank, K - 1);

  for (int begin = 0; begin < size; begin += kWarpSize) {
    const int j = begin + lane;
    const float dist = j < size ? functor(leaf[j], qi) : kFar;

    // Insert the lanes' distances one after the other. The set only gets
    // closer, so a distance that is too far now stays too far.
    unsigned candidates = __ballot_sync(kAllLanes, dist < worst);
    while (candidates != 0) {
      const float next = __shfl_sync(kAllLanes, dist, __ffs(candidates) - 1);
      candidates &= candidates - 1;

      // Everything farther than `next` moves up by one lane.
      const float below = __shfl_up_sync(kAllLanes, rank, 1);
      if (rank > next) rank = lane > 0 ? fmaxf(below, next) : next;
    }
    worst = __shfl_sync(kAllLanes, rank, K - 1);
  }

  if (lane < K) out[i * K + lane] = rank;
}

template <typename T, typename Functor>
__global__ void NnMinKernelImpl(const T* lnt, const int* leaf_size, const T* q,
                                const int* node_idx, float* out, int num_active,
                                int max_leaf_size, Functor functor) {
  const int i = SlotOfThisWarp();
  if (i >= num_active) return;
  const int leaf_id = node_idx[i];
  if (leaf_id < 0) return;
  const int size = leaf_size[leaf_id];
  const T* leaf = lnt + static_cast<std::size_t>(leaf_id) * max_leaf_size;
  const T qi = q[i];
  const int lane = LaneOfThisThread();

  float my_min = std::numeric_limits<float>::max();
  for (int j = lane; j < size; j += kWarpSize) {
    my_min = fminf(my_min, functor(leaf[j], qi));
  }

  const float min = WarpReduce(
      my_min, [](const float a, const float b) { return fminf(a, b); });
  if (lane == 0) out[i] = fminf(out[i], min);
}

////////////////////////////////////////////////////////////////////////////////
// Wrapper functions for kernel launch
////////////////////////////////////////////////////////////////////////////////

template <typename T, typename Functor>
void NearestNeighborKernel(const int tid, int stream_id, const T* u_lnt,
                           int max_leaf_size, const int* u_leaf_size,
                           const T* u_q, const int* u_node_idx, int num_active,
                           float* u_out, Functor functor) {
  if (num_active <= 0) return;  // an empty grid is a launch error
  const auto my_stream_id = tid * kNumStreams + stream_id;
  NnMinKernelImpl<<<GridSize(num_active), kBlockSize, 0,
                    streams[my_stream_id]>>>(u_lnt, u_leaf_size, u_q,
                                             u_node_idx, u_out, num_active,
                                             max_leaf_size, functor);
  HANDLE_ERROR(cudaGetLastError());
}

template <typename T, typename Functor>
void BarnesKernel(const int tid, int stream_id, const T* u_lnt,
                  int max_leaf_size, const int* u_leaf_size, const T* u_q,
                  const int* u_node_idx, int num_active, float* u_out,
                  Functor functor) {
  if (num_active <= 0) return;  // an empty grid is a launch error
  const auto my_stream_id = tid * kNumStreams + stream_id;
  BarnesKernelImpl<<<GridSize(num_active), kBlockSize, 0,
                     streams[my_stream_id]>>>(u_lnt, u_leaf_size, u_q,
                                              u_node_idx, u_out, num_active,
                                              max_leaf_size, functor);
  HANDLE_ERROR(cudaGetLastError());
}

template <typename T, int K, typename Functor>
void KnnKernel(const int tid, int stream_id, const T* u_lnt, int max_leaf_size,
               const int* u_leaf_size, const T* u_q, const int* u_node_idx,
               int num_active, float* u_out, Functor functor) {
  if (num_active <= 0) return;  // an empty grid is a launch error
  const auto my_stream_id = tid * kNumStreams + stream_id;
  KnnKernelImpl<T, K>
      <<<GridSize(num_active), kBlockSize, 0, streams[my_stream_id]>>>(
          u_lnt, u_leaf_size, u_q, u_node_idx, u_out, num_active, max_leaf_size,
          functor);
  HANDLE_ERROR(cudaGetLastError());
}

// Instantiating the ones we are using
template void NearestNeighborKernel<Point4F, dist::Euclidean>(
    int tid, int stream_id, const Point4F* u_lnt, int max_leaf_size,
    const int* u_leaf_size, const Point4F* u_q, const int* u_node_idx,
    int num_active, float* u_out, dist::Euclidean functor_type);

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
