#include <vector>

#include "CudaUtils.cuh"
#include "Redwood/Core.hpp"

namespace redwood {

std::vector<cudaStream_t> streams;

__global__ void CudaWarmup() {
  const auto tid = blockIdx.x * blockDim.x + threadIdx.x;
  float ia, ib;
  ia = ib = 0.0f;
  ib += ia + tid;
}

void Init(const int num_threads) {
  for (auto stream : streams) HANDLE_ERROR(cudaStreamDestroy(stream));
  streams.resize(num_threads * kNumStreams);
  for (int tid = 0; tid < num_threads; ++tid) {
    for (int stream_id = 0; stream_id < kNumStreams; stream_id++) {
      HANDLE_ERROR(cudaStreamCreate(&streams[tid * kNumStreams + stream_id]));
    }
  }

  CudaWarmup<<<1, 1024>>>();
  DeviceSynchronize();
}

void DeviceSynchronize() { HANDLE_ERROR(cudaDeviceSynchronize()); }

void DeviceStreamSynchronize(const int tid, const int stream_id) {
  HANDLE_ERROR(cudaStreamSynchronize(streams[tid * kNumStreams + stream_id]));
}

void AttachStreamMem(const int tid, const int stream_id, void* addr) {
  HANDLE_ERROR(
      cudaStreamAttachMemAsync(streams[tid * kNumStreams + stream_id], addr));
}

}  // namespace redwood
