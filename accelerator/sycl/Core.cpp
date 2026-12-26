#include "Redwood/Core.hpp"

#include <iostream>
#include <sycl/sycl.hpp>
#include <vector>

#include "Consts.hpp"

// Backend-wide SYCL state, shared with Usm.cpp and Kernel.cpp via extern.
// USM allocations bind to this context, so Init() must run before UsmMalloc().
sycl::device g_device;
sycl::context g_context;
std::vector<sycl::queue> g_queues;  // kNumStreams per CPU thread

namespace redwood {

void Init(int num_threads) {
  // default_selector_v picks the best available device. In CI / containers
  // that is typically the OpenCL CPU runtime; on a SYCL-capable GPU it picks
  // the GPU. gpu_selector_v would abort when no GPU is present.
  // Later calls only change the number of queues, so that memory allocated
  // before them stays valid.
  if (g_queues.empty()) {
    g_device = sycl::device(sycl::default_selector_v);
    g_context = sycl::context(g_device);
    std::cout << "redwood(SYCL)::Init device: "
              << g_device.get_info<sycl::info::device::name>() << std::endl;
  }

  // In order, like CUDA streams: two reductions into the same results must not
  // overlap.
  g_queues.clear();
  for (int i = 0; i < num_threads * kNumStreams; ++i) {
    g_queues.emplace_back(g_context, g_device,
                          sycl::property::queue::in_order());
  }
}

void DeviceStreamSynchronize(int tid, int stream_id) {
  g_queues[tid * kNumStreams + stream_id].wait_and_throw();
}

void DeviceSynchronize() {
  for (auto& q : g_queues) q.wait_and_throw();
}

void AttachStreamMem(int /*tid*/, int /*stream_id*/, void* /*addr*/) {
  // No-op: malloc_shared memory is accessible from every queue in the context.
}

}  // namespace redwood
