#pragma once

namespace redwood {

// The functions that every backend implements, together with Usm.hpp and
// Kernel.hpp.

// Sets up two work streams for each CPU thread. Call it before anything else.
void Init(int num_threads);

// Waits for everything, or for one stream of one thread.
void DeviceSynchronize();
void DeviceStreamSynchronize(int tid, int stream_id);

// Tells the backend that only this stream uses `addr`, so the CPU may touch it
// while other streams run. Only CUDA needs this.
void AttachStreamMem(int tid, int stream_id, void* addr);

}  // namespace redwood
