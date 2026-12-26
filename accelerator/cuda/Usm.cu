#include "CudaUtils.cuh"
#include "Redwood/Usm.hpp"

namespace redwood {

void* UsmMalloc(std::size_t n) {
  if (n == 0) return nullptr;
  void* tmp;
  HANDLE_ERROR(cudaMallocManaged(&tmp, n));
  return tmp;
}

void UsmFree(void* ptr) {
  if (ptr) {
    HANDLE_ERROR(cudaFree(ptr));
  }
}

}  // namespace redwood
