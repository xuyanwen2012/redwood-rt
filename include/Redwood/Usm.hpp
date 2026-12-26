#pragma once

#include <cstddef>
#include <new>
#include <vector>

namespace redwood {

// Memory that both the CPU and the accelerator can access. Call redwood::Init()
// first: SYCL binds the memory to the context created there.
void* UsmMalloc(std::size_t n);
void UsmFree(void* ptr);

template <typename T>
T* UsmMalloc(std::size_t n) {
  return static_cast<T*>(UsmMalloc(n * sizeof(T)));
}

template <typename T>
class UsmAlloc {
 public:
  // must not change name
  using value_type = T;
  using pointer = value_type*;

  UsmAlloc() noexcept = default;

  template <typename U>
  UsmAlloc(const UsmAlloc<U>&) noexcept {}

  // must not change name
  value_type* allocate(std::size_t n, const void* = nullptr) {
    void* ptr = UsmMalloc(n * sizeof(value_type));
    if (ptr == nullptr && n > 0) throw std::bad_alloc();
    return static_cast<value_type*>(ptr);
  }

  void deallocate(pointer p, std::size_t) { UsmFree(p); }
};

/* Equality operators */
template <class T, class U>
bool operator==(const UsmAlloc<T>&, const UsmAlloc<U>&) {
  return true;
}

template <class T, class U>
bool operator!=(const UsmAlloc<T>&, const UsmAlloc<U>&) {
  return false;
}

template <typename T>
using UsmVector = std::vector<T, redwood::UsmAlloc<T>>;
}  // namespace redwood
