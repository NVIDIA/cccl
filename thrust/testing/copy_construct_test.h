#pragma once

#include <thrust/detail/config.h>

#include <nv/target>

#include <cstddef>

// A type whose copy constructor records whether it ran as device or host code. Used to verify
// that algorithms like uninitialized_copy/uninitialized_fill actually construct elements on the
// system they claim to target.
struct CopyConstructTest
{
  _CCCL_HIDE_FROM_ABI CopyConstructTest() = default;

  _CCCL_HOST_DEVICE_API CopyConstructTest(const CopyConstructTest&)
  {
    NV_IF_TARGET(NV_IS_DEVICE,
                 (copy_constructed_on_device = true; copy_constructed_on_host = false;),
                 (copy_constructed_on_device = false; copy_constructed_on_host = true;));
  }

  _CCCL_HIDE_FROM_ABI CopyConstructTest& operator=(const CopyConstructTest&) = default;

  bool copy_constructed_on_host{false};
  bool copy_constructed_on_device{false};
};

struct is_copy_constructed_on_device
{
  _CCCL_HOST_DEVICE_API bool operator()(const CopyConstructTest& t) const
  {
    return t.copy_constructed_on_device;
  }
};

struct is_copy_constructed_on_host
{
  _CCCL_HOST_DEVICE_API bool operator()(const CopyConstructTest& t) const
  {
    return t.copy_constructed_on_host;
  }
};

// Trivially copy constructible, but assigning to it is visible, so an algorithm that constructs elements in raw
// storage must not assign instead (see https://github.com/NVIDIA/cccl/issues/723)
struct AssignmentTest
{
  int value{0};
  bool assigned{false};

  _CCCL_HIDE_FROM_ABI AssignmentTest()                      = default;
  _CCCL_HIDE_FROM_ABI AssignmentTest(const AssignmentTest&) = default;

  _CCCL_HOST_DEVICE_API explicit AssignmentTest(int v)
      : value(v)
  {}

  _CCCL_HOST_DEVICE_API AssignmentTest& operator=(const AssignmentTest& other)
  {
    value    = other.value;
    assigned = true;
    return *this;
  }
};

// Constructing from an int and assigning an int give different values, so the two cannot replace each other
struct ConstructFromIntTest
{
  int value;

  _CCCL_HOST_DEVICE_API ConstructFromIntTest(int x)
      : value(x + 1)
  {}

  _CCCL_HOST_DEVICE_API ConstructFromIntTest& operator=(int x)
  {
    value = x - 1;
    return *this;
  }
};

// Like ConstructFromIntTest, but the constructor from int is explicit
struct ExplicitFromIntTest
{
  int value;

  _CCCL_HOST_DEVICE_API explicit ExplicitFromIntTest(int x)
      : value(x + 1)
  {}

  _CCCL_HOST_DEVICE_API ExplicitFromIntTest& operator=(int x)
  {
    value = x - 1;
    return *this;
  }
};

// Raw, uninitialized host storage for n elements of T
template <typename T, std::size_t N>
struct UninitializedStorage
{
  alignas(T) unsigned char bytes[N * sizeof(T)]{};

  _CCCL_HOST_API T* begin()
  {
    return reinterpret_cast<T*>(bytes);
  }

  _CCCL_HOST_API T* end()
  {
    return begin() + N;
  }
};
