// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/iterator/iterator_categories.h>
#include <thrust/iterator/iterator_traversal_tags.h>

#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/is_convertible.h>

THRUST_NAMESPACE_BEGIN

namespace detail
{
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(...) -> void;

// host
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const random_access_host_iterator_tag&) -> random_access_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const bidirectional_host_iterator_tag&) -> bidirectional_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const forward_host_iterator_tag&) -> forward_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const input_host_iterator_tag&) -> single_pass_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const output_host_iterator_tag&) -> incrementable_traversal_tag;

// device
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const random_access_device_iterator_tag&)
  -> random_access_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const bidirectional_device_iterator_tag&)
  -> bidirectional_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const forward_device_iterator_tag&) -> forward_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const input_device_iterator_tag&) -> single_pass_traversal_tag;
_CCCL_HOST_DEVICE_API auto cat_to_traversal_impl(const output_device_iterator_tag&) -> incrementable_traversal_tag;

template <typename CategoryOrTraversal>
struct iterator_category_to_traversal
{
  using type _CCCL_NODEBUG =
    ::cuda::std::conditional_t<::cuda::std::is_convertible_v<CategoryOrTraversal, incrementable_traversal_tag>,
                               CategoryOrTraversal,
                               decltype(cat_to_traversal_impl(CategoryOrTraversal{}))>;
};

template <typename CategoryOrTraversal>
using iterator_category_to_traversal_t = typename iterator_category_to_traversal<CategoryOrTraversal>::type;
} // namespace detail

THRUST_NAMESPACE_END
