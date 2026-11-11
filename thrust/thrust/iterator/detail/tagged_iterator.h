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
#include <thrust/iterator/iterator_adaptor.h>
#include <thrust/iterator/iterator_traits.h>
#include <thrust/type_traits/is_contiguous_iterator.h>

#include <cuda/__iterator/contiguous_iterator_adaptor.h>
#include <cuda/std/__concepts/concept_macros.h>

THRUST_NAMESPACE_BEGIN
namespace detail
{
template <typename, typename>
class tagged_iterator;

template <typename Iterator, typename Tag>
using make_tagged_iterator_base =
  iterator_adaptor<tagged_iterator<Iterator, Tag>,
                   Iterator,
                   it_value_t<Iterator>,
                   Tag,
                   typename iterator_traversal<Iterator>::type,
                   it_reference_t<Iterator>,
                   it_difference_t<Iterator>>;

template <typename Iterator, typename Tag>
class tagged_iterator : public make_tagged_iterator_base<Iterator, Tag>
{
  using super_t = make_tagged_iterator_base<Iterator, Tag>;

public:
  _CCCL_HIDE_FROM_ABI tagged_iterator() = default;

  _CCCL_HOST_DEVICE_API explicit tagged_iterator(Iterator x)
      : super_t(x)
  {}

  //! @brief Rebuilds the stored iterator in place over the storage at @p ptrs.
  //! @param[in] ptrs The addresses of the storage that replaces the storage this iterator accesses.
  _CCCL_TEMPLATE(class... Ts)
  _CCCL_REQUIRES(::cuda::__iter_can_rebind<Iterator, ::cuda::std::tuple<Ts*...>>)
  // NOLINTNEXTLINE(readability-identifier-naming): libcu++ calls this by name
  _CCCL_HOST_DEVICE_API void __rebind(const ::cuda::std::tuple<Ts*...>& ptrs)
  {
    ::cuda::__rebind_iterator_adaptor(this->base_reference(), ptrs);
  }
};

//! \p make_tagged_iterator creates a \p tagged_iterator from a \c Iterator with system tag \c Tag.
//!
//! \tparam Tag Any system tag.
//! \tparam Iterator Any iterator type.
//! \param iter The iterator of interest.
//! \return An iterator whose system tag is \p Tag and whose behavior is otherwise equivalent to \p iter.
template <typename Tag, typename Iterator>
_CCCL_HOST_API auto make_tagged_iterator(Iterator iter) -> tagged_iterator<Iterator, Tag>
{
  return tagged_iterator<Iterator, Tag>(iter);
}
} // namespace detail

// tagged_iterator is trivial if its base iterator is.
template <typename BaseIterator, typename Tag>
struct proclaim_contiguous_iterator<detail::tagged_iterator<BaseIterator, Tag>> : is_contiguous_iterator<BaseIterator>
{};

THRUST_NAMESPACE_END
