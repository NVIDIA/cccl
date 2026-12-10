// SPDX-FileCopyrightText: Copyright (c) 2008-2021, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file
 *  \brief A pointer to a variable which resides in memory associated with a
 *  system.
 */

#pragma once

#include <thrust/detail/config.h>

#ifdef _CCCL_IMPLICIT_SYSTEM_HEADER_GCC
#  pragma GCC system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_CLANG)
#  pragma clang system_header
#elif defined(_CCCL_IMPLICIT_SYSTEM_HEADER_MSVC)
#  pragma system_header
#endif // no system header

#include <thrust/detail/reference_forward_declaration.h>
#include <thrust/detail/type_traits/pointer_traits.h>
#include <thrust/detail/use_default.h>
#include <thrust/iterator/iterator_adaptor.h>
#include <thrust/iterator/iterator_facade.h>
#include <thrust/iterator/iterator_traversal_tags.h>

#include <cuda/std/__cstddef/types.h>
#include <cuda/std/__host_stdlib/iosfwd>
#include <cuda/std/__host_stdlib/memory>
#include <cuda/std/__iterator/iterator_traits.h> // IWYU pragma: keep
#include <cuda/std/__memory/addressof.h>
#include <cuda/std/__memory/pointer_traits.h>
#include <cuda/std/__type_traits/conditional.h>
#include <cuda/std/__type_traits/enable_if.h>
#include <cuda/std/__type_traits/is_reference.h>
#include <cuda/std/__type_traits/is_same.h>
#include <cuda/std/__type_traits/is_void.h>
#include <cuda/std/__type_traits/remove_cv.h>
#include <cuda/std/__type_traits/remove_cvref.h>
#include <cuda/std/__type_traits/remove_pointer.h>
#include <cuda/std/__type_traits/type_identity.h>
#include <cuda/std/__type_traits/void_t.h>

THRUST_NAMESPACE_BEGIN
template <typename Element, typename Tag, typename Reference = use_default, typename Derived = use_default>
class pointer;
THRUST_NAMESPACE_END

// Specialize `std::iterator_traits` (picked up by cuda::std::iterator_traits) to avoid problems with the name of
// pointer's constructor shadowing its nested pointer type. We do this before pointer is defined so the specialization
// is correctly used inside the definition.
template <typename Element, typename Tag, typename Reference, typename Derived>
struct std::iterator_traits<THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>>
{
  using pointer           = Element*; // must match the return type of pointer::operator->()
  using iterator_category = typename THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>::iterator_category;
  using value_type        = typename THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>::value_type;
  using difference_type   = typename THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>::difference_type;
  using reference         = typename THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>::reference;
};

THRUST_NAMESPACE_BEGIN
namespace detail
{
// this metafunction computes the type of iterator_adaptor thrust::pointer should inherit from
template <typename Element, typename Tag, typename Reference, typename Derived>
struct pointer_base
{
  // void pointers should have no element type
  // note that we remove_cv from the Element type to get the value_type
  using value_type = typename ::cuda::std::conditional_t<::cuda::std::is_void_v<::cuda::std::remove_cvref_t<Element>>,
                                                         ::cuda::std::type_identity<void>,
                                                         ::cuda::std::remove_cv<Element>>::type;

  // if no Derived type is given, just use pointer
  using derived_type = ::cuda::std::
    conditional_t<::cuda::std::is_same_v<Derived, use_default>, pointer<Element, Tag, Reference, Derived>, Derived>;

  // void pointers should have no reference type
  // if no Reference type is given, just use reference
  using reference_type = typename ::cuda::std::conditional_t<
    ::cuda::std::is_void_v<::cuda::std::remove_cvref_t<Element>>,
    ::cuda::std::type_identity<void>,
    ::cuda::std::conditional_t<::cuda::std::is_same_v<Reference, use_default>,
                               ::cuda::std::type_identity<reference<Element, derived_type>>,
                               ::cuda::std::type_identity<Reference>>>::type;

  using type =
    iterator_adaptor<derived_type, Element*, value_type, Tag, random_access_traversal_tag, reference_type, std::ptrdiff_t>;
};
} // namespace detail

/*! \addtogroup memory_management Memory Management
 *  \{
 */

// the base type for all of thrust's tagged pointers.
// for reasonable pointer-like semantics, derived types should reimplement the following:
// 1. no-argument constructor
// 2. constructor from OtherElement *
// 3. constructor from OtherPointer related by convertibility
// 4. constructor from OtherPointer to void
// 5. assignment from OtherPointer related by convertibility
// These should just call the corresponding members of pointer.

/*! \p pointer stores a pointer to an object allocated in memory. Like \p device_ptr, this
 *  type ensures type safety when dispatching standard algorithms on ranges resident in memory.
 *
 *  \p pointer generalizes \p device_ptr by relaxing the backend system associated with the \p pointer.
 *  Instead of the backend system specified by \p THRUST_DEVICE_SYSTEM, \p pointer's
 *  system is given by its second template parameter, \p Tag. For the purpose of Thrust dispatch,
 *  <tt>device_ptr<Element></tt> and <tt>pointer<Element,device_system_tag></tt> are considered equivalent.
 *
 *  The raw pointer encapsulated by a \p pointer may be obtained through its <tt>get</tt> member function
 *  or the \p raw_pointer_cast free function.
 *
 *  \tparam Element specifies the type of the pointed-to object.
 *
 *  \tparam Tag specifies the system with which this \p pointer is associated. This may be any Thrust
 *          backend system, or a user-defined tag.
 *
 *  \tparam Reference allows the client to specify the reference type returned upon derereference.
 *          By default, this type is <tt>reference<Element,pointer></tt>.
 *
 *  \tparam Derived allows the client to specify the name of the derived type when \p pointer is used as
 *          a base class. This is useful to ensure that arithmetic on values of the derived type return
 *          values of the derived type as a result. By default, this type is <tt>pointer<Element,Tag,Reference></tt>.
 *
 *  \note \p pointer is not a smart pointer; it is the client's responsibility to deallocate memory
 *        pointer to by \p pointer.
 *
 *  \see device_ptr
 *  \see reference
 *  \see raw_pointer_cast
 */
template <typename Element, typename Tag, typename Reference, typename Derived>
class pointer : public detail::pointer_base<Element, Tag, Reference, Derived>::type
{
  using super_t      = typename detail::pointer_base<Element, Tag, Reference, Derived>::type;
  using derived_type = typename detail::pointer_base<Element, Tag, Reference, Derived>::derived_type;

  // friend iterator_core_access to give it access to dereference
  friend class iterator_core_access;

  template <typename SuperRef = typename super_t::reference>
  _CCCL_HOST_DEVICE_API SuperRef dereference() const
  {
    const auto& derived_ptr = static_cast<const derived_type&>(*this);
    if constexpr (::cuda::std::is_reference_v<SuperRef>)
    {
      // Implementation for dereference() when Reference is Element&, e.g. cuda's managed_memory_pointer
      return *derived_ptr.get();
    }
    else
    {
      // Implementation for pointers with proxy references:
      return SuperRef(derived_ptr);
    }
  }

  // don't provide access to this part of super_t's interface
  using super_t::base;
  using typename super_t::base_type;

public:
  /*! The type of the raw pointer
   */
  using raw_pointer = typename super_t::base_type;

  /*! \p pointer's default constructor initializes its encapsulated pointer to \c 0
   */
  _CCCL_HOST_DEVICE_API pointer()
      : super_t(static_cast<Element*>(nullptr))
  {}

  // NOTE: This is needed so that Thrust smart pointers can be used in `std::unique_ptr`.
  _CCCL_HOST_DEVICE_API pointer(::cuda::std::nullptr_t)
      : super_t(static_cast<Element*>(nullptr))
  {}

  /*! This constructor allows construction of a <tt>pointer<const T, ...></tt> from a <tt>T*</tt>.
   *
   *  \param ptr A raw pointer to copy from, presumed to point to a location in \p Tag's memory.
   *  \tparam OtherElement \p OtherElement shall be convertible to \p Element.
   */
  // XXX consider making the pointer implementation a template parameter which defaults to Element *
  template <typename OtherElement>
  _CCCL_HOST_DEVICE_API explicit pointer(OtherElement* ptr)
      : super_t(ptr)
  {}

  /*! This constructor allows initialization from another pointer-like object.
   *
   *  \param other The \p OtherPointer to copy.
   *
   *  \tparam OtherPointer The tag associated with \p OtherPointer shall be convertible to \p Tag,
   *                       and its element type shall be convertible to \p Element.
   */
  template <typename OtherPointer, detail::enable_if_pointer_is_convertible_t<OtherPointer, pointer>* = nullptr>
  _CCCL_HOST_DEVICE_API pointer(const OtherPointer& other)
      : super_t(static_cast<Element*>(::cuda::std::to_address(other)))
  {}

#ifndef _CCCL_DOXYGEN_INVOKED // Doxygen cannot handle this constructor and creates a duplicate ID with the ctor above
  // OtherPointer's element_type shall be void
  // OtherPointer's system shall be convertible to Tag
  template <typename OtherPointer,
            detail::enable_if_void_pointer_is_system_convertible_t<OtherPointer, pointer>* = nullptr>
  _CCCL_HOST_DEVICE_API explicit pointer(const OtherPointer& other)
      : super_t(static_cast<Element*>(::cuda::std::to_address(other)))
  {}
#endif

  // assignment

  // NOTE: This is needed so that Thrust smart pointers can be used in `std::unique_ptr`.
  //
  // pointer is a CRTP base, so derived_type& is the correct return type. Returning pointer&
  // instead would slice off the derived type.
  // NOLINTBEGIN(misc-unconventional-assign-operator): CRTP base, see above
  _CCCL_HOST_DEVICE_API derived_type& operator=(::cuda::std::nullptr_t)
  {
    super_t::base_reference() = nullptr;
    return static_cast<derived_type&>(*this);
  }
  // NOLINTEND(misc-unconventional-assign-operator)

  /*! Assignment operator allows assigning from another pointer-like object whose element type
   *  is convertible to \c Element.
   *
   *  \param other The other pointer-like object to assign from.
   *  \return <tt>*this</tt>
   *
   *  \tparam OtherPointer The tag associated with \p OtherPointer shall be convertible to \p Tag,
   *                       and its element type shall be convertible to \p Element.
   */
  // NOLINTBEGIN(misc-unconventional-assign-operator): CRTP base, see above
  template <typename OtherPointer>
  _CCCL_HOST_DEVICE_API detail::enable_if_pointer_is_convertible_t<OtherPointer, pointer, derived_type&>
  operator=(const OtherPointer& other)
  {
    super_t::base_reference() = ::cuda::std::to_address(other);
    return static_cast<derived_type&>(*this);
  }
  // NOLINTEND(misc-unconventional-assign-operator)

  // observers

  /*! \p get returns this \p pointer's encapsulated raw pointer.
   *  \return This \p pointer's raw pointer.
   */
  _CCCL_HOST_DEVICE_API Element* get() const
  {
    return super_t::base();
  }

  _CCCL_HOST_DEVICE_API Element* operator->() const
  {
    return super_t::base();
  }

  // NOTE: This is needed so that Thrust smart pointers can be used in `std::unique_ptr`.
  _CCCL_HOST_DEVICE_API explicit operator bool() const
  {
    return bool(get());
  }

  template <class T,
            ::cuda::std::enable_if_t<(::cuda::std::is_void_v<Element> || ::cuda::std::is_same_v<T, Element>), int> = 0>
  _CCCL_HOST_DEVICE_API static derived_type pointer_to(T& r)
  {
    return static_cast<derived_type>(::cuda::std::addressof(r));
  }

#if _CCCL_HOSTED()
  template <typename CharT, typename Traits>
  _CCCL_HOST_API friend std::basic_ostream<CharT, Traits>&
  operator<<(std::basic_ostream<CharT, Traits>& os, const pointer& p)
  {
    return os << p.get();
  }
#endif // _CCCL_HOSTED()

  // NOTE: This is needed so that Thrust smart pointers can be used in `std::unique_ptr`.
  _CCCL_HOST_DEVICE_API friend bool operator==(::cuda::std::nullptr_t, pointer p)
  {
    return nullptr == p.get();
  }

  _CCCL_HOST_DEVICE_API friend bool operator==(pointer p, ::cuda::std::nullptr_t)
  {
    return nullptr == p.get();
  }

  _CCCL_HOST_DEVICE_API friend bool operator!=(::cuda::std::nullptr_t, pointer p)
  {
    return !(nullptr == p);
  }

  _CCCL_HOST_DEVICE_API friend bool operator!=(pointer p, ::cuda::std::nullptr_t)
  {
    return !(nullptr == p);
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  [[nodiscard]]
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_equal<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool> operator==(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return lhs.get() == rhs.get();
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_equal<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator==(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_equal<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator!=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return !(lhs.get() == rhs.get());
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_equal<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator!=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator<(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return lhs.get() < rhs.get();
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator<(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator>=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return !(lhs.get() < rhs.get());
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator>=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator>(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return rhs.get() < lhs.get();
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator>(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator<=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs)
  {
    return !(rhs.get() < lhs.get());
  }

  template <typename OtherElement, typename OtherTag, typename OtherReference, typename OtherDerived>
  _CCCL_HOST_DEVICE_API friend ::cuda::std::enable_if_t<
    !detail::ptr_can_compare_less_than<pointer, pointer<OtherElement, OtherTag, OtherReference, OtherDerived>>,
    bool>
  operator<=(pointer const& lhs, pointer<OtherElement, OtherTag, OtherReference, OtherDerived> const& rhs) = delete;
};

/*! \} // memory_management
 */

THRUST_NAMESPACE_END

_CCCL_BEGIN_NAMESPACE_CUDA_STD

// Specialize pointer traits for everything that has the raw_pointer alias
template <typename Pointer>
struct pointer_traits<Pointer, void_t<typename Pointer::raw_pointer>>
{
  using pointer         = Pointer;
  using element_type    = remove_pointer_t<typename Pointer::raw_pointer>;
  using difference_type = ptrdiff_t;

  template <typename U>
  using rebind = typename THRUST_NS_QUALIFIER::detail::rebind_pointer<pointer, U>::type;

  // Backwards compatibility with thrust::detail::pointer_traits
  using raw_pointer = typename pointer::raw_pointer;

  // Thrust historically provided a non-standard pointer_to for pointer<void>
  template <class T, enable_if_t<(is_void_v<element_type> || is_same_v<T, element_type>), int> = 0>
  [[nodiscard]] _CCCL_HOST_DEVICE_API static pointer pointer_to(T& r) noexcept(noexcept(::cuda::std::addressof(r)))
  {
    return pointer(static_cast<element_type*>(::cuda::std::addressof(r)));
  }

  //! @brief Retrieve the address of the element pointed at by an thrust pointer
  //! @param iter A thrust::pointer
  //! @return A pointer to the element pointed to by the thrust pointer
  [[nodiscard]] _CCCL_HOST_DEVICE_API static constexpr raw_pointer to_address(const pointer iter) noexcept
  {
    return iter.get();
  }
};

_CCCL_END_NAMESPACE_CUDA_STD

#if _CCCL_HOSTED()
// Specialize `std::pointer_traits` for `thrust::pointer`, mirroring the
// `cuda::std::pointer_traits` specialization above. The primary template
// computes `rebind` by replacing the first template argument of the pointer
// type, which would keep the original `Reference` type even though it depends
// on the element type being replaced. Delegate to
// `thrust::detail::rebind_pointer` instead, which rebinds the reference (and
// derived) type together with the element type.
template <typename Element, typename Tag, typename Reference, typename Derived>
struct std::pointer_traits<THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>>
{
  using pointer         = THRUST_NS_QUALIFIER::pointer<Element, Tag, Reference, Derived>;
  using element_type    = ::cuda::std::remove_pointer_t<typename pointer::raw_pointer>;
  using difference_type = ::std::ptrdiff_t;

  template <typename U>
  using rebind = typename THRUST_NS_QUALIFIER::detail::rebind_pointer<pointer, U>::type;

  // Thrust historically provided a non-standard pointer_to for pointer<void>
  template <
    class T,
    ::cuda::std::enable_if_t<(::cuda::std::is_void_v<element_type> || ::cuda::std::is_same_v<T, element_type>), int> = 0>
  [[nodiscard]] static pointer pointer_to(T& r) noexcept(noexcept(::cuda::std::addressof(r)))
  {
    return pointer(static_cast<element_type*>(::cuda::std::addressof(r)));
  }

  //! @brief Retrieve the address of the element pointed at by a thrust pointer
  //! @param p A thrust::pointer
  //! @return The raw pointer encapsulated by \p p
  [[nodiscard]] static constexpr element_type* to_address(const pointer& p) noexcept
  {
    return p.get();
  }
};
#endif // _CCCL_HOSTED()
