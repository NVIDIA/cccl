// SPDX-FileCopyrightText: Copyright (c) 2008-2013, NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/*! \file error_code.h
 *  \brief An object used to hold error values, such as those originating from the
 *         operating system or other low-level application program interfaces.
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

#include <cerrno>
#include <system_error>

THRUST_NAMESPACE_BEGIN

namespace system
{
/*! \addtogroup system_diagnostics
 *  \{
 */

//! Deprecated [Since 3.7]
using error_category // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_category instead") = ::std::error_category;

//! Deprecated [Since 3.7]
using error_code // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_code instead") = ::std::error_code;

//! Deprecated [Since 3.7]
using error_condition // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_condition instead") = ::std::error_condition;

//! A metafunction returning whether or not the parameter is an \p error_code enum.
//! Deprecated [Since 3.7]
template <typename T>
struct CCCL_DEPRECATED_BECAUSE("Use std::is_error_code_enum instead") is_error_code_enum : ::std::is_error_code_enum<T>
{};

//! A metafunction returning whether or not the parameter is an \p error_condition enum.
//! Deprecated [Since 3.7]
template <typename T>
struct CCCL_DEPRECATED_BECAUSE("Use std::is_error_condition_enum instead")
is_error_condition_enum : ::std::is_error_condition_enum<T>
{};

//! Deprecated [Since 3.7]
CCCL_DEPRECATED_BECAUSE("Use std::generic_category instead") _CCCL_HOST_API inline const ::std::error_category&
generic_category() noexcept
{
  return ::std::generic_category();
}

//! Deprecated [Since 3.7]
CCCL_DEPRECATED_BECAUSE("Use std::system_category instead") _CCCL_HOST_API inline const ::std::error_category&
system_category() noexcept
{
  return ::std::system_category();
}

namespace errc
{
//! An enum containing common error codes.
//! Deprecated [Since 3.7]
enum CCCL_DEPRECATED_BECAUSE("Use std::errc instead") errc_t // NOLINT(cppcoreguidelines-use-enum-class)
{
  address_family_not_supported       = EAFNOSUPPORT,
  address_in_use                     = EADDRINUSE,
  address_not_available              = EADDRNOTAVAIL,
  already_connected                  = EISCONN,
  argument_list_too_long             = E2BIG,
  argument_out_of_domain             = EDOM,
  bad_address                        = EFAULT,
  bad_file_descriptor                = EBADF,
  bad_message                        = EBADMSG,
  broken_pipe                        = EPIPE,
  connection_aborted                 = ECONNABORTED,
  connection_already_in_progress     = EALREADY,
  connection_refused                 = ECONNREFUSED,
  connection_reset                   = ECONNRESET,
  cross_device_link                  = EXDEV,
  destination_address_required       = EDESTADDRREQ,
  device_or_resource_busy            = EBUSY,
  directory_not_empty                = ENOTEMPTY,
  executable_format_error            = ENOEXEC,
  file_exists                        = EEXIST,
  file_too_large                     = EFBIG,
  filename_too_long                  = ENAMETOOLONG,
  function_not_supported             = ENOSYS,
  host_unreachable                   = EHOSTUNREACH,
  identifier_removed                 = EIDRM,
  illegal_byte_sequence              = EILSEQ,
  inappropriate_io_control_operation = ENOTTY,
  interrupted                        = EINTR,
  invalid_argument                   = EINVAL,
  invalid_seek                       = ESPIPE,
  io_error                           = EIO,
  is_a_directory                     = EISDIR,
  message_size                       = EMSGSIZE,
  network_down                       = ENETDOWN,
  network_reset                      = ENETRESET,
  network_unreachable                = ENETUNREACH,
  no_buffer_space                    = ENOBUFS,
  no_child_process                   = ECHILD,
  no_link                            = ENOLINK,
  no_lock_available                  = ENOLCK,
  no_message_available               = ENODATA,
  no_message                         = ENOMSG,
  no_protocol_option                 = ENOPROTOOPT,
  no_space_on_device                 = ENOSPC,
  no_stream_resources                = ENOSR,
  no_such_device_or_address          = ENXIO,
  no_such_device                     = ENODEV,
  no_such_file_or_directory          = ENOENT,
  no_such_process                    = ESRCH,
  not_a_directory                    = ENOTDIR,
  not_a_socket                       = ENOTSOCK,
  not_a_stream                       = ENOSTR,
  not_connected                      = ENOTCONN,
  not_enough_memory                  = ENOMEM,
  not_supported                      = ENOTSUP,
  operation_canceled                 = ECANCELED,
  operation_in_progress              = EINPROGRESS,
  operation_not_permitted            = EPERM,
  operation_not_supported            = EOPNOTSUPP,
  operation_would_block              = EWOULDBLOCK,
  owner_dead                         = EOWNERDEAD,
  permission_denied                  = EACCES,
  protocol_error                     = EPROTO,
  protocol_not_supported             = EPROTONOSUPPORT,
  read_only_file_system              = EROFS,
  resource_deadlock_would_occur      = EDEADLK,
  resource_unavailable_try_again     = EAGAIN,
  result_out_of_range                = ERANGE,
  state_not_recoverable              = ENOTRECOVERABLE,
  stream_timeout                     = ETIME,
  text_file_busy                     = ETXTBSY,
  timed_out                          = ETIMEDOUT,
  too_many_files_open_in_system      = ENFILE,
  too_many_files_open                = EMFILE,
  too_many_links                     = EMLINK,
  too_many_symbolic_link_levels      = ELOOP,
  value_too_large                    = EOVERFLOW,
  wrong_protocol_type                = EPROTOTYPE,
}; // end errc_t

_CCCL_SUPPRESS_DEPRECATED_PUSH

//! \return <tt>std::error_code(static_cast<int>(e), std::generic_category())</tt>
//! Deprecated [Since 3.7]
CCCL_DEPRECATED_BECAUSE("Use std::make_error_code with std::errc instead") _CCCL_HOST_API inline ::std::error_code
make_error_code(errc_t e) noexcept
{
  return ::std::error_code(static_cast<int>(e), ::std::generic_category());
}

//! \return <tt>std::error_condition(static_cast<int>(e), std::generic_category())</tt>
//! Deprecated [Since 3.7]
CCCL_DEPRECATED_BECAUSE("Use std::make_error_condition with std::errc instead")
_CCCL_HOST_API inline ::std::error_condition
make_error_condition(errc_t e) noexcept
{
  return ::std::error_condition(static_cast<int>(e), ::std::generic_category());
}

_CCCL_SUPPRESS_DEPRECATED_POP
} // end namespace errc

_CCCL_SUPPRESS_DEPRECATED_PUSH
using errc::make_error_code;
using errc::make_error_condition;
_CCCL_SUPPRESS_DEPRECATED_POP

/*! \} // end system_diagnostics
 */
} // namespace system

// import names into thrust::

//! Deprecated [Since 3.7]
using error_category // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_category instead") = ::std::error_category;

//! Deprecated [Since 3.7]
using error_code // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_code instead") = ::std::error_code;

//! Deprecated [Since 3.7]
using error_condition // NOLINT(readability-redundant-qualified-alias)
  CCCL_DEPRECATED_BECAUSE("Use std::error_condition instead") = ::std::error_condition;

_CCCL_SUPPRESS_DEPRECATED_PUSH
using system::generic_category;
using system::is_error_code_enum;
using system::is_error_condition_enum;
using system::make_error_code;
using system::make_error_condition;
using system::system_category;
_CCCL_SUPPRESS_DEPRECATED_POP

namespace errc = system::errc;

THRUST_NAMESPACE_END

_CCCL_SUPPRESS_DEPRECATED_PUSH
namespace std
{
template <>
struct is_error_condition_enum<THRUST_NS_QUALIFIER::system::errc::errc_t> : true_type
{};
} // namespace std
_CCCL_SUPPRESS_DEPRECATED_POP
