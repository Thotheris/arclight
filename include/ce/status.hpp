#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

namespace ce {

enum class ErrorCode : uint16_t {
    Ok = 0,
    InvalidConfig,
    InvalidArgument,
    UnsupportedFormat,
    UnsupportedVersion,
    IntegrityError,
    ShapeMismatch,
    OutOfMemory,
    DeviceError,
    NotImplemented,
    IoError,
    InternalError,
    Cancelled,
};

[[nodiscard]] constexpr std::string_view error_code_name(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok:                 return "Ok";
        case ErrorCode::InvalidConfig:      return "InvalidConfig";
        case ErrorCode::InvalidArgument:    return "InvalidArgument";
        case ErrorCode::UnsupportedFormat:  return "UnsupportedFormat";
        case ErrorCode::UnsupportedVersion: return "UnsupportedVersion";
        case ErrorCode::IntegrityError:     return "IntegrityError";
        case ErrorCode::ShapeMismatch:      return "ShapeMismatch";
        case ErrorCode::OutOfMemory:        return "OutOfMemory";
        case ErrorCode::DeviceError:        return "DeviceError";
        case ErrorCode::NotImplemented:     return "NotImplemented";
        case ErrorCode::IoError:            return "IoError";
        case ErrorCode::InternalError:      return "InternalError";
        case ErrorCode::Cancelled:          return "Cancelled";
    }
    return "Unknown";
}

struct Error {
    ErrorCode code = ErrorCode::Ok;
    std::string field;
    std::string message;

    [[nodiscard]] constexpr bool ok() const noexcept {
        return code == ErrorCode::Ok;
    }

    [[nodiscard]] static Error make(ErrorCode c, std::string_view f, std::string_view msg) {
        return Error{c, std::string(f), std::string(msg)};
    }

    [[nodiscard]] std::string format() const {
        std::string out(error_code_name(code));
        if (!field.empty()) {
            out += " [";
            out += field;
            out += "]";
        }
        if (!message.empty()) {
            out += ": ";
            out += message;
        }
        return out;
    }
};

template <typename T>
class [[nodiscard]] Result {
public:
    using value_type = T;

    template <typename U = T>
        requires (!std::same_as<std::remove_cvref_t<U>, Result> &&
                  !std::same_as<std::remove_cvref_t<U>, Error> &&
                  std::is_constructible_v<T, U>)
    constexpr Result(U&& value) noexcept(std::is_nothrow_constructible_v<T, U>)
        : storage_(std::in_place_index<0>, std::forward<U>(value)) {}

    constexpr Result(Error err) noexcept(std::is_nothrow_move_constructible_v<Error>)
        : storage_(std::in_place_index<1>, std::move(err)) {}

    [[nodiscard]] static constexpr Result ok(T value) noexcept(std::is_nothrow_move_constructible_v<T>) {
        return Result(std::move(value));
    }

    [[nodiscard]] static Result err(ErrorCode code, std::string_view field, std::string_view msg) {
        return Result(Error::make(code, field, msg));
    }

    [[nodiscard]] constexpr bool has_value() const noexcept {
        return storage_.index() == 0;
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return has_value();
    }

    [[nodiscard]] constexpr T& value() & noexcept {
        return *std::get_if<0>(&storage_);
    }

    [[nodiscard]] constexpr const T& value() const& noexcept {
        return *std::get_if<0>(&storage_);
    }

    [[nodiscard]] constexpr T&& value() && noexcept {
        return std::move(*std::get_if<0>(&storage_));
    }

    [[nodiscard]] constexpr Error& error() & noexcept {
        return *std::get_if<1>(&storage_);
    }

    [[nodiscard]] constexpr const Error& error() const& noexcept {
        return *std::get_if<1>(&storage_);
    }

    [[nodiscard]] constexpr T& operator*() & noexcept { return value(); }
    [[nodiscard]] constexpr const T& operator*() const& noexcept { return value(); }
    [[nodiscard]] constexpr T* operator->() noexcept { return std::get_if<0>(&storage_); }
    [[nodiscard]] constexpr const T* operator->() const noexcept { return std::get_if<0>(&storage_); }

    template <typename U>
    [[nodiscard]] constexpr T value_or(U&& fallback) const& {
        return has_value() ? value() : static_cast<T>(std::forward<U>(fallback));
    }

private:
    std::variant<T, Error> storage_;
};

template <>
class [[nodiscard]] Result<void> {
public:
    using value_type = void;

    constexpr Result() noexcept = default;

    Result(Error err) noexcept(std::is_nothrow_move_constructible_v<Error>)
        : error_(std::move(err)) {}

    [[nodiscard]] static constexpr Result ok() noexcept {
        return Result();
    }

    [[nodiscard]] static Result err(ErrorCode code, std::string_view field, std::string_view msg) {
        return Result(Error::make(code, field, msg));
    }

    [[nodiscard]] constexpr bool has_value() const noexcept {
        return error_.ok();
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept {
        return has_value();
    }

    [[nodiscard]] constexpr Error& error() & noexcept { return error_; }
    [[nodiscard]] constexpr const Error& error() const& noexcept { return error_; }

private:
    Error error_{};
};

} // namespace ce
