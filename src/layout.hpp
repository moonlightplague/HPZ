#pragma once

#include "internal.hpp"

namespace hpz::detail {

constexpr size_t file_header_size = 64;
constexpr size_t entry_size = 20;
constexpr size_t chunk_header_size = 128;
constexpr uint8_t magic[] = {'H', 'P', 'Z', 1};
constexpr uint16_t positions_flag = 1;
constexpr uint16_t domain_flag = 2;
constexpr uint8_t sliced_velocity_flag = 1;
constexpr uint8_t token_stream_flag = 2;
constexpr uint8_t token_cell = 1u << 0;
constexpr uint8_t token_count = 1u << 1;
constexpr uint8_t token_gap = 1u << 5;

} // namespace hpz::detail
