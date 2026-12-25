#pragma once

namespace hpz::detail {

// The benchmark can select each host-side optimization independently.
#ifdef HPZ_ABLATION
inline unsigned ablation_options = 0;

inline bool batch_encode_downloads() { return (ablation_options & 1u) != 0; }
inline bool compact_token_gaps() { return (ablation_options & 2u) != 0; }
#else
constexpr bool batch_encode_downloads() { return true; }
constexpr bool compact_token_gaps() { return true; }
#endif

} // namespace hpz::detail
