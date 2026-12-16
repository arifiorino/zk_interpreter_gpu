#pragma once

#include <cstddef>
#include <cstdint>

namespace pascal_poseidon {

// Generate the multiplication trace for the fixed eight-to-four Poseidon hash.
// Inputs are 12 row-major arrays of `hashes` canonical Goldilocks words:
// X0..X7 followed by the supplied H0..H3. The caller validates canonicality.
// Gates are three row-major arrays A, B, C, each of 512 * hashes words;
// gate g for hash i is at g * hashes + i within each array.
// The four output gates retain the supplied H in C, so A*B=C fails if H is wrong.
// All GPU work and host copies finish before this function returns. Chunking
// bounds temporary GPU storage independently of the full host trace size.
void trace(const std::uint64_t* host_inputs, std::size_t hashes,
           std::uint64_t* host_gates);

} // namespace pascal_poseidon
