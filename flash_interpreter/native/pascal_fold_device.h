// Portable CUDA proximity folding for Pascal and newer GPUs.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "pascal_field.h"

namespace pascal_device {
class Fold {
public:
  virtual ~Fold() = default;

  // Host tables contain real_rows rows of ell and r elements respectively,
  // packed as degree canonical base-field words per element (degree 1 or 3).
  // The block beginning at first_row has next_power_of_two(real_rows) rows
  // (at least one, as for a host Table with zero real rows);
  // absent rows retain zero. Blocks must be aligned and may not overlap.
  virtual void add_part(std::size_t first_row, unsigned degree,
                        std::size_t real_rows,
                        const std::uint64_t* host_message,
                        const std::uint64_t* host_tail) = 0;

  // Device pointer to rows * ell zero-initialized extension elements in
  // row-major order. Populate it on the default CUDA stream before round/bind.
  virtual E* coefficients() = 0;
  virtual std::array<E, 3> round() = 0;
  virtual void bind(const E& challenge) = 0;

  // Only the final row is downloaded; called after exactly row_bits binds.
  // host_tail may be null when r is zero; the coefficient output is optional.
  virtual void finish(E* host_message, E* host_tail,
                      E* host_coefficients = nullptr) = 0;
};

// ell must be a nonzero power of two; r may be arbitrary, including zero.
// Owned CUDA buffers are released with the returned object. Invalid arguments
// and CUDA failures throw standard exceptions without terminating the process.
std::unique_ptr<Fold> make_fold(unsigned row_bits, std::size_t ell,
                               std::size_t r);
}  // namespace pascal_device
