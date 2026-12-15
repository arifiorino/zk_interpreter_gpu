#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include "pascal_field.h"

namespace pascal_device {
class Product {
public:
  virtual ~Product() = default;
  virtual std::array<E, 3> round() = 0;
  virtual void bind(const E &challenge) = 0;
  virtual std::array<E, 3> end_values() = 0;
};

// Copy 3*n packed canonical base-field words from host memory through CUDA.
// point contains exactly log_n extension-field values.
std::unique_ptr<Product> make_product(const void *base_words, size_t n,
                                      const E *point, unsigned log_n);
}
