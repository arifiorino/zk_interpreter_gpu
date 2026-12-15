#include "pascal.h"
#include "pascal_device.h"

namespace flash_pascal {
namespace {
using namespace blk;

pascal_device::E encode(const E &value) {
  return {{{value.c[0].v}, {value.c[1].v}, {value.c[2].v}}};
}
std::vector<E> decode(const std::array<pascal_device::E, 3> &values) {
  std::vector<E> result(3);
  for (size_t i = 0; i < result.size(); ++i)
    for (size_t c = 0; c < 3; ++c) result[i].c[c] = F{values[i].c[c].value};
  return result;
}

class Inner final : public SumcheckProver<E> {
public:
  Inner(const Table &witness, const std::vector<E> &point) {
    static_assert(std::is_standard_layout_v<F> && std::is_trivially_copyable_v<F> &&
                  sizeof(F) == sizeof(pascal_device::F) && offsetof(F, v) == 0);
    std::vector<pascal_device::E> coordinates;
    for (const E &value : point) coordinates.push_back(encode(value));
    device_ = pascal_device::make_product(witness.a.data(), witness.len, coordinates.data(), point.size());
  }
  std::vector<E> round() override { return decode(device_->round()); }
  void bind(const E &challenge) override { device_->bind(encode(challenge)); }
  std::vector<E> end_values() override { return decode(device_->end_values()); }
private:
  std::unique_ptr<pascal_device::Product> device_;
};
} // namespace

std::unique_ptr<SumcheckProver<E>> inner(const Table &abc, const std::vector<E> &point) {
  BLK_REQUIRE(point.size() >= 2 && abc.rows == 3 && abc.deg == 1 &&
              (size_t(1) << point.size()) == abc.len, "invalid product sumcheck input");
  return std::make_unique<Inner>(abc, point);
}
} // namespace flash_pascal
