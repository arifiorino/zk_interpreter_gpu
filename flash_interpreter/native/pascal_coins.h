#pragma once
#include "coins/run_coins.h"

namespace flash_pascal {
// Retains upstream ownership, context derivation, stream ledger, field rejection
// sampling, regeneration and key wiping; only large byte draws use the GPU.
class PascalCoins final : public blk::StreamCoins {
public:
  using blk::StreamCoins::StreamCoins;
  void bytes(blk::u8 *out, size_t n) override;
};
std::unique_ptr<blk::Coins> new_coins(const blk::Digest &inputs);
void check_coins_startup();
void self_test_coins();
}
