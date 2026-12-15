"""Allocate only active transform rows for codes longer than 2²⁴.

The first commitment of this benchmark uses three long rows. FlashProve's
encoder normally allocates space for all 16 possible rows. Only the temporary
allocation and address formation for inactive rows change in the build copy.
"""
from pathlib import Path
import sys

source = Path("FlashProve/prover/engine/encode_kernels.cuh").read_text()
for old, new in (
    ("work_.resize((size_t)SLAB_ROWS << log_n);",
     "work_.resize((size_t)(log_n > 24 ? live : SLAB_ROWS) << log_n);"),
    ("const u64 *row = work + ((size_t)r << log_n);",
     "const u64 *row = r < live && !sources ? work + ((size_t)r << log_n) : nullptr;"),
):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected encoder revision at {old}")
    source = source.replace(old, new)
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(source)
