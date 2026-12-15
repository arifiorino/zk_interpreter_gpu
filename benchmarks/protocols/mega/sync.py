"""Wait for the three proof Merkle caps before reading pinned host buffers."""
from pathlib import Path
import sys

service = Path(sys.argv[1]) / "plonky2/plonky2/src/integration/commitments.rs"
text = service.read_text()
marker = "        Ok(caps\n"
if text.count(marker) != 1:
    raise ValueError("unexpected commitment implementation")
service.write_text(text.replace(marker, """        // copy_w_offset runs asynchronously on this stream. Wait before
        // the CPU reads the pinned buffers to assemble the proof caps.
        stream.synchronize()?;
""" + marker))
