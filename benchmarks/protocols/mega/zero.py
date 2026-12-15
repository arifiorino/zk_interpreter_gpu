"""Initialize the active GPU quotient accumulator inside its timed phase."""
from pathlib import Path
import sys

service = Path(sys.argv[1]) / "plonky2/plonky2/src/integration/quotient/service.rs"
text = service.read_text()
marker = "        for i in 0..rate as usize {"
if text.count(marker) != 1:
    raise ValueError("unexpected quotient implementation")
service.write_text(text.replace(marker, """        // Gate kernels add into the quotient segment. DeviceAllocation::alloc
        // calls cudaMalloc, which does not guarantee a zero initial value.
        let range = inputs.layout.fp_range(crate::integration::layout::PolySegment::Quotients);
        let output = &mut workspace.fp_inputs[range];
        // A byte slice covers exactly these Goldilocks elements. The all-zero
        // word represents zero, and the gate kernels follow on this stream.
        let bytes = unsafe { output.transmute_mut::<u8>() };
        cudart::memory::memory_set_async(bytes, 0, &stream).unwrap();

""" + marker))
