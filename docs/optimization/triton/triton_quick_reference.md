# Triton Quick Reference

- `import triton` — Imports the tools for compiling and launching Triton kernels.
- `import triton.language as tl` — Imports the operations used inside Triton kernels.
- `tl.program_id(axis=0)` — Returns the current program instance's coordinate along launch grid axis 0.
- `tl.arange(0, BLOCK_SIZE)` — Creates integer offsets from `0` through `BLOCK_SIZE - 1`.
- `tl.load(ptr + offsets, mask=valid, other=0)` — Reads valid addresses and returns zero for masked elements.
- `tl.store(ptr + offsets, values, mask=valid)` — Writes values to the valid addresses.
- `tl.atomic_add(ptr, value)` — Adds to the value at `ptr` atomically and returns the previous value.
- `tl.sum(x, axis=0)` — Sums the elements of `x` along axis 0.
- `tl.maximum(x, y)` — Takes the elementwise maximum of `x` and `y`.
- `tl.where(condition, x, y)` — Selects elements from `x` where `condition` is true and from `y` where it is false.

[Triton language API](https://triton-lang.org/main/python-api/triton.language.html)
