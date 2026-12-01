# Eager weight read

Safetensors files are normally memory-mapped: tensors are file pages the kernel faults in on first touch and may drop again. On a network or object-storage-backed mount (NFS, CIFS, FUSE such as geesefs, 9p) that means weights are pulled one page fault at a time, single stream, while they are moved to the GPU, and the RAM cache of loaded models does not really hold them in RAM.

The shared loader (`src/platform/runtime/native/io/safetensors_loader.py`, `weight_reader.py`) can instead read the needed tensors with parallel `os.preadv` range reads (128 MB chunks, 16 threads by default) into RAM the process owns. Adjacent small tensors share one buffer; large tensors get their own, so dropping a tensor frees its memory. Page cache of the read ranges is released with `posix_fadvise(DONTNEED)`.

Flags (Admin -> Backends -> Optimizations -> Memory):

- `native_weight_read_mode`: `auto` (default), `mmap`, `eager`. `auto` reads eagerly on a network filesystem (mountinfo fstype `nfs*`, `cifs`, `smb*`, `9p`, `ceph`, `fuse.*`, ... on Linux; UNC path or remote drive on Windows) and always on a remote worker; local disks keep the mapping, which avoids a second copy in RAM.
- `native_weight_read_threads`: parallel reads, 0 = 16.

Eager needs the selected tensors plus 2 GB headroom as free RAM; otherwise the loader falls back to the mapping and logs why. Every file logs one line: `[WEIGHT_READ] path=... size=... mode=... threads=... seconds=... rate=... (reason)`.

Numerics are unchanged: tensors are byte-identical to the mapped ones. Throughput on object-backed mounts at different thread counts is not yet measured on a real pod.
