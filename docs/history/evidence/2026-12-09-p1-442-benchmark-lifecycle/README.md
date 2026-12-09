# P1.442 sanitizer evidence

The runner now releases its benchmark bundle and scratch allocations before normal exit. Before the fix, LeakSanitizer reported 98,804,280 bytes in 82 allocations retained until process exit. This was process-lifetime retention rather than a cross-request leak, but it obscured actual leak checks and made the benchmark lifecycle less clear.

`asan-ubsan-validation.txt` contains four T5500 persistent-pool runs (2/3/6/12 workers), each with five warmups and nine measured repeats. All passed parity, AddressSanitizer, LeakSanitizer and UndefinedBehaviorSanitizer with `halt_on_error=1`; no leak or sanitizer diagnostic was emitted. Maximum SiTU error was `1.43051147e-6`.

`tsan-limitation.txt` records the attempted ThreadSanitizer run and its runtime startup failure. It does not establish race freedom.

`source-and-binary-sha256.txt` identifies the tested source and sanitizer binary. `t5500-post-validation.txt` records the host and GPU state after testing; GPU0's hosted service was untouched and GPU1 remained idle. This is CPU benchmark lifecycle evidence, not model inference or throughput evidence.
