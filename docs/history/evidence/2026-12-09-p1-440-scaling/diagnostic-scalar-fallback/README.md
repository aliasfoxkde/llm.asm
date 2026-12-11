# P1.440 diagnostic run — scalar fallback

This first matrix is retained as a failed diagnostic. Passing the worker-count
argument caused the native runner to skip parsing the requested IQ4 ISA, so it
silently used the scalar IQ4_NL path. The interleaved old/new comparison exposed
the regression: the old runner median was 402.43 ms and the new runner median
was 725.16 ms with one worker. These samples are not accepted as optimized-path
scaling evidence.

The runner parser was fixed to parse the IQ4 ISA whenever that argument is
present, regardless of whether the worker-count argument follows it. The runner
now prints the selected IQ2_XXS and IQ4_NL ISA to stderr, and the evidence
verifier requires both to be SSSE3 for the accepted matrix. See the parent
P1.440 report for the corrected matrix and result.
