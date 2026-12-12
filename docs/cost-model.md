# How lockstep runs and scores a kernel

The simulator is a teaching model that charges for the things a real GPU punishes (warps that split, scattered global loads, shared memory bank conflicts, threads waiting at barriers) with small round numbers you can add up by hand. It does not predict run time on any real GPU, because there is no latency hiding, no cache and no occupancy limit, and blocks run one after another.

## Execution

Blocks run one at a time and in order, and inside a block the warps take turns issuing one instruction each.

A warp runs its 32 lanes in lockstep under an active mask. When the lanes disagree at a branch, the warp runs the taken side with those lanes, then the other side with the rest, and the two groups merge again at the branch's immediate post-dominator, which is the first instruction that every path from the branch has to pass through. This is the reconvergence stack of pre-Volta NVIDIA GPUs, and it is why divergence costs time, since both sides are issued with some lanes switched off. Lanes that `return` drop out of the warp for good.

Lockstep supports full-warp `__syncwarp()` and shuffles, not arbitrary participant masks. Every lane must reach the call and pass `0xffffffff` (the default for `__syncwarp()`). A narrower shuffle width changes the source groups, not the mask. In a partial last warp, all launched lanes must participate; selecting a nonexistent source is an error. An up/down shuffle that crosses its group boundary still returns the caller's value.

## Numbers

`threadIdx`, `blockIdx`, `blockDim` and `gridDim` are unsigned, so `threadIdx.x - 1 >= 0` holds even for thread 0. Convert the index **before** subtracting: assign it to an `int`, or use `(int)threadIdx.x`, `int(threadIdx.x)` or `static_cast<int>(threadIdx.x)`.

Integer arithmetic uses 32 bits. A `u` suffix makes a literal unsigned, as does setting the high bit of a hexadecimal or octal literal. Thus `0xffffffff >> 16` is `0x0000ffff`, not a full mask. Shift counts must be 0–31. Wider integer literals and unsigned declarations are not supported.

Both arms of `?:` determine its type, but only the selected arm runs. For example, `(true ? 1 : 0.0f) / 2` is `0.5f`. A fused float multiply-add rounds the sum of the exact product and addend to binary32. A product stored in a separate statement or folded before the addition has already rounded.

## Cycles

Every warp keeps its own clock, and each instruction it issues moves the clock forward:

| Instruction | Cycles |
|---|---|
| anything | 1 to issue, whatever the number of active lanes |
| `expf`, `logf`, `sqrtf`, `rsqrtf`, float `/`, int `/` or `%` by a non-constant | 4 in total |
| `__shfl_*_sync` | 2 in total |
| global load, store or atomic | 1 + 4 for each 32-byte sector the warp touches |
| global atomic | 4 more for each lane that hits an address another lane already hit |
| shared load or store | 1 + 1 per wavefront |
| shared atomic | 1 + the most lanes that land in one bank |
| `__syncthreads()` | 1, then the warp waits until the slowest warp of its block arrives |

Shared memory has 32 banks. Word `w`, counted from the start of the block’s shared memory, lives in bank `w % 32`. A wavefront serves at most one word per bank. Count distinct words in **each** bank and take the maximum, not the sum. Reading one word from 32 lanes is a broadcast (one wavefront); reading 32 different words in one bank takes 32 wavefronts. Plain writes by multiple lanes to one word are a race, not a broadcast. For atomics, count every lane in the bank, even at the same word.

The cycles score is the sum of all warps' clocks at the end, which is the same as the instructions issued plus the extra cycles in the table plus the time warps spent waiting at barriers. The editor margin shows that total split by source line.

The sectors score sums the distinct 32-byte global sectors touched **per warp instruction**. Each array starts at a sector boundary, so element `i` belongs to sector `floor(i / 8)`. Reading floats 0–31 touches four sectors, 1–32 touches five, and reading the same float in all lanes touches one. A later instruction touching that sector counts it again. The memory diagram shows distinct bytes addressed versus bytes covered by those sectors, not cache misses or DRAM traffic.

The lines score counts lines that contain code, so blank lines, comments and lines holding only braces are free.

Par for each level is the score of a reference solution, saved in `src/levels/par.json`, and the test suite checks that the file matches.

## What a solve checks

Each level uses a fixed launch and deterministic input data. Output arrays start at zero. Map first runs on `a[i] = i` for `i = 0…31`, then checks a second array of half-integers drawn from −31.5 to 31.5. The second run can disprove a solution such as `out[i] = i + 10.0f;` but never adds to the score. A failed check shows the failing input and trace; a solve shows and scores the first run. Other levels check one example each. Passing does not establish correctness on other data or launch sizes.

The checker compares each output with a JavaScript reference. All levels require exact values except these two, where `e` is the expected value:

| Level | Maximum absolute error per element | Additional check |
|---|---|---|
| Softmax | `max(1e-9, 1e-5 × abs(e))` | Each row of 128 probabilities must sum to 1 within `1e-6`. |
| Flash attention | `max(1e-6, 1e-4 × abs(e))` | None. The output is a weighted sum of values, not a probability matrix. |

The row check sums the simulated outputs in JavaScript number precision. It catches a small bias repeated across a row even if each probability is within its own bound.

## Errors

The simulator reports these errors at the relevant source line:

- Out of bounds: an index outside a global array, or outside a whole shared array.
- Deadlock: the simulator requires every thread in the block to reach the same `__syncthreads()` instruction. Two calls on the same source line are still different barriers.
- Race: different threads access the same 4-byte word without ordering, at least one writes, and at least one access is non-atomic. Two `atomicAdd` calls can safely update one word, but a plain read racing either update is an error. `__syncthreads()` orders accesses across a block, `__syncwarp()` within a warp. Threads in different blocks are never ordered in this model. A trace can continue past a race; its values are not a guaranteed outcome.
- Wrong answer: a value or a row sum fails the checks above.

Shared memory starts out as garbage (NaN for floats), and reading a word nobody wrote gives a warning.
