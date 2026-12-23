# Benchmarks: aloy-polling

`just jitter` times how late polls start
([`tick_jitter.py`](tick_jitter.py)). Leave the machine idle for the five
minutes it takes.

## Rust or Python

A scheduler promises to start each fetch when it is due. A prototype in
Python was raced against the same one in Rust, on threads and on an event
loop. Each time is from the moment a fetch was due to the first line of the
fetch function, which is Python under either scheduler. The bare sleep is
one thread that sleeps until each fetch is due and calls it: the least that
the machine and the interpreter allow.

The rule was set before the race. Rust is chosen only if its 99th
percentile is at most half of Python's and at least 1 ms lower, in some
case and in every round of it. In no case was it both, so the scheduler is
Python. The Rust prototype went with the package's crates, and the
[last commit that has it](https://github.com/OllieKampo/aloy/commit/8290f8b32deb374614425cef09f23b3b59bc7085)
still runs the whole race. `just jitter` now times the Python one and the
bare sleep.

One source falls due every 20 ms, and 200 fall due together every half
second. "Busy" is one more thread of plain Python that never waits. 99th
percentile in ms, as the median of five rounds and their range, on Linux
6.18, a virtual machine with 4 cores, and Python 3.12.16, 3.14.11 and
3.14.11 free-threaded:

| Case | Other thread | Scheduler | 3.12 | 3.14 | 3.14t |
| --- | --- | --- | ---: | ---: | ---: |
| 1 source | None | Bare sleep | 0.27 (0.27 to 0.32) | 0.27 (0.26 to 0.34) | 0.29 (0.28 to 0.30) |
| 1 source | None | Python, threads | 0.35 (0.32 to 0.83) | 0.34 (0.34 to 0.78) | 0.38 (0.30 to 0.60) |
| 1 source | None | Rust, threads | 0.31 (0.28 to 0.32) | 0.30 (0.27 to 0.32) | 0.29 (0.25 to 0.71) |
| 1 source | None | Python, loop | 1.19 (1.15 to 1.23) | 1.18 (1.14 to 1.20) | 1.16 (1.14 to 1.19) |
| 1 source | None | Rust, loop | 0.53 (0.43 to 0.61) | 0.56 (0.52 to 0.62) | 0.56 (0.51 to 0.61) |
| 1 source | Busy | Bare sleep | 5.54 (5.49 to 5.69) | 5.49 (5.45 to 5.51) | 0.33 (0.25 to 1.01) |
| 1 source | Busy | Python, threads | 5.59 (5.54 to 6.29) | 5.66 (5.55 to 5.69) | 0.36 (0.34 to 1.39) |
| 1 source | Busy | Rust, threads | 5.53 (5.48 to 5.76) | 5.59 (5.53 to 5.71) | 0.31 (0.30 to 0.39) |
| 1 source | Busy | Python, loop | 5.53 (5.36 to 5.96) | 5.42 (5.39 to 5.47) | 1.17 (1.13 to 1.20) |
| 1 source | Busy | Rust, loop | 5.75 (5.63 to 5.87) | 5.80 (5.77 to 5.86) | 0.53 (0.47 to 0.75) |
| 200 sources | None | Bare sleep | 0.29 (0.26 to 0.41) | 0.33 (0.30 to 0.34) | 0.30 (0.30 to 1.15) |
| 200 sources | None | Python, threads | 9.22 (8.55 to 9.88) | 9.24 (8.94 to 10.51) | 10.46 (10.07 to 10.97) |
| 200 sources | None | Rust, threads | 8.62 (8.40 to 9.00) | 8.77 (7.91 to 10.55) | 5.49 (4.46 to 11.01) |
| 200 sources | None | Python, loop | 2.66 (2.39 to 3.72) | 2.37 (1.81 to 2.80) | 2.69 (2.41 to 3.94) |
| 200 sources | None | Rust, loop | 1.95 (1.84 to 7.48) | 1.69 (1.51 to 1.78) | 1.75 (1.60 to 2.29) |
| 200 sources | Busy | Bare sleep | 5.53 (5.46 to 5.69) | 5.52 (5.48 to 5.64) | 0.32 (0.31 to 0.33) |
| 200 sources | Busy | Python, threads | 39.47 (34.76 to 40.12) | 40.04 (39.74 to 44.04) | 9.71 (9.05 to 10.89) |
| 200 sources | Busy | Rust, threads | 29.53 (24.54 to 46.60) | 24.69 (23.52 to 30.83) | 8.51 (5.84 to 11.18) |
| 200 sources | Busy | Python, loop | 7.49 (6.90 to 7.79) | 6.96 (6.94 to 7.43) | 2.62 (2.55 to 2.72) |
| 200 sources | Busy | Rust, loop | 7.16 (6.88 to 7.25) | 6.66 (6.61 to 8.13) | 1.76 (1.66 to 1.98) |

- **With the GIL, a busy thread decides the lateness.** A thread that wakes
  waits up to 5 ms, the interpreter's switch interval, for the busy one to
  let go. A Rust scheduler waits as long, because the fetch it calls is
  Python.
- **Threads take turns to watch the clock.** The thread that sees a fetch
  fall due runs it. A scheduler that passed each fetch to a pool would wait
  for the interpreter twice.
- **asyncio's timers cost up to 1 ms on Linux.** It rounds a wait up to
  whole milliseconds, and rounds some up twice. A single timer for each
  poll was up to 2.5 ms late at the 99th percentile, and by the rule that
  would have chosen Rust. The prototype sets each timer in two steps, the
  first 1 ms early, which leaves only the 1 ms.
- **Rust came closest with 200 blocking fetches due at once.** Its 99th
  percentile there is 1.05 to 1.9 times lower. Its median is 2 times lower
  on an idle interpreter and 2 to 3 times beside a busy thread. Each of
  those fetches wakes a thread that needs the interpreter, and 200 of them
  take Python several milliseconds. A source's `jitter` spreads such polls
  out, and async fetches start in about a quarter of the time.
