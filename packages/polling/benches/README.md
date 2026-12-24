# Benchmarks: aloy-polling

`just jitter` times how late polls start
([`tick_jitter.py`](tick_jitter.py)). Leave the machine idle for the five
minutes it takes.

## Rust or Python

A scheduler promises to start each fetch when it is due. The package's
scheduler, in Rust, races the same design in Python, on threads and on an
event loop. Each time is from the moment a poll was due to the first line of
the fetch function, which is Python under either scheduler.

The rule was set before the race. Rust is chosen if its 99th percentile is
at most half of Python's for one asyncio source on Linux, and nowhere more
than 10% later. It met the first half in an idle program and on a
free-threaded interpreter. It missed the second in 7 of 80 cases, all of them
on macOS or Windows. Rust was chosen all the same, for the reasons below.

One source falls due every 20 ms, and 200 fall due together every half
second. A busy thread is one more thread of plain Python that never waits.
99th percentile in ms, Python's scheduler / Rust's, as the median of five
rounds of 3 seconds on GitHub's runners (x86_64), 23 December 2026. The 80
cases include Python 3.12, which is close to 3.14, and an ARM Mac:

| Sources | Busy thread | Runs on | Linux 3.14 | Linux 3.14t | Windows 3.14 | Windows 3.14t | macOS 3.14 | macOS 3.14t |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | No | threads | 0.17 / 0.15 | 0.16 / 0.15 | 0.77 / 0.75 | 0.77 / 0.70 | 121 / 1.5 | 128 / 1.3 |
| 1 | No | asyncio | 1.1 / 0.28 | 1.1 / 0.32 | 16 / 0.90 | 16 / 0.83 | 2.4 / 8.2 | 2.2 / 0.84 |
| 1 | Yes | threads | 5.2 / 5.2 | 0.16 / 0.16 | 16 / 20 | 0.77 / 0.72 | 150 / 44 | 120 / 1.9 |
| 1 | Yes | asyncio | 5.2 / 5.3 | 1.1 / 0.19 | 31 / 34 | 16 / 0.84 | 40 / 43 | 3.9 / 3.8 |
| 200 | No | threads | 4.5 / 3.7 | 2.7 / 0.92 | 7.2 / 3.7 | 8.4 / 2.5 | 114 / 12 | 233 / 24 |
| 200 | No | asyncio | 1.8 / 1.1 | 1.6 / 0.85 | 12 / 1.8 | 11 / 1.7 | 5.6 / 3.3 | 3.9 / 3.1 |
| 200 | Yes | threads | 21 / 14 | 2.6 / 2.7 | 54 / 12 | 9.2 / 1.9 | 179 / 51 | 175 / 9.2 |
| 200 | Yes | asyncio | 6.4 / 6.2 | 1.6 / 0.83 | 22 / 20 | 16 / 1.8 | 43 / 37 | 5.9 / 2.8 |

These times leave out the polls that never started, because the one before
was so late that they were skipped. The 200 sources lost under 6% of theirs
at worst, and nothing was lost on Linux. For one source due every 20 ms, the
percentage that started, Python's scheduler / Rust's:

| Busy thread | Runs on | Windows 3.14 | Windows 3.14t | macOS 3.14 | macOS 3.14t |
| --- | --- | ---: | ---: | ---: | ---: |
| No | threads | 100 / 100 | 100 / 100 | 51 / 100 | 39 / 100 |
| No | asyncio | 80 / 100 | 78 / 100 | 100 / 98 | 100 / 100 |
| Yes | threads | 61 / 62 | 100 / 100 | 33 / 51 | 37 / 100 |
| Yes | asyncio | 38 / 55 | 72 / 100 | 51 / 33 | 95 / 98 |

- **An exact timer matters more than the language.** Windows ends most
  waits up to 16 ms late, and so asyncio's timers there. macOS ends them
  late to save power, by 70 ms or more on GitHub's machines. Linux's
  asyncio rounds a wait up by 1 ms. The Rust scheduler uses a finer timer on
  each system.
- **Python can use finer timers too, but not beside a busy thread.** Linux's
  `timerfd`, which Python 3.13 added, comes close to Rust in an idle
  program, as does a helper thread on Windows. Both need the interpreter to
  wake the loop. Beside a busy thread `timerfd` was 10 to 14 ms late, and
  the helper started under a third of 200 polls, over 2 seconds late. These
  are trials whose code is not in the repository.
- **With the GIL, a busy thread delays every poll.** A thread that wakes
  waits 5 ms, the interpreter's switch interval, for the busy one to let go.
  A Rust scheduler waits as long, because the fetch it calls is Python. On
  Windows and macOS the wait is often longer, and both schedulers then skip
  many of the polls due every 20 ms.
- **Two losses came back each time, both beside a busy thread with the GIL.**
  On macOS, over three races, Rust started 20 to 45% of the asyncio polls due
  every 20 ms, and asyncio's own timers 40 to 60%. The cause is not known. On
  Windows, one blocking source was up to a quarter later.
- **An idle Mac's asyncio figures are noise.** GitHub's Macs are shared. The
  same case was 3 times later in Rust in this race, and 2 times sooner in a
  longer one the same day.
- **Threads take turns to watch the clock.** The thread that sees a poll
  fall due runs it, and keeps the interpreter for the next one. A scheduler
  that passed each fetch to a pool would wait for the interpreter twice.
- **The threads now call the fetch from Python.** In this race Rust called
  it, which aborted a program that ended during a fetch, before Python 3.14.
  A second race after the change kept the result on threads: Rust was sooner
  or level in every column but one, a source beside a busy thread on Windows
  3.14, at 16 / 21 ms. Rust's times moved by 1 ms or less on Linux, and by
  2 ms or less on Windows. On the Mac, which was busier for both schedulers,
  200 sources in an idle program went from 114 / 12 to 151 / 98 ms on 3.14,
  where Rust's five rounds ran from 11 to 196 ms.
