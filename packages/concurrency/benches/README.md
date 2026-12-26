# Benchmarks: aloy-concurrency

`just bench concurrency` races each type against its rivals. Every library
passes the same values between the same threads, through the same loop, and
every value is checked. A rival's time is a multiple of aloy's, so a figure
above 1 means aloy is faster.

## Channel

The gate is `queue.Queue`: twice its speed with no limit on what is waiting
and with a limit of 100, and no slower at a limit of 1 or when two threads
answer each other. It is met on every system, with the GIL and without it,
except for one stream without the GIL on two of three AMD processors.

aloy's time in µs for a value, or for a value and its answer, then
`queue.Queue`'s time as a multiple of it.
Medians of nine rounds on GitHub's runners (x86_64), 26 December 2026:

| Race | Linux 3.14 | Linux 3.14t | Windows 3.14 | Windows 3.14t | macOS 3.14 | macOS 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit, 1 thread to 1 | 0.10 / 6.2 | 0.23 / 7.5 | 0.19 / 7.5 | 0.31 / 11.4 | 0.60 / 7.1 | 1.14 / 5.6 |
| No limit, 4 to 4 | 0.10 / 6.1 | 0.36 / 9.4 | 0.21 / 7.1 | 0.54 / 14.5 | 0.60 / 6.5 | 1.08 / 6.4 |
| Limit of 100, 1 to 1 | 0.17 / 6.3 | 0.51 / 3.8 | 0.50 / 4.2 | 0.53 / 9.2 | 1.70 / 2.9 | 1.25 / 6.9 |
| The same, kept values | 0.16 / 6.3 | 0.22 / 7.6 | 0.47 / 4.4 | 0.27 / 15.6 | 1.89 / 3.1 | 1.04 / 4.7 |
| Limit of 100, 4 to 4 | 0.52 / 3.2 | 0.56 / 7.0 | 0.96 / 3.9 | 1.15 / 10.7 | 2.75 / 3.1 | 1.48 / 18.4 |
| Limit of 1, 1 to 1 | 0.70 / 12.5 | 1.45 / 9.1 | 1.30 / 26.9 | 1.38 / 14.4 | 64.72 / 1.3 | 1.57 / 21.3 |
| Answers | 1.10 / 8.9 | 1.30 / 10.7 | 1.30 / 28.8 | 1.68 / 24.6 | 57.67 / 1.5 | 1.95 / 17.6 |

- **`queue.SimpleQueue` is faster one way.** It is written in C, and has no
  limit and no `close`. It took 0.6 to 0.9 times aloy's time in streams with
  no limit. When two threads answered each other it took 1.9 to 34 times as
  long, but 0.9 times on the Mac with the GIL.
- **aiologic is slower in every race.** It took 2.7 to 6.2 times as long with
  no limit, and at least 19 times as long with a limit of 100. Its queues
  serve asyncio tasks too.
- **An ARM Mac with the GIL met the gate as well.** With no limit
  `queue.Queue` took 9.4 times as long there, one thread to one, and 2.2
  times as long when two threads answered each other.
- **Without the GIL, new values can cost more than the queue does.** A thread
  that drops the last reference to an object which another thread made pays
  for it, whatever carried it. In the streams above, every value is an `int`
  that its sender has just made. In the race named `kept`, a list keeps the
  values, and nothing else differs. On AMD's processors that saves a channel
  most of its time.

  One thread to one with a limit of 100 on Python 3.14t, `queue.Queue`'s time
  as a multiple of aloy's, over 20 of GitHub's Linux machines for new values
  and 8 for kept ones:

  | Processor | New values | Kept values |
  | --- | ---: | ---: |
  | AMD EPYC 9V45 | 1.1 | 7.3 |
  | AMD EPYC 9V74 | 1.5 | 7.5 |
  | AMD EPYC 7763 | 2.1 | Not run |
  | Intel Xeon, four kinds | 3.0 to 4.2 | 5.8 to 6.5 |

  `Channel` misses the gate for new values on the first two, where one takes
  about 0.8 µs. A longer spin did not help, nor did a yield before the first
  look.
- **The spin before a sleep costs busy threads almost nothing.** A thread
  received a value each millisecond beside one and four busy threads. With
  the spin they got from 0.0 to 0.3% less processor time than without it, on
  Linux 3.14 and 3.14t. Without the GIL, the receiver itself used 22 µs for a
  value where it had used 14.
- **A sender that finds the channel full lets a quarter of it come free**
  before it looks again, as long as it spins. At a limit of 100, one thread
  to one without the GIL, that took 4 to 24% off a value's time on six kinds
  of processor.
