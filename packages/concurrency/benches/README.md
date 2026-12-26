# Benchmarks: aloy-concurrency

`just bench concurrency` races each type against its rivals. Every library
passes the same values between the same threads, through the same loop, and
every value is checked. A rival's time is a multiple of aloy's, so a figure
above 1 means aloy is faster.

## Channel

The gate is `queue.Queue`: twice its speed with no limit on what is waiting
and with a limit of 100, and no slower at a limit of 1 or when two threads
answer each other. It is met on Linux, Windows and ARM Macs, with the GIL and
without it, except for one stream without the GIL on two of three AMD
processors.

aloy's time in µs for a value, or for a value and its answer, then
`queue.Queue`'s time as a multiple of it.
Medians of nine rounds on GitHub's runners, 26 December 2026:

| Race | Linux 3.14 | Linux 3.14t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit, 1 thread to 1 | 0.13 / 6.2 | 0.42 / 3.4 | 0.20 / 7.3 | 0.29 / 13.4 | 0.13 / 7.2 | 0.27 / 5.6 |
| No limit, 4 to 4 | 0.14 / 5.9 | 0.33 / 6.5 | 0.22 / 6.8 | 0.30 / 43.0 | 0.17 / 5.8 | 0.45 / 5.7 |
| Limit of 100, 1 to 1 | 0.51 / 2.7 | 0.55 / 3.1 | 0.54 / 4.1 | 0.38 / 11.4 | 0.41 / 3.2 | 0.71 / 5.5 |
| The same, kept values | 0.39 / 3.3 | 0.36 / 3.6 | 0.51 / 4.3 | 0.20 / 20.6 | 0.31 / 5.2 | 0.18 / 8.7 |
| Limit of 100, 4 to 4 | 0.73 / 3.3 | 0.43 / 5.5 | 1.19 / 3.4 | 0.52 / 30.4 | 0.53 / 3.9 | 0.72 / 7.9 |
| Limit of 1, 1 to 1 | 1.50 / 17.3 | 0.97 / 11.2 | 1.32 / 25.6 | 0.82 / 15.2 | 4.17 / 3.4 | 0.80 / 45.8 |
| Answers | 1.62 / 16.2 | 1.30 / 9.1 | 1.43 / 26.5 | 1.12 / 11.6 | 3.12 / 5.5 | 1.68 / 19.9 |

- **`queue.SimpleQueue` is faster one way.** It is written in C, and has no
  limit and no `close`. In streams with no limit it took 0.4 to 0.8 times
  aloy's time, and 1.3 times in one of the twelve. When two threads answered
  each other it took 3.8 to 25 times as long.
- **aiologic is slower in every race.** It took 2.8 to 6.2 times as long with
  no limit, and at least 21 times as long with a limit of 100. Its queues
  serve asyncio tasks too.
- **GitHub's Intel Macs are too busy to judge by.** In one race of four
  threads to four with no limit, on 3.14t, `queue.Queue` took 0.6 times
  aloy's time. The libraries then took turns, 40 rounds each on three such
  Macs. `SimpleQueue` slowed down about as often as aloy, by up to 90 times.
  `queue.Queue` took 1.9 to 4.8 times as long as aloy at the
  median, and 5.6 to 5.9 times at the lower quartile. Every other race there
  met the gate.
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
