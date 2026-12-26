# Benchmarks: aloy-concurrency

`just bench concurrency` races each type against its rivals. Every library
passes the same values between the same threads, through the same loop, and
every value is checked. A rival's time is a multiple of aloy's, so a figure
above 1 means aloy is faster.

## Channel

The gate is `queue.Queue`: twice its speed with no limit on what is waiting
and with a limit of 100, and no slower at a limit of 1 or when two threads
answer each other. It is met on Linux, Windows and ARM Macs, with the GIL and
without it.

aloy's time in µs for a value, or for a value and its answer, then
`queue.Queue`'s time as a multiple of it. Medians of nine rounds on GitHub's
runners, 26 December 2026. For Linux they are the medians of two machines on
3.14 and of ten on 3.14t:

| Race | Linux 3.14 | Linux 3.14t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit, 1 thread to 1 | 0.11 / 6.1 | 0.14 / 7.4 | 0.15 / 7.0 | 0.29 / 10.7 | 0.14 / 7.9 | 0.16 / 10.7 |
| No limit, 4 to 4 | 0.12 / 5.9 | 0.18 / 9.0 | 0.16 / 6.5 | 0.48 / 10.6 | 0.16 / 7.8 | 0.44 / 9.2 |
| Limit of 100, 1 to 1 | 0.39 / 3.3 | 0.17 / 6.8 | 0.36 / 4.1 | 0.38 / 11.7 | 0.34 / 4.8 | 0.76 / 3.8 |
| The same, kept values | 0.30 / 3.9 | 0.13 / 8.4 | 0.34 / 4.3 | 0.40 / 9.1 | 0.33 / 5.9 | 0.40 / 5.9 |
| Limit of 100, 4 to 4 | 0.62 / 3.0 | 0.21 / 10.8 | 0.63 / 4.1 | 0.57 / 18.6 | 0.52 / 4.5 | 0.78 / 8.7 |
| Limit of 1, 1 to 1 | 1.12 / 17.3 | 0.57 / 47.9 | 1.05 / 21.7 | 0.72 / 52.4 | 3.95 / 4.6 | 1.27 / 39.8 |
| Answers | 1.36 / 17.6 | 1.36 / 22.3 | 1.00 / 24.4 | 1.60 / 30.4 | 3.77 / 5.0 | 2.90 / 17.1 |

- **`queue.SimpleQueue` is faster one way.** It is written in C, and has no
  limit and no `close`. In streams with no limit it took 0.4 to 0.8 times
  aloy's time, and 1.3 times in one of the twelve. When two threads answered
  each other it took 3.8 to 25 times as long.
- **aiologic is slower in every race.** It took 2.8 to 6.2 times as long with
  no limit, and at least 21 times as long with a limit of 100. Its queues
  serve asyncio tasks too.
- **The race does not end on Python 3.15t.** There aiologic 0.17.1 loses
  values, and its receivers then wait for ever. Alone, `Channel` passed its
  streams 2,820 times without losing one, and the standard queues passed too.
- **GitHub's Intel Macs are too busy to judge by.** In one race of four
  threads to four with no limit, on 3.14t, `queue.Queue` took 0.6 times
  aloy's time. The libraries then took turns, 40 rounds each on three such
  Macs. `SimpleQueue` slowed down about as often as aloy, by up to 90 times.
  `queue.Queue` took 1.9 to 4.8 times as long as aloy at the
  median, and 5.6 to 5.9 times at the lower quartile. Every other race there
  met the gate.
- **Without the GIL, new values cost more than kept ones.** A thread that
  drops the last reference to an object which another thread made pays for
  it. In the streams above, every value is an `int` that its sender has just
  made. In the race named `kept`, a list keeps the values, and nothing else
  differs.

  In Python itself, the two threads fight over a lock each time, and on
  AMD's processors a value took 0.7 to 0.8 µs. The wheel for 3.14t avoids it
  with one `unsafe` block, in `src/channel.rs`. The table is one thread to
  one with a limit of 100 on Python 3.14t, as `queue.Queue`'s time in
  multiples of aloy's, on ten of GitHub's Linux machines. Without the block,
  the figures are from 20 others:

  | Processor | Without the block | With it | Kept values |
  | --- | ---: | ---: | ---: |
  | AMD EPYC 9V45 | 1.1 | 6.7 | 8.5 |
  | AMD EPYC 9V74 | 1.5 | 7.0 | 8.4 |
  | AMD EPYC 7763 | 2.1 | 8.0 | 9.6 |
  | Intel Xeon, two kinds | 3.0 to 4.2 | 5.7 to 6.6 | 7.2 to 8.1 |

  The wheel for 3.15 cannot do this, so on 3.15t a value took 0.4 to 0.75 µs
  on AMD's processors.
- **The spin before a sleep costs busy threads almost nothing.** A thread
  received a value each millisecond beside one and four busy threads. With
  the spin they got from 0.0 to 0.3% less processor time than without it, on
  Linux 3.14 and 3.14t. Without the GIL, the receiver itself used 22 µs for a
  value where it had used 14.
- **A sender that finds the channel full lets a quarter of it come free**
  before it looks again, as long as it spins. At a limit of 100, one thread
  to one without the GIL, that took 4 to 24% off a value's time on six kinds
  of processor.
