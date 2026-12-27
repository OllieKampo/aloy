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
`queue.Queue`'s time as a multiple of it. Medians of nine rounds of the
release wheels on GitHub's runners, 26 December 2026. Linux is the median of
five machines, or of six for 3.15t. The others are one machine each, and the
ARM Mac ran a plain release build of the same code:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit, 1 thread to 1 | 0.10 / 6.2 | 0.18 / 8.1 | 0.18 / 7.4 | 0.11 / 6.4 | 0.13 / 15.3 | 0.14 / 7.9 | 0.16 / 10.7 |
| No limit, 4 to 4 | 0.10 / 6.0 | 0.21 / 9.2 | 0.22 / 10.1 | 0.11 / 6.0 | 0.17 / 21.2 | 0.16 / 7.8 | 0.44 / 9.2 |
| Limit of 100, 1 to 1 | 0.28 / 4.4 | 0.22 / 7.0 | 0.21 / 6.8 | 0.26 / 4.0 | 0.17 / 15.0 | 0.34 / 4.8 | 0.76 / 3.8 |
| The same, kept values | 0.18 / 5.8 | 0.15 / 8.6 | 0.18 / 7.5 | 0.23 / 4.4 | 0.12 / 19.4 | 0.33 / 5.9 | 0.40 / 5.9 |
| Limit of 100, 4 to 4 | 0.51 / 3.0 | 0.27 / 11.3 | 0.26 / 11.8 | 0.56 / 3.2 | 0.21 / 29.9 | 0.52 / 4.5 | 0.78 / 8.7 |
| Limit of 1, 1 to 1 | 0.72 / 14.9 | 0.55 / 42.0 | 0.62 / 51.2 | 0.65 / 28.2 | 0.28 / 19.8 | 3.95 / 4.6 | 1.27 / 39.8 |
| Answers | 1.45 / 9.6 | 1.40 / 21.8 | 1.40 / 22.2 | 0.93 / 21.9 | 0.65 / 10.8 | 3.77 / 5.0 | 2.90 / 17.1 |

- **`queue.SimpleQueue` is faster one way with the GIL.** It is written in C,
  and has no limit and no `close`. In streams with no limit on Linux and
  Windows it took 0.6 to 0.7 times aloy's time with the GIL. Without the GIL
  the two are close: it took 0.7 to 1.4 times. When two threads answered each
  other it took 2.6 to 28 times as long there.
- **aiologic is slower in every race.** It took 2.1 to 8.6 times as long with
  no limit, and at least 6.7 times as long with one. Its queues serve asyncio
  tasks too. It is left out on free-threaded Python 3.15, where its version
  0.17.1 lost values on Linux, and its receivers then waited for ever.
- **At a limit of 1 with the GIL, the gain depends on the machine.** Each
  value makes the interpreter change hands, which some systems do slowly. On
  an Intel Xeon virtual machine with four processors a value took 11 µs on
  3.14, and `queue.Queue` took 2.5 times that.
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

  Python has the receiver hand each value back to its sender under a lock,
  and the two fight over it. On AMD's processors a value then took 0.7 to
  0.8 µs. The wheels for 3.14t and 3.15t avoid that with one `unsafe` block,
  in `src/channel.rs`. This is one thread to one with a limit of 100, as
  `queue.Queue`'s time in multiples of aloy's. On 3.14t it took 20 of
  GitHub's Linux machines without the block and 15 with it, and on 3.15t six:

  | Processor | 3.14t without it | 3.14t | 3.14t, kept values | 3.15t |
  | --- | ---: | ---: | ---: | ---: |
  | AMD EPYC 9V45 | 1.1 | 6.7 | 8.5 | Not run |
  | AMD EPYC 9V74 | 1.5 | 7.0 | 8.4 | 6.5 |
  | AMD EPYC 7763 | 2.1 | 8.4 | 9.6 | 7.0 |
  | Intel Xeon | 3.0 to 4.2 | 4.7 to 6.6 | 3.7 to 8.1 | 4.1 |

- **The spin before a sleep costs busy threads almost nothing.** A thread
  received a value each millisecond beside one and four busy threads. With
  the spin they got from 0.0 to 0.3% less processor time than without it, on
  Linux 3.14 and 3.14t. Without the GIL, the receiver itself used 22 µs for a
  value where it had used 14.
- **A sender that finds the channel full lets a quarter of it come free**
  before it looks again, as long as it spins. At a limit of 100, one thread
  to one without the GIL, that took 4 to 24% off a value's time on six kinds
  of processor.

## select

No maintained library has a `select` for threads. Its rival is therefore what
programs do without one: every producer puts pairs of a name and a value on
one `queue.Queue`, and the consumer looks at the name. The gate is twice the
throughput of that, and it is met everywhere.

Three threads send, and one receives from all three. The figures read as those
above, and are medians of nine rounds of the release wheels on GitHub's
runners, 27 December 2026. Linux is the median of six machines and Windows of
two. The ARM Mac is one:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit | 0.29 / 3.0 | 0.28 / 7.9 | 0.24 / 6.1 | 0.37 / 3.2 | 0.39 / 12.7 | 0.29 / 5.2 |
| Limit of 100 | 0.53 / 2.8 | 0.90 / 5.5 | 0.53 / 6.0 | 0.59 / 3.4 | 1.16 / 12.1 | 0.69 / 7.6 |

- **`queue.SimpleQueue` is faster with the GIL here too.** With no limit it
  took 0.4 to 0.5 times aloy's time. Without the GIL it took 0.9 to 1.7 times.
- **A token among the sources costs little.** It added up to 32% to a value's
  time.
- **Each further source adds 16 to 38 ns to a call.** With one channel, a
  `send` and a `select` took 0.12 to 0.35 µs together, and with 30 channels
  0.6 to 1.3 µs.

## CancelToken

Threads stop on a `threading.Event` today. It has no deadline, and no `select`
can wait on it. The gate is twice its speed when two threads answer each other,
each on a token that is used once, and it is met everywhere. Medians as above,
from three Linux machines and one with Windows:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: |
| Answers | 1.45 / 13.4 | 1.40 / 22.0 | 1.55 / 20.2 | 1.05 / 20.1 | 2.15 / 14.9 |
| Eight threads answer one | 49 / 2.7 | 20 / 13.1 | 20 / 12.3 | 13 / 11.4 | 36 / 13.3 |

- **Eight threads with the GIL gain the least.** They take turns to run
  whatever wakes them. On an Intel virtual machine with four processors the
  two were level there, at 1.05 times.
- **To ask costs 27 to 62 ns.** `event.is_set()` took 1.5 to 1.9 times as long
  as `token.cancelled`.
- **To make one costs 50 to 110 ns.** An event took 4.2 to 7.2 times as long.

## tick

[`tick_lateness.py`](tick_lateness.py) times how long after a tick is due its
receiver runs, for a tick every 20 ms. The gate is at most 5 ms in 99% of
cases. These are the medians and, after them, the 99th percentiles in ms, on
GitHub's runners on 27 December 2026. Each is the range over runs of 300 ticks
on Pythons 3.12 to 3.15 and both free-threaded builds:

| Waits with | Linux | Windows |
| --- | ---: | ---: |
| `tick` | 0.07 to 0.12 / 0.08 to 0.19 | 0.34 to 0.40 / 0.72 to 0.79 |
| `time.sleep` | 0.06 to 0.10 / 0.07 to 0.19 | 0.31 to 0.36 / 0.70 to 1.63 |
| `Event.wait` | 0.07 to 0.15 / 0.09 to 0.27 | 2.27 to 2.76 / 15.9 to 16.5 |
| A loop that never sleeps | 0.00 / 0.00 to 0.02 | 0.00 / 0.00 to 0.04 |

- **On a Mac, a plain wait can be over 100 ms late.** macOS puts timers
  together to save power. `time.sleep` and `Event.wait` were 25 to 39 ms late
  at the median there, and 115 to 147 ms at the 99th percentile. A tick uses
  a kernel timer that is marked as critical, which macOS leaves alone.
- **A virtual Mac is slow to wake even so.** Its processor has been idle, and
  the longer the sleep, the later it ends. A tick therefore wakes once more,
  5 ms before it is due. Several ways of sleeping took turns of 50 ticks each,
  on three of GitHub's ARM Macs:

  | Way to sleep for 20 ms | Over 5 ms late, of 2,400 |
  | --- | ---: |
  | One critical timer | 269 |
  | The same, on a real-time thread | 280 |
  | A timer that ends 2 ms early, then another | 133 |
  | A timer that ends 5 ms early, then another | 16 |
  | A timer that ends 10 ms early, then another | 35 |
  | A timer that ends 10 ms early, then naps of 1 ms | 28 |
  | A loop that never sleeps | 18 |

  So what is left is the machine's own doing.
