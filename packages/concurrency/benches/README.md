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

## Channel between threads and tasks

Programs join a thread and an asyncio task with janus or culsans today. The
gate is twice the speed of both, each way, with no limit and with a limit of
100, and no slower at a limit of 1. It is met at the median on Linux, Windows
and ARM Macs, with the GIL and without it. One of the nine Linux machines
missed it, as said below.

A thread sends to a task in the rows named *in*, and a task to a thread in
those named *out*. In *answers*, a task sends a value and waits for a thread's
answer. aloy's time is in µs for a value, then janus's and culsans's as
multiples of it. Medians of nine rounds of the release wheels on GitHub's
runners, 28 December 2026. Linux is the median of three machines, an ARM Mac
without the GIL of two, and the others are one each:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| In, no limit | 0.28 / 3.5 / 4.8 | 0.32 / 3.9 / 7.8 | 0.23 / 3.4 / 7.7 | 0.33 / 4.0 / 5.4 | 0.54 / 5.6 / 13.5 | 0.29 / 3.5 / 4.5 | 0.47 / 3.5 / 6.2 |
| In, limit of 100 | 0.65 / 14.5 / 3.2 | 0.66 / 3.1 / 4.3 | 0.28 / 5.8 / 7.2 | 0.91 / 19.2 / 3.1 | 0.97 / 6.2 / 9.2 | 0.60 / 14.6 / 3.5 | 0.69 / 5.5 / 6.8 |
| In, limit of 1 | 25 / 1.6 / 1.9 | 1.00 / 44 / 45 | 3.9 / 7.5 / 8.4 | 13 / 3.5 / 3.8 | 2.2 / 37 / 38 | 34 / 2.5 / 1.8 | 2.6 / 40 / 32 |
| Out, no limit | 0.28 / 4.3 / 5.0 | 0.81 / 2.2 / 2.9 | 0.28 / 3.4 / 6.0 | 0.34 / 4.4 / 5.5 | 0.93 / 5.2 / 7.6 | 0.39 / 3.8 / 3.9 | 0.56 / 3.4 / 5.9 |
| Out, limit of 100 | 0.70 / 14.3 / 3.2 | 0.81 / 2.3 / 3.9 | 0.28 / 8.4 / 7.5 | 0.88 / 18.8 / 3.2 | 1.00 / 5.0 / 8.7 | 0.79 / 10.9 / 2.3 | 0.60 / 9.3 / 5.3 |
| Out, limit of 1 | 25 / 1.4 / 1.8 | 1.10 / 41 / 44 | 3.8 / 7.5 / 8.6 | 13 / 3.5 / 3.8 | 2.0 / 40 / 41 | 29 / 2.6 / 2.0 | 8.5 / 16.8 / 16.6 |
| Answers | 26 / 1.5 / 1.7 | 6.2 / 7.6 / 8.2 | 6.3 / 4.7 / 5.2 | 14 / 3.5 / 3.8 | 9.2 / 9.3 / 9.9 | 31 / 2.5 / 1.8 | 29 / 5.0 / 4.0 |

- **Without the GIL, a task that sends to a thread has two paces.** With no
  limit, each value took about 0.35 or 0.75 µs, on 3.14t on one virtual machine
  with four processors, and which one is chance. At the slower pace, janus took
  2.1 and 2.2 times as long as aloy on two Intel Xeon 6975P-C with 3.14t, and
  1.85 times on one with 3.15t.
- **At a limit of 1 with the GIL on Linux, all are close.** Each value wakes
  the event loop and makes the interpreter change hands twice, and that takes
  most of the time.
- **Between two tasks, `asyncio.Queue` is close.** Threads cannot use it. It
  took 1.2 to 1.5 times as long as aloy with no limit, and 1.1 to 1.8 times with
  a limit of 100. At a limit of 1 it took 0.9 to 1.1 times, and 0.6 times on one
  ARM Mac.
- **aiologic is slower at a limit.** Between a thread and a task it took 1.2 to
  4.9 times as long with no limit, 1.3 to 43 times at a limit of 1, and at least
  20 times with one of 100. It is left out on 3.15t for the reason above.
- **One race says little about an ARM Mac.** GitHub's are virtual, and nine
  rounds of one race there have ranged from 0.4 to 1.2 µs a value. In 40 rounds
  in turns on two of them, janus and culsans took at least 2.1 times as long as
  aloy with the GIL, in each race with no limit or one of 100.

## select

No maintained library has a `select` for threads. Its rival is therefore what
programs do without one: every producer puts pairs of a name and a value on
one `queue.Queue`, and the consumer looks at the name. The gate is twice the
throughput of that on Linux, and it is met.

Three threads send, and one receives from all three. The figures read as those
above, and are medians of nine rounds of the release wheels on GitHub's
runners, 27 December 2026. Linux is the median of six machines and Windows of
two. The ARM Macs are one for 3.14 and two for 3.14t:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| No limit | 0.29 / 3.0 | 0.28 / 7.9 | 0.24 / 6.1 | 0.37 / 3.2 | 0.39 / 12.7 | 0.32 / 2.9 | 0.32 / 4.9 |
| Limit of 100 | 0.53 / 2.8 | 0.90 / 5.5 | 0.53 / 6.0 | 0.59 / 3.4 | 1.16 / 12.1 | 0.78 / 1.9 | 0.66 / 6.7 |

- **`queue.SimpleQueue` is faster with the GIL here too.** With no limit it
  took 0.4 to 0.5 times aloy's time. Without the GIL it took 0.8 to 1.7 times.
- **A token among the sources costs little.** It added up to 32% to a value's
  time.
- **Each further source adds 16 to 38 ns to a call.** With one channel, a
  `send` and a `select` took 0.12 to 0.35 µs together, and with 30 channels
  0.6 to 1.3 µs.

### select_async

A task that serves several threads has them all put pairs on one queue of janus
or culsans today. One that serves other tasks shares an `asyncio.Queue` in the
same way. Or it keeps a task for each queue that receives from it, and waits for
the first with `asyncio.wait`.

Three senders each have a channel. The figures are as above, from the machines
of the races between threads and tasks. The rivals are janus and culsans in the
first two rows, and `asyncio.Queue` and `asyncio.wait` in the others. There is no
gate:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Into a task, no limit | 0.56 / 1.9 / 2.5 | 0.45 / 3.9 / 7.4 | 0.36 / 3.1 / 6.4 | 0.72 / 2.0 / 2.6 | 0.90 / 6.1 / 11.2 | 0.49 / 2.3 / 2.9 | 0.54 / 3.1 / 4.6 |
| Into a task, limit of 100 | 1.01 / 19.0 / 2.9 | 1.23 / 4.6 / 7.6 | 0.66 / 5.6 / 6.6 | 1.29 / 15.6 / 3.0 | 2.3 / 10.2 / 12.9 | 0.90 / 16.4 / 2.4 | 0.54 / 11.9 / 7.5 |
| Of tasks, no limit | 0.64 / 0.8 / 8.6 | 0.53 / 0.9 / 9.3 | 0.47 / 1.0 / 9.5 | 0.84 / 0.9 / 7.8 | 1.05 / 0.9 / 8.8 | 0.69 / 1.2 / 44 | 0.77 / 0.9 / 51 |
| Of tasks, limit of 100 | 0.70 / 1.0 / 10.2 | 0.57 / 1.1 / 11.4 | 0.49 / 1.1 / 11.4 | 0.91 / 1.1 / 9.3 | 1.13 / 1.1 / 10.4 | 0.80 / 1.8 / 38 | 0.88 / 1.5 / 49 |

## CancelToken

Threads stop on a `threading.Event` today. It has no deadline, and no `select`
can wait on it. The gate is twice its speed on Linux when two threads answer
each other, each on a token that is used once, and it is met. Medians as above,
from three Linux machines and one of each of the others:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15t | Windows 3.14 | Windows 3.14t | ARM Mac 3.14 | ARM Mac 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Answers | 1.45 / 13.4 | 1.40 / 22.0 | 1.55 / 20.2 | 1.05 / 20.1 | 2.15 / 14.9 | 7.20 / 1.7 | 2.35 / 19.9 |
| Eight threads answer one | 49 / 2.7 | 20 / 13.1 | 20 / 12.3 | 13 / 11.4 | 36 / 13.3 | 127 / 1.0 | 34 / 15.1 |

- **Eight threads with the GIL gain the least.** They take turns to run
  whatever wakes them. The two are level there on the Mac, and were on an
  Intel virtual machine with four processors.
- **Between a thread and a task it is level with the GIL on Linux.** A thread
  sets a token that a task waits for, and the task one that the thread waits
  for. Today that takes an `asyncio.Event`, set with `call_soon_threadsafe`, and
  a `threading.Event` for the answer. The ranges are over Pythons 3.12 to 3.15 on
  28 December 2026. No ARM Mac was free:

  | System | With the GIL | Without it |
  | --- | ---: | ---: |
  | Linux | 36 to 49 µs / 0.8 to 1.2 | 7.6 to 16 µs / 2.6 to 4.9 |
  | Windows | 14 to 40 µs / 1.3 to 3.1 | 3.5 to 4.0 µs / 12 to 17 |
  | Intel Mac | 113 to 159 µs / 1.8 to 2.0 | 72 to 91 µs / 3.3 to 3.7 |

- **To ask costs 27 to 62 ns.** `event.is_set()` took 1.5 to 1.9 times as long
  as `token.cancelled`.
- **To make one costs 50 to 110 ns.** An event took 4.2 to 7.2 times as long.

## AtomicInt and AtomicRef

A program guards a value with a `threading.Lock` today. The gate is twice the
speed of that for one thread, to add to a counter and to read a reference. Both
meet it everywhere.

aloy's time in ns for one call and the loop around it, then the times of a lock
and of cereggii as multiples of it. With four threads, the time is that of all
their calls together divided by how many there were. Medians of nine rounds of
the release wheels on GitHub's runners, 31 December 2026. Linux is the median
of five machines and Windows of two, and Linux on ARM is one:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15 | Linux 3.15t | Windows 3.14 | Windows 3.14t | Linux ARM 3.14 | Linux ARM 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Add | 35 / 2.8 / 1.5 | 30 / 3.7 / 1.4 | 31 / 2.2 / 1.3 | 30 / 2.6 / 1.3 | 42 / 3.9 / 1.5 | 53 / 3.6 / 1.4 | 37 / 3.4 / 1.4 | 37 / 4.3 / 1.5 |
| Add, 4 threads | 31 / 2.9 / 1.5 | 45 / 4.2 / 1.5 | 32 / 2.2 / 1.2 | 37 / 5.2 / 2.0 | 44 / 3.7 / 1.4 | 56 / 16 / 1.6 | 39 / 3.4 / 1.4 | 78 / 3.2 / 0.9 |
| Read a counter | 29 / 3.0 / 0.7 | 25 / 3.5 / 0.7 | 34 / 1.9 / 0.5 | 25 / 2.5 / 0.8 | 33 / 4.1 / 0.9 | 40 / 3.6 / 0.8 | 32 / 3.4 / 0.6 | 37 / 3.4 / 0.6 |
| Read a reference | 14 / 5.2 / 1.3 | 13 / 6.8 / 1.3 | 12 / 4.7 / 1.5 | 14 / 4.4 / 1.4 | 22 / 6.4 / 1.4 | 25 / 6.1 / 1.2 | 16 / 6.9 / 1.3 | 17 / 7.5 / 1.3 |
| Read a reference, 4 threads | 15 / 5.5 / 1.3 | 65 / 3.3 / 1.6 | 13 / 4.4 / 1.5 | 69 / 2.1 / 1.7 | 24 / 6.1 / 1.3 | 101 / 6.4 / 1.0 | 17 / 6.5 / 1.4 | 69 / 2.8 / 0.9 |
| Update a reference | 212 / 0.5 / 0.4 | 194 / 0.5 / 0.5 | 192 / 0.4 / 0.5 | 212 / 0.4 / 0.5 | 347 / 0.5 / 0.4 | 398 / 0.5 / 0.5 | 263 / 0.5 / 0.5 | 282 / 0.6 / 0.6 |
| Update a reference, 4 threads | 190 / 0.5 / 0.5 | 852 / 0.3 / 0.6 | 197 / 0.4 / 0.5 | 879 / 0.3 / 0.6 | 364 / 0.5 / 0.4 | 1,601 / 0.7 / 0.4 | 271 / 0.6 / 0.5 | 995 / 0.3 / 0.5 |

- **Python 3.15 made its own lock faster.** With the GIL, a lock took 2.1 to 2.6
  times as long as `add` there, and 2.7 to 3.9 times on 3.14. Without the GIL it
  took 2.6 to 4.3 times.
- **`add` needs a call written by hand for that.** On one machine with 3.15,
  a lock took 78 ns, `add` 54 as PyO3 calls it, and 38 as `src/atomic.rs` does,
  with two `unsafe` blocks. Most of the difference is what PyO3 needs to unpack
  one argument. `set.add(1)`, which does little more than to call C, took 28.
- **The counter adds faster than cereggii's, and is read more slowly.** With one
  thread, cereggii took 1.2 to 1.8 times as long to add. To read a counter it
  took 0.5 to 0.9 times as long.
- **To read a reference costs what an attribute does.** A plain attribute with no
  lock took 0.9 to 1.1 times as long for one thread, and 0.9 to 2.2 times for
  four. The object is in a slot of a Python class, which Python reads itself.
- **To replace the object is what pays for that.** An `update` takes two to
  three times as long as one by hand under a lock. Four threads that do nothing
  else, without the GIL, often find that another was first and call `fn` again.
- **Macs meet the gate too.** On two ARM Macs and one Intel Mac, a lock took 2.3
  to 4.8 times as long as `add` with one thread, and 2.3 to 7.8 times as long to
  read a reference.

## RWLock

The gate is readerwriterlock's fair lock, which has the turns that are closest to
ours: twice its speed, for one thread to read. It is met everywhere. To compare,
a `threading.Lock` lets one thread read at a time.

In *sums*, four threads each add up a dictionary of their own, of 20 numbers in
about 0.1 µs or of 1,000 in about 4. In *waits*, four threads each hold the lock
to read for 0.2 ms without the GIL, as if they waited for a file, and a fifth
writes ten times. The figures are as above, from as many machines on 28 December
2026, and the rivals are readerwriterlock and `threading.Lock`. On a task they are aiorwlock and
`asyncio.Lock`:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15 | Linux 3.15t | Windows 3.14 | Windows 3.14t | Linux ARM 3.14 | Linux ARM 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Read | 182 / 5.3 / 0.4 | 180 / 6.1 / 0.5 | 197 / 2.9 / 0.3 | 175 / 3.5 / 0.4 | 278 / 7.1 / 0.6 | 276 / 7.9 / 0.7 | 258 / 5.1 / 0.5 | 266 / 5.4 / 0.5 |
| Write | 182 / 3.5 / 0.4 | 185 / 4.1 / 0.5 | 194 / 2.0 / 0.3 | 173 / 2.4 / 0.4 | 294 / 4.6 / 0.6 | 303 / 5.0 / 0.6 | 254 / 3.5 / 0.5 | 271 / 3.6 / 0.5 |
| Sums of 20 | 325 / 3.3 / 0.7 | 647 / 7.9 / 1.4 | 344 / 2.2 / 0.6 | 626 / 6.5 / 1.2 | 646 / 3.6 / 0.8 | 463 / 17 / 5.9 | 472 / 3.3 / 0.8 | 616 / 6.8 / 0.8 |
| The same, 1 write in 20 | 368 / 3.1 / 0.7 | 777 / 5.4 / 0.9 | 362 / 2.1 / 0.6 | 814 / 5.3 / 0.8 | 688 / 3.5 / 0.8 | 623 / 14 / 4.5 | 505 / 3.1 / 0.7 | 832 / 5.9 / 0.7 |
| Sums of 1,000 | 4,616 / 1.2 / 1.0 | 2,943 / 1.7 / 3.2 | 4,362 / 1.1 / 1.0 | 2,383 / 1.6 / 3.1 | 7,367 / 1.3 / 1.0 | 6,800 / 1.2 / 3.2 | 5,628 / 1.2 / 1.0 | 1,988 / 2.5 / 4.9 |
| The same, 1 write in 20 | 4,706 / 1.3 / 0.9 | 3,277 / 1.7 / 2.8 | 4,187 / 1.1 / 1.0 | 2,867 / 1.9 / 2.7 | 7,061 / 1.2 / 1.0 | 8,912 / 1.2 / 2.4 | 5,438 / 1.2 / 1.0 | 2,473 / 2.2 / 3.9 |
| Waits, in µs | 76 / 1.0 / 3.6 | 75 / 1.0 / 3.7 | 76 / 1.0 / 3.6 | 76 / 1.0 / 3.6 | 167 / 1.0 / 3.5 | 167 / 1.0 / 3.4 | 76 / 1.0 / 3.4 | 72 / 1.0 / 3.6 |
| Read, on a task | 479 / 6.5 / 0.6 | 446 / 7.1 / 0.6 | 439 / 6.1 / 0.6 | 429 / 6.7 / 0.6 | 855 / 6.1 / 0.7 | 910 / 6.3 / 0.6 | 597 / 5.9 / 0.7 | 605 / 6.3 / 0.7 |

- **With the GIL, only reads that wait gain from it.** Others take turns anyway,
  and a `threading.Lock` is then as fast or faster.
- **Without the GIL, reads gain from about a microsecond on.** On one machine, a
  `Lock` took 0.7 times as long for reads of 0.1 µs, 2.1 times for 1.3 µs and 5
  times for 4.4 µs.
- **Writes that are common cost more than they do under a `Lock`.** On the same
  machine without the GIL, with sums of 20 and one write in five, each turn took
  6.7 µs, and 0.9 under a `Lock`.
- **Turns keep both sides going.** Four threads wrote for 0.2 ms again and again,
  for 1.2 s, beside one that read. It got to read 1,868 times. With
  readerwriterlock's `RWLockWrite`, which puts writers first, it did so twice.
- **Macs meet the gate too.** On one of each kind, a read with readerwriterlock
  took 4.2 to 4.7 times as long on 3.14, and 2.1 to 2.6 times on 3.15.

## ConcurrentMap

The map is plain Python, and there is no gate. The first rival is what a program
writes today, a dict with a `threading.Lock` around each change. The second is
cereggii, whose `AtomicDict` counts with `compare_and_set` in a loop, and whose
`AtomicCache` finds a value.

*Count* adds 1 to a value with `update_value`. *Find* asks `get_or_insert` for a
value that is there. In *work*, four threads each change a key of their own, and
each change waits for 1 ms without the GIL, as if it read a file.

aloy's time in ns for one call and the loop around it, then the times of the lock
and of cereggii as multiples of it. With four threads, the time is that of all
their calls together divided by how many there were. Medians of nine rounds of
the release wheels on GitHub's runners, 1 January 2027. Linux is the median of
three machines and Windows of two, and Linux on ARM is one:

| Race | Linux 3.14 | Linux 3.14t | Linux 3.15 | Linux 3.15t | Windows 3.14 | Windows 3.14t | Linux ARM 3.14 | Linux ARM 3.14t |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Read | 48 / 2.2 / 1.2 | 56 / 2.5 / 1.2 | 40 / 2.4 / 1.4 | 55 / 1.8 / 1.1 | 54 / 2.6 / 0.9 | 66 / 2.7 / 0.9 | 32 / 3.0 / 1.1 | 42 / 3.4 / 1.3 |
| Read, 4 threads | 49 / 2.2 / 1.1 | 147 / 2.1 / 0.3 | 40 / 2.4 / 1.5 | 136 / 1.6 / 0.3 | 59 / 2.5 / 0.9 | 190 / 4.8 / 0.3 | 37 / 2.6 / 1.1 | 298 / 1.8 / 0.2 |
| Set | 375 / 0.3 / 0.2 | 424 / 0.3 / 0.2 | 354 / 0.2 / 0.2 | 431 / 0.2 / 0.2 | 435 / 0.3 / 0.2 | 576 / 0.3 / 0.2 | 233 / 0.4 / 0.3 | 361 / 0.5 / 0.3 |
| Count | 456 / 0.3 / 0.6 | 530 / 0.3 / 0.6 | 428 / 0.3 / 0.6 | 512 / 0.2 / 0.6 | 518 / 0.4 / 0.5 | 648 / 0.3 / 0.5 | 273 / 0.4 / 0.6 | 335 / 0.5 / 0.7 |
| Count, 4 threads, one key | 451 / 0.3 / 0.6 | 975 / 0.4 / 0.7 | 438 / 0.3 / 0.6 | 916 / 0.3 / 0.7 | 534 / 0.4 / 0.5 | 5,300 / 0.2 / 0.1 | 279 / 0.4 / 0.6 | 612 / 0.6 / 1.0 |
| Count, 4 threads, a key each | 495 / 0.3 / 0.5 | 1,376 / 0.3 / 0.1 | 483 / 0.2 / 0.6 | 1,353 / 0.2 / 0.1 | 546 / 0.4 / 0.5 | 3,373 / 0.3 / 0.05 | 285 / 0.4 / 0.6 | 1,355 / 0.2 / 0.05 |
| Find | 92 / 1.3 / 4.6 | 95 / 1.6 / 4.8 | 94 / 1.0 / 4.2 | 97 / 1.2 / 4.6 | 109 / 1.4 / 4.3 | 126 / 1.5 / 4.3 | 68 / 1.6 / 3.7 | 68 / 2.0 / 5.2 |
| Work of 1 ms, in µs | 274 / 3.9 | 277 / 3.9 | 273 / 4.0 | 278 / 3.9 | 406 / 3.9 | 411 / 3.8 | 268 / 4.0 | 273 / 3.9 |

- **It pays where a function takes a while.** One lock holds up every key. With
  1 ms of work at four keys, it took 3.8 to 4.0 times as long as the map, which
  runs the functions side by side.
- **For a short change, a lock is faster.** To add 1 or to set a value under a
  lock takes about a third of the time. The map calls two functions, marks the
  key as busy and takes the mark away. Without the GIL, four threads that do
  nothing else get in each other's way, and the lock took 0.2 to 0.6 times as
  long.
- **Many threads that only count at one key need a lock without the GIL.** Once
  there are far more of them than processors, each change waits until a thread
  has woken. On Linux, 16 threads took 2 to 6 µs a change and 32 took 9 to 76,
  and a lock 0.4 to 0.7 µs. On Windows and Macs, 32 took 80 to 280 µs. With the
  GIL they get on better: 16 took about 0.5 µs on Linux and a lock half of that.
- **Reads cost little more than a dict's.** One under a lock took 1.8 to 3.4
  times as long, and 1.6 to 4.8 times with four threads. A plain dict takes half
  as long with the GIL, and is as safe to read.
- **cereggii counts faster and finds more slowly.** With one thread it took 0.5
  to 0.7 times as long to count. Without the GIL, at a key each, it took a tenth
  or less, since its dictionary is written in C and made for that. It has no
  `in`, `pop`, `setdefault`, `items` or `copy`.
- **Threads at one key share it.** Four changed it for 1 ms at a time, over and
  over for 1.5 s, on each Python and system. The one with the most turns had at
  most 2.3 times as many as the one with the fewest. On Python 3.12, a `Lock`
  left one of the four with a single turn in 12 of 18 such races.
- **Macs show the same.** On two ARM Macs and one Intel Mac, one lock took about
  3.2 to 3.9 times as long for the work, and 0.3 to 0.4 times as long to count
  with one thread. Only four threads at one key do worse there without the GIL:
  the lock took 0.05 to 0.11 times as long.

## As threads are added

How each type does on free-threaded Python with 1 to 16 threads. They share out
the same number of calls, so a time that stays the same means that more threads
get no more done, and one that halves that they get twice as much done. The
criteria are that a channel stays ahead of `queue.Queue`, and that a counter and
reads of both atomics stay ahead of a `threading.Lock`. They are met on every
machine, system and version.

aloy's time in ns for one call, then the times of the lock, or of `queue.Queue`,
and of cereggii as multiples of it. A channel has as many receivers as senders,
so eight threads there are eight of each. Medians of nine rounds of the release
wheel for 3.14t, and of five Linux machines with four processors each, 1 January
2027:

| Race | 1 thread | 2 | 4 | 8 | 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Channel, no limit | 301 / 5.7 | 350 / 9.1 | 334 / 8.5 | 364 / 8.4 | |
| Channel, limit of 100 | 362 / 5.5 | 377 / 10 | 371 / 10 | 422 / 10 | |
| Add | 31 / 3.7 / 1.4 | 51 / 3.2 / 1.5 | 48 / 5.5 / 1.9 | 53 / 4.5 / 1.3 | 56 / 4.0 / 1.2 |
| Add to an attribute | 35 / 3.4 / 1.4 | 54 / 3.6 / 2.4 | 59 / 6.4 / 2.3 | 57 / 5.4 / 3.0 | 52 / 4.9 / 2.8 |
| Read a counter | 25 / 3.5 / 0.7 | 13 / 7.4 / 0.7 | 13 / 16 / 0.7 | 17 / 13 / 0.7 | 15 / 12 / 0.8 |
| Read a reference | 13 / 6.7 / 1.3 | 44 / 2.7 / 1.3 | 64 / 3.4 / 1.3 | 75 / 3.1 / 1.1 | 76 / 3.2 / 1.0 |
| Update a reference | 198 / 0.5 / 0.5 | 516 / 0.3 / 0.6 | 935 / 0.4 / 0.7 | 936 / 0.3 / 0.6 | 985 / 0.3 / 0.6 |
| Read a map | 37 / 2.6 / 1.3 | 120 / 1.8 / 0.5 | 145 / 2.1 / 0.3 | 131 / 2.1 / 0.4 | 130 / 2.0 / 0.4 |
| Count, one key | 373 / 0.3 / 0.6 | 479 / 0.4 / 1.2 | 683 / 0.6 / 1.4 | 1,085 / 0.3 / 0.9 | 2,065 / 0.2 / 0.5 |
| Count, a key each | 372 / 0.3 / 0.6 | 651 / 0.3 / 0.2 | 1,408 / 0.3 / 0.1 | 1,685 / 0.2 / 0.09 | 2,038 / 0.2 / 0.08 |
| Work of 1 ms, in µs | 1,062 / 1.0 | 537 / 2.0 | 275 / 3.9 | 147 / 7.4 | 92 / 12 |

- **More threads do not add faster.** They all need the one number. The best that
  a program can do is to count in a variable of each thread's own, and add that
  to the counter now and then.
- ***Add to an attribute* is `self.count.add(1)`.** Python counts a reference to
  the counter for each, and threads fight over that count more than over the
  number. `add` has Python leave it alone once another thread gets in the midst
  of a sum. With 2 to 16 threads on Linux, Windows and an ARM Mac, that took 0.5
  to 0.75 times as long as a build without it, and 0.7 to 0.9 on an Intel Mac. A
  thread that keeps `add = count.add` in a variable gains nothing from it. From
  four threads on that form took 1.1 to 1.3 times as long with it on Linux on
  ARM, and at most 1.2 times elsewhere.
- **Reads of a counter go side by side, and reads of a reference do not.** Each
  read of a reference counts one to the object that it gives. A plain attribute
  with no lock took 0.5 to 2.1 times as long.
- **Many threads that replace a reference are better off with a lock.** An
  `update` that finds another was first starts over.
- **The map gains where functions take a while.** With work of 1 ms and 16
  threads, one lock took ten times as long or more. Short changes and reads gain
  nothing from more threads. With cereggii's dictionary, a change at a key of
  each thread's own took about a tenth as long from four threads on. On Windows
  and ARM Macs, 16 threads that only count at one key took 43 to 67 µs a change,
  and under a lock 0.2 to 1.4.
- **Other systems show the same.** These are the lowest figures of ten machines,
  which are two with Windows, two ARM Macs and one with Linux on ARM besides the
  five, on 3.14t and 3.15t. `queue.Queue` took at least 3.1 times as long as a
  channel. A lock took at least 1.5 times as long as `add`, 1.4 times as long as
  `self.count.add(1)`, and 1.8 times as long to read a counter. To read a
  reference it took at least 1.9 times as long with up to four threads. On one
  machine with 16 it took as long as `AtomicRef` did, and a plain attribute took
  longer still.

## tick

[`tick_lateness.py`](tick_lateness.py) times how long after a tick is due its
receiver runs, for a tick every 20 ms. The gate is at most 5 ms in 99% of
cases. These are the medians and, after them, the 99th percentiles in ms, on
GitHub's runners on 27 December 2026. Each is the range over runs of 300 ticks
on Pythons 3.12 to 3.15 and both free-threaded builds. Those of the ARM Macs are
the twelve runs that began once the machine had settled:

| Waits with | Linux | Windows | Intel Mac | ARM Mac |
| --- | ---: | ---: | ---: | ---: |
| `tick` | 0.07 to 0.21 / 0.15 to 2.12 | 0.34 to 0.37 / 0.71 to 0.79 | 0.14 to 0.20 / 0.74 to 3.46 | 0.25 to 1.45 / 2.57 to 2.75 |
| `time.sleep` | 0.06 to 0.16 / 0.14 to 2.07 | 0.33 to 0.35 / 0.70 to 0.76 | 26 to 32 / 119 to 140 | 33 to 38 / 143 to 153 |
| `Event.wait` | 0.06 to 0.22 / 0.15 to 2.22 | 2.35 to 2.93 / 16.0 to 16.4 | 24 to 31 / 113 to 135 | 26 to 40 / 135 to 141 |
| A loop that never sleeps | 0.00 / 0.00 to 0.01 | 0.00 / 0.00 to 0.14 | 0.00 to 0.01 / 0.01 to 0.17 | 0.00 to 0.01 / 0.01 to 67.7 |

A tick on an asyncio task is as late as asyncio's own timers, and has no gate.
These are from runs of 300 ticks on 28 December 2026, when no ARM Mac was free:

| Waits with | Linux | Windows | Intel Mac |
| --- | ---: | ---: | ---: |
| `tick` on a task | 0.60 to 0.78 / 1.11 to 3.75 | 2.35 to 7.61 / 15.7 to 19.3 | 1.08 to 1.37 / 2.72 to 4.56 |
| `asyncio.sleep` | 0.59 to 0.76 / 1.09 to 3.77 | 2.38 to 2.98 / 15.9 to 16.4 | 0.46 to 1.49 / 2.64 to 82.5 |

- **On a Mac, a plain wait can be over 100 ms late.** macOS puts timers
  together to save power. A tick uses a kernel timer that is marked as
  critical, which macOS leaves alone.
- **An ARM Mac that has just started misses the gate.** GitHub starts one for
  each job, and its load average was 90 at first. In eight runs before it fell
  below 12, or right after a build, ticks had a 99th percentile of 5.3 to 14 ms.
  A loop that never sleeps had up to 21 then.
- **So does an Intel Mac right after a build.** On two with a load average of 14,
  two builds of the package took turns for 6,000 ticks each. In one 437 were over
  5 ms late, and in the other 473.
- **A virtual Mac is slow to wake even so.** Its processor has been idle, and
  the longer the sleep, the later it ends. A tick therefore wakes once more,
  5 ms before it is due. Several ways of sleeping took turns of 50 ticks each,
  on three of GitHub's ARM Macs. A Python script timed them through
  `select.kqueue`, and is not kept here:

  | Way to sleep for 20 ms | Over 5 ms late, of 2,400 |
  | --- | ---: |
  | One critical timer | 269 |
  | The same, on a real-time thread | 280 |
  | A timer that ends 2 ms early, then another | 133 |
  | A timer that ends 5 ms early, then another | 16 |
  | A timer that ends 10 ms early, then another | 35 |
  | A timer that ends 10 ms early, then naps of 1 ms | 28 |
  | A loop that never sleeps | 18 |

  The Macs were starting up at the time, so what is left is their own doing.
