# aloy

Every released aloy package in one install. Aloy is a family of small
Python packages with Rust cores, built so that an AI agent picks the
right tool and uses it correctly first time.

```sh
pip install aloy
```

| Package | Import | For |
| --- | --- | --- |
| [`aloy-structures`](https://pypi.org/project/aloy-structures/) | `aloy.structures` | Data structures the standard library lacks |
| [`aloy-concurrency`](https://pypi.org/project/aloy-concurrency/) | `aloy.concurrency` | Channels with `select`, atomics and locks, for threads and asyncio |

Each package also installs alone, as `pip install aloy-structures`, and
none depends on another. Python 3.12 or later, including free-threaded
builds.

Which package versions each version of this bundle installs is in the
[repository's README](https://github.com/OllieKampo/aloy#the-aloy-bundle).
