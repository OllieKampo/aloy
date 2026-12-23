# aloy

Every released aloy package in one install. Aloy is a family of small
Python packages, with Rust where a benchmark earns it, built so that an
AI agent picks the right tool and uses it correctly first time.

```sh
pip install aloy
```

| Package | Import | For |
| --- | --- | --- |
| [`aloy-structures`](https://pypi.org/project/aloy-structures/) | `aloy.structures` | Data structures the standard library lacks |

Each package also installs alone, as `pip install aloy-structures`, and
none depends on another. Python 3.12 or later, including free-threaded
builds.

Which package versions each version of this bundle installs is in the
[repository's README](https://github.com/OllieKampo/aloy#the-aloy-bundle).
