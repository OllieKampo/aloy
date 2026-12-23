# Sources

The pages and discussions the design in [`design.md`](design.md) and the
package pages rests on.

- [PyO3 0.30 guide: building and distribution](https://docs.rs/crate/pyo3/0.30.1/source/guide/src/building-and-distribution.md)
- [PyO3 0.30 guide: supporting free-threaded CPython](https://docs.rs/crate/pyo3/0.30.1/source/guide/src/free-threading.md)
- [maturin: project layout](https://www.maturin.rs/project_layout)
- [uv: workspaces](https://docs.astral.sh/uv/concepts/projects/workspaces)
- [rustworkx](https://github.com/Qiskit/rustworkx)
- [Shapely on PyPI](https://pypi.org/project/shapely/), [trimesh on PyPI](https://pypi.org/project/trimesh/) and [PyGLM on PyPI](https://pypi.org/project/PyGLM)
- [SciPy: Rotation.from_quat](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.from_quat.html), [RigidTransform](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html) and [differential_evolution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.differential_evolution.html)
- [cachebox](https://github.com/awolverp/cachebox), [advanced-caching](https://pypi.org/project/advanced-caching/), [ft_utils](https://facebookincubator.github.io/ft_utils/introduction.html) and [cereggii](https://github.com/dpdani/cereggii)
- [Python: thread safety guarantees](https://docs.python.org/3.14/library/threadsafety.html) and [What's new in Python 3.15](https://docs.python.org/3.15/whatsnew/3.15.html)
- [PyPI: yanking](https://docs.pypi.org/project-management/yanking)
- [Python discussion: a deleted PyPI filename cannot be reused](https://discuss.python.org/t/delete-an-existing-project-on-pypi-and-then-create-one-with-the-same-name-but-got-error-the-filename-has-already-been-used/11628)
- Rivals to the structures, checked on 13 December 2026: [pqdict](https://pypi.org/project/pqdict), [heapdict](https://pypi.python.org/pypi/heapdict), [rheaps](https://pypi.org/project/rheaps/), [SciPy's DisjointSet](https://docs.scipy.org/doc/scipy-1.6.2/reference/generated/scipy.cluster.hierarchy.DisjointSet.html), [fastdisjointset](https://pypi.org/project/fastdisjointset), [intervaltree](https://pypi.org/project/intervaltree/), [ncls](https://pypi.org/project/ncls/), [pygtrie](https://github.com/efiop/pygtrie), [marisa-trie](https://github.com/BoboTiG/marisa-trie), [datrie](https://pypi.python.org/pypi/datrie/0.2), [runstats](https://pypi.org/project/runstats), [rolling](https://pypi.org/project/rolling) and [NumCircBuf](https://pypi.org/project/numcircbuf/)
- Rivals to graphs, checked on the same day: [rustnx](https://pypi.org/project/rustnx/), [pyastar2d](https://pypi.org/project/pyastar2d/1.0.2/) and [astar](https://pypi.org/project/astar)
- Rivals to concurrency, checked on the same day: the ft_utils [concurrency](https://facebookincubator.github.io/ft_utils/concurrency_api.html) and [synchronization](https://facebookincubator.github.io/ft_utils/synchronization_api.html) pages, [ft-utils on PyPI](https://pypi.org/project/ft-utils/), [cereggii on PyPI](https://pypi.org/project/cereggii) and [pygolang](https://pypi.org/project/pygolang/0.0.0.dev4)
- Rivals to concurrency, checked on 23 December 2026: [janus](https://pypi.org/project/janus/), [culsans](https://pypi.org/project/culsans/), [aiologic](https://pypi.org/project/aiologic/), [readerwriterlock](https://pypi.org/project/readerwriterlock/) and [wrapt](https://pypi.org/project/wrapt/), and again ft-utils, cereggii and pygolang. For rate limits, [pyrate-limiter](https://pypi.org/project/pyrate-limiter/) and [aiolimiter](https://pypi.org/project/aiolimiter/)
- For the deferred optimiser: [nevergrad](https://engineering.fb.com/ai-research/nevergrad/)
- The old aloy repository, read at commit 138901d (December 2024). It is now private and is a reference only
