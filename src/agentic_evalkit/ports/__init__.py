"""Protocol seams and the harness contract, importable without any adapter.

Each module here holds one port that adapter packages implement and
orchestration code consumes: :mod:`~agentic_evalkit.ports.targets`,
:mod:`~agentic_evalkit.ports.graders`, :mod:`~agentic_evalkit.ports.datasets`,
:mod:`~agentic_evalkit.ports.benchmarks` and
:mod:`~agentic_evalkit.ports.harness`. This package depends only on the wire
models, so importing a port never runs a ``targets``, ``graders`` or
``benchmarks`` package ``__init__``.

The old ``<package>.base`` paths (and ``benchmarks.harness``) re-export these
names and stay valid.
"""
