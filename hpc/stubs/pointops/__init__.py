"""Placeholder for Pointcept's compiled 'pointops' CUDA library, which cannot be built on CentOS 7.

Pointcept imports pointops at the top of engines/hooks/evaluator.py even for plain semantic
segmentation. Our configs do not use it (no 'origin_coord' mapping, no instance segmentation),
so importing works and any real use fails loudly with a clear message instead of silently.
"""


def __getattr__(name):
    raise RuntimeError(
        f"pointops.{name} was called, but pointops is only a placeholder on the KAU HPC. "
        "Remove the config option that needs it (e.g. 'origin_coord' in the test pipeline).")
