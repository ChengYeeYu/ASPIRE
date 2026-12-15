"""Code-as-Steering harness: programs that steer a frozen SmolVLA in LIBERO / LIBERO-PRO.

The package was named `steer` until 2026-12-15. Old code (library versions replayed by panel.py, the seed library of
compare_library.py, old programs in experiments/) still imports `steer.*`. The finder below maps `steer` and `steer.<x>` to
the SAME module objects `harness` and `harness.<x>` (first finder: else the path finder would load a second copy of
harness/<x>.py under the old name)."""
import importlib
import importlib.abc
import importlib.util
import sys


class _Alias(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path=None, target=None):
        if name == "steer" or name.startswith("steer."):
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return importlib.import_module("harness" + spec.name[len("steer"):])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _Alias) for f in sys.meta_path):
    sys.meta_path.insert(0, _Alias())
