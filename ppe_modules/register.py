from __future__ import annotations


def register_custom_modules() -> None:
    """Register custom modules in the namespace used by Ultralytics YAML parsing."""
    from ultralytics.nn import tasks

    from .caa import C2fCAA

    tasks.C2fCAA = C2fCAA

