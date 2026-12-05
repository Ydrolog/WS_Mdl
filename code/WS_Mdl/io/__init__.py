import importlib

__all__ = ['unlock']


def __getattr__(name: str):
    if name != 'unlock':
        raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

    value = getattr(importlib.import_module('WS_Mdl.io.sim'), name)
    globals()[name] = value
    return value
