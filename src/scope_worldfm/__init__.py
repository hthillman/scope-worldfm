"""WorldFM novel view synthesis plugin for Daydream Scope."""

from scope.core.plugins.hookspecs import hookimpl


@hookimpl
def register_pipelines(register):
    from .pipeline import WorldFMPipeline

    register(WorldFMPipeline)
