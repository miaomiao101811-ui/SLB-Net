"""TensorBoard logger wrapper."""

from __future__ import annotations

import warnings


class _NullTensorboardLogger:
    def configure(self, *args, **kwargs):
        del args, kwargs

    def log_value(self, *args, **kwargs):
        del args, kwargs


try:
    import tensorboard_logger as tb_logger
except Exception as exc:  # pragma: no cover - depends on local protobuf install.
    warnings.warn(
        "tensorboard_logger is unavailable "
        f"({type(exc).__name__}); TensorBoard logging is disabled.",
        RuntimeWarning,
        stacklevel=2,
    )
    tb_logger = _NullTensorboardLogger()
