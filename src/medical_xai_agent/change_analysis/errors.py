"""Typed errors exposed by the M3 change-analysis boundary."""

from __future__ import annotations


class M3Error(RuntimeError):
    code = "M3_ERROR"


class M3InvalidInputError(M3Error):
    code = "M3_INVALID_INPUT"


class M3ConfigurationError(M3Error):
    code = "M3_CONFIGURATION_ERROR"


class M3ArtifactWriteError(M3Error):
    code = "M3_ARTIFACT_WRITE_FAILED"


class M3RunAlreadyExistsError(M3Error):
    code = "M3_RUN_ALREADY_EXISTS"


class M3ProcessingError(M3Error):
    code = "M3_PROCESSING_FAILED"


class M3ServiceError(M3Error):
    code = "M3_SERVICE_FAILED"


__all__ = [
    "M3ArtifactWriteError",
    "M3ConfigurationError",
    "M3Error",
    "M3InvalidInputError",
    "M3ProcessingError",
    "M3RunAlreadyExistsError",
    "M3ServiceError",
]
