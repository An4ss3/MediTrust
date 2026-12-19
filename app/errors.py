"""Exceptions with a message that can be shown to the user (no file content, no image data, no stack trace)."""

from __future__ import annotations


class AppError(Exception):
    """Base class: ``user_message`` is safe to display; ``detail`` is for the developer log only."""

    def __init__(self, user_message: str, detail: str = ""):
        super().__init__(user_message)
        self.user_message = user_message
        self.detail = detail


class ArtifactError(AppError):
    """A required model or archive file is missing or differs from the frozen SHA-256."""


class InputError(AppError):
    """An image cannot be read or does not satisfy the input contract."""


class InferenceError(AppError):
    """A model could not produce a prediction."""
