from typing import Any, Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """Standard API response envelope."""

    success: bool = True
    message: str = "Success"
    data: T | None = None


class ErrorResponse(BaseModel):
    """Standard error response envelope."""

    success: bool = False
    message: str
    detail: Any = None


def success_response(data: T | None = None, message: str = "Success") -> ApiResponse[T]:
    """Build a standard success response."""
    return ApiResponse(success=True, message=message, data=data)
