"""
User domain.

This module provides the core abstractions for user management in the StarQuery Agents framework.
"""

from .base import UserService
from .models import User
from .resolver import UserResolver
from .request_context import RequestContext
from .token import AuthenticationError, SharedTokenUserResolver

__all__ = [
    "UserService",
    "User",
    "UserResolver",
    "RequestContext",
    "AuthenticationError",
    "SharedTokenUserResolver",
]
