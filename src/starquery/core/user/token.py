"""
One shared service token, with the caller naming the user on each request.

Meant for a backend that already knows who its user is and calls StarQuery on
their behalf: there is one secret to manage, not one per user. Anyone holding
the token can act as any user, so keep it on the server side only.

    Authorization: Bearer <STARQUERY_API_TOKEN>
    X-StarQuery-User: ana
    X-StarQuery-Groups: analysts          (optional, comma-separated)
"""

from __future__ import annotations

import hmac
import re
from typing import Iterable, Optional, Sequence

from .models import User
from .request_context import RequestContext
from .resolver import UserResolver

MIN_TOKEN_LENGTH = 32
MAX_GROUPS = 32
_NAME = re.compile(r"[A-Za-z0-9._@+-]{1,128}")


class AuthenticationError(Exception):
    """The request did not prove who is calling. Servers answer 401."""


class SharedTokenUserResolver(UserResolver):
    """Accepts one shared bearer token and takes the user from a header.

    Args:
        token: The shared secret, at least 32 characters.
        user_header: Header that names the user.
        groups_header: Header with the user's extra groups, comma-separated.
        base_groups: Groups every user gets, e.g. the group ``run_sql`` is
            registered for.
        allowed_groups: When set, groups the caller may name. Any other
            group is refused, so a caller cannot make itself an approver
            unless that group is listed here.
    """

    def __init__(
        self,
        token: str,
        *,
        user_header: str = "X-StarQuery-User",
        groups_header: str = "X-StarQuery-Groups",
        base_groups: Sequence[str] = ("user",),
        allowed_groups: Optional[Iterable[str]] = None,
    ) -> None:
        if len(token) < MIN_TOKEN_LENGTH:
            raise ValueError(
                f"the shared token must be at least {MIN_TOKEN_LENGTH} characters"
            )
        self._token = token.encode()
        self.user_header = user_header
        self.groups_header = groups_header
        self.base_groups = list(base_groups)
        self.allowed_groups = (
            set(allowed_groups) if allowed_groups is not None else None
        )

    async def resolve_user(self, request_context: RequestContext) -> User:
        self._check_token(request_context)

        user_id = (_header(request_context, self.user_header) or "").strip()
        if not user_id:
            raise AuthenticationError(f"{self.user_header} header is missing")
        if not _NAME.fullmatch(user_id):
            raise AuthenticationError(
                f"{self.user_header} must be 1-128 characters of letters, "
                "digits and . _ @ + -"
            )

        groups = list(self.base_groups)
        for group in self._requested_groups(request_context):
            if group not in groups:
                groups.append(group)
        return User(id=user_id, username=user_id, group_memberships=groups)

    def _check_token(self, request_context: RequestContext) -> None:
        authorization = _header(request_context, "Authorization") or ""
        scheme, _, presented = authorization.partition(" ")
        if scheme.lower() != "bearer" or not presented.strip():
            raise AuthenticationError("Authorization: Bearer <token> is missing")
        if not hmac.compare_digest(presented.strip().encode(), self._token):
            raise AuthenticationError("invalid token")

    def _requested_groups(self, request_context: RequestContext) -> list[str]:
        raw = _header(request_context, self.groups_header) or ""
        groups = [g.strip() for g in raw.split(",") if g.strip()]
        if len(groups) > MAX_GROUPS:
            raise AuthenticationError(f"at most {MAX_GROUPS} groups")
        for group in groups:
            if not _NAME.fullmatch(group):
                raise AuthenticationError(f"invalid group name: {group[:40]!r}")
            if self.allowed_groups is not None and group not in self.allowed_groups:
                raise AuthenticationError(f"group not allowed: {group}")
        return groups


def _header(request_context: RequestContext, name: str) -> Optional[str]:
    # Starlette lowercases header names; tests and other callers may not.
    wanted = name.lower()
    for key, value in request_context.headers.items():
        if key.lower() == wanted:
            return value
    return None
