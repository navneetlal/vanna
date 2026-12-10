"""
Framework-agnostic chat handling logic.
"""

import uuid
from typing import AsyncGenerator, Iterable, List, Optional

from ...core import Agent
from ...core.feedback import record_feedback
from ...core.user import RequestContext, User
from .models import (
    ChatRequest,
    ChatResponse,
    ChatStreamChunk,
    FeedbackRequest,
    FeedbackResponse,
)


class ChatHandler:
    """Core chat handling logic - framework agnostic."""

    def __init__(
        self,
        agent: Agent,
        *,
        approver_groups: Optional[Iterable[str]] = None,
    ):
        """Initialize chat handler.

        Args:
            agent: The agent to handle chat requests
            approver_groups: Groups whose "up" ratings save queries for reuse.
                ``None`` lets every user's rating save.
        """
        self.agent = agent
        self.approver_groups = (
            list(approver_groups) if approver_groups is not None else None
        )

    async def authenticate(self, request_context: RequestContext) -> User:
        """Resolve the caller before any work starts.

        Streaming endpoints call this first so a bad token becomes a 401
        instead of an error event inside a 200 stream.

        Raises:
            starquery.core.user.AuthenticationError: the caller is not known.
        """
        return await self.agent.user_resolver.resolve_user(request_context)

    async def handle_feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        """Rate the latest answer in a conversation.

        Raises:
            starquery.core.feedback.ConversationNotFound: unknown conversation.
            starquery.core.user.AuthenticationError: the caller is not known.
        """
        user = await self.authenticate(request.request_context)
        outcome = await record_feedback(
            self.agent,
            user,
            request.conversation_id,
            request.rating,
            comment=request.comment,
            approver_groups=self.approver_groups,
        )
        return FeedbackResponse(**outcome.model_dump())

    async def handle_stream(
        self, request: ChatRequest
    ) -> AsyncGenerator[ChatStreamChunk, None]:
        """Stream chat responses.

        Args:
            request: Chat request

        Yields:
            Chat stream chunks
        """
        conversation_id = request.conversation_id or self._generate_conversation_id()
        # Use request_id from client for tracking, or use the one generated internally
        request_id = request.request_id or str(uuid.uuid4())

        async for component in self.agent.send_message(
            request_context=request.request_context,
            message=request.message,
            conversation_id=conversation_id,
            request_id=request_id,
        ):
            yield ChatStreamChunk.from_component(component, conversation_id, request_id)

    async def handle_poll(self, request: ChatRequest) -> ChatResponse:
        """Handle polling-based chat.

        Args:
            request: Chat request

        Returns:
            Complete chat response
        """
        chunks = []
        async for chunk in self.handle_stream(request):
            chunks.append(chunk)

        return ChatResponse.from_chunks(chunks)

    def _generate_conversation_id(self) -> str:
        """Generate a new conversation ID: a full random UUID.

        A short id would clash once there are many conversations, and a clash
        either mixes a user's conversations or, across users, fails the
        request.
        """
        return str(uuid.uuid4())
