import uuid
import enum
import logging
from typing import Optional

import strawberry
from strawberry.types import Info
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.database import async_session
from app.cache import get_cached, set_cached, invalidate_user_recommendations, _build_cache_key
from app.models import (
    User as UserModel,
    Content as ContentModel,
    Interaction as InteractionModel,
    Recommendation as RecommendationModel,
    InteractionType,
)
from app.agents import ProfileAgent, RankingAgent

logger = logging.getLogger(__name__)


@strawberry.enum
class InteractionTypeGQL(enum.Enum):
    VIEW = "view"
    LIKE = "like"
    SHARE = "share"
    BOOKMARK = "bookmark"
    CLICK = "click"


@strawberry.type
class UserType:
    id: strawberry.ID
    username: str
    email: str
    preferences: list[str]


@strawberry.type
class ContentType:
    id: strawberry.ID
    title: str
    body: str
    category: str
    tags: list[str]
    popularity_score: float


@strawberry.type
class RecommendationType:
    id: strawberry.ID
    content: ContentType
    score: float
    reasoning: str


@strawberry.type
class InteractionResponse:
    success: bool
    message: str


@strawberry.type
class Query:
    @strawberry.field
    async def user(self, id: strawberry.ID) -> Optional[UserType]:
        async with async_session() as session:
            result = await session.execute(
                select(UserModel).where(UserModel.id == uuid.UUID(id))
            )
            user = result.scalar_one_or_none()
            if not user:
                return None
            return UserType(
                id=strawberry.ID(str(user.id)),
                username=user.username,
                email=user.email,
                preferences=user.preferences or [],
            )

    @strawberry.field
    async def content(self, id: strawberry.ID) -> Optional[ContentType]:
        async with async_session() as session:
            result = await session.execute(
                select(ContentModel).where(ContentModel.id == uuid.UUID(id))
            )
            content = result.scalar_one_or_none()
            if not content:
                return None
            return ContentType(
                id=strawberry.ID(str(content.id)),
                title=content.title,
                body=content.body,
                category=content.category,
                tags=content.tags or [],
                popularity_score=content.popularity_score,
            )

    @strawberry.field
    async def recommendations(
        self, user_id: strawberry.ID, limit: int = 10
    ) -> list[RecommendationType]:
        cache_key = _build_cache_key("recommendations", user_id=str(user_id), limit=limit)
        cached = await get_cached(cache_key)
        if cached is not None:
            return [
                RecommendationType(
                    id=strawberry.ID(r["id"]),
                    content=ContentType(
                        id=strawberry.ID(r["content"]["id"]),
                        title=r["content"]["title"],
                        body=r["content"]["body"],
                        category=r["content"]["category"],
                        tags=r["content"]["tags"],
                        popularity_score=r["content"]["popularity_score"],
                    ),
                    score=r["score"],
                    reasoning=r["reasoning"],
                )
                for r in cached
            ]

        async with async_session() as session:
            result = await session.execute(
                select(RecommendationModel)
                .options(selectinload(RecommendationModel.content))
                .where(RecommendationModel.user_id == uuid.UUID(user_id))
                .order_by(RecommendationModel.score.desc())
                .limit(limit)
            )
            recs = result.scalars().all()
            recommendations = [
                RecommendationType(
                    id=strawberry.ID(str(rec.id)),
                    content=ContentType(
                        id=strawberry.ID(str(rec.content.id)),
                        title=rec.content.title,
                        body=rec.content.body,
                        category=rec.content.category,
                        tags=rec.content.tags or [],
                        popularity_score=rec.content.popularity_score,
                    ),
                    score=rec.score,
                    reasoning=rec.reasoning,
                )
                for rec in recs
            ]

            cache_payload = [
                {
                    "id": str(rec.id),
                    "content": {
                        "id": str(rec.content.id),
                        "title": rec.content.title,
                        "body": rec.content.body,
                        "category": rec.content.category,
                        "tags": rec.content.tags or [],
                        "popularity_score": rec.content.popularity_score,
                    },
                    "score": rec.score,
                    "reasoning": rec.reasoning,
                }
                for rec in recs
            ]
            await set_cached(cache_key, cache_payload)

            return recommendations


@strawberry.type
class Mutation:
    @strawberry.mutation
    async def record_interaction(
        self,
        user_id: strawberry.ID,
        content_id: strawberry.ID,
        interaction_type: InteractionTypeGQL,
    ) -> InteractionResponse:
        async with async_session() as session:
            interaction = InteractionModel(
                user_id=uuid.UUID(user_id),
                content_id=uuid.UUID(content_id),
                interaction_type=InteractionType(interaction_type.value),
            )
            session.add(interaction)
            await session.commit()

        await invalidate_user_recommendations(str(user_id))
        return InteractionResponse(
            success=True, message="Interaction recorded"
        )

    @strawberry.mutation
    async def generate_recommendations(
        self, user_id: strawberry.ID, limit: int = 10
    ) -> list[RecommendationType]:
        """Run the two-agent LLM pipeline to generate fresh recommendations."""
        profile_agent = ProfileAgent()
        ranking_agent = RankingAgent()

        async with async_session() as session:
            user_result = await session.execute(
                select(UserModel).where(UserModel.id == uuid.UUID(user_id))
            )
            user = user_result.scalar_one_or_none()
            if not user:
                return []

            interactions_result = await session.execute(
                select(InteractionModel)
                .options(selectinload(InteractionModel.content))
                .where(InteractionModel.user_id == uuid.UUID(user_id))
                .order_by(InteractionModel.timestamp.desc())
                .limit(50)
            )
            interactions = interactions_result.scalars().all()

            interaction_data = [
                {
                    "type": i.interaction_type.value,
                    "title": i.content.title,
                    "category": i.content.category,
                    "tags": i.content.tags or [],
                }
                for i in interactions
            ]

            user_profile = await profile_agent.analyze(
                preferences=user.preferences or [],
                interactions=interaction_data,
            )
            logger.info(f"Generated profile for user {user_id}: {user_profile.top_categories}")

            content_result = await session.execute(
                select(ContentModel).order_by(ContentModel.published_at.desc()).limit(100)
            )
            all_content = content_result.scalars().all()

            candidates = [
                {
                    "id": str(c.id),
                    "title": c.title,
                    "category": c.category,
                    "tags": c.tags or [],
                    "popularity_score": c.popularity_score,
                }
                for c in all_content
            ]

            ranking_result = await ranking_agent.rank(
                profile=user_profile,
                candidates=candidates,
            )

            recommendations = []
            for item in ranking_result.ranked_items[:limit]:
                content = next(
                    (c for c in all_content if str(c.id) == item.content_id), None
                )
                if not content:
                    continue

                rec = RecommendationModel(
                    user_id=uuid.UUID(user_id),
                    content_id=content.id,
                    score=item.score,
                    reasoning=item.reasoning,
                )
                session.add(rec)
                recommendations.append(
                    RecommendationType(
                        id=strawberry.ID(str(rec.id)),
                        content=ContentType(
                            id=strawberry.ID(str(content.id)),
                            title=content.title,
                            body=content.body,
                            category=content.category,
                            tags=content.tags or [],
                            popularity_score=content.popularity_score,
                        ),
                        score=item.score,
                        reasoning=item.reasoning,
                    )
                )

            await session.commit()

        await invalidate_user_recommendations(str(user_id))
        cache_key = _build_cache_key("recommendations", user_id=str(user_id), limit=limit)
        cache_payload = [
            {
                "id": str(r.id),
                "content": {
                    "id": str(r.content.id),
                    "title": r.content.title,
                    "body": r.content.body,
                    "category": r.content.category,
                    "tags": r.content.tags,
                    "popularity_score": r.content.popularity_score,
                },
                "score": r.score,
                "reasoning": r.reasoning,
            }
            for r in recommendations
        ]
        await set_cached(cache_key, cache_payload)

        return recommendations


schema = strawberry.Schema(query=Query, mutation=Mutation)
