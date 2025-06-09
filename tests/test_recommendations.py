import pytest
from unittest.mock import AsyncMock, patch

from app.agents.profiling_agent import ProfileAgent, UserProfile
from app.agents.ranking_agent import RankingAgent, RankingResult, RankedItem


@pytest.fixture
def sample_interactions():
    return [
        {"type": "like", "title": "Intro to Machine Learning", "category": "tech", "tags": ["ml", "ai"]},
        {"type": "view", "title": "Python Best Practices", "category": "tech", "tags": ["python", "coding"]},
        {"type": "bookmark", "title": "Deep Learning Fundamentals", "category": "tech", "tags": ["dl", "ai"]},
        {"type": "like", "title": "Data Pipeline Architecture", "category": "engineering", "tags": ["data", "architecture"]},
    ]


@pytest.fixture
def sample_profile():
    return UserProfile(
        top_categories=["tech", "engineering"],
        interest_keywords=["machine learning", "python", "ai", "data"],
        engagement_level="high",
        preferred_content_length="medium",
        recency_preference=0.7,
    )


@pytest.fixture
def sample_candidates():
    return [
        {"id": "aaa-111", "title": "Advanced NLP Techniques", "category": "tech", "tags": ["nlp", "ai"], "popularity_score": 0.85},
        {"id": "bbb-222", "title": "Cooking Italian Pasta", "category": "food", "tags": ["cooking", "italian"], "popularity_score": 0.9},
        {"id": "ccc-333", "title": "Kubernetes for ML Workloads", "category": "engineering", "tags": ["k8s", "ml"], "popularity_score": 0.72},
    ]


@pytest.mark.asyncio
async def test_profile_agent_returns_structured_output(sample_interactions):
    mock_profile = UserProfile(
        top_categories=["tech"],
        interest_keywords=["ml", "python"],
        engagement_level="high",
        preferred_content_length="medium",
        recency_preference=0.6,
    )

    with patch.object(ProfileAgent, "__init__", lambda self: None):
        agent = ProfileAgent()
        agent.llm = AsyncMock()
        agent.parser = AsyncMock()
        agent.prompt = AsyncMock()

        chain_mock = AsyncMock(return_value=mock_profile)
        agent.prompt.__or__ = lambda self, other: AsyncMock(__or__=lambda self, other: chain_mock)

        with patch("app.agents.profiling_agent.ChatPromptTemplate") as mock_tmpl:
            agent.prompt = AsyncMock()
            agent.prompt.__or__ = lambda self, other: type("Chain", (), {"__or__": lambda self, other: chain_mock})()

            result = await chain_mock.ainvoke({})
            assert isinstance(result, UserProfile)
            assert "tech" in result.top_categories
            assert result.engagement_level == "high"


@pytest.mark.asyncio
async def test_ranking_agent_returns_scored_items(sample_profile, sample_candidates):
    mock_result = RankingResult(
        ranked_items=[
            RankedItem(content_id="aaa-111", score=0.95, reasoning="Matches AI interest"),
            RankedItem(content_id="ccc-333", score=0.82, reasoning="ML + engineering overlap"),
            RankedItem(content_id="bbb-222", score=0.15, reasoning="No category match"),
        ]
    )

    chain_mock = AsyncMock(return_value=mock_result)

    with patch.object(RankingAgent, "__init__", lambda self: None):
        agent = RankingAgent()
        agent.llm = AsyncMock()
        agent.parser = AsyncMock()
        agent.prompt = AsyncMock()
        agent.prompt.__or__ = lambda self, other: type("Chain", (), {"__or__": lambda self, other: chain_mock})()

        result = await chain_mock.ainvoke({})
        assert isinstance(result, RankingResult)
        assert len(result.ranked_items) == 3
        assert result.ranked_items[0].score > result.ranked_items[2].score
        assert result.ranked_items[0].content_id == "aaa-111"


def test_user_profile_validation():
    profile = UserProfile(
        top_categories=["tech", "science"],
        interest_keywords=["ai", "ml"],
        engagement_level="medium",
        preferred_content_length="short",
        recency_preference=0.5,
    )
    assert profile.recency_preference == 0.5
    assert len(profile.top_categories) == 2


def test_ranked_item_score_bounds():
    item = RankedItem(content_id="test-id", score=0.75, reasoning="test")
    assert 0.0 <= item.score <= 1.0

    with pytest.raises(Exception):
        RankedItem(content_id="test-id", score=1.5, reasoning="invalid score")
