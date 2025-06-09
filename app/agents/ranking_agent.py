from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.config import settings
from app.agents.profiling_agent import UserProfile


class RankedItem(BaseModel):
    content_id: str = Field(description="UUID of the content item")
    score: float = Field(description="Relevance score between 0.0 and 1.0", ge=0.0, le=1.0)
    reasoning: str = Field(description="Brief explanation of why this content is relevant")


class RankingResult(BaseModel):
    """Structured output of ranked content recommendations."""
    ranked_items: list[RankedItem] = Field(description="Content items ranked by relevance")


class RankingAgent:
    """Agent 2: Ranks candidate content against a user profile."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.2,
            api_key=settings.openai_api_key,
        )
        self.parser = PydanticOutputParser(pydantic_object=RankingResult)
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a content ranking specialist. Given a user profile and a list of "
                "candidate content items, rank them by relevance to the user. Assign a score "
                "between 0.0 and 1.0 and provide brief reasoning for each.\n\n"
                "{format_instructions}",
            ),
            (
                "human",
                "User Profile:\n"
                "- Top categories: {top_categories}\n"
                "- Interest keywords: {interest_keywords}\n"
                "- Engagement level: {engagement_level}\n"
                "- Preferred content length: {preferred_content_length}\n"
                "- Recency preference: {recency_preference}\n\n"
                "Candidate Content:\n{candidates}\n\n"
                "Rank these items by relevance to the user profile.",
            ),
        ])

    async def rank(self, profile: UserProfile, candidates: list[dict]) -> RankingResult:
        candidates_text = "\n".join(
            f"- ID: {c['id']} | Title: '{c['title']}' | Category: {c['category']} | "
            f"Tags: {', '.join(c.get('tags', []))} | Popularity: {c.get('popularity_score', 0)}"
            for c in candidates
        )
        chain = self.prompt | self.llm | self.parser
        result = await chain.ainvoke({
            "top_categories": ", ".join(profile.top_categories),
            "interest_keywords": ", ".join(profile.interest_keywords),
            "engagement_level": profile.engagement_level,
            "preferred_content_length": profile.preferred_content_length,
            "recency_preference": str(profile.recency_preference),
            "candidates": candidates_text,
            "format_instructions": self.parser.get_format_instructions(),
        })
        return result
