from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from app.config import settings


class UserProfile(BaseModel):
    """Structured output representing inferred user preferences."""
    top_categories: list[str] = Field(description="Top content categories the user prefers")
    interest_keywords: list[str] = Field(description="Keywords representing user interests")
    engagement_level: str = Field(description="Overall engagement level: low, medium, or high")
    preferred_content_length: str = Field(description="Preference for short, medium, or long content")
    recency_preference: float = Field(
        description="Weight for recency vs popularity, 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )


class ProfileAgent:
    """Agent 1: Analyzes user interaction history to build a preference profile."""

    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0.1,
            api_key=settings.openai_api_key,
        )
        self.parser = PydanticOutputParser(pydantic_object=UserProfile)
        self.prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "You are a user preference analyst. Given a user's interaction history, "
                "infer their content preferences and produce a structured profile.\n\n"
                "{format_instructions}",
            ),
            (
                "human",
                "User preferences: {preferences}\n\n"
                "Interaction history:\n{interactions}\n\n"
                "Analyze this data and produce a user preference profile.",
            ),
        ])

    async def analyze(self, preferences: list[str], interactions: list[dict]) -> UserProfile:
        interactions_text = "\n".join(
            f"- {i['type']} on '{i['title']}' (category: {i['category']}, tags: {', '.join(i.get('tags', []))})"
            for i in interactions
        )
        chain = self.prompt | self.llm | self.parser
        profile = await chain.ainvoke({
            "preferences": ", ".join(preferences) if preferences else "none specified",
            "interactions": interactions_text or "No interactions yet",
            "format_instructions": self.parser.get_format_instructions(),
        })
        return profile
