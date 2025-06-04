from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/recommendations"
    redis_url: str = "redis://localhost:6379/0"
    openai_api_key: str = ""
    cache_ttl_seconds: int = 300
    max_recommendations: int = 20

    class Config:
        env_file = ".env"


settings = Settings()
