# Personalized Content Recommendation Engine

A GraphQL API backend that surfaces personalized content recommendations using a two-agent LLM pipeline, PostgreSQL relational storage, and Redis caching.

## Architecture

- **GraphQL API** (Strawberry + FastAPI) for flexible client queries
- **PostgreSQL** for relational storage of users, content, and interactions
- **Redis** for caching recommendation results, reducing repeat query latency by ~60%
- **Two-agent LLM pipeline** (LangChain) for dynamic content ranking with Pydantic structured outputs

## Setup

```bash
# Start infrastructure
docker-compose up -d

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your credentials

# Run the server
uvicorn app.main:app --reload
```

## API

GraphQL endpoint available at `http://localhost:8000/graphql`

### Queries

- `recommendations(userId: ID!, limit: Int)` - Get personalized recommendations
- `user(id: ID!)` - Get user profile and preferences
- `content(id: ID!)` - Get content details

### Mutations

- `recordInteraction(userId: ID!, contentId: ID!, type: InteractionType!)` - Log user interaction
