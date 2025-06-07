import json
import hashlib
from typing import Optional, Any
from functools import wraps

import redis.asyncio as redis

from app.config import settings

pool = redis.ConnectionPool.from_url(settings.redis_url, decode_responses=True)


def get_redis_client() -> redis.Redis:
    return redis.Redis(connection_pool=pool)


def _build_cache_key(prefix: str, **kwargs) -> str:
    raw = json.dumps(kwargs, sort_keys=True, default=str)
    hash_suffix = hashlib.md5(raw.encode()).hexdigest()[:12]
    return f"{prefix}:{hash_suffix}"


async def get_cached(key: str) -> Optional[Any]:
    client = get_redis_client()
    try:
        data = await client.get(key)
        if data:
            return json.loads(data)
    finally:
        await client.aclose()
    return None


async def set_cached(key: str, value: Any, ttl: Optional[int] = None) -> None:
    client = get_redis_client()
    ttl = ttl or settings.cache_ttl_seconds
    try:
        await client.setex(key, ttl, json.dumps(value, default=str))
    finally:
        await client.aclose()


async def invalidate_pattern(pattern: str) -> None:
    """Remove all keys matching a glob pattern."""
    client = get_redis_client()
    try:
        cursor = 0
        while True:
            cursor, keys = await client.scan(cursor=cursor, match=pattern, count=100)
            if keys:
                await client.delete(*keys)
            if cursor == 0:
                break
    finally:
        await client.aclose()


async def invalidate_user_recommendations(user_id: str) -> None:
    await invalidate_pattern(f"recommendations:*{user_id}*")


def cached_query(prefix: str, ttl: Optional[int] = None):
    """Decorator for caching async resolver results."""
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            cache_key = _build_cache_key(prefix, **kwargs)
            cached = await get_cached(cache_key)
            if cached is not None:
                return cached
            result = await func(*args, **kwargs)
            await set_cached(cache_key, result, ttl)
            return result
        return wrapper
    return decorator
