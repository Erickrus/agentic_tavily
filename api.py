"""
FastAPI wrapper for the Agentic Search Engine.

Provides a Tavily-compatible REST API for web search.
"""

import asyncio
import os
from typing import Optional, List
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from search_engine import AgenticSearchEngine, SearchResponse, SearchResult


# Pydantic models for API
class SearchResultModel(BaseModel):
    """A single search result."""
    title: str
    url: str
    snippet: str = Field(alias="content")
    position: int = Field(alias="score")

    class Config:
        populate_by_name = True


class SearchRequest(BaseModel):
    """Search request body."""
    query: str = Field(..., description="The search query")
    search_engine: str = Field(
        default="google",
        description="Search engine to use: google, bing, duckduckgo"
    )
    max_results: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of results to return"
    )
    include_answer: bool = Field(
        default=True,
        description="Whether to include an AI-generated answer"
    )
    captcha_wait_seconds: int = Field(
        default=None,
        ge=10,
        le=300,
        description="Seconds to wait for manual CAPTCHA solving. Default: 120 for Google, 60 for Bing, 30 for DuckDuckGo"
    )


class SearchResponseModel(BaseModel):
    """Search response body."""
    query: str
    results: List[SearchResultModel]
    answer: Optional[str] = None
    raw_content: Optional[str] = None


# Global engine instance (will be initialized on startup)
engine: Optional[AgenticSearchEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    global engine
    print("Initializing Agentic Search Engine...")
    engine = AgenticSearchEngine()
    yield
    print("Shutting down...")


app = FastAPI(
    title="Agentic Search API",
    description="""
A Tavily-like search API powered by LangChain and browser automation.

This API uses Chrome DevTools MCP to perform real web searches and extract results.
    """,
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/")
async def root():
    """Root endpoint with API info."""
    return {
        "name": "Agentic Search API",
        "version": "1.0.0",
        "description": "Tavily-like search API using browser automation",
        "endpoints": {
            "/search": "POST - Perform a search query",
            "/search/quick": "GET - Quick search with query parameter",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "engine": "ready" if engine else "not initialized"}


@app.post("/search", response_model=SearchResponseModel)
async def search(request: SearchRequest):
    """
    Perform a web search using browser automation.

    This endpoint navigates to the specified search engine,
    performs the search, and extracts results from the page.
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Search engine not initialized")

    try:
        # Create a new engine instance with request parameters
        search_engine = AgenticSearchEngine(
            search_engine=request.search_engine,
            max_results=request.max_results,
            include_answer=request.include_answer,
            captcha_wait_seconds=request.captcha_wait_seconds
        )

        response = await search_engine.search(request.query)

        # Convert to response model
        results = [
            SearchResultModel(
                title=r.title,
                url=r.url,
                content=r.snippet,
                score=r.position
            )
            for r in response.results
        ]

        return SearchResponseModel(
            query=response.query,
            results=results,
            answer=response.answer,
            raw_content=response.raw_content
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/search/quick", response_model=SearchResponseModel)
async def quick_search(
    q: str = Query(..., description="Search query"),
    engine: str = Query(default="google", description="Search engine"),
    max_results: int = Query(default=5, ge=1, le=10, description="Max results")
):
    """
    Quick search endpoint with query parameters.

    Simpler alternative to the POST endpoint for quick searches.
    """
    request = SearchRequest(
        query=q,
        search_engine=engine,
        max_results=max_results,
        include_answer=True
    )
    return await search(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
