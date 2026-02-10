"""
Test script for the Agentic Search Engine.
"""

import asyncio
import httpx
from search_engine import AgenticSearchEngine


async def test_direct_search():
    """Test the search engine directly."""
    print("="*60)
    print("Testing Direct Search Engine")
    print("="*60)

    engine = AgenticSearchEngine(
        search_engine="google",
        max_results=5,
        include_answer=True
    )

    query = "Python LangChain tutorial 2024"
    print(f"\nSearching for: {query}\n")

    response = await engine.search(query)

    print(f"\nQuery: {response.query}")
    print(f"Results found: {len(response.results)}")

    for result in response.results:
        print(f"\n{result.position}. {result.title}")
        print(f"   URL: {result.url}")
        snippet = result.snippet[:100] + "..." if len(result.snippet) > 100 else result.snippet
        print(f"   {snippet}")

    if response.answer:
        print(f"\nAnswer: {response.answer[:200]}...")


async def test_api():
    """Test the API endpoint."""
    print("\n" + "="*60)
    print("Testing API Endpoint")
    print("="*60)

    async with httpx.AsyncClient() as client:
        # Test health endpoint
        try:
            resp = await client.get("http://localhost:8000/health")
            print(f"\nHealth check: {resp.json()}")
        except Exception as e:
            print(f"\nAPI not running. Start it with: ./run_api.sh")
            print(f"Error: {e}")
            return

        # Test search endpoint
        search_request = {
            "query": "Python FastAPI tutorial",
            "search_engine": "google",
            "max_results": 3,
            "include_answer": True
        }

        print(f"\nSearching via API: {search_request['query']}")
        resp = await client.post(
            "http://localhost:8000/search",
            json=search_request,
            timeout=120.0
        )

        if resp.status_code == 200:
            data = resp.json()
            print(f"Results: {len(data['results'])}")
            for r in data['results']:
                print(f"  - {r['title']}")
        else:
            print(f"Error: {resp.status_code} - {resp.text}")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "api":
        asyncio.run(test_api())
    else:
        asyncio.run(test_direct_search())
