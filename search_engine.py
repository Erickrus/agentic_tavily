"""
Tavily-like Search Engine using LangChain + Chrome DevTools MCP

This module provides a search engine that uses browser automation
to perform web searches and extract results.
"""

import asyncio
import os
import json
from typing import Optional, List
from dataclasses import dataclass, asdict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession
from langchain_mcp_adapters.tools import load_mcp_tools

# Disable proxy for localhost
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'


@dataclass
class SearchResult:
    """A single search result."""
    title: str
    url: str
    snippet: str
    position: int


@dataclass
class SearchResponse:
    """Response from a search query."""
    query: str
    results: List[SearchResult]
    answer: Optional[str] = None
    raw_content: Optional[str] = None


class AgenticSearchEngine:
    """
    A Tavily-like search engine that uses browser automation via MCP
    to perform searches and extract results.
    """

    def __init__(
        self,
        search_engine: str = "google",
        max_results: int = 10,
        include_answer: bool = True,
        model: str = "claude-opus-4-5-20251101",
        captcha_wait_seconds: int = None,
    ):
        self.search_engine = search_engine
        self.max_results = max_results
        self.include_answer = include_answer
        self.model = model

        # Default wait times per search engine (Google needs more time)
        default_wait_times = {
            "google": 120,
            "bing": 60,
            "duckduckgo": 30,
        }
        self.captcha_wait_seconds = captcha_wait_seconds or default_wait_times.get(search_engine, 120)

        # Search engine URLs
        self.search_urls = {
            "google": "https://www.google.com/search?q=",
            "bing": "https://www.bing.com/search?q=",
            "duckduckgo": "https://duckduckgo.com/?q=",
        }

    def _get_system_prompt(self) -> str:
        """Generate the system prompt for the search agent."""
        return f"""You are a Web Search Agent that extracts search results from web pages.

Your task is to:
1. Navigate to the search engine and perform the search
2. Extract search results from the page
3. Return the results in a structured JSON format

IMPORTANT INSTRUCTIONS:
- Use the browser tools to navigate and extract content
- Extract up to {self.max_results} results
- For each result, extract: title, url, and snippet/description
- Return results as a JSON array with this exact format:
{{
    "results": [
        {{"title": "...", "url": "...", "snippet": "..."}},
        ...
    ],
    "answer": "A brief summary answering the query based on the results"
}}

Search Engine: {self.search_engine}
Base URL: {self.search_urls.get(self.search_engine, self.search_urls['google'])}

CAPTCHA/Human Verification Handling:
- If you detect a CAPTCHA, reCAPTCHA, "unusual traffic", or human verification page, respond ONLY with:
  {{"captcha_detected": true, "message": "CAPTCHA detected, waiting for manual solve..."}}
- After responding with captcha_detected, the system will wait {self.captcha_wait_seconds} seconds for manual solving
- Then you will be asked to continue extracting results

Steps to follow:
1. First, navigate to the search URL with the query
2. Wait for the page to load
3. Take a snapshot to check the page content
4. If CAPTCHA detected, report it and wait
5. Extract the search results from the DOM
6. Format and return the JSON response

CRITICAL: Your final response MUST be valid JSON only, no other text."""

    async def search(self, query: str) -> SearchResponse:
        """
        Perform a search query and return structured results.

        Args:
            query: The search query string

        Returns:
            SearchResponse with results and optional answer
        """
        server_params = StdioServerParameters(
            command="npx",
            args=["@playwright/mcp@latest", "--port", "8931"],
            env=os.environ.copy()
        )

        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()

                # Load browser tools
                tools = await load_mcp_tools(session)
                print(f"Loaded {len(tools)} browser tools")

                # Initialize LLM
                llm = ChatAnthropic(
                    model=self.model,
                    temperature=0,
                )
                llm_with_tools = llm.bind_tools(tools)

                # Build the agent graph
                def agent_node(state: MessagesState):
                    return {"messages": [llm_with_tools.invoke(state["messages"])]}

                tool_node = ToolNode(tools)

                builder = StateGraph(MessagesState)
                builder.add_node("agent", agent_node)
                builder.add_node("tools", tool_node)
                builder.add_edge(START, "agent")
                builder.add_conditional_edges("agent", tools_condition)
                builder.add_edge("tools", "agent")

                graph = builder.compile()

                # Prepare the search request
                search_url = self.search_urls.get(
                    self.search_engine,
                    self.search_urls['google']
                )
                full_url = f"{search_url}{query.replace(' ', '+')}"

                system_msg = SystemMessage(content=self._get_system_prompt())
                user_msg = HumanMessage(
                    content=f"Search for: {query}\nNavigate to: {full_url}"
                )

                initial_state = {"messages": [system_msg, user_msg]}

                # Execute the search with CAPTCHA handling
                final_state = await self._execute_with_captcha_handling(
                    graph, initial_state, query
                )

                # Parse the response
                return self._parse_response(query, final_state)

    async def _execute_with_captcha_handling(
        self, graph, initial_state: dict, query: str
    ) -> dict:
        """Execute search with CAPTCHA detection and waiting."""
        final_state = None
        captcha_handled = False

        async for event in graph.astream(initial_state, stream_mode="values"):
            if "messages" in event:
                final_state = event
                last_msg = event["messages"][-1]

                if last_msg.type == "ai":
                    if getattr(last_msg, "tool_calls", None):
                        print(f"  -> Tool: {last_msg.tool_calls[0]['name']}")
                    else:
                        # Check if CAPTCHA was detected
                        content = last_msg.content
                        if self._is_captcha_response(content) and not captcha_handled:
                            captcha_handled = True
                            print("\n" + "="*50)
                            print(f"CAPTCHA DETECTED!")
                            print(f"Please solve the CAPTCHA in the browser.")
                            print(f"Waiting {self.captcha_wait_seconds} seconds...")
                            print("="*50 + "\n")

                            # Wait for manual CAPTCHA solving
                            await asyncio.sleep(self.captcha_wait_seconds)

                            print("Resuming search after CAPTCHA wait...")

                            # Continue with a new message asking to extract results
                            continue_msg = HumanMessage(
                                content="The CAPTCHA should be solved now. Please take a new snapshot and extract the search results."
                            )

                            # Add continue message and re-run
                            continued_state = {
                                "messages": event["messages"] + [continue_msg]
                            }

                            # Continue execution
                            async for cont_event in graph.astream(
                                continued_state, stream_mode="values"
                            ):
                                if "messages" in cont_event:
                                    final_state = cont_event
                                    cont_last_msg = cont_event["messages"][-1]
                                    if cont_last_msg.type == "ai":
                                        if getattr(cont_last_msg, "tool_calls", None):
                                            print(f"  -> Tool: {cont_last_msg.tool_calls[0]['name']}")

        return final_state

    def _is_captcha_response(self, content: str) -> bool:
        """Check if the response indicates a CAPTCHA was detected."""
        if not content:
            return False

        content_lower = content.lower()

        # Check for explicit captcha_detected JSON
        if '"captcha_detected"' in content_lower or "'captcha_detected'" in content_lower:
            return True

        # Check for common CAPTCHA indicators in the response
        captcha_indicators = [
            "captcha",
            "recaptcha",
            "unusual traffic",
            "human verification",
            "verify you're not a robot",
            "prove you're not a robot",
            "automated requests",
            "sorry, we couldn't complete your request"
        ]

        return any(indicator in content_lower for indicator in captcha_indicators)

    def _parse_response(self, query: str, state: dict) -> SearchResponse:
        """Parse the agent's response into a SearchResponse."""
        if not state or "messages" not in state:
            return SearchResponse(query=query, results=[], answer=None)

        # Get the last AI message
        last_ai_msg = None
        for msg in reversed(state["messages"]):
            if msg.type == "ai" and not getattr(msg, "tool_calls", None):
                last_ai_msg = msg
                break

        if not last_ai_msg:
            return SearchResponse(query=query, results=[], answer=None)

        content = last_ai_msg.content

        # Try to parse JSON from the response
        try:
            # Find JSON in the response
            start_idx = content.find('{')
            end_idx = content.rfind('}') + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = content[start_idx:end_idx]
                data = json.loads(json_str)

                results = []
                for i, r in enumerate(data.get("results", [])):
                    results.append(SearchResult(
                        title=r.get("title", ""),
                        url=r.get("url", ""),
                        snippet=r.get("snippet", ""),
                        position=i + 1
                    ))

                return SearchResponse(
                    query=query,
                    results=results,
                    answer=data.get("answer"),
                    raw_content=content
                )
        except json.JSONDecodeError:
            pass

        # Fallback: return raw content
        return SearchResponse(
            query=query,
            results=[],
            answer=content,
            raw_content=content
        )


async def main():
    """Test the search engine."""
    engine = AgenticSearchEngine(
        search_engine="google",
        max_results=5,
        include_answer=True
    )

    query = input("Enter search query: ")
    print(f"\nSearching for: {query}\n")

    response = await engine.search(query)

    print("\n" + "="*50)
    print("SEARCH RESULTS")
    print("="*50)

    for result in response.results:
        print(f"\n{result.position}. {result.title}")
        print(f"   URL: {result.url}")
        print(f"   {result.snippet[:100]}..." if len(result.snippet) > 100 else f"   {result.snippet}")

    if response.answer:
        print("\n" + "="*50)
        print("ANSWER")
        print("="*50)
        print(response.answer)


if __name__ == "__main__":
    asyncio.run(main())
