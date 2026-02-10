import asyncio
import os
from typing import Literal

# 1. Latest LangChain 2.0 / LangGraph Imports
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool

# LangGraph Low-Level API (The new standard)
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.prebuilt import ToolNode, tools_condition

# MCP Imports
from mcp.client.stdio import stdio_client, StdioServerParameters
from mcp.client.session import ClientSession
from langchain_mcp_adapters.tools import load_mcp_tools

import os
os.environ['NO_PROXY']='localhost,127.0.0.1'

async def run_custom_deep_agent():
    # --- Step 1: Connect to MCP Server ---
    server_params = StdioServerParameters(
        command="npx",
        args=["-y", "chrome-devtools-mcp@latest"],
        env=os.environ.copy()
    )

    print("Connecting to Chrome DevTools MCP Server...")

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            
            # Load tools from Chrome
            tools = await load_mcp_tools(session)
            print(f"Loaded {len(tools)} tools from Chrome MCP.")

            # --- Step 2: Initialize LLM (Ollama) ---
            # Ensure the model supports tool calling (e.g., llama3.1, mistral-nemo)
            llm = ChatOllama(model="gpt-oss:20b", temperature=0)

            # Bind tools to the LLM so it knows they exist
            llm_with_tools = llm.bind_tools(tools)

            # --- Step 3: Define the Deep Agent Graph (LangGraph) ---
            
            # Node 1: The Reasoner (The Agent)
            # It decides what to do next based on the state
            def reasoner_node(state: MessagesState):
                return {"messages": [llm_with_tools.invoke(state["messages"])]}

            # Node 2: The Action (Tool Execution)
            # This is a prebuilt node that executes tools requested by the LLM
            tool_node = ToolNode(tools)

            # Build the State Graph
            builder = StateGraph(MessagesState)

            # Add Nodes
            builder.add_node("agent", reasoner_node)
            builder.add_node("tools", tool_node)

            # Add Edges (The Flow)
            builder.add_edge(START, "agent")
            
            # Conditional Edge:
            # If the LLM returned a tool call -> Go to 'tools'
            # If the LLM returned a final answer -> Go to END
            builder.add_conditional_edges(
                "agent",
                tools_condition,
            )
            
            # After tools run, loop back to the agent to process the result
            builder.add_edge("tools", "agent")

            # Compile the graph
            react_graph = builder.compile()

            print("\nAgent is ready. Starting task...\n")

            # --- Step 4: Execute ---
            
            # System prompt to define behavior
            system_msg = SystemMessage(content="""
            You are a Chrome Automation Agent.
            1. Use the tools to navigate and extract data.
            2. If you need to wait for a page to load, check the network or wait.
            3. Always verify the URL before taking actions.
            """)
            
            user_query = input("user> ")

            initial_state = {"messages": [system_msg, HumanMessage(content=user_query)]}

            # Stream the events
            async for event in react_graph.astream(initial_state, stream_mode="values"):
                # Inspect the last message to see what's happening
                if "messages" in event:
                    last_msg = event["messages"][-1]
                    if last_msg.type == "ai":
                        # If it has tool_calls, it's planning; otherwise it's answering
                        if getattr(last_msg, "tool_calls", None):
                            print(f"Planning Action: {last_msg.tool_calls[0]['name']}")
                        else:
                            print(f"Answer: {last_msg.content}")
                    elif last_msg.type == "tool":
                        print(f"Tool Result: {str(last_msg.content)[:100]}...")

            print("\nTask Complete.")

if __name__ == "__main__":
    asyncio.run(run_custom_deep_agent())
