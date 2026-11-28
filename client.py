from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.prebuilt import create_react_agent
from langchain_groq import ChatGroq
from langchain.chat_models import init_chat_model

from dotenv import load_dotenv
import asyncio

load_dotenv()


async def main():

    # 1. Connect to multiple MCP servers
    client = MultiServerMCPClient(
        {
            "math": {
                "command": "python",
                "args": ["mathserver.py"],
                "transport": "stdio",
            },
            "weather": {
                "url": "http://localhost:8000/mcp",
                "transport": "streamable_http",
            },
        }
    )

    # 2. Retrieve tools from MCP servers
    tools = await client.get_tools()

    # 3. Initialize the LLM
    
    model=init_chat_model("groq:qwen/qwen3.8-27b")
    

    # 4. Create a ReAct agent
    agent = create_react_agent(
        model,
        tools
    )

    # 5. Invoke the agent
    math_response = await agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "what's (3 + 5) x 12?"
                }
            ]
        }
    )

    # 6. Print the response
    print("Math response:", math_response["messages"][-1].content)
    weather_response = await agent.ainvoke(
    {
        "messages": [
            {"role": "user", "content": "what is the weather in california?"}
        ]
    }
)

    print("Weather response:", weather_response["messages"][-1].content)

asyncio.run(main())