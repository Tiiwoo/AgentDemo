import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from saver import SimpleSqliteSaver

load_dotenv()

kimi_model = ChatOpenAI(
    model="moonshotai/kimi-k2",
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
    temperature=0,
    max_tokens=1024,
    max_retries=2,
)


def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"


def calc(a: float, b: float, op: str) -> str:
    """Perform a basic arithmetic calculation on two numbers.

    Args:
        a: The first number.
        b: The second number.
        op: The operation, one of "+", "-", "*", "/".
    """
    match op:
        case "+":
            return str(a + b)
        case "-":
            return str(a - b)
        case "*":
            return str(a * b)
        case "/":
            return "Error: division by zero" if b == 0 else str(a / b)
        case _:
            return f"Error: unknown op {op!r}, must be one of +, -, *, /"


checkpointer = SimpleSqliteSaver("data/checkpoints.db")

agent = create_agent(
    model=kimi_model,
    tools=[get_weather, calc],
    system_prompt="You are a helpful assistant",
    checkpointer=checkpointer,
)

thread_1 = {"configurable": {"thread_id": "demo-1"}}
thread_2 = {"configurable": {"thread_id": "demo-2"}}

print("\n===== Turn 1 (thread demo-1): 自我介绍 =====")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫小明，记住我的名字"}]},
    config=thread_1,
)
result["messages"][-1].pretty_print()

print("\n===== Turn 2 (thread demo-1): 测试记忆 =====")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    config=thread_1,
)
result["messages"][-1].pretty_print()

print("\n===== Turn 3 (thread demo-2, 新会话): 应该不知道 =====")
result = agent.invoke(
    {"messages": [{"role": "user", "content": "我叫什么名字？"}]},
    config=thread_2,
)
result["messages"][-1].pretty_print()
