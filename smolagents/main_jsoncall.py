import os
from datetime import datetime, timedelta

from dotenv import load_dotenv
from langfuse import get_client
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from smolagents import DuckDuckGoSearchTool, LiteLLMModel, ToolCallingAgent, tool

from tools import suggest_menu

load_dotenv()

# Langfuse tracing (keys come from LANGFUSE_* in .env)
langfuse = get_client()
if langfuse.auth_check():
    print("Langfuse connected")
else:
    print("Langfuse authentication failed - check LANGFUSE_* in .env")

SmolagentsInstrumentor().instrument()


# A ToolCallingAgent does not write Python, so the time math must live in a tool.
@tool
def calculate_ready_time(durations_minutes: list[int]) -> str:
    """
    Calculates when everything will be ready if all tasks start right now,
    one after another.
    Args:
        durations_minutes: Duration of each task, in minutes (e.g. [30, 60, 45, 45]).
    """
    total = sum(durations_minutes)
    now = datetime.now()
    ready = now + timedelta(minutes=total)
    return (
        f"Total: {total} minutes. Start: {now:%Y-%m-%d %H:%M}. "
        f"Ready at: {ready:%Y-%m-%d %H:%M}."
    )


# Local model served by Ollama (it must support native tool calling)
model = LiteLLMModel(
    model_id=os.environ["MODEL_ID"],
    api_base=os.environ["OLLAMA_API_BASE"],
    api_key=os.environ["OLLAMA_API_KEY"],
    num_ctx=int(os.environ["OLLAMA_NUM_CTX"]),
)

agent = ToolCallingAgent(
    tools=[DuckDuckGoSearchTool(), suggest_menu, calculate_ready_time],
    model=model,
)

agent.run(
    """
    Alfred needs to prepare for the party. Here are the tasks:
    1. Prepare the drinks - 30 minutes
    2. Decorate the mansion - 60 minutes
    3. Set up the menu - 45 minutes
    4. Prepare the music and playlist - 45 minutes

    If we start right now, at what time will the party be ready?
    Use the calculate_ready_time tool.
    """
)

# Make sure all traces are sent before the process exits
langfuse.flush()
