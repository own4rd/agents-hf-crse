import os

from dotenv import load_dotenv
from langfuse import get_client
from openinference.instrumentation.smolagents import SmolagentsInstrumentor
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel

from tools import suggest_menu

# Loads .env into os.environ (HF_TOKEN and LANGFUSE_* are read from the environment)
load_dotenv()

# Langfuse tracing (keys come from LANGFUSE_* in .env)
langfuse = get_client()
if langfuse.auth_check():
    print("Langfuse connected")
else:
    print("Langfuse authentication failed - check LANGFUSE_* in .env")

SmolagentsInstrumentor().instrument()

# Local model served by Ollama
model = LiteLLMModel(
    model_id=os.environ["MODEL_ID"],
    api_base=os.environ["OLLAMA_API_BASE"],
    api_key=os.environ["OLLAMA_API_KEY"],
    num_ctx=int(os.environ["OLLAMA_NUM_CTX"]),
)

agent = CodeAgent(tools=[DuckDuckGoSearchTool(), suggest_menu], model=model)


agent.run(
    """
    Alfred needs to prepare for the party. Here are the tasks:
    1. Prepare the drinks - 30 minutes
    2. Decorate the mansion - 60 minutes
    3. Set up the menu - 45 minutes
    4. Prepare the music and playlist - 45 minutes

    If we start right now, at what time will the party be ready?
    """
)

# Make sure all traces are sent before the process exits
langfuse.flush()
