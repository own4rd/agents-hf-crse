import os

from dotenv import load_dotenv
from huggingface_hub import login
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel

from tools import suggest_menu

load_dotenv()

REPO_ID = os.environ["HF_REPO_ID"]

# Local model served by Ollama (not uploaded to the Hub, only the agent definition)
model = LiteLLMModel(
    model_id=os.environ["MODEL_ID"],
    api_base=os.environ["OLLAMA_API_BASE"],
    api_key=os.environ["OLLAMA_API_KEY"],
    num_ctx=int(os.environ["OLLAMA_NUM_CTX"]),
)

agent = CodeAgent(tools=[DuckDuckGoSearchTool(), suggest_menu], model=model)

if __name__ == "__main__":
    login(token=os.environ["HF_TOKEN"])  # token with write permission
    agent.push_to_hub(REPO_ID)

    # To download the agent again (runs the tools' code, so only trust your own repo):
    # alfred_agent = CodeAgent.from_hub(REPO_ID, trust_remote_code=True, model=model)
    # alfred_agent.run("Give me the best playlist for a party at Wayne's mansion.")
