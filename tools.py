import os
from exa import Exa
from dotenv import load_dotenv

load_dotenv(override=True)

def web_search_tool(query: str) -> dict:
    """Search the web using Exa API."""
    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise ValueError("EXA_API_KEY environment variable is not set")
    
    exa = Exa(api_key=api_key)
    result = exa.search_and_contents(
        query,
        livecrawl = "never",
        num_results = 3,
        text = {
            "max_characters": 1000
        },
        type = "auto"
    )
    return {"results": result}

def weather_tool(query: str) -> dict: