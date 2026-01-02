import json
import os
from pathlib import Path
from typing import Any, Dict
from urllib import parse, request

from dotenv import load_dotenv
from exa_py import Exa

load_dotenv(override=True)


def web_search_tool(query: str) -> dict:
    """Search the web using Exa API."""
    api_key = os.getenv("EXA_API_KEY")
    if not api_key:
        raise ValueError("EXA_API_KEY environment variable is not set")

    exa = Exa(api_key=api_key)
    result = exa.search_and_contents(
        query,
        livecrawl="never",
        num_results=3,
        text={"max_characters": 1000},
        type="auto",
    )
    return {"results": result}


def load_product_details(query: str) -> Dict[str, Any]:
    """Call the OpenFoodFacts API to fetch product metadata for a food query."""

    search_terms = (query or "").strip()
    if not search_terms:
        raise ValueError("query must include a non-empty search term.")

    params = {
        "search_terms": search_terms,
        "fields": "code,product_name,brands,ingredients_text",
        "search_simple": 1,
        "action": "process",
        "json": 1,
        "page_size": 10,
    }
    encoded_params = parse.urlencode(params, safe=",")
    url = f"https://world.openfoodfacts.org/cgi/search.pl?{encoded_params}"

    try:
        with request.urlopen(url, timeout=15) as response:
            if response.status != 200:
                raise RuntimeError(f"OpenFoodFacts returned status {response.status}")
            payload = json.loads(response.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"Failed to load product details: {exc}") from exc

    products = payload.get("products") or []
    summarized = [
        {
            "code": item.get("code"),
            "name": item.get("product_name"),
            "brands": item.get("brands"),
            "ingredients": item.get("ingredients_text"),
        }
        for item in products
    ]

    return {
        "query": query,
        "count": payload.get("count", len(summarized)),
        "page": payload.get("page"),
        "page_size": payload.get("page_size"),
        "products": summarized,
    }
