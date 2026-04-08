#!/usr/bin/env python3
"""Beauty advisor agent TUI demo using Strands Agents SDK + Amazon Bedrock."""

import json
import os

from dotenv import load_dotenv

load_dotenv()

import boto3
from strands import Agent, tool
from strands.models.bedrock import BedrockModel
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

console = Console()

# ---------------------------------------------------------------------------
# Fake in-memory customer database
# ---------------------------------------------------------------------------

CUSTOMERS = {
    "alice": {
        "name": "Alice Johnson",
        "age": 32,
        "location": "Miami, Florida, US",
        "skin_type": "combination",
        "preferences": ["sunscreen", "lightweight makeup"],
    },
    "maria": {
        "name": "María García",
        "age": 28,
        "location": "Barcelona, Spain",
        "skin_type": "oily",
        "preferences": ["oil-free products", "cleansers"],
    },
    "yuki": {
        "name": "Yuki Tanaka",
        "age": 45,
        "location": "Tokyo, Japan",
        "skin_type": "dry",
        "preferences": ["anti-aging", "hydrating products"],
    },
    "emma": {
        "name": "Emma Wilson",
        "age": 38,
        "location": "London, United Kingdom",
        "skin_type": "sensitive",
        "preferences": ["gentle cleansers", "mineral sunscreen"],
    },
    "fatima": {
        "name": "Fatima Al-Rashid",
        "age": 35,
        "location": "Dubai, UAE",
        "skin_type": "normal",
        "preferences": ["SPF protection", "premium skincare"],
    },
}

# ---------------------------------------------------------------------------
# Fake in-memory weather database (forecast for next month: May 2026)
# ---------------------------------------------------------------------------

WEATHER = {
    "miami, florida, us": {
        "month": "May 2026",
        "summary": "Hot and humid with frequent afternoon thunderstorms",
        "avg_high_c": 31,
        "avg_low_c": 24,
        "humidity": "78%",
        "uv_index": "Very High (9-11)",
        "precipitation_mm": 160,
        "sunshine_hours_per_day": 9,
    },
    "barcelona, spain": {
        "month": "May 2026",
        "summary": "Warm and mostly sunny with occasional light rain",
        "avg_high_c": 22,
        "avg_low_c": 14,
        "humidity": "65%",
        "uv_index": "High (6-8)",
        "precipitation_mm": 50,
        "sunshine_hours_per_day": 8,
    },
    "tokyo, japan": {
        "month": "May 2026",
        "summary": "Warm and increasingly humid, pre-rainy season",
        "avg_high_c": 24,
        "avg_low_c": 15,
        "humidity": "62%",
        "uv_index": "High (6-8)",
        "precipitation_mm": 140,
        "sunshine_hours_per_day": 6,
    },
    "london, united kingdom": {
        "month": "May 2026",
        "summary": "Mild and changeable with a mix of sun and showers",
        "avg_high_c": 17,
        "avg_low_c": 9,
        "humidity": "70%",
        "uv_index": "Moderate (4-5)",
        "precipitation_mm": 50,
        "sunshine_hours_per_day": 7,
    },
    "dubai, uae": {
        "month": "May 2026",
        "summary": "Very hot and dry with intense sun exposure all day",
        "avg_high_c": 39,
        "avg_low_c": 26,
        "humidity": "45%",
        "uv_index": "Extreme (11+)",
        "precipitation_mm": 0,
        "sunshine_hours_per_day": 11,
    },
}

# ---------------------------------------------------------------------------
# Core tool logic (testable without Strands decorators)
# ---------------------------------------------------------------------------


def lookup_customer(customer_name: str) -> str:
    """Look up a customer by first name. Returns JSON or an error message."""
    key = customer_name.strip().lower()
    if key in CUSTOMERS:
        return json.dumps(CUSTOMERS[key], indent=2)
    available = ", ".join(c.title() for c in CUSTOMERS)
    return f"Customer '{customer_name}' not found. Available customers: {available}"


def lookup_weather(location: str) -> str:
    """Fetch weather forecast for a location. Returns JSON or an error message."""
    key = location.strip().lower()
    if key in WEATHER:
        return json.dumps(WEATHER[key], indent=2)
    for loc_key, data in WEATHER.items():
        if key in loc_key or loc_key in key:
            return json.dumps(data, indent=2)
    return f"No weather data available for '{location}'."


def query_knowledge_base(query: str, kb_client, knowledge_base_id: str) -> str:
    """Query a Bedrock Knowledge Base and return formatted results."""
    response = kb_client.retrieve(
        knowledgeBaseId=knowledge_base_id,
        retrievalQuery={"text": query},
        retrievalConfiguration={
            "vectorSearchConfiguration": {"numberOfResults": 10}
        },
    )
    results = []
    for item in response.get("retrievalResults", []):
        text = item.get("content", {}).get("text", "")
        score = item.get("score", 0)
        source = (
            item.get("location", {}).get("s3Location", {}).get("uri", "unknown")
        )
        results.append({"text": text, "score": round(score, 3), "source": source})
    return json.dumps(results, indent=2) if results else "No results found."


# ---------------------------------------------------------------------------
# Strands tool wrappers (thin — delegate to core logic, with TUI summaries)
# ---------------------------------------------------------------------------


def _tool_log(tool_name: str, summary: str):
    """Print a concise tool result summary to the console."""
    console.print(f"  [bold yellow]\u2192 {tool_name}:[/bold yellow] [dim]{summary}[/dim]")


@tool
def get_customer_profile(customer_name: str) -> str:
    """Look up a customer's profile by their first name.

    Returns the customer's full name, age, location, skin type, and preferences.

    Args:
        customer_name: The first name of the customer (case-insensitive).
    """
    result = lookup_customer(customer_name)
    try:
        data = json.loads(result)
        _tool_log("Customer", f"{data['name']} | {data['location']} | skin: {data['skin_type']}")
    except (json.JSONDecodeError, KeyError):
        _tool_log("Customer", result[:80])
    return result


@tool
def get_weather_forecast(location: str) -> str:
    """Get the weather forecast for the next month at a given location.

    Returns temperature, humidity, UV index, precipitation, and a summary.

    Args:
        location: The location to check (e.g. 'Miami, Florida, US').
    """
    result = lookup_weather(location)
    try:
        data = json.loads(result)
        _tool_log("Weather", f"{data['month']} | {data['summary']} | UV: {data['uv_index']}")
    except (json.JSONDecodeError, KeyError):
        _tool_log("Weather", result[:80])
    return result


def _get_kb_client():
    return boto3.client(
        "bedrock-agent-runtime",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )


def _get_kb_id():
    return os.environ.get("BEDROCK_KB_ID", "NFQVDXFGBU")


@tool
def search_product_catalog(query: str) -> str:
    """Search the Imagenery beauty product catalog and discount policies.

    Use this to look up product names, prices, ratings, bundles, and promotional rules.

    Args:
        query: A search query describing the products or policies to find.
    """
    result = query_knowledge_base(query, _get_kb_client(), _get_kb_id())
    try:
        items = json.loads(result)
        sources = {os.path.basename(r["source"]) for r in items}
        _tool_log("Catalog", f"query=\"{query}\" | {len(items)} results from {', '.join(sources)}")
    except (json.JSONDecodeError, KeyError, TypeError):
        _tool_log("Catalog", result[:80])
    return result


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a beauty expert and personal shopping advisor for Imagenery, a premium skincare and beauty brand.

Given a customer's name, follow these steps:

1. Look up their profile using the get_customer_profile tool.
2. Extract the customer's location from their profile.
3. Use the get_weather_forecast tool to check the weather prediction for the next month at that location.
4. Search the product catalog using the search_product_catalog tool to find products that match the customer's skin type, preferences, and the upcoming weather conditions. Make multiple searches if needed (e.g. one per category or concern).
5. Also search for the discount policy using the search_product_catalog tool to understand current promotions and discount rules.

Then compile a personalized shopping list recommendation that:
- Opens with a warm, personalized greeting mentioning the customer by name.
- Is tailored to the customer's skin type and preferences.
- Is appropriate for the weather conditions in their area for the coming month.
- Includes specific product names and prices from the catalog.
- States the number of product categories included in the recommendation.
- Shows the total cost of the recommended items (before any discounts).
- Explains which discount policy applies to their cart, considering the total amount and the number of categories.

Return the output in well-formatted markdown.
"""


class _LLMCounterCallback:
    """Suppress default streaming; count and display LLM invocations."""

    def __init__(self):
        self.invocations = 0

    def __call__(self, **kwargs):
        if kwargs.get("start_event_loop"):
            self.invocations += 1
            console.print(f"  [bold blue]\u25B6 LLM call #{self.invocations}[/bold blue]")

    def reset(self):
        self.invocations = 0


llm_callback = _LLMCounterCallback()


def create_agent() -> Agent:
    model_id = os.environ.get(
        "BEDROCK_MODEL_ID", "us.anthropic.claude-sonnet-4-20250514-v1:0"
    )
    model = BedrockModel(model_id=model_id)
    return Agent(
        model=model,
        tools=[get_customer_profile, get_weather_forecast, search_product_catalog],
        system_prompt=SYSTEM_PROMPT,
        callback_handler=llm_callback,
    )


# ---------------------------------------------------------------------------
# TUI
# ---------------------------------------------------------------------------


def main():
    console.print()
    console.print(
        Panel(
            "[bold magenta]Imagenery Beauty Advisor[/bold magenta]\n"
            "[dim]Powered by Strands Agents + Amazon Bedrock[/dim]\n\n"
            "I'll create a personalized shopping list based on the customer's\n"
            "profile, local weather, and our current product catalog & promotions.\n\n"
            f"[dim]Available customers: {', '.join(c.title() for c in CUSTOMERS)}[/dim]",
            title="Welcome",
            border_style="magenta",
        )
    )

    agent = create_agent()

    while True:
        console.print()
        name = Prompt.ask(
            "[bold cyan]Enter customer name[/bold cyan] [dim](or 'quit' to exit)[/dim]"
        ).strip()

        if name.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        console.print()
        console.print("[bold green]Thinking...[/bold green]")
        console.print()
        llm_callback.reset()
        try:
            result = agent(
                f"Create a personalised shopping recommendation for the customer named: {name}"
            )
            result_text = str(result)
        except Exception as e:
            result_text = f"**Error:** {e}"
        console.print(f"\n  [bold blue]Total LLM invocations: {llm_callback.invocations}[/bold blue]")

        console.print()
        console.print(
            Panel(
                Markdown(result_text),
                title=f"Recommendation for {name.title()}",
                border_style="green",
                padding=(1, 2),
            )
        )


if __name__ == "__main__":
    main()
