import json
import logging
from datetime import date, timedelta
from typing import Any, Dict, List

logger = logging.getLogger()
logger.setLevel(logging.INFO)


CUSTOMER_DB = {
    "alice": {
        "customer_name": "Alice",
        "location": "Barcelona, Spain",
        "weather_location": "barcelona",
        "tier": "Gold",
        "favorite_category": "Cleansers and Makeup Removers",
    },
    "bob": {
        "customer_name": "Bob",
        "location": "Buenos Aires, Argentina",
        "weather_location": "buenos aires",
        "tier": "Silver",
        "favorite_category": "Sun Care",
    },
    "charlie": {
        "customer_name": "Charlie",
        "location": "Seattle, USA",
        "weather_location": "seattle",
        "tier": "Platinum",
        "favorite_category": "Serums",
    },
    "diana": {
        "customer_name": "Diana",
        "location": "Tokyo, Japan",
        "weather_location": "tokyo",
        "tier": "Gold",
        "favorite_category": "Moisturizers",
    },
}


LOCATION_DATA = {
    "barcelona": {
        "display_name": "Barcelona, Spain",
        "hemisphere": "north",
        "forecasts": {
            "spring": [
                ("Partly sunny and mild", 20, 13),
                ("Mostly sunny with a light coastal breeze", 21, 14),
            ],
            "summer": [
                ("Hot and sunny", 29, 22),
                ("Clear skies with dry heat", 30, 23),
            ],
            "autumn": [
                ("Warm with scattered clouds", 23, 17),
                ("Pleasant and mostly sunny", 22, 16),
            ],
            "winter": [
                ("Cool but bright", 14, 8),
                ("Partly cloudy with a light breeze", 13, 7),
            ],
        },
    },
    "buenos aires": {
        "display_name": "Buenos Aires, Argentina",
        "hemisphere": "south",
        "forecasts": {
            "spring": [
                ("Mild with sunny breaks", 22, 14),
                ("Pleasant and mostly clear", 23, 15),
            ],
            "summer": [
                ("Warm and humid", 31, 23),
                ("Sunny with late cloud build-up", 30, 22),
            ],
            "autumn": [
                ("Cooler with scattered clouds", 19, 12),
                ("Fresh and mostly dry", 18, 11),
            ],
            "winter": [
                ("Chilly morning, bright afternoon", 14, 8),
                ("Cool with variable cloud", 13, 7),
            ],
        },
    },
    "seattle": {
        "display_name": "Seattle, USA",
        "hemisphere": "north",
        "forecasts": {
            "spring": [
                ("Light showers and cool air", 14, 8),
                ("Cloudy with a few sunny breaks", 15, 9),
            ],
            "summer": [
                ("Dry and pleasantly warm", 25, 14),
                ("Mostly sunny", 26, 15),
            ],
            "autumn": [
                ("Cloudy with light rain", 13, 9),
                ("Cool and damp", 12, 8),
            ],
            "winter": [
                ("Cold with drizzle", 8, 4),
                ("Overcast and chilly", 7, 3),
            ],
        },
    },
    "tokyo": {
        "display_name": "Tokyo, Japan",
        "hemisphere": "north",
        "forecasts": {
            "spring": [
                ("Comfortable with clear spells", 19, 11),
                ("Mild and bright", 20, 12),
            ],
            "summer": [
                ("Hot and humid", 31, 25),
                ("Sunny with sticky evening air", 32, 26),
            ],
            "autumn": [
                ("Pleasant and mostly sunny", 23, 16),
                ("Dry with light clouds", 22, 15),
            ],
            "winter": [
                ("Cool and dry", 11, 4),
                ("Sunny but crisp", 10, 3),
            ],
        },
    },
}


LOCATION_ALIASES = {
    "barcelona": "barcelona",
    "barcelona, spain": "barcelona",
    "buenos aires": "buenos aires",
    "buenos aires, argentina": "buenos aires",
    "seattle": "seattle",
    "seattle, usa": "seattle",
    "tokyo": "tokyo",
    "tokyo, japan": "tokyo",
}


def lambda_handler(event: Dict[str, Any], context: Any) -> Dict[str, Any]:
    """AWS Lambda handler for Bedrock agent action groups."""
    action_group = event.get("actionGroup", "unknown")
    function = event.get("function", "unknown")
    message_version = event.get("messageVersion", 1)

    try:
        parameter_map = _parameters_to_dict(event.get("parameters", []))

        if function == "find_customer_information":
            customer_name = _require_parameter(parameter_map, "customer_name")
            response_body = _find_customer_information(customer_name)
        elif function == "get_weather_forecast":
            location = _require_parameter(parameter_map, "location")
            response_body = _get_weather_forecast(location)
        else:
            raise ValueError(
                f"Unsupported function '{function}'. "
                "Supported functions: find_customer_information, get_weather_forecast."
            )

        response = _build_bedrock_response(
            action_group=action_group,
            function=function,
            message_version=message_version,
            body=response_body,
        )
        logger.info("Response: %s", response)
        return response

    except Exception as exc:
        logger.error("Failed to process request: %s", exc)
        response = _build_bedrock_response(
            action_group=action_group,
            function=function,
            message_version=message_version,
            body={
                "ok": False,
                "error": str(exc),
                "function": function,
            },
        )
        logger.info("Error response: %s", response)
        return response


def _build_bedrock_response(
    action_group: str, function: str, message_version: Any, body: Any
) -> Dict[str, Any]:
    return {
        "response": {
            "actionGroup": action_group,
            "function": function,
            "functionResponse": {
                "responseBody": {
                    "TEXT": {
                        "body": _serialize_body(body),
                    }
                }
            },
        },
        "messageVersion": message_version,
    }


def _parameters_to_dict(parameters: Any) -> Dict[str, Any]:
    if isinstance(parameters, dict):
        return parameters

    if not isinstance(parameters, list):
        return {}

    parameter_map: Dict[str, Any] = {}
    for item in parameters:
        if not isinstance(item, dict):
            continue

        name = item.get("name")
        if not name:
            continue

        parameter_map[name] = item.get("value")

    return parameter_map


def _require_parameter(parameter_map: Dict[str, Any], name: str) -> str:
    value = parameter_map.get(name)
    if value in (None, ""):
        raise ValueError(f"Missing required parameter '{name}'.")
    return str(value)


def _serialize_body(body: Any) -> str:
    if isinstance(body, str):
        return body
    return json.dumps(body, ensure_ascii=True)


def _find_customer_information(customer_name: str) -> Dict[str, Any]:
    customer = CUSTOMER_DB.get(customer_name.strip().lower())
    if customer is None:
        known_customers = ", ".join(
            sorted(entry["customer_name"] for entry in CUSTOMER_DB.values())
        )
        raise ValueError(
            f"Customer '{customer_name}' was not found in the demo database. "
            f"Available demo customers: {known_customers}."
        )

    return {
        "ok": True,
        "customer": {
            "customer_name": customer["customer_name"],
            "location": customer["location"],
            "weather_location": customer["weather_location"],
            "tier": customer["tier"],
            "favorite_category": customer["favorite_category"],
        },
    }


def _get_weather_forecast(location: str) -> Dict[str, Any]:
    location_key = _normalize_location(location)
    if location_key is None:
        supported_locations = ", ".join(
            sorted(entry["display_name"] for entry in LOCATION_DATA.values())
        )
        raise ValueError(
            f"Location '{location}' is not supported by the mock weather service. "
            f"Supported locations: {supported_locations}."
        )

    location_info = LOCATION_DATA[location_key]
    season = _season_for_today(location_info["hemisphere"])
    forecasts = location_info["forecasts"][season]
    dates = _forecast_dates(len(forecasts))

    forecast_items = []
    for forecast_date, (summary, high_c, low_c) in zip(dates, forecasts):
        forecast_items.append(
            {
                "date_label": forecast_date,
                "summary": summary,
                "high_c": high_c,
                "low_c": low_c,
            }
        )

    return {
        "ok": True,
        "forecast": {
            "location": location_info["display_name"],
            "weather_location": location_key,
            "season": season,
            "days": forecast_items,
        },
    }


def _normalize_location(location: str) -> str | None:
    return LOCATION_ALIASES.get(location.strip().lower())


def _season_for_today(hemisphere: str) -> str:
    month = date.today().month
    north_season = _season_for_month(month)
    if hemisphere == "north":
        return north_season

    opposites = {
        "spring": "autumn",
        "summer": "winter",
        "autumn": "spring",
        "winter": "summer",
    }
    return opposites[north_season]


def _season_for_month(month: int) -> str:
    if month in (3, 4, 5):
        return "spring"
    if month in (6, 7, 8):
        return "summer"
    if month in (9, 10, 11):
        return "autumn"
    return "winter"


def _forecast_dates(days: int) -> List[str]:
    today = date.today()
    labels = ["today", "tomorrow"]
    results = []

    for offset in range(days):
        forecast_day = today + timedelta(days=offset)
        prefix = labels[offset] if offset < len(labels) else forecast_day.isoformat()
        results.append(f"{prefix} ({forecast_day.isoformat()})")

    return results
