"""Chat loop for the RarePlanes demo.

The model never receives photo bytes. A classify tool call is filled with the
photos selected for this turn, and the session tally lives here.
"""

import base64
import json
import os
from pathlib import Path

from rareplanes_classes import CLASSES

MAX_ROUNDS = 4
MAX_IMAGES = 8
CLASSIFY_TOOLS = {"classify_overhead_aircraft", "classify_aircraft_batch"}
DEFAULT_BASE_URL = (
    "https://maas.apps.ocp.9j696.sandbox5421.opentlc.com"
    "/llm-deploy/redhataigpt-oss-20b-essential/v1"
)
DEFAULT_MODEL = "redhataigpt-oss-20b-essential"
DEFAULT_MCP_URL = "http://rareplanes-mcp.cv-shard-training.svc.cluster.local:8080/mcp"
PHOTO_REQUIRED = "A photo is required."

SYSTEM = (
    "You are the assistant at an overhead aircraft desk. "
    "A vision model was trained on synthetic overhead photos to sort aircraft into seven classes "
    "by size, propeller or jet, and engine count. People use this desk to look at a new overhead "
    "photo and to talk about the aircraft already classified in this chat. "
    "Answer ordinary questions in plain language. Do not call a tool for those. "
    "You cannot see photo pixels. When the user attached photos this turn and wants them classified, "
    "call classify_overhead_aircraft for one photo or classify_aircraft_batch for more than one. "
    'Pass the string "attached" as the image value. The application replaces it with the photo. '
    "Do not invent image URLs. "
    "Call describe_aircraft_classes only when you need the class catalog. It does not need a photo. "
    "If no photo is attached, do not call a classify tool. "
    "When asked how many aircraft of each type you have seen, use session_tally from earlier tool results. "
    "A tally field counts only that call. session_tally is the running total. You are not the counter of record."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_aircraft_classes",
            "description": (
                "Return the seven aircraft classes, their attributes, the makes in each class, "
                "and the makes the model excludes. No photo is required."
            ),
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_overhead_aircraft",
            "description": (
                "Classify the one overhead crop attached to this turn. "
                'Pass image as "attached". The application supplies the photo.'
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image": {
                        "type": "string",
                        "description": 'Use "attached". The application supplies the photo.',
                    }
                },
                "required": ["image"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_aircraft_batch",
            "description": (
                "Classify the overhead crops attached to this turn, up to 8. "
                'Pass images as ["attached"]. The application supplies the photos.'
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "images": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": 'Use ["attached"]. The application supplies the photos.',
                    }
                },
                "required": ["images"],
            },
        },
    },
]


def new_history():
    return [{"role": "system", "content": SYSTEM}]


def empty_tally():
    return {name: 0 for name in CLASSES}


def data_url(blob):
    encoded = base64.b64encode(blob).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def candidate_paths(item):
    if isinstance(item, str):
        yield item
        return
    if isinstance(item, dict):
        for key in ("path", "name"):
            if item.get(key):
                yield item[key]
        return
    for attr in ("path", "name"):
        value = getattr(item, attr, None)
        if value:
            yield value


def read_upload(item):
    """Bytes from a raw upload, a path, or the file object Gradio submits with the text."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    for candidate in candidate_paths(item):
        path = Path(str(candidate))
        if path.is_file():
            return path.read_bytes()
    read = getattr(item, "read", None)
    if callable(read):
        return read()
    raise TypeError("upload is not bytes or a file")


def images_for_turn(uploaded):
    """Photo bytes for this turn, capped at 8."""
    return [read_upload(item) for item in uploaded][:MAX_IMAGES]


def add_tally(session, addition):
    for name, count in addition.items():
        session[name] = int(session.get(name, 0)) + int(count)
    return session


def call_tally(result):
    tally = result.get("tally")
    if isinstance(tally, dict):
        return {str(name): int(count) for name, count in tally.items()}
    name = result.get("class")
    if isinstance(name, str) and name:
        return {name: 1}
    return {}


def assistant_message(message):
    stored = {"role": "assistant", "content": message.get("content")}
    calls = message.get("tool_calls") or []
    if calls:
        stored["tool_calls"] = calls
    reasoning = message.get("reasoning")
    if reasoning:
        stored["reasoning"] = reasoning
    return stored


def logged_arguments(name, image_count):
    if name == "classify_overhead_aircraft" and image_count:
        return {"image": "uploaded-image"}
    if name == "classify_aircraft_batch" and image_count:
        return {"images": ["uploaded-image"] * image_count}
    return {}


def classify_result(name, images, call_tool, session):
    if not images:
        return {"error": PHOTO_REQUIRED}, False
    sources = [data_url(blob) for blob in images]
    if len(sources) == 1 and name == "classify_overhead_aircraft":
        result = call_tool("classify_overhead_aircraft", {"image": sources[0]})
    else:
        result = call_tool("classify_aircraft_batch", {"images": sources})
    if not isinstance(result, dict):
        result = {"result": result}
    else:
        result = dict(result)
    addition = call_tally(result)
    if addition and "tally" not in result:
        result["tally"] = addition
    if addition:
        add_tally(session, addition)
    result["session_tally"] = dict(session)
    return result, True


def turn_text(user_text, images):
    """One turn: the question, and a note when photos came with it.

    The model cannot see pixels. The note is how it knows this turn has photos
    and can decide whether to classify them.
    """
    text = (user_text or "").strip()
    if not images:
        return text or "Hello."
    if not text:
        return "Please classify the attached photos."
    count = len(images)
    note = (
        "1 overhead photo is attached to this message."
        if count == 1
        else f"{count} overhead photos are attached to this message."
    )
    return f"{text}\n\n{note}"


def run_turn(history, user_text, images, tally, complete, call_tool, trace=None):
    """One user message. Returns the answer text and the updated session tally."""
    images = list(images)[:MAX_IMAGES]
    history.append({"role": "user", "content": turn_text(user_text, images)})
    for _round in range(MAX_ROUNDS):
        message = complete(history, TOOLS)
        if trace is not None:
            trace.model(history, message)
        history.append(assistant_message(message))
        calls = message.get("tool_calls") or []
        if not calls:
            return message.get("content") or "", tally
        for call in calls:
            name = (call.get("function") or {}).get("name") or ""
            called = False
            if name in CLASSIFY_TOOLS:
                try:
                    result, called = classify_result(name, images, call_tool, tally)
                except Exception as error:
                    result = {"error": str(error)}
            elif name == "describe_aircraft_classes":
                try:
                    result = call_tool("describe_aircraft_classes", {})
                    called = True
                except Exception as error:
                    result = {"error": str(error)}
                if not isinstance(result, dict):
                    result = {"result": result}
            else:
                result = {"error": f"unknown tool {name}"}
            if trace is not None:
                arguments = logged_arguments(name, len(images) if called else 0)
                trace.tool(name, arguments, result)
            history.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or name,
                    "content": json.dumps(result),
                }
            )
    return "I could not finish the tool calls.", tally


def chat_completion(base_url, api_key, model, messages, tools):
    """One chat completion. The raw JSON keeps the reasoning field gpt-oss returns."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    raw = client.chat.completions.with_raw_response.create(
        model=model,
        messages=messages,
        tools=tools,
    )
    payload = json.loads(raw.text)
    return payload["choices"][0]["message"]


def maas_settings():
    return {
        "base_url": os.environ.get("MAAS_BASE_URL", DEFAULT_BASE_URL),
        "api_key": os.environ.get("MAAS_API_KEY", ""),
        "model": os.environ.get("MAAS_MODEL", DEFAULT_MODEL),
        "mcp_url": os.environ.get("MCP_URL", DEFAULT_MCP_URL),
    }
