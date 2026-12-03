"""Gradio chat for the RarePlanes classifier.

Run this in the workbench:

    python chat/app.py

The workbench proxy serves port 7860 at
/notebook/cv-shard-training/cv-workbench/proxy/7860/.
"""

import asyncio
import json
import os
import sys
import threading
import uuid
from pathlib import Path

# `python chat/app.py` puts chat/ on sys.path and hides this package.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

from chat.agent import (
    candidate_paths,
    chat_completion,
    empty_tally,
    images_for_turn,
    maas_settings,
    new_history,
    run_turn,
)
from chat.tracing import MLflowTrace, require_tracing, start_turn

PORT = 7860
PROXY_ROOT = "/notebook/cv-shard-training/cv-workbench/proxy/7860"


def unpack_tool(result):
    if isinstance(result, dict):
        return result
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        return structured
    blocks = getattr(result, "content", None) or []
    texts = []
    for block in blocks:
        text = getattr(block, "text", None)
        if text:
            texts.append(text)
    if len(texts) == 1:
        try:
            parsed = json.loads(texts[0])
        except json.JSONDecodeError:
            return {"text": texts[0]}
        if isinstance(parsed, dict):
            return parsed
    return {"text": str(result)}


def call_mcp(url, name, arguments):
    from mcp import Client

    async def once():
        async with Client(url) as client:
            return unpack_tool(await client.call_tool(name, arguments))

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(once())

    box = {}

    def worker():
        try:
            box["value"] = asyncio.run(once())
        except Exception as error:
            box["error"] = error

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()
    if "error" in box:
        raise box["error"]
    return box["value"]


def message_parts(message):
    """Text and files from one composer submit. They arrive together."""
    if isinstance(message, str):
        return message, []
    if not isinstance(message, dict):
        return "", []
    text = message.get("text") or ""
    files = message.get("files") or []
    if isinstance(files, (str, dict)):
        files = [files]
    return text, list(files)


def display_message(text, files):
    parts = []
    for item in files:
        for candidate in candidate_paths(item):
            path = Path(str(candidate))
            if path.is_file():
                parts.append({"path": str(path)})
                break
    shown = (text or "").strip()
    if shown:
        parts.append(shown)
    elif not parts and files:
        count = len(files)
        parts.append("1 photo" if count == 1 else f"{count} photos")
    if not parts:
        return "Hello."
    if len(parts) == 1:
        return parts[0]
    return parts


def visible_error(error, secret):
    text = str(error)
    if secret:
        text = text.replace(secret, "[redacted]")
    return text


def build(settings):
    # Imported here so the unit tests can load the helpers without Gradio.
    import gradio as gr

    def complete(messages, tools):
        return chat_completion(
            settings["base_url"],
            settings["api_key"],
            settings["model"],
            messages,
            tools,
        )

    def call_tool(name, arguments):
        return call_mcp(settings["mcp_url"], name, arguments)

    def send(message, messages, tally, session_id, transcript):
        user_text, files = message_parts(message)
        shown = display_message(user_text, files)
        trace_text = user_text.strip() or ("Photos attached." if files else "Hello.")
        try:
            blobs = images_for_turn(files)
            with start_turn(session_id, trace_text, len(blobs)) as span:
                answer, tally = run_turn(
                    messages,
                    user_text,
                    blobs,
                    tally,
                    complete,
                    call_tool,
                    trace=MLflowTrace(),
                )
                span.set_outputs({"answer": answer, "session_tally": dict(tally)})
        except Exception as error:
            answer = visible_error(error, settings["api_key"])
        transcript = list(transcript or [])
        transcript.append({"role": "user", "content": shown})
        transcript.append({"role": "assistant", "content": answer})
        return transcript, {"text": "", "files": []}, messages, tally

    with gr.Blocks(title="Overhead aircraft desk") as demo:
        gr.Markdown(
            "# Overhead aircraft desk\n\n"
            "A classifier trained on synthetic overhead photos sorts an aircraft you attach. "
            "Ask what you are looking at, or ask about the aircraft already seen in this chat."
        )
        chatbot = gr.Chatbot(label="Chat", height=560)
        composer = gr.MultimodalTextbox(
            show_label=False,
            placeholder="Ask a question. Use the upload button to attach an overhead photo.",
            file_count="multiple",
            file_types=["image"],
            sources=["upload"],
            lines=2,
            submit_btn=True,
            autofocus=True,
        )
        session_box = gr.Textbox(label="MLflow session", interactive=False, lines=1)
        messages = gr.State(new_history())
        tally_state = gr.State(empty_tally())
        session_id = gr.State("")

        def open_session():
            session = uuid.uuid4().hex
            return new_history(), empty_tally(), session, session

        demo.load(open_session, outputs=[messages, tally_state, session_id, session_box])
        composer.submit(
            send,
            inputs=[composer, messages, tally_state, session_id, chatbot],
            outputs=[chatbot, composer, messages, tally_state],
        )
    return demo


def main():
    require_tracing()
    settings = maas_settings()
    if not settings["api_key"]:
        raise SystemExit("Set MAAS_API_KEY")
    root = os.environ.get("GRADIO_ROOT_PATH", PROXY_ROOT)
    print("session traces go to experiment rareplanes-chat", flush=True)
    print(f"proxy path {root or '/'}", flush=True)
    build(settings).launch(
        server_name="0.0.0.0",
        server_port=PORT,
        root_path=root or None,
        share=False,
        strict_cors=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
