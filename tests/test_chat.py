"""Chat loop checks. No cluster, no model, and no photo body in the log."""

import base64
import json
import tempfile
import unittest
from pathlib import Path

from chat.agent import (
    PHOTO_REQUIRED,
    empty_tally,
    images_for_turn,
    new_history,
    run_turn,
    turn_text,
)
from chat.app import display_message, message_parts, visible_error
from chat.tracing import redact


def tool_call(name, call_id):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": name, "arguments": '{"images":["attached"]}'},
            }
        ],
    }


def answer(text):
    return {"role": "assistant", "content": text}


class ChatTurnTest(unittest.TestCase):
    def test_upload_reaches_the_tool(self):
        upload = b"\xff\xd8upload-bytes"
        with tempfile.TemporaryDirectory() as directory:
            shot = Path(directory) / "shot.jpg"
            shot.write_bytes(upload)
            choices = (
                images_for_turn([upload]),
                images_for_turn([{"path": str(shot)}]),
            )
            shown = display_message("What is this?", [{"path": str(shot)}])
        self.assertEqual(choices[0], [upload])
        self.assertEqual(choices[1], [upload])
        self.assertEqual(shown[0], {"path": str(shot)})
        self.assertEqual(shown[1], "What is this?")
        self.assertEqual(
            message_parts({"text": "What is this?", "files": [upload]}),
            ("What is this?", [upload]),
        )
        self.assertEqual(visible_error(RuntimeError("denied"), ""), "denied")
        self.assertEqual(visible_error(RuntimeError("key-123"), "key-123"), "[redacted]")
        for blobs in choices:
            seen = {}

            def call_tool(name, arguments, seen=seen):
                seen["name"] = name
                seen["image"] = arguments["images"][0]
                return {"count": 1, "tally": {"small_jet": 1}, "images": []}

            replies = [
                tool_call("classify_aircraft_batch", "call-1"),
                answer("One small jet."),
            ]

            def complete(messages, tools, replies=replies):
                return replies.pop(0)

            run_turn(new_history(), "What is this?", blobs, empty_tally(), complete, call_tool)
            encoded = seen["image"].split(",", 1)[1]
            self.assertEqual(base64.b64decode(encoded), blobs[0])
            self.assertEqual(seen["name"], "classify_aircraft_batch")

    def test_session_tally_adds_across_turns_and_followup_skips_the_tool(self):
        calls = []

        def call_tool(name, arguments):
            calls.append(name)
            if len(calls) == 1:
                return {"count": 2, "tally": {"small_jet": 2}, "images": []}
            return {"class": "large_quad_jet", "confidence": 0.9}

        replies = [
            tool_call("classify_aircraft_batch", "call-1"),
            answer("Two small jets."),
            tool_call("classify_overhead_aircraft", "call-2"),
            answer("And one large quad jet."),
            answer("Those were the earlier results."),
        ]

        def complete(messages, tools):
            return replies.pop(0)

        history = new_history()
        tally = empty_tally()
        blob = b"\xff\xd8one"
        run_turn(history, "Classify these.", [blob, blob], tally, complete, call_tool)
        run_turn(history, "And this one.", [blob], tally, complete, call_tool)
        self.assertEqual(tally["small_jet"], 2)
        self.assertEqual(tally["large_quad_jet"], 1)
        before = len(calls)
        text, tally = run_turn(history, "What did we find?", [], tally, complete, call_tool)
        self.assertEqual(text, "Those were the earlier results.")
        self.assertEqual(len(calls), before)
        self.assertEqual(tally["small_jet"], 2)

    def test_question_and_photo_stay_one_turn_and_the_model_decides(self):
        seen = {}

        def call_tool(name, arguments):
            seen.setdefault("called", []).append(name)
            return {"class": "small_single_prop", "confidence": 0.99}

        replies = [
            tool_call("classify_overhead_aircraft", "call-1"),
            answer("Small single prop."),
            answer("Wingspan is one of the class attributes."),
        ]

        def complete(messages, tools):
            if messages[-1]["role"] == "user" and "text" not in seen:
                seen["text"] = messages[-1]["content"]
            return replies.pop(0)

        history = new_history()
        text, tally = run_turn(
            history,
            "What type of plane is this?",
            [b"\xff\xd8plane"],
            empty_tally(),
            complete,
            call_tool,
        )
        self.assertEqual(text, "Small single prop.")
        self.assertIn("What type of plane is this?", seen["text"])
        self.assertIn("1 overhead photo is attached", seen["text"])
        self.assertEqual(seen["called"], ["classify_overhead_aircraft"])
        self.assertEqual(tally["small_single_prop"], 1)
        self.assertEqual(
            turn_text("What is this?", [b"x", b"y"]),
            "What is this?\n\n2 overhead photos are attached to this message.",
        )
        before = len(seen["called"])
        follow, tally = run_turn(
            history,
            "What does wingspan mean here?",
            [b"\xff\xd8plane"],
            tally,
            complete,
            call_tool,
        )
        self.assertEqual(follow, "Wingspan is one of the class attributes.")
        self.assertEqual(len(seen["called"]), before)
        user_turns = [item["content"] for item in history if item["role"] == "user"]
        self.assertIn("What does wingspan mean here?", user_turns[-1])
        self.assertIn("1 overhead photo is attached", user_turns[-1])
        self.assertEqual(tally["small_single_prop"], 1)

    def test_classify_without_a_photo_does_not_call_the_tool(self):
        def call_tool(name, arguments):
            raise AssertionError("MCP was called")

        replies = [tool_call("classify_aircraft_batch", "call-1"), answer("I need a photo.")]

        def complete(messages, tools):
            return replies.pop(0)

        history = new_history()
        run_turn(history, "Classify it.", [], empty_tally(), complete, call_tool)
        tool_messages = [item for item in history if item.get("role") == "tool"]
        self.assertIn(PHOTO_REQUIRED, tool_messages[0]["content"])

    def test_logged_payload_has_no_image_body(self):
        from chat.tracing import MemoryTrace

        blob = b"\xff\xd8\xff\x00secret-image"
        trace = MemoryTrace()

        def call_tool(name, arguments):
            return {
                "count": 1,
                "tally": {"small_jet": 1},
                "images": [{"source": arguments["images"][0]}],
            }

        replies = [tool_call("classify_aircraft_batch", "call-1"), answer("One small jet.")]

        def complete(messages, tools):
            return replies.pop(0)

        run_turn(
            new_history(),
            "What is this?",
            [blob],
            empty_tally(),
            complete,
            call_tool,
            trace=trace,
        )
        logged = json.dumps(trace.events)
        self.assertNotIn("base64", logged)
        self.assertNotIn("secret-image", logged)
        self.assertIn("uploaded-image", logged)
        self.assertEqual(redact("data:image/jpeg;base64,AAAA"), "uploaded-image")
