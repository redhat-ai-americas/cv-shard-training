#!/usr/bin/env python3
"""Call the classifier tool on the local MCP server."""

import asyncio
import os

from mcp import Client

URL = os.environ.get("MCP_URL", "http://127.0.0.1:8080/mcp")
SAMPLE = os.environ.get("SAMPLE_URL", "http://127.0.0.1:8080/samples/small_jet.jpg")


async def main():
    async with Client(URL) as client:
        listed = await client.list_tools()
        tools = getattr(listed, "tools", None)
        if tools is None:
            tools = listed if isinstance(listed, (list, tuple)) else []
        names = [getattr(tool, "name", str(tool)) for tool in tools]
        print(f"tools={','.join(names)}", flush=True)
        result = await client.call_tool("classify_overhead_aircraft", {"image": SAMPLE})
        body = getattr(result, "structured_content", None) or result
        print(f"one={body}", flush=True)
        text = str(body)
        if "small_jet" not in text or "possible_makes" not in text:
            raise SystemExit(f"single classification missing class detail: {text}")
        batch = await client.call_tool(
            "classify_aircraft_batch",
            {"images": ["sample:small_jet", "sample:large_quad_jet", "sample:small_jet"]},
        )
        batch_text = str(getattr(batch, "structured_content", None) or batch)
        print(f"batch={batch_text}", flush=True)
        if '"small_jet": 2' not in batch_text and "'small_jet': 2" not in batch_text:
            raise SystemExit(f"batch tally missing two small jets: {batch_text}")


if __name__ == "__main__":
    asyncio.run(main())
