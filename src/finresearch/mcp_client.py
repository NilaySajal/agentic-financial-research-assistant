"""MCP client side: launches the MCP servers and lets agents call their tools."""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import Client, StdioServerParameters

SEC_SERVER = "sec_edgar"
NEWS_SERVER = "market_news"


class ToolError(RuntimeError):
    """An MCP tool returned an error."""

    def __init__(self, server: str, tool: str, message: str) -> None:
        super().__init__(f"{server}.{tool}: {message}")
        self.server = server
        self.tool = tool
        self.message = message


def stdio_servers(env: dict[str, str] | None = None) -> dict[str, StdioServerParameters]:
    """Launch both servers as subprocesses with the current interpreter.

    The environment is passed explicitly: MCP's stdio transport otherwise forwards only
    a small safe subset, which would drop SEC_USER_AGENT and DATA_DIR.
    """
    env = dict(os.environ if env is None else env)
    return {
        SEC_SERVER: StdioServerParameters(
            command=sys.executable, args=["-m", "finresearch.mcp_servers.sec_edgar_server"], env=env
        ),
        NEWS_SERVER: StdioServerParameters(
            command=sys.executable, args=["-m", "finresearch.mcp_servers.market_news_server"], env=env
        ),
    }


def _result_text(result: Any) -> str:
    parts = [getattr(block, "text", "") for block in (getattr(result, "content", None) or [])]
    return "".join(p for p in parts if p)


class MCPToolbox:
    """Holds one open MCP session per server for the lifetime of the app.

    ``servers`` maps a name to anything ``mcp.Client`` accepts: ``StdioServerParameters``
    for real subprocesses, or an ``MCPServer`` instance to connect in-process (tests).
    """

    def __init__(self, servers: dict[str, Any]) -> None:
        self._targets = servers
        self._clients: dict[str, Client] = {}
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> MCPToolbox:
        self._stack = AsyncExitStack()
        try:
            for name, target in self._targets.items():
                self._clients[name] = await self._stack.enter_async_context(Client(target))
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._stack is not None:
            await self._stack.aclose()
        self._clients.clear()

    async def list_tools(self) -> dict[str, list[str]]:
        out = {}
        for name, client in self._clients.items():
            listed = await client.list_tools()
            out[name] = sorted(tool.name for tool in listed.tools)
        return out

    async def call(self, server: str, tool: str, arguments: dict[str, Any]) -> Any:
        """Call ``tool`` on ``server`` and return its JSON-decoded result."""
        client = self._clients.get(server)
        if client is None:
            raise ToolError(server, tool, "server is not connected")
        result = await client.call_tool(tool, arguments)
        text = _result_text(result)
        if getattr(result, "is_error", False):
            raise ToolError(server, tool, text or "unknown error")
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise ToolError(server, tool, f"non-JSON result: {text[:200]}") from exc
