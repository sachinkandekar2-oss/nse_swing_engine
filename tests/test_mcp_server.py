"""Tests for the MCP server."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mcp_server.server import list_tools, call_tool, handle_mcp_request


class TestListTools:
    def test_returns_tools(self) -> None:
        tools = list_tools()
        assert isinstance(tools, list)
        assert len(tools) > 0

    def test_tool_has_name(self) -> None:
        tools = list_tools()
        for tool in tools:
            assert "name" in tool
            assert "description" in tool


class TestCallTool:
    def test_unknown_tool(self) -> None:
        result = call_tool("nonexistent_tool", {})
        assert "error" in result

    def test_detect_oi_spurts(self) -> None:
        result = call_tool("detect_oi_spurts", {"threshold": 1.0})
        assert "result" in result
        assert "spurts" in result["result"]


class TestHandleMCPRequest:
    def test_tools_list(self) -> None:
        request = {"method": "tools/list", "id": 1}
        response = handle_mcp_request(request)
        assert response["id"] == 1
        assert "tools" in response["result"]

    def test_unknown_method(self) -> None:
        request = {"method": "unknown/method", "id": 2}
        response = handle_mcp_request(request)
        assert "error" in response
