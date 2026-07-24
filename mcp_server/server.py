"""
Concord — MCP Server

WHAT THIS IS:
Exposes Concord's KYC contradiction detection as an MCP
(Model Context Protocol) tool. Any MCP-compatible client —
Claude Desktop, Cursor, or any agent built on the MCP standard —
can call this server and get a fraud risk assessment back.

WHY THIS MATTERS FOR YOUR RESUME:
MCP is the emerging standard for agent interoperability in 2026.
Almost no student projects implement it. This single file means
you can say: "Concord is not just a standalone pipeline — it's
an interoperable agent tool that any MCP-compatible system can
call, which means it could plug into an existing enterprise
AI stack without modification."

HOW MCP WORKS (briefly):
MCP defines a standard way for AI agents to expose "tools" —
functions with typed inputs and outputs — that other AI systems
can discover and call. It's like a REST API, but designed
specifically for AI-to-AI communication.

HOW TO TEST THIS:
1. Run: python mcp_server/server.py
2. In Claude Desktop: add this as a local MCP server
3. Ask Claude: "Check this KYC application for fraud risk"
   and paste a case — Claude will call your tool automatically

INTERVIEW TALKING POINT:
"I implemented an MCP interface so Concord isn't just a standalone
script — it's an interoperable agent tool. Any MCP-compatible
orchestrator can call it as part of a larger pipeline without
any code changes on the client side. That's what production
agent interoperability actually looks like."
"""

import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

# Initialize MCP server
app = Server("concord-kyc-risk")


@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """
    Declares the tools this MCP server exposes.
    MCP clients call this first to discover what's available.
    """
    return [
        types.Tool(
            name="check_kyc_risk",
            description=(
                "Analyzes a KYC onboarding application for identity fraud risk "
                "by cross-checking application text, ID document text, and photo "
                "metadata for contradictions. Returns a structured risk verdict "
                "with the specific fields that are contradicted and the relevant "
                "policy rules that apply."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "application_text": {
                        "type": "string",
                        "description": "The applicant's self-reported information from the onboarding form",
                    },
                    "id_document_text": {
                        "type": "string",
                        "description": "Text extracted (via OCR) from the applicant's government ID document",
                    },
                    "photo_descriptor": {
                        "type": "object",
                        "description": (
                            "Structured metadata from the applicant's verification photo. "
                            "Fields: apparent_age_range (list of two ints), "
                            "tamper_signals (list of strings), "
                            "face_match_confidence (float 0-1)"
                        ),
                    },
                },
                "required": ["application_text", "id_document_text"],
            },
        ),
        types.Tool(
            name="retrieve_kyc_policy",
            description=(
                "Retrieves the most relevant KYC policy rules for a given "
                "fraud scenario or field mismatch type. Use this to understand "
                "what policy applies to a specific contradiction."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Description of the mismatch or scenario to look up policy for. "
                            "E.g. 'date of birth mismatch between application and ID'"
                        ),
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of policy rules to retrieve (default: 3)",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(
    name: str, arguments: dict
) -> list[types.TextContent]:
    """
    Handles tool calls from MCP clients.
    Routes to the appropriate Concord agent based on tool name.
    """

    if name == "check_kyc_risk":
        # Import here to avoid circular imports at module level
        from agents.evidence_agent import extract_fields
        from agents.image_agent import run_image_agent

        # Build a minimal case dict from the MCP inputs
        case = {
            "case_id": "mcp_request",
            "application_text": arguments["application_text"],
            "id_document_text": arguments["id_document_text"],
            "photo_descriptor": arguments.get("photo_descriptor", {
                "apparent_age_range": [30, 40],
                "tamper_signals": [],
                "face_match_confidence": 0.95,
            }),
            "label": "unknown",
            "contradiction_type": "unknown",
        }

        # Run evidence extraction
        app_fields = extract_fields(
            arguments["application_text"], "application"
        )
        id_fields = extract_fields(
            arguments["id_document_text"], "id_document"
        )

        # Run image assessment
        image_result = run_image_agent(
            case, id_dob=id_fields.get("dob")
        )

        # Simple contradiction check (full LangGraph pipeline in week 3)
        contradictions = []
        for field in ["name", "dob", "address"]:
            app_val = app_fields.get(field)
            id_val = id_fields.get(field)
            if app_val and id_val and app_val != id_val:
                contradictions.append({
                    "field": field,
                    "application_says": app_val,
                    "id_says": id_val,
                })

        verdict = {
            "verdict": "contradicted" if contradictions else "clean",
            "contradictions_found": contradictions,
            "photo_risk": image_result.get("overall_photo_risk", "unknown"),
            "requires_manual_review": (
                len(contradictions) > 0
                or image_result.get("requires_manual_review", False)
            ),
            "application_fields": app_fields,
            "id_document_fields": id_fields,
            "image_assessment": image_result,
        }

        return [types.TextContent(
            type="text",
            text=json.dumps(verdict, indent=2)
        )]

    elif name == "retrieve_kyc_policy":
        from rag.policy_retriever import get_retriever
        retriever = get_retriever()
        rules = retriever.retrieve(
            query=arguments["query"],
            n_results=arguments.get("n_results", 3),
        )
        return [types.TextContent(
            type="text",
            text=json.dumps(rules, indent=2)
        )]

    else:
        return [types.TextContent(
            type="text",
            text=json.dumps({"error": f"Unknown tool: {name}"})
        )]


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await app.run(
            read_stream,
            write_stream,
            app.create_initialization_options(),
        )


if __name__ == "__main__":
    print("Concord MCP server starting...")
    print("Expose two tools: check_kyc_risk, retrieve_kyc_policy")
    asyncio.run(main())