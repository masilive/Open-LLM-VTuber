"""Constructs prompts for servers and tools, formats tool information for OpenAI API."""

from copy import deepcopy
from typing import Dict, Optional, List, Tuple, Any
from loguru import logger

from .types import FormattedTool
from .mcp_client import MCPClient
from .server_registry import ServerRegistry
from ..config_manager.agent import MCPToolPolicy


class ToolAdapter:
    """Dynamically fetches tool information from enabled MCP servers and formats it."""

    def __init__(self, server_registery: Optional[ServerRegistry] = None) -> None:
        """Initialize with an ServerRegistry."""
        self.server_registery = server_registery or ServerRegistry()

    async def get_server_and_tool_info(
        self, enabled_servers: List[str]
    ) -> Tuple[Dict[str, Dict[str, str]], Dict[str, FormattedTool]]:
        """Fetch tool information from specified enabled MCP servers."""
        servers_info: Dict[str, Dict[str, str]] = {}
        formatted_tools: Dict[str, FormattedTool] = {}

        if not enabled_servers:
            logger.warning(
                "MC: No enabled MCP servers specified. Cannot fetch tool info."
            )
            return servers_info, formatted_tools

        logger.debug(f"MC: Fetching tool info for enabled servers: {enabled_servers}")

        # Use a single client instance for efficiency
        async with MCPClient(self.server_registery) as client:
            for server_name in enabled_servers:
                if server_name not in self.server_registery.servers:
                    logger.warning(
                        f"MC: Enabled server '{server_name}' not found in Server Manager. Skipping."
                    )
                    continue

                try:
                    servers_info[server_name] = {}
                    tools = await client.list_tools(server_name)
                    logger.debug(
                        f"MC: Found {len(tools)} tools on server '{server_name}'"
                    )
                    for tool in tools:
                        servers_info[server_name][tool.name] = {}
                        tool_info = servers_info[server_name][tool.name]
                        tool_info["description"] = tool.description
                        tool_info["parameters"] = tool.inputSchema.get("properties", {})
                        tool_info["required"] = tool.inputSchema.get("required", [])

                        # Store the tool info in FormattedTool format
                        formatted_tools[tool.name] = FormattedTool(
                            input_schema=tool.inputSchema,
                            related_server=server_name,
                            description=tool.description,
                            # Generic schema will be generated later if needed
                            generic_schema=None,
                        )
                except (ValueError, RuntimeError, ConnectionError) as e:
                    logger.error(
                        f"MC: Failed to get info for server '{server_name}': {e}"
                    )
                    continue  # Continue to next server
                except Exception as e:
                    logger.error(
                        f"MC: Unexpected error for server '{server_name}': {e}"
                    )
                    continue  # Continue to next server

        logger.debug(
            f"MC: Finished fetching tool info. Found {len(formatted_tools)} tools across enabled servers."
        )
        return servers_info, formatted_tools

    @staticmethod
    def _apply_policy(
        policy: MCPToolPolicy,
        servers_info: Dict[str, Dict[str, str]],
        formatted_tools: Dict[str, FormattedTool],
    ) -> Tuple[Dict[str, Dict[str, str]], Dict[str, FormattedTool]]:
        """Remove denied tools and report policy entries that match nothing."""
        unknown = sorted(set(policy.tools) - set(formatted_tools))
        if unknown:
            # A misspelt name would otherwise leave the tool on the default.
            logger.warning(
                "MC: mcp_tool_policy names tools that no enabled server provides: "
                f"{', '.join(unknown)}"
            )

        def allowed(tools: dict) -> dict:
            return {
                name: value
                for name, value in tools.items()
                if policy.action_for(name) != "deny"
            }

        servers_info = {
            server: allowed(tools)
            for server, tools in servers_info.items()
            if allowed(tools)
        }
        return servers_info, allowed(formatted_tools)

    def construct_mcp_prompt_string(
        self, servers_info: Dict[str, Dict[str, str]]
    ) -> str:
        """Build a single prompt string describing enabled servers and their tools."""
        full_prompt_content = ""
        if not servers_info:
            logger.warning(
                "MC: Cannot construct MCP prompt string, servers_info is empty."
            )
            return full_prompt_content

        logger.debug(
            f"MC: Constructing MCP prompt string for {len(servers_info)} server(s)."
        )

        for server_name, tools in servers_info.items():
            if not tools:  # Skip servers where info couldn't be fetched
                logger.warning(
                    f"MC: No tool info available for server '{server_name}', skipping in prompt."
                )
                continue

            prompt_content = f"Server: {server_name}\n"
            prompt_content += "    Tools:\n"
            for tool_name, tool_info in tools.items():
                prompt_content += f"        {tool_name}:\n"
                # Ensure description is handled correctly (might be None)
                description = (
                    tool_info.get("description") or "No description available."
                )
                prompt_content += f"            Description: {description}\n"
                parameters = tool_info.get("parameters", {})
                if parameters:
                    prompt_content += "            Parameters:\n"
                    for param_name, param_info in parameters.items():
                        param_desc = param_info.get("description") or param_info.get(
                            "title", "No description provided."
                        )
                        param_type = param_info.get(
                            "type", "string"
                        )  # Default to string if type missing
                        prompt_content += f"                {param_name}:\n"
                        prompt_content += f"                    Type: {param_type}\n"
                        prompt_content += (
                            f"                    Description: {param_desc}\n"
                        )
                required = tool_info.get("required", [])
                if required:
                    prompt_content += f"            Required: {', '.join(required)}\n"
            full_prompt_content += prompt_content + "\n"  # Add newline between servers

        logger.debug("MC: Finished constructing MCP prompt string.")
        return full_prompt_content.strip()  # Remove trailing newline

    def format_tools_for_api(
        self, formatted_tools_dict: Dict[str, FormattedTool]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Format tools to OpenAI and Claude function-calling compatible schemas."""
        openai_tools = []
        claude_tools = []

        if not formatted_tools_dict:
            logger.warning(
                "MC: Cannot format tools for API, input dictionary is empty."
            )
            return openai_tools, claude_tools

        logger.debug(f"MC: Formatting {len(formatted_tools_dict)} tools for API usage.")

        for tool_name, data_object in formatted_tools_dict.items():
            if not isinstance(data_object, FormattedTool):
                logger.warning(f"MC: Skipping invalid tool format for '{tool_name}'")
                continue

            tool_description = data_object.description or "No description provided."

            # The server's JSON schema is passed through so that nested objects,
            # unions and "$ref"/"$defs" keep their meaning.
            claude_input_schema = deepcopy(data_object.input_schema)
            claude_input_schema["type"] = "object"
            claude_input_schema.setdefault("properties", {})
            claude_input_schema.setdefault("required", [])

            # OpenAI additionally rejects arrays without "items".
            openai_function_params = deepcopy(claude_input_schema)
            openai_function_params.setdefault("additionalProperties", False)
            for param_name, param_schema in openai_function_params[
                "properties"
            ].items():
                self._complete_param_schema(tool_name, param_name, param_schema)

            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool_name,
                        "description": tool_description,
                        "parameters": openai_function_params,
                    },
                }
            )

            claude_tools.append(
                {
                    "name": tool_name,
                    "description": tool_description,
                    "input_schema": claude_input_schema,
                }
            )

        logger.debug(
            f"MC: Finished formatting tools. OpenAI: {len(openai_tools)}, Claude: {len(claude_tools)}."
        )
        return openai_tools, claude_tools

    @staticmethod
    def _complete_param_schema(
        tool_name: str, param_name: str, param_schema: Dict[str, Any]
    ) -> None:
        """Fill in what a top-level parameter schema is missing, in place.

        Args:
            tool_name: Tool the parameter belongs to.
            param_name: Name of the parameter.
            param_schema: JSON schema of the parameter.
        """
        composite_keys = ("type", "anyOf", "oneOf", "allOf", "$ref", "enum")
        if not any(key in param_schema for key in composite_keys):
            param_schema["type"] = "string"
        if not param_schema.get("description"):
            param_schema["description"] = param_schema.get(
                "title", "No description provided."
            )
        if param_schema.get("type") == "array" and "items" not in param_schema:
            logger.warning(
                f"MC: Array parameter '{param_name}' in tool '{tool_name}' is missing 'items' definition. Assuming items are strings."
            )
            param_schema["items"] = {"type": "string"}

    async def get_tool_bundle(
        self, enabled_servers: List[str], policy: Optional[MCPToolPolicy] = None
    ) -> Tuple[
        str, List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, FormattedTool]
    ]:
        """Discover tools once, starting each server a single time.

        Args:
            enabled_servers: Names of the MCP servers to query.
            policy: Tools it denies are left out, so the model never sees them.

        Returns:
            The MCP prompt string, the OpenAI tools, the Claude tools and the raw
            tool definitions keyed by tool name.
        """
        logger.info(
            f"MC: Running dynamic tool construction for servers: {enabled_servers}"
        )
        servers_info, formatted_tools_dict = await self.get_server_and_tool_info(
            enabled_servers
        )
        if policy:
            servers_info, formatted_tools_dict = self._apply_policy(
                policy, servers_info, formatted_tools_dict
            )
        mcp_prompt_string = self.construct_mcp_prompt_string(servers_info)
        openai_tools, claude_tools = self.format_tools_for_api(formatted_tools_dict)
        logger.info("MC: Dynamic tool construction complete.")
        return mcp_prompt_string, openai_tools, claude_tools, formatted_tools_dict

    async def get_tools(
        self, enabled_servers: List[str]
    ) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Run the dynamic fetching and formatting process."""
        return (await self.get_tool_bundle(enabled_servers))[:3]
