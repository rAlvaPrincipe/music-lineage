"""The graph as an MCP server: its tools, usable by any MCP client (an agent, an IDE, a chat application).

    python -m lineage.tools.mcp_server                                          the client starts it (stdio)
    npx @modelcontextprotocol/inspector python -m lineage.tools.mcp_server      to try it in the browser

The client asks the server for the list of its tools (name, description, JSON schema: the same as tools.schema),
then calls them; the server runs the functions of kg.py. Run it from the folder of the project, where .env is.
"""
from mcp.server.fastmcp import FastMCP

from .kg import get_influences, influence_path, propose_relations, search_artist

mcp = FastMCP("music-lineage", log_level="WARNING")
for tool in [search_artist, get_influences, influence_path, propose_relations]:
    mcp.tool()(tool)

if __name__ == "__main__":
    mcp.run()  # stdio: the client writes the requests to standard input and reads the answers from standard output
