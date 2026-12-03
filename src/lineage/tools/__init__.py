"""L3: the tools of the agents. A tool is a Python function with a docstring and typed arguments, that returns text.
The LLM does not run it: it reads its name, its docstring and the JSON schema of its arguments (schema below),
and answers with the tool to call and the arguments; the program runs it and gives the result back to the LLM.

    kg.py          the graph: search_artist, get_influences, influence_path, propose_relations
    text.py        the paragraphs of the corpus (search_paragraphs) and Wikipedia (search_wikipedia, read_wikipedia)
    skills.py      the skills in skills/: their catalog, load_skill, run_script
    mcp_server.py  the tools of kg.py as an MCP server, for any MCP client
"""
import inspect

from pydantic import create_model


def schema(tool) -> dict:
    """What the LLM sees of a tool: name, description (the docstring), parameters (JSON schema of the arguments)."""
    fields = {name: (p.annotation, ... if p.default is p.empty else p.default)
              for name, p in inspect.signature(tool).parameters.items()}
    return {"type": "function", "function": {"name": tool.__name__, "description": inspect.getdoc(tool),
                                             "parameters": create_model(tool.__name__, **fields).model_json_schema()}}
