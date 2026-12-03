"""L3: agents. An agent is an LLM in a loop: it chooses a tool, reads the result, and goes on until it answers.

    loop.py      the loop from scratch, on the API of the LLM
    rag.py       agentic RAG: the agent chooses what to search, the graph or the text; evaluated on the questions of L2
    extract.py   relations extracted by an agent, with and without the skill influence-extraction
    mas.py       a multi-agent system that adds the artist you are listening to to the graph

build_agent below is the loop of loop.py as a LangGraph graph: the one the other modules use.
"""
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from ..config import env
from ..llm import LLM
from ..tools.kg import short


def agent_llm(model: str | None = None) -> LLM:
    """The LLM of the agents: LLM_* in .env, with AGENT_REASONING_EFFORT ("none" for Azure's gpt-6 models:
    with reasoning they accept tools only in the Responses API, not in Chat Completions)."""
    llm = LLM(model)
    llm.reasoning_effort = env("AGENT_REASONING_EFFORT")
    return llm


def chat_model(model: str | None = None) -> ChatOpenAI:
    """The same LLM for LangGraph, with the client of LangChain, on the Chat Completions API."""
    llm = agent_llm(model)
    return ChatOpenAI(model=llm.model, base_url=str(llm.client.base_url), api_key=llm.client.api_key,
                      temperature=llm.temperature, reasoning_effort=llm.reasoning_effort, use_responses_api=False,
                      max_tokens=4000,  # an answer that runs away stops here, before the timeout
                      timeout=120, max_retries=5)  # a request with no answer is retried after 2 minutes


def build_agent(tools: list, prompt: str, model: str | None = None, checkpointer=None):
    """The node "agent" calls the LLM, the node "tools" runs the tools it asked for, then back to "agent";
    when the LLM asks for no tool, the end. A tool that fails returns the error to the LLM, which can correct itself.
    With a checkpointer the conversation is remembered between two calls (same thread_id)."""
    llm = chat_model(model).bind_tools(tools)

    def agent(state: MessagesState):
        return {"messages": [llm.invoke([SystemMessage(prompt), *state["messages"]])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)  # tool calls -> "tools", otherwise -> the end
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)


def tokens(messages) -> int:
    """The tokens of all the LLM calls of a conversation, input + output."""
    return sum(m.usage_metadata["total_tokens"] for m in messages if m.type == "ai")


def steps(messages) -> None:
    """The trajectory in short: one line per tool call, with the beginning of what it returned, then the answer."""
    returned = {m.tool_call_id: m.text for m in messages if m.type == "tool"}
    for m in messages:
        for call in m.tool_calls if m.type == "ai" else []:
            arguments = ", ".join(repr(value) for value in call["args"].values())
            print(f"  {call['name']}({arguments})".ljust(58), "→", short(returned[call["id"]], 70))
    print("  answer:", messages[-1].text)


def show(messages) -> None:
    """The trajectory of an agent: every LLM call with its tokens, the tools it asked for and what they returned."""
    for m in messages:
        if m.type == "ai":
            print(f"LLM: {m.usage_metadata['input_tokens']} tokens in, {m.usage_metadata['output_tokens']} out")
            for call in m.tool_calls:
                print(f"  → {call['name']}({call['args']})")
            if m.text:
                print(f"  {m.text}")
        elif m.type == "tool":
            print(f"  ← {short(m.text, 300)}")
        else:
            print(f"{m.type}: {m.text}")
