"""The agent loop from scratch, on the Chat Completions API: no framework.

    question ─► LLM ─► tool calls? ── no ──► answer
                 ▲          │ yes
                 └─ results ◄── run the tools

The LLM does not run anything: it answers with the name and the arguments (JSON) of the tools to call; we run them
and add their results to the conversation. Every call sends the whole conversation again: the tokens grow at
every step.
"""
import json

from ..tools import schema
from . import agent_llm


def run(question: str, tools: list, prompt: str, max_steps: int = 10) -> list:
    llm = agent_llm()
    by_name = {tool.__name__: tool for tool in tools}
    messages = [{"role": "system", "content": prompt}, {"role": "user", "content": question}]
    for step in range(1, max_steps + 1):
        message = llm.chat(messages, tools=[schema(tool) for tool in tools])
        messages.append(message)  # the answer of the LLM: a text, or the tools to call
        print(f"step {step} · {len(messages) - 1} messages sent · {llm.tokens} tokens so far")
        if not message.tool_calls:
            print(f"  [assistant] content: {message.content}")
            return messages
        for call in message.tool_calls:
            arguments = json.loads(call.function.arguments)
            print(f"  [assistant] tool_call: {call.function.name}({arguments})")
            result = by_name[call.function.name](**arguments)  # we run it, not the LLM
            lines = result.splitlines()
            print(f"  [tool]      {call.function.name} →")
            print("\n".join(f"              | {line}" for line in lines[:8]))
            if len(lines) > 8:
                print(f"              | ... {len(lines) - 8} more lines")
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return messages
