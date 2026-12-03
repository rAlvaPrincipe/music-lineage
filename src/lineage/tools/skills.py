"""Skills: know-how in a folder, loaded only when the task needs it (progressive disclosure).

    skills/<name>/SKILL.md   a frontmatter (name, description) and the instructions, in Markdown
    skills/<name>/*.py       scripts that the agent runs

The system prompt has only the catalog: one line per skill, name and description. When the task matches a
description, the agent reads the instructions (load_skill) and runs the scripts (run_script).
The format is the open Agent Skills standard (agentskills.io).
"""
import re
import subprocess
import sys
from pathlib import Path

SKILLS = Path(__file__).parent / "skills"


def catalog() -> str:
    """One line per skill, "- name: description", from the frontmatter of its SKILL.md: it goes in the system prompt."""
    lines = []
    for path in sorted(SKILLS.glob("*/SKILL.md")):
        front = path.read_text().split("---")[1]
        name, description = (re.search(rf"^{key}: (.+)$", front, re.MULTILINE)[1] for key in ("name", "description"))
        lines.append(f"- {name}: {description}")
    return "\n".join(lines)


def load_skill(name: str) -> str:
    """Reads the instructions of a skill (its SKILL.md). Load a skill before a task that matches its description."""
    return (SKILLS / name / "SKILL.md").read_text()


def run_script(skill: str, script: str, input: str) -> str:
    """Runs a script of a skill, with `input` as its standard input, and returns what it prints."""
    result = subprocess.run([sys.executable, SKILLS / skill / script], input=input, capture_output=True, text=True)
    return result.stdout + result.stderr
