"""Export the LangGraph diagrams (generated from the real graphs) to docs/*.mmd and docs/*.png.
PNG export needs mermaid-cli (mmdc); without it, only the .mmd files are written."""
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))

from agent.multi_agent import build_multi_graph
from agent.graph import build_graph
from agent.tools import build_tools
from fake_llm import FakeLLM

DOCS = Path(__file__).resolve().parent.parent / "docs"


def main() -> None:
    llm = FakeLLM(script=[])
    graphs = {
        "graph_single_agent": build_graph(llm, build_tools()).get_graph().draw_mermaid(),
        "graph_multi_agent": build_multi_graph(llm).get_graph().draw_mermaid(),
    }
    for name, text in graphs.items():
        (DOCS / f"{name}.mmd").write_text(text, encoding="utf-8")
    sources = list(DOCS.glob("*.mmd"))
    if not shutil.which("mmdc"):
        print("mmdc not found: .mmd files written, PNG skipped")
        return
    for source in sources:
        subprocess.run(["mmdc", "-i", str(source), "-o", str(source.with_suffix(".png")), "-s", "2", "-b", "white"],
                       check=True)
        print("wrote", source.with_suffix(".png").name)


if __name__ == "__main__":
    main()
