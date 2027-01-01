"""Aggregate results/judged_results.jsonl into tables (CSV) and figures (PNG) for the report.
Usage: python scripts/analyze.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from scripts.evalutils import CONFIGS, JUDGED_PATH, RESULTS_DIR, read_jsonl

FIG_DIR = RESULTS_DIR / "figures"
COLORS = ["#8A8D91", "#1F6FB5", "#E70013", "#E5A100", "#2E8B57", "#7B4FA0", "#444444"]


def load() -> pd.DataFrame:
    rows = read_jsonl(JUDGED_PATH)
    if not rows:
        sys.exit("No judged results. Run: python scripts/benchmark.py ; python scripts/judge.py")
    df = pd.DataFrame(rows)
    failed = int((df["status"] == "error").sum())
    if failed:
        print(f"{failed} failed calls (status error) are left out of every average.")
        df = df[df["status"] != "error"].copy()
    df["label"] = df["config"].map(lambda c: CONFIGS[c]["label"])
    df["quality"] = df["judge_correctness"] / 2          # 0..1
    df["groundedness"] = df["judge_groundedness"] / 2
    df["hallucination"] = df["judge_groundedness"].apply(lambda g: None if pd.isna(g) else float(g < 2))
    return df


def summarize(df: pd.DataFrame, by="config") -> pd.DataFrame:
    g = df.groupby(by)
    out = pd.DataFrame({
        "questions": g.size(),
        "fact_recall": g["fact_recall"].mean(),
        "correctness_0_1": g["quality"].mean(),
        "groundedness_0_1": g["groundedness"].mean(),
        "hallucination_rate": g["hallucination"].mean(),
        "tool_ok": g["tool_ok"].mean(),
        "status_ok": g["status_ok"].mean(),
        "seconds": g["seconds"].mean(),
        "llm_calls": g["llm_calls"].mean(),
        "input_tokens": g["input_tokens"].mean(),
        "output_tokens": g["output_tokens"].mean(),
        "total_tokens": g["total_tokens"].mean(),
    })
    return out.round(3)


def bar(ax, labels, values, title, ylabel, fmt="{:.2f}", color=None):
    bars = ax.bar(labels, values, color=color or COLORS[: len(labels)])
    ax.set_title(title, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=20, labelsize=8)
    for b, v in zip(bars, values):
        if pd.notna(v):
            ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)


def figures(df: pd.DataFrame, summary: pd.DataFrame, same_sources: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = [CONFIGS[c]["label"] for c in summary.index]
    for name, column, title, ylabel, fmt in [
        ("quality", "correctness_0_1", "Exactitude moyenne (juge LLM, 0 à 1)", "score", "{:.2f}"),
        ("hallucination", "hallucination_rate", "Taux de réponses avec contenu non soutenu", "taux", "{:.2f}"),
        ("latency", "seconds", "Temps moyen par question", "secondes", "{:.1f}"),
        ("tokens", "total_tokens", "Tokens moyens par question (entrée + sortie)", "tokens", "{:.0f}"),
        ("calls", "llm_calls", "Appels LLM moyens par question", "appels", "{:.1f}"),
    ]:
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        bar(ax, labels, summary[column].values, title, ylabel, fmt)
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"{name}.png", dpi=170)
        plt.close(fig)

    pivot = df.pivot_table(index="category", columns="label", values="quality", aggfunc="mean")
    pivot = pivot[[CONFIGS[c]["label"] for c in summary.index if CONFIGS[c]["label"] in pivot.columns]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    pivot.plot.bar(ax=ax, color=COLORS[: len(pivot.columns)], width=0.8)
    ax.set_title("Exactitude par type de question (juge LLM, 0 à 1)", fontsize=11)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.legend(fontsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "by_category.png", dpi=170)
    plt.close(fig)

    if len(same_sources):
        fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
        sl = [CONFIGS[c]["label"] for c in same_sources.index]
        bar(axes[0], sl, same_sources["correctness_0_1"].values, "Exactitude", "0 à 1")
        bar(axes[1], sl, same_sources["seconds"].values, "Temps (s)", "s", "{:.1f}")
        bar(axes[2], sl, same_sources["total_tokens"].values, "Tokens", "tokens", "{:.0f}")
        fig.suptitle("Sources identiques : documents uniquement", fontsize=11)
        fig.tight_layout()
        fig.savefig(FIG_DIR / "same_sources.png", dpi=170)
        plt.close(fig)


def main() -> None:
    df = load()
    order = [c for c in CONFIGS if c in set(df["config"])]
    summary = summarize(df).loc[order]
    summary.to_csv(RESULTS_DIR / "summary_by_config.csv")
    by_cat = df.pivot_table(index="category", columns="label", values="quality", aggfunc="mean").round(3)
    by_cat.to_csv(RESULTS_DIR / "quality_by_category.csv")

    # Same sources: documents-only questions, classic RAG against the agent restricted to the documents tool
    docs_only = df[(df["category"].isin(["documents", "unanswerable", "out of scope"])) & df["config"].isin(["classic_rag", "agent_docs"])]
    same_sources = summarize(docs_only).reindex([c for c in ("classic_rag", "agent_docs") if c in set(docs_only["config"])])
    same_sources.to_csv(RESULTS_DIR / "same_sources.csv")

    # Added value of SQL and web: questions that need them
    added = df[df["category"].isin(["sql", "web", "docs+sql", "docs+web", "sql+web", "all three", "memory"])]
    added_summary = summarize(added)
    added_summary.loc[[c for c in order if c in added_summary.index]].to_csv(RESULTS_DIR / "added_value.csv")

    figures(df, summary, same_sources)
    print(summary.to_string())
    print("\nSame sources:\n", same_sources.to_string())
    print(f"\nTables in {RESULTS_DIR}, figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
