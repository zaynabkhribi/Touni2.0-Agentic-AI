"""Touni agentic: Streamlit interface for the agentic RAG (documents + SQL + web)."""
import uuid

import streamlit as st

from agent import settings
from src import config
from src.theme import agent_sources_html, apply_theme, format_answer, hero_html
from src.vectorstore import get_collection, index_exists

st.set_page_config(page_title="Touni, agent de voyage", layout="centered", initial_sidebar_state="auto")
apply_theme()

SUGGESTIONS = [
    "Que voir à Sousse, et la médina est-elle classée par l'UNESCO ?",
    "Combien de sites tunisiens sont au patrimoine mondial de l'UNESCO ?",
    "What is the weather like in Tozeur this week?",
    "Combien coûte le trajet de Sousse à Monastir ?",
]

if "history" not in st.session_state:
    st.session_state.history = []
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


@st.cache_resource(show_spinner=False)
def get_system(architecture: str, tool_names: tuple):
    """One system per configuration. Its memory (per thread) lives as long as the app runs."""
    if architecture == "multi":
        from agent.multi_agent import MultiAgentSystem

        return MultiAgentSystem(tuple(t for t in tool_names if t != "planner"))
    from agent.runner import AgentSystem

    return AgentSystem(tool_names)


with st.sidebar:
    st.markdown("<div class='side-title'>Réglages</div>", unsafe_allow_html=True)
    architecture = st.radio("Architecture", ["single", "multi"], format_func=lambda a: "Agent unique" if a == "single" else "Multi-agent (bonus)")
    use_docs = st.checkbox("Outil Documents", value=True)
    use_sql = st.checkbox("Outil SQL (base de données)", value=True)
    use_web = st.checkbox("Outil Web", value=True)
    use_planner = st.checkbox("Agent planificateur (bonus)", value=settings.ENABLE_PLANNER, disabled=architecture == "multi")
    settings.USE_MCP_SQL = st.checkbox("SQL via serveur MCP (bonus)", value=settings.USE_MCP_SQL)
    show_trace = st.checkbox("Afficher la trace de l'agent", value=True)
    if st.button("Nouvelle conversation", use_container_width=True):
        st.session_state.history = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
    st.divider()
    if index_exists():
        st.success(f"Index documents : {get_collection().count()} vecteurs")
    else:
        st.error("Index introuvable. Lancez : python scripts/ingest.py")
    if settings.DB_PATH.exists():
        st.success("Base SQL prête")
    else:
        st.error("Base SQL introuvable. Lancez : python scripts/create_database.py")

STATUS_LABELS = {
    "blocked": "Demande bloquée par les garde-fous.",
    "out_of_scope": "Question hors périmètre.",
    "step_limit": "Limite d'étapes atteinte.",
}


def render_trace(result: dict) -> None:
    with st.expander(f"Trace : {len(result['tools_used'])} appel(s) d'outil, {result['llm_calls']} appel(s) LLM, "
                     f"{result['total_tokens']} tokens, {result['seconds']} s", expanded=False):
        for e in result["trace"]:
            kind = e.get("type")
            if kind == "guardrail":
                st.markdown(f"**Garde-fou ({e['check']})** : {e['result']}")
            elif kind == "decision":
                calls = ", ".join(f"`{c['tool']}`" for c in e["tool_calls"]) or "réponse directe"
                who = e.get("agent", "agent")
                st.markdown(f"**Décision {e['step']} ({who})** : {calls}")
                for c in e["tool_calls"]:
                    st.code(str(c["args"]), language="json")
            elif kind == "tool":
                flag = " (erreur)" if e.get("error") else ""
                st.markdown(f"**Observation `{e['tool']}`{flag}** ({e['seconds']} s, {e['n_sources']} source(s))")
                st.text(e["observation"])
            elif kind == "reflection":
                st.markdown(f"**Vérification** : {e['verdict']} {e.get('issues', '')}")
            elif kind == "limit":
                st.markdown(f"**Limite** : {e['note']}")


def render_result(result: dict) -> None:
    if result["status"] in STATUS_LABELS:
        st.markdown(f"<div class='refusal'>{format_answer(result['answer'])}</div>", unsafe_allow_html=True)
    else:
        st.markdown(format_answer(result["answer"]), unsafe_allow_html=True)
        st.markdown(agent_sources_html(result["sources"], config.SOURCE_URLS), unsafe_allow_html=True)
    if show_trace:
        render_trace(result)


typed = st.chat_input("Posez votre question à Touni (français ou anglais)")
question = typed or st.session_state.pop("pending", None)
if question:
    st.session_state.history.append({"role": "user", "content": question})

st.markdown(hero_html(), unsafe_allow_html=True)
if not st.session_state.history:
    st.markdown("<div class='welcome'><b>Aslema !</b> Je choisis moi-même entre les documents, la base de données "
                "et le web, et je cite mes sources. Posez votre question ou choisissez une idée :</div>", unsafe_allow_html=True)
    columns = st.columns(2)
    for i, suggestion in enumerate(SUGGESTIONS):
        if columns[i % 2].button(suggestion, key=f"suggestion{i}", use_container_width=True):
            st.session_state.pending = suggestion
            st.rerun()

for message in st.session_state.history:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.write(message["content"])
        else:
            render_result(message["result"])

if question:
    with st.chat_message("assistant"):
        chosen = tuple(n for n, on in (("documents", use_docs), ("sql", use_sql), ("web", use_web)) if on)
        if use_planner and architecture == "single":
            chosen += ("planner",)
        if not chosen:
            st.error("Activez au moins un outil.")
        elif use_docs and not index_exists():
            st.error("L'index des documents n'existe pas encore. Lancez : python scripts/ingest.py")
        else:
            try:
                with st.spinner("Touni réfléchit et choisit ses outils..."):
                    result = get_system(architecture, chosen).ask(question, st.session_state.thread_id)
                render_result(result)
                st.session_state.history.append({"role": "assistant", "result": result})
            except Exception as error:  # missing key, network error, quota
                st.error(f"Erreur : {error}")
