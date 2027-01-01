# Touni, Agentic RAG (Tunisie)

Mini-projet « Agentic RAG » : le RAG du projet précédent (5 PDF sur le tourisme en Tunisie) devient un agent LangGraph
qui choisit entre trois outils : **documents** (retriever existant), **base SQL** (lecture seule) et **recherche web**.

Architecture choisie : **agent unique** (architecture 1). Bonus : serveur **MCP**, **agent planificateur** d'itinéraires,
**architecture multi-agent** comparée à l'agent unique.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (Linux/Mac : source .venv/bin/activate)
pip install -r requirements.txt
copy .env.example .env            # puis écrire GROQ_API_KEY dans .env
```

1. Copier les 5 PDF dans `data/raw/` (mêmes noms que dans `src/config.py`).
2. Indexer les documents : `python scripts/ingest.py` (le premier lancement télécharge le modèle d'embedding).
3. Créer la base SQL : `python scripts/create_database.py` (schéma `database/schema.sql`, données `database/seed.sql`).
4. Lancer l'interface : `streamlit run app_agent.py`.

`app.py` reste l'interface du RAG classique (projet précédent).

## Contenu

| Dossier | Rôle |
|---|---|
| `src/` | RAG précédent : chargement, nettoyage, découpage, embeddings, Chroma, retriever, pipeline classique |
| `agent/tools.py` | outils `search_documents`, `query_database`, `web_search` |
| `agent/db.py` | accès SQL en lecture seule (4 couches de protection) |
| `agent/graph.py` | agent unique : garde-fous, boucle outils, vérification (Reflection), mémoire, limites |
| `agent/guardrails.py`, `agent/prompts.py` | garde-fous et prompts |
| `agent/mcp_sql_server.py`, `agent/mcp_client.py` | bonus MCP |
| `agent/planner.py` | bonus : agent planificateur (utilisé comme outil `plan_itinerary`) |
| `agent/multi_agent.py` | bonus : orchestrateur + 3 agents spécialisés |
| `database/`, `data/tunisia.db` | scripts de création et d'alimentation, base SQLite (5 tables de référence UNESCO et UNICEF) |
| `data/eval_questions.json` | 28 questions d'évaluation (outils attendus, références) |
| `scripts/` | benchmark, juge, analyse, génération du rapport, export des graphes |
| `tests/` | tests avec un LLM simulé (sans clé API) |

## Tests du code (sans clé API)

```bash
python tests/test_agent.py     # agent unique : outils, erreurs SQL, vérification, limite, mémoire, garde-fous
python tests/test_bonus.py     # planificateur et multi-agent
python tests/test_mcp.py       # serveur MCP
python tests/test_app.py       # interface
```

## Évaluation et rapport

```bash
python scripts/benchmark.py --configs agent_full --questions D1,S1,A1   # essai rapide
python scripts/benchmark.py                                              # RAG classique, agent (documents), agent (3 outils), multi-agent
python scripts/benchmark.py --configs agent_docs_sql,agent_docs_web,agent_planner   # configurations supplémentaires
python scripts/judge.py          # métriques automatiques + juge LLM
python scripts/analyze.py        # tableaux (results/*.csv) et figures (results/figures)


Le benchmark reprend là où il s'est arrêté (utile avec les limites de l'API Groq) ; `--sleep` règle la pause entre les questions.
Compléter dans `data/eval_questions.json` la question D5 (plats cités par `gastronomie_tunisienne_fr.pdf`) et vérifier les faits des questions D1 à D4 dans vos PDF.

## Sécurité

- La clé API est lue dans `.env` (jamais dans le code). `.env` est ignoré par git.
- Le SQL est en lecture seule : une seule instruction SELECT, mots-clés d'écriture interdits, base ouverte avec `mode=ro`, autorisateur SQLite.
- Les résultats web sont traités comme non fiables.

## Lancer le benchmark avec les limites de Groq

Le niveau gratuit de Groq autorise 100 requêtes par jour et par modèle pour `openai/gpt-oss-120b` (10 par minute, 8000 tokens par minute, 200 000 tokens par jour). Un agent fait 3 à 5 appels par question, donc il faut répartir le benchmark sur plusieurs jours.

```
python scripts/clean_results.py --drop agent_docs,agent_full   # une fois, avant de recommencer
python scripts/benchmark.py --configs agent_docs               # s'arrête seul à la limite journalière
python scripts/benchmark.py --configs agent_full               # le lendemain, puis multi_agent
python scripts/judge.py                                        # mettre JUDGE_MODEL=openai/gpt-oss-20b dans .env (limite séparée)
python scripts/analyze.py ;
```
Les appels en échec ne sont jamais enregistrés comme résultats (ils vont dans `results/errors.jsonl`) et sont refaits au lancement suivant.
