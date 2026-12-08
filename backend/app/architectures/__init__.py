from . import advanced, agentic, crag, graphrag, hyde, naive, selfrag

# Colours match the RAG Architectures Story Guide / RAG Talkies.
ARCHITECTURES = {
    "naive": {"name": "Naive RAG", "color": "#5b6475", "fixes": "The baseline",
              "best_for": "Clean FAQs and simple lookups", "run": naive.run},
    "advanced": {"name": "Advanced RAG", "color": "#2f5bea", "fixes": "Finds the right chunks",
                 "best_for": "Most production systems", "run": advanced.run},
    "hyde": {"name": "HyDE", "color": "#c2185b", "fixes": "Vague or short questions",
             "best_for": "Questions worded unlike the documents", "run": hyde.run},
    "crag": {"name": "Corrective RAG", "color": "#e8710a", "fixes": "Bad retrieval reaching the LLM",
             "best_for": "Knowledge bases with gaps", "run": crag.run},
    "selfrag": {"name": "Self-RAG", "color": "#2e8b57", "fixes": "Unsupported claims",
                "best_for": "Answers where every claim must be backed", "run": selfrag.run},
    "agentic": {"name": "Agentic RAG", "color": "#d32f2f", "fixes": "Questions needing several searches",
                "best_for": "Multi-step and comparison questions", "run": agentic.run},
    "graphrag": {"name": "GraphRAG", "color": "#00838f", "fixes": "Connections and whole-collection themes",
                 "best_for": "Entity-heavy data, 'main themes' questions", "run": graphrag.run},
}


def meta() -> list[dict]:
    return [{"id": k, **{f: v for f, v in a.items() if f != "run"}} for k, a in ARCHITECTURES.items()]
