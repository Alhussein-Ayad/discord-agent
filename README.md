# Discord Docs Agent

A LangGraph agent that helps developers build Discord Activities and follow the official Discord developer tutorials.

- **RAG** over the Discord Activities guides and Tutorials (`search_discord_docs`)
- **Time tool** for the current date and time (`get_time`)

> Full documentation of deliverables 1–7 coming soon.

## Setup

```bash
git clone --depth 1 https://github.com/discord/discord-api-docs.git data/discord-api-docs
pip install -r requirements.txt
```

Create a `.env` file:
```
NOMIC_API_KEY=your_nomic_key
GOOGLE_API_KEY=your_gemini_key
```

1. Run `discord_rag.ipynb` to build the vector DB (`chroma_db/`) and run the agent.
2. Or run `python agent.py` to run the sample questions from the terminal.