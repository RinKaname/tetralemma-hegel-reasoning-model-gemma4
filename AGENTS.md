# AGENTS.md — RinKaname/tetralemma-hegel-reasoning-model-gemma4

> Migrated from Google Jules memories for Google Antigravity.

## Workflow & Preferences

- Before making code changes, enter deep planning mode: ask clarifying questions to confirm assumptions and requirements (avoiding questions whose answers can be derived directly from the codebase). Create an execution plan only after requirements are clear; once approved, execute autonomously without asking for further confirmation unless blocked.

## Build, Run & Test

- Project dependencies are tracked in a requirements.txt file. transformers must be installed directly from the Hugging Face github (git+https://github.com/huggingface/transformers.git) for bleeding-edge Gemma 4 compatibility. Other dependencies include gradio, ddgs, kagglehub, torch, accelerate, beautifulsoup4, requests, chromadb, sentence-transformers, yfinance, and matplotlib.
- Strict user directive: Do not revert updated library dependencies or deprecated arguments. Always explicitly use the ddgs package (from ddgs import DDGS) instead of duckduckgo_search, and use dtype instead of torch_dtype when initializing models.
- The project uses TextIteratorStreamer and Python threading alongside transformers to provide real-time streaming output in the Gradio UI.
- The project uses Gradio to build UI prototypes.

## Architecture & Project Notes

- The repository is named 'Gemma-4 Dialectical-Engine' and is focused on LLM prompt engineering experiments, specifically using cognitive/philosophical frameworks (Hegelian Dialectic, Tetralemma, Strategic Execution, and Corporate Valuation Analyst) via structured XML tags as scaffolding for models like Gemma 4.
- The 'Corporate Valuation Analyst' framework structures reasoning with, and <memory_consolidation> tags. It utilizes yfinance to fetch financial metrics and matplotlib to generate charts saved locally, returning them as Markdown.
- System prompts explicitly instruct the model to use standard Markdown LaTeX formatting ($ for inline, $$ for block) when generating mathematical formulas to ensure correct rendering in the UI.
- To support LaTeX rendering, Gradio Chatbot and Markdown components must be initialized with explicit latex_delimiters (e.g., [{"left": "$$", "right": "$$", "display": True}, {"left": "$", "right": "$", "display": False}]).
- Due to multi-GPU tensor bugs in the transformers library for the multimodal Gemma 4 architecture, explicitly pin the model to a single GPU (e.g., device_map="cuda:0") rather than using device_map="auto".
- The project uses chromadb (PersistentClient) and sentence-transformers for a local, self-curating metamemory (RAG) system.
- The AI is designed to access its metamemory via <metamemory> tags and store new insights autonomously by outputting a <memory_consolidation> tag which is parsed in code to update the database.
- The 'Strategic Execution (Agentic)' framework structures reasoning withtag.
- The project uses the ddgs library (which replaced duckduckgo-search) to provide a free web search tool for RAG (Retrieval-Augmented Generation) to ground the model and prevent factual hallucinations.
- When generating downloadable files dynamically in the Gradio UI, use tempfile.NamedTemporaryFile(delete=False) instead of hardcoded filenames to prevent race conditions and concurrency issues in multi-user environments.
- When loading models with transformers (e.g., AutoModelForCausalLM.from_pretrained), use the dtype parameter (which supersedes the older torch_dtype requirement in recent versions) to ensure proper initialization.
- The Gradio UI implements a dual-mode interface using gr.Tabs: 'Deep Analysis (Single Turn)' for exhaustive philosophical breakdowns and 'Philosophical Debate (Chat)' for multi-turn conversational chat using gr.Chatbot and gr.State.
- The project uses beautifulsoup4 and requests for deep web scraping in the RAG pipeline to extract full text from search result URLs.
- The project logs chat interactions to a 'chat_history.json' file, which must be created/exist before initializing a Gradio 'gr.DownloadButton' pointing to it to prevent app startup crashes.
- Gradio UI components displaying generated text should have show_copy_button=True enabled to allow users to easily copy the output.
- When using the Hugging Face transformers API for Gemma 4, specifically processor.apply_chat_template, the parameter enable_thinking=True must be explicitly included to activate the model's reasoning capabilities.
- The project uses the kagglehub and transformers libraries to load the Gemma 4 model (specifically google/gemma-4/transformers/gemma-4-e2b-it).
- Once an execution plan is created and approved, proceed autonomously. Trust the plan and do not ask for further confirmation unless absolutely necessary.
