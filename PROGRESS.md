# Maruti Suzuki Brochure Q&A (RAG) — Progress

Status: M1 in progress

## Done
- Created project layout: backend/, scripts/, frontend/, data/raw/, tests/
- .gitignore, .env.example, requirements.txt
- backend/config.py
- git init (master)

## Next
- Create .venv, install pinned requirements
- Create GitHub repo Sam29W/maruti-rag and push
- Record: git, python, gh, ollama status in M1 commit

## Blocked
- stray empty dir `{backend,scripts,frontend,data}` present (rm blocked by sandbox classifier); harmless, real dirs exist

## Commands
- cd $HOME/projects/maruti-rag
- python -m venv .venv
- .venv\Scripts\Activate.ps1   (PowerShell) or .venv\Scripts\activate.bat
- python -m pip install -r requirements.txt
