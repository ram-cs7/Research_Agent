#!/usr/bin/env bash
# ============================================================
# setup.sh  —  One-shot environment bootstrap
# Usage:  bash setup.sh
# ============================================================
set -e

RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; CYAN='\033[0;36m'; NC='\033[0m'

echo -e "${CYAN}"
echo "  ╔══════════════════════════════════════╗"
echo "  ║   Autonomous Research Agent Setup    ║"
echo "  ╚══════════════════════════════════════╝"
echo -e "${NC}"

# ── Python check ───────────────────────────────────────────────────────────
PYTHON=$(which python3 || which python)
PY_VER=$($PYTHON --version 2>&1 | awk '{print $2}')
echo -e "${GREEN}✔ Python ${PY_VER}${NC}"

# ── Virtual env ────────────────────────────────────────────────────────────
if [ ! -d ".venv" ]; then
    echo -e "${YELLOW}Creating virtual environment...${NC}"
    $PYTHON -m venv .venv
fi

source .venv/bin/activate
echo -e "${GREEN}✔ Virtual environment activated${NC}"

# ── Upgrade pip ────────────────────────────────────────────────────────────
pip install --upgrade pip --quiet

# ── Install dependencies ───────────────────────────────────────────────────
echo -e "${YELLOW}Installing dependencies (this may take 2-3 minutes)...${NC}"
pip install -r requirements.txt --quiet
echo -e "${GREEN}✔ Dependencies installed${NC}"

# ── Create .env if missing ─────────────────────────────────────────────────
if [ ! -f ".env" ]; then
    cp .env.example .env
    echo -e "${YELLOW}⚠  .env created from .env.example${NC}"
    echo -e "${YELLOW}   → Open .env and set LLM_API_KEY (and optionally LLM_BASE_URL) before running${NC}"
else
    echo -e "${GREEN}✔ .env already exists${NC}"
fi

# ── Create data directories ────────────────────────────────────────────────
mkdir -p data/chroma_db data/reports data/uploads
echo -e "${GREEN}✔ Data directories ready${NC}"

# ── Summary ────────────────────────────────────────────────────────────────
echo ""
echo -e "${CYAN}Setup complete! Next steps:${NC}"
echo ""
echo "  1. Edit .env and set your LLM_API_KEY and LLM_BASE_URL"
echo "     (e.g., set LLM_BASE_URL to https://api.groq.com/openai/v1 for Groq)"
echo ""
echo "  2. Optional: set TAVILY_API_KEY for better search"
echo "     (free tier at https://app.tavily.com)"
echo ""
echo "  3. Run the Streamlit UI:"
echo -e "     ${GREEN}source .venv/bin/activate && streamlit run app.py${NC}"
echo ""
echo "  4. Or use the CLI:"
echo -e "     ${GREEN}python main.py \"What are the latest AI developments?\"${NC}"
echo ""
echo "  5. Run tests:"
echo -e "     ${GREEN}python -m pytest tests/ -v${NC}"
echo ""
