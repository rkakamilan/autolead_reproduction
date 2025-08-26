# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
AutoLead-like Hybrid Optimizer - A minimal implementation of LLM-guided Bayesian Optimization for molecular optimization, combining OpenAI GPT with scikit-optimize for multi-objective lead optimization.

## Common Development Commands

### Environment Setup
```bash
# Create and activate uv environment (recommended)
uv venv --python 3.10
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv add -r requirements.txt
```

### Running the Application
```bash
# MOCK mode (no internet required)
python autolead_minimal.py \
  --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" \
  --T 12 \
  --warmstart_k 6 \
  --seed 13 \
  --out_csv results_mock.csv

# OpenAI GPT mode (requires API key)
export OPENAI_API_KEY="sk-..."
python autolead_minimal.py \
  --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" \
  --T 12 \
  --warmstart_k 6 \
  --use_gpt \
  --gpt_model gpt-4o-mini \
  --out_csv results_gpt.csv
```

### Dependencies
- RDKit for molecular descriptors and validation (installed separately with uv)
- scikit-optimize for Gaussian Process Bayesian Optimization  
- OpenAI SDK for LLM molecular generation (optional)
- Standard scientific stack: numpy, pandas, tqdm

## Core Architecture

### Hybrid LLM-BO Framework
- **Two modes**: LLM exploration vs BO exploitation with probabilistic switching `p_t = min((t^2)/T, 1)`
- **Warmstart phase**: Initial exploration using LLM to seed BO with diverse candidates
- **Main optimization loop**: Adaptive switching between LLM and BO based on iteration progress

### Molecular Representation
- **10-dimensional normalized descriptor space**: MW, logP, TPSA, HBD, HBA, RB, RING, AROM_RING, SAT_RING, FSP3
- **Utility function**: Multi-objective aggregation of QED and Lipinski Rule of 5 compliance
- **SMILES validation**: RDKit-based molecular sanitization and validation

### Key Components
- `AutoLeadMinimal`: Main optimizer class coordinating LLM and BO
- `evaluate_properties()`: Molecular property calculation and QED scoring
- `gpt_llm_edit()` / `mock_llm_edit()`: Molecular generation via LLM or rule-based fallback
- `normalize_desc()` / `denormalize_desc()`: Descriptor space transformations
- Bayesian Optimization using GP surrogate with LCB acquisition function (minimizing -utility)

### Fallback Strategy
- MOCK mode uses SMARTS-based minimal edits when GPT unavailable
- Robust error handling for invalid SMILES generation
- Automatic fallback to previous best candidates on failures

## Key Files
- `autolead_minimal.py`: Complete implementation (~540 lines)
- `requirements.txt`: Python dependencies
- `README_AutoLead_Minimal.md`: Detailed Japanese documentation

## Development Notes
- The utility function is simplified for demonstration - production use should incorporate synthesis feasibility, toxicity, and additional ADMET properties
- GPT responses require validation as they may produce chemically invalid structures
- The MOCK reaction system is minimal - expand with comprehensive reaction networks for real applications