#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AutoLead-like Hybrid Optimizer (Minimal Reference Implementation)

- Molecule generation: LLM (OpenAI GPT) OR MOCK (rule-based one-step edits)
- BO search space: 10-D normalized RDKit descriptors
- Surrogate: scikit-optimize Gaussian Process (base_estimator="GP")
- Acquisition: LCB (lower confidence bound) [used for minimization of -utility]
- Hybrid schedule: p_t = min((t^2)/T, 1) to switch from LLM exploration to BO exploitation

This script is a faithful minimalization of the core ideas described in:
  AutoLead: An LLM-Guided Bayesian Optimization Framework for Multi-Objective Lead Optimization
  (bioRxiv, 2025.08.19.671029)

Author: ChatGPT (reference implementation)
License: MIT (this file)
"""

from __future__ import annotations

import os
import sys
import json
import math
import time
import random
import argparse
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

# RDKit
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, Crippen, Lipinski, QED
from rdkit.Chem import rdChemReactions

# skopt (Bayesian Optimization)
from skopt import Optimizer
from skopt.space import Real

# tqdm for progress
from tqdm import trange


# ---------------------------
# Descriptor mapping (phi)
# ---------------------------

DESC_MAX = {
    "MW": 500.0,               # Da
    "logP": 5.0,               # unitless
    "TPSA": 200.0,             # Å^2
    "HBD": 10.0,               # count
    "HBA": 10.0,               # count
    "RB": 20.0,                # rotatable bonds
    "RING": 10.0,              # total rings
    "AROM_RING": 5.0,          # aromatic rings
    "SAT_RING": 5.0,           # saturated rings
    "FSP3": 1.0,               # fraction C sp3 (already bounded [0,1])
}

DESC_ORDER = list(DESC_MAX.keys())


def sanitize_mol(mol: Chem.Mol) -> Optional[Chem.Mol]:
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        return None


def smiles_to_mol(smiles: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    return sanitize_mol(mol)


def compute_raw_descriptors(mol: Chem.Mol) -> Dict[str, float]:
    """Compute the 10 raw descriptors (un-normalized)."""
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    hbd = Lipinski.NumHDonors(mol)
    hba = Lipinski.NumHAcceptors(mol)
    rb = Lipinski.NumRotatableBonds(mol)
    ring = rdMolDescriptors.CalcNumRings(mol)
    arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    sat = rdMolDescriptors.CalcNumSaturatedRings(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    return {
        "MW": mw,
        "logP": logp,
        "TPSA": tpsa,
        "HBD": float(hbd),
        "HBA": float(hba),
        "RB": float(rb),
        "RING": float(ring),
        "AROM_RING": float(arom),
        "SAT_RING": float(sat),
        "FSP3": float(fsp3),
    }


def normalize_desc(raw: Dict[str, float]) -> np.ndarray:
    """Normalize to [0,1] by dividing by DESC_MAX (clipped)."""
    x = []
    for k in DESC_ORDER:
        vmax = DESC_MAX[k]
        val = raw[k]
        x.append(max(0.0, min(1.0, val / vmax)))
    return np.array(x, dtype=float)


def denormalize_desc(vec: np.ndarray) -> Dict[str, float]:
    """Denormalize from [0,1] to raw units using DESC_MAX."""
    assert len(vec) == len(DESC_ORDER)
    raw = {}
    for i, k in enumerate(DESC_ORDER):
        raw[k] = float(vec[i] * DESC_MAX[k])
    return raw


# ---------------------------
# Property evaluation f(s)
# ---------------------------

def evaluate_properties(smiles: str) -> Optional[Dict[str, float]]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    raw = compute_raw_descriptors(mol)
    # Include QED
    # qed = rdMolDescriptors.CalcQED(mol)
    qed = QED.qed(mol)
    raw["QED"] = float(qed)
    return raw


def lipinski_pass(props: Dict[str, float]) -> bool:
    """Rule of Five: MW<=500, logP<=5, HBD<=5, HBA<=10"""
    return (props["MW"] <= 500.0 and
            props["logP"] <= 5.0 and
            props["HBD"] <= 5.0 and
            props["HBA"] <= 10.0)


# ---------------------------
# Utility aggregator U(f)
# ---------------------------

@dataclass
class Objectives:
    target_qed: float = 0.7
    enforce_lipinski: bool = True
    # Weighted average over (QED↑, logP in range?, TPSA range?, etc.) can be extended.
    # For minimal reference, we use: average of (QED_norm, Lipinski_indicator).
    # QED is already [0,1]; Lipinski is {0,1}.


def utility(props: Dict[str, float], obj: Objectives) -> float:
    """
    Minimal multi-objective aggregator.
    - Component 1: QED in [0,1]
    - Component 2: Lipinski pass indicator (1 if pass else 0), optionally enforced.
    """
    qed_term = max(0.0, min(1.0, props.get("QED", 0.0)))
    lip = 1.0 if lipinski_pass(props) else 0.0
    if obj.enforce_lipinski:
        return 0.5 * qed_term + 0.5 * lip
    else:
        return qed_term


# ---------------------------
# MOCK LLM: one-step edits
# ---------------------------

# A small library of one-step reactions to mimic "minimal edits".
# Reactions are illustrative and not exhaustive.
REACTION_SMARTS = [
    # add methyl to aromatic ring: [cH] -> [c-CH3]
    ("[cH:1]>>[c:1]C", "add_methyl_aromatic"),
    # hydroxylate aliphatic carbon: [CH2] -> [CH(OH)]
    ("[CH2:1]>>[CH:1](O)", "hydroxylate_CH2"),
    # halogen exchange: Cl->F (reduce MW, modify logP)
    ("[Cl:1]>>[F:1]", "cl_to_f"),
    # demethylate O-CH3 -> O-H (reduce MW, logP, increase HBD)
    ("[O:1]C>>[O:1]H", "demethylate_OMe"),
    # introduce amide from amine + carboxy (very simplified motif)
    ("[N:1]>>[N:1]C(=O)C", "acylate_amine_simple"),
]


def apply_random_reaction(smiles: str, rng: random.Random) -> Optional[str]:
    mol = smiles_to_mol(smiles)
    if mol is None:
        return None
    rxn_smirks, _ = rng.choice(REACTION_SMARTS)
    try:
        rxn = rdChemReactions.ReactionFromSmarts(rxn_smirks)
        prods = rxn.RunReactants((mol,))
        candidates = []
        for ps in prods:
            for p in ps:
                smi = Chem.MolToSmiles(sanitize_mol(p), canonical=True) if p is not None else None
                if smi:
                    candidates.append(smi)
        if not candidates:
            return None
        # choose a valid product randomly
        return rng.choice(candidates)
    except Exception:
        return None


def mock_llm_edit(base_smiles: str, history: List[Tuple[str, float]], rng: random.Random) -> Optional[str]:
    """
    MOCK LLM: perform a single minimal, chemically plausible edit using a small reaction library.
    Chooses edits at random; in practice, heuristics can bias by utility gradients.
    """
    for _ in range(8):
        smi = apply_random_reaction(base_smiles, rng)
        if smi and smiles_to_mol(smi):
            return smi
    return None


def mock_llm_from_features(target_raw_desc: Dict[str, float], base_smiles: str, rng: random.Random) -> Optional[str]:
    """
    MOCK feature->SMILES "decoder": perturb base_smiles to move approximate direction
    using simple edits; does not guarantee matching target descriptors.
    """
    return mock_llm_edit(base_smiles, history=[], rng=rng)


# ---------------------------
# OpenAI GPT helpers (optional)
# ---------------------------

from pathlib import Path
import toml

GLOBAL_CONFIG_PATH = Path(os.environ["HOME"]) / "work" / "settings" / "config.toml"
config = toml.load(GLOBAL_CONFIG_PATH)
OPENAI_APIKEY = config["MY_OPENAI_API_KEY"]
os.environ['OPENAI_API_KEY'] = OPENAI_APIKEY


def openai_completion(prompt: str, model: str = "gpt-4o-mini") -> Optional[str]:
    """
    Call OpenAI Chat Completions (or Responses) API to get a single SMILES line.
    Expects OPENAI_API_KEY in env. Returns the first line of content stripped.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    # Try new SDK style first, fallback to legacy.
    try:
        # New style (2024+)
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=64,
        )
        text = resp.choices[0].message.content.strip()
        return text.splitlines()[0].strip()
    except Exception:
        pass

    try:
        # Legacy style
        import openai
        openai.api_key = api_key
        resp = openai.ChatCompletion.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=64,
        )
        text = resp["choices"][0]["message"]["content"].strip()
        return text.splitlines()[0].strip()
    except Exception:
        return None


PROMPT_OPTIMIZE = """You are an expert medicinal chemist.
Return ONE valid SMILES that makes a minimal, chemically plausible edit to the base molecule
to improve the following objectives, while preserving the core scaffold and validity.

Past molecules and scores (utility in [0,1]): {history}

Optimization objectives: {objectives}

Base molecule (SMILES): {base_smiles}

Constraints:
- Allowed ops: add/delete/substitute small functional groups; small ring substitutions
- Do NOT change the core scaffold or generate a completely different topology
- Prefer single-step modifications
- Avoid unstable or obviously reactive groups

Return ONLY the SMILES (no explanation, no markup).
"""


PROMPT_FROM_FEATURES = """You are an expert medicinal chemist.
Return ONE valid, drug-like SMILES that approximately matches the following target molecular descriptors
(MW, logP, TPSA, HBD, HBA, RB, RING, AROM_RING, SAT_RING, FSP3) while remaining chemically plausible:

Target (raw units): {target_raw}

The molecule should be consistent with prior candidates:
{history}

Prefer minimal edits around the following base molecule if useful:
Base: {base_smiles}

Constraints:
- Valid SMILES only
- Drug-like, no charged salts, no disconnected components
- Small changes are preferred

Return ONLY the SMILES (no explanation, no markup).
"""


def gpt_llm_edit(base_smiles: str, objectives: Objectives, history: List[Tuple[str, float]], model: str, rng: random.Random) -> Optional[str]:
    hist_str = json.dumps(history[-5:]) if history else "[]"
    obj_str = f"maximize QED (target≥{objectives.target_qed}); satisfy Lipinski (if enforce={objectives.enforce_lipinski})"
    prompt = PROMPT_OPTIMIZE.format(history=hist_str, objectives=obj_str, base_smiles=base_smiles)
    resp = openai_completion(prompt, model=model)
    if not resp:
        return None
    # Validate SMILES
    if smiles_to_mol(resp):
        return resp
    return None


def gpt_llm_from_features(target_raw_desc: Dict[str, float], base_smiles: str, history: List[Tuple[str, float]], model: str) -> Optional[str]:
    hist_str = json.dumps(history[-5:]) if history else "[]"
    prompt = PROMPT_FROM_FEATURES.format(target_raw=target_raw_desc, history=hist_str, base_smiles=base_smiles)
    resp = openai_completion(prompt, model=model)
    if not resp:
        return None
    if smiles_to_mol(resp):
        return resp
    return None


# ---------------------------
# Hybrid Optimizer
# ---------------------------

@dataclass
class Config:
    T: int = 12
    warmstart_k: int = 6
    seed: int = 13
    use_gpt: bool = False
    gpt_model: str = "gpt-4o-mini"
    early_stop_on_target: bool = True
    verbose: bool = True


@dataclass
class Record:
    step: int
    mode: str              # "LLM" or "BO"
    smiles: str
    utility: float
    qed: float
    logp: float
    tpsa: float
    hbd: float
    hba: float
    mw: float
    rb: float
    ring: float
    arom_ring: float
    sat_ring: float
    fsp3: float
    lipinski: bool


class AutoLeadMinimal:
    def __init__(self, base_smiles: str, cfg: Config, obj: Objectives):
        self.base_smiles = base_smiles
        self.cfg = cfg
        self.obj = obj
        self.rng = random.Random(cfg.seed)

        # BO over 10-D unit hypercube
        self.dim = len(DESC_ORDER)
        self.space = [Real(0.0, 1.0, name=f"x{i}") for i in range(self.dim)]
        self.optimizer = Optimizer(
            dimensions=self.space,
            base_estimator="GP",
            acq_func="LCB",              # analogous to UCB for minimization of -utility
            acq_func_kwargs={"kappa": 1.96},
            random_state=cfg.seed,
        )

        self.history: List[Tuple[str, float]] = []   # (smiles, utility)
        self.records: List[Record] = []

        # Initialize dataset with base
        props0 = evaluate_properties(base_smiles)
        if props0 is None:
            raise ValueError("Invalid base SMILES")
        u0 = utility(props0, self.obj)
        self._append_record(step=0, mode="INIT", smiles=base_smiles, props=props0, util=u0)
        self.history.append((base_smiles, u0))

    def _append_record(self, step: int, mode: str, smiles: str, props: Dict[str, float], util: float):
        rec = Record(
            step=step, mode=mode, smiles=smiles, utility=util,
            qed=props["QED"], logp=props["logP"], tpsa=props["TPSA"],
            hbd=props["HBD"], hba=props["HBA"], mw=props["MW"],
            rb=props["RB"], ring=props["RING"], arom_ring=props["AROM_RING"],
            sat_ring=props["SAT_RING"], fsp3=props["FSP3"],
            lipinski=lipinski_pass(props)
        )
        self.records.append(rec)

    def _llm_generate_candidate(self, base_smiles: str) -> Optional[str]:
        if self.cfg.use_gpt:
            smi = gpt_llm_edit(base_smiles, self.obj, self.history, self.cfg.gpt_model, self.rng)
            if smi:
                return smi
        # fallback or MOCK mode
        return mock_llm_edit(base_smiles, self.history, self.rng)

    def _llm_decode_from_features(self, x: np.ndarray, base_smiles: str) -> Optional[str]:
        raw_target = denormalize_desc(x)
        if self.cfg.use_gpt:
            smi = gpt_llm_from_features(raw_target, base_smiles, self.history, self.cfg.gpt_model)
            if smi:
                return smi
        return mock_llm_from_features(raw_target, base_smiles, self.rng)

    def warmstart(self, k: int):
        """Generate k initial candidates via LLM (exploration)."""
        base = self.base_smiles
        for i in range(k):
            smi = self._llm_generate_candidate(base) or base
            props = evaluate_properties(smi)
            if props is None:
                continue
            util = utility(props, self.obj)
            self.history.append((smi, util))
            self._append_record(step=len(self.records), mode="LLM", smiles=smi, props=props, util=util)
            # Push to BO with descriptor vector input and -utility as objective (minimize)
            x = normalize_desc(props)
            self.optimizer.tell([float(v) for v in x], -float(util))
            base = smi  # chain single-step edits

    def run(self) -> pd.DataFrame:
        """Run T iterations of hybrid optimization."""
        # Warmstart
        self.warmstart(self.cfg.warmstart_k)

        # Main loop
        for t in range(1, self.cfg.T + 1):
            pt = min((t ** 2) / max(1, self.cfg.T), 1.0)  # switching probability
            use_bo = (self.rng.random() < pt) and (len(self.optimizer.Xi) >= 3)

            if use_bo:
                # BO propose next x and decode to SMILES via LLM
                x_next = self.optimizer.ask()
                x_vec = np.array(x_next, dtype=float)
                smi = self._llm_decode_from_features(x_vec, base_smiles=self.records[-1].smiles)
                mode = "BO"
            else:
                # LLM exploration around the best-so-far
                best_idx = int(np.argmax([r.utility for r in self.records]))
                smi_best = self.records[best_idx].smiles
                smi = self._llm_generate_candidate(smi_best)
                mode = "LLM"

            if not smi or not smiles_to_mol(smi):
                # fallback to base if generation fails
                smi = self.records[-1].smiles

            props = evaluate_properties(smi)
            if props is None:
                # keep previous best if evaluation fails
                props = evaluate_properties(self.records[-1].smiles)

            util = utility(props, self.obj)
            self._append_record(step=len(self.records), mode=mode, smiles=smi, props=props, util=util)
            # Update BO model
            x = normalize_desc(props)
            self.optimizer.tell([float(v) for v in x], -float(util))
            self.history.append((smi, util))

            # Early stop if objectives satisfied strongly
            if self.cfg.early_stop_on_target and util >= 0.99:
                break

        # Make a dataframe
        df = pd.DataFrame([asdict(r) for r in self.records])
        # Rank by utility
        df["rank"] = df["utility"].rank(method="dense", ascending=False)
        df = df.sort_values(by=["utility", "step"], ascending=[False, True]).reset_index(drop=True)
        return df


# ---------------------------
# CLI
# ---------------------------

def main():
    p = argparse.ArgumentParser(description="AutoLead-like Hybrid Optimizer (Minimal)")
    p.add_argument("--smiles", type=str, required=True, help="Base SMILES")
    p.add_argument("--T", type=int, default=12, help="Iteration budget")
    p.add_argument("--warmstart_k", type=int, default=6, help="Warmstart candidates")
    p.add_argument("--seed", type=int, default=13, help="Random seed")
    p.add_argument("--use_gpt", action="store_true", help="Use OpenAI GPT (requires OPENAI_API_KEY)")
    p.add_argument("--gpt_model", type=str, default="gpt-4o-mini", help="OpenAI model name")
    p.add_argument("--no_early_stop", action="store_true", help="Disable early stop")
    p.add_argument("--target_qed", type=float, default=0.7, help="Target QED")
    p.add_argument("--no_lipinski", action="store_true", help="Do not enforce Lipinski in utility")
    p.add_argument("--out_csv", type=str, default="autolead_results.csv", help="Output CSV path")
    args = p.parse_args()

    cfg = Config(
        T=args.T, warmstart_k=args.warmstart_k, seed=args.seed,
        use_gpt=bool(args.use_gpt), gpt_model=args.gpt_model,
        early_stop_on_target=not args.no_early_stop, verbose=True
    )
    obj = Objectives(target_qed=args.target_qed, enforce_lipinski=not args.no_lipinski)

    opt = AutoLeadMinimal(base_smiles=args.smiles, cfg=cfg, obj=obj)
    df = opt.run()
    df.to_csv(args.out_csv, index=False)
    print(f"[INFO] Done. Results -> {args.out_csv}")
    # Print top-5
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
