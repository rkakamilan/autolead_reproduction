# AutoLead-like Hybrid Optimizer (Minimal)
**RDKit + scikit-optimize + OpenAI GPT** による AutoLead 型（LLM×Bayesian Optimization）分子最適化の最小実装です。

> 参考：AutoLead: *An LLM-Guided Bayesian Optimization Framework for Multi-Objective Lead Optimization*（bioRxiv, 2025.08.19.671029）

## 概要
- **分子生成**：LLM（OpenAI GPT）またはローカル **MOCK** ルールによる最小編集（反応SMARTS）
- **探索空間**：RDKitの**10次元正規化ディスクリプタ**（MW, logP, TPSA, HBD, HBA, RB, RING, AROM_RING, SAT_RING, FSP3）
- **BO**：`scikit-optimize` の GP + LCB 取得関数（最小化問題として -utility を最小化）
- **ハイブリッド戦略**：初期は LLM 探索、後半に BO 搾取への**確率的切替**

## インストール
おすすめは Conda 環境です。

```bash
# 1) 新規環境の作成（Python 3.10+ を推奨）
conda create -n autolead python=3.10 -y
conda activate autolead

# 2) RDKit のインストール
# (conda-forge からのインストール推奨)
conda install -c conda-forge rdkit -y

# 3) 残りの依存関係
pip install -r requirements.txt
```

`requirements.txt` には下記が含まれます：
- scikit-optimize
- scikit-learn
- numpy, pandas, tqdm
- openai（GPT利用時）

## 使い方（MOCKモード：インターネット不要）
```bash
python autolead_minimal.py \
  --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" \
  --T 12 \
  --warmstart_k 6 \
  --seed 13 \
  --out_csv results_mock.csv
```

## 使い方（OpenAI GPTモード：APIキー必要）
```bash
# OpenAI API キーを環境変数に設定
export OPENAI_API_KEY="sk-..."

python autolead_minimal.py \
  --smiles "CCOc1ccc2nc(S(N)(=O)=O)sc2c1" \
  --T 12 \
  --warmstart_k 6 \
  --use_gpt \
  --gpt_model gpt-4o-mini \
  --out_csv results_gpt.csv
```

> **注意**：GPTが出力するSMILESは必ずしも化学的に妥当とは限りません。本実装は**バリデーション**を行い、無効な場合はフォールバックします。

## 出力
`autolead_results.csv`（指定可能）に各反復の記録が保存されます。主な列：
- `step`, `mode`（INIT / LLM / BO）
- `smiles`, `utility`, `qed`, `logp`, `tpsa`, `hbd`, `hba`, `mw`, `rb`, `ring`, `arom_ring`, `sat_ring`, `fsp3`
- `lipinski`（Ro5 準拠の真偽値）, `rank`（utility降順のランク）

## 実装メモ
- 目的関数 `utility` は簡略化した**多目的集約**（QED と Lipinski 準拠の平均）です。用途に応じて拡張してください。
- BO の取得関数は `LCB` を使用（`-utility` の最小化問題）。`kappa` で探索・搾取バランスを調整できます。
- Hybrid 切替確率は `p_t = min((t^2)/T, 1)`（AutoLead 論文の方針）。
- MOCK 反応は SMARTS による**最小編集**を模擬したデモ実装です。プロダクション用途では**反応網の拡充**と**合成容易性（SA score）**、**毒性・除外基**の評価を追加してください。

## 既知の制限
- GPTの応答とRDKitのバリデーション間にミスマッチが起きる可能性。
- Lipinski, QED 以外の特性（溶解性、代謝安定性、hERG 等）は未統合。
- 合成可能性や立体化学の制御は最小限。

## ライセンス
- 本リポジトリのコードは MIT。
- RDKit, scikit-optimize, OpenAI SDK は各ライセンスに従います。

---

**再現のための参考**  
AutoLead 論文（bioRxiv, 2025.08.19.671029）における 10 次元ディスクリプタ空間、LLM↔BO のハイブリッド切替、
UCB 系の獲得関数、Warmstart 戦略等を反映しています。
