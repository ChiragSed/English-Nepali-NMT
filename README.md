# English → Nepali NMT architecture comparison

This repository compares four neural machine translation systems on the supplied Tatoeba English–Nepali corpus (`npi.txt`):

| ID | Architecture |
|---|---|
| `rnn` | vanilla RNN encoder–decoder |
| `seq2seq` | GRU encoder–decoder (no attention) |
| `additive` | GRU encoder–decoder with Bahdanau/additive attention |
| `multiplicative` | GRU encoder–decoder with Luong/general multiplicative attention |

English → Nepali is the translation direction. Every model receives the identical cleaned corpus, vocabulary, partitions, maximum length, batch size, optimisation schedule, decoding rule, and seed. The only planned difference is the listed architecture.

## Reproduce

Python 3.10+ is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train.py --models rnn seq2seq additive multiplicative --epochs 30 --batch-size 64
```

Use `--quick` for a one-epoch smoke test. Outputs are written to `outputs/`: checkpoints, `results.json`, and `report_results.md`. Run `python train.py --report-only` to regenerate the report supplement.

## Protocol

`npi.txt` contains English, Nepali, and attribution columns. The program reads only the first two columns, Unicode-normalises text, removes exact duplicate pairs, removes sequences exceeding 20 tokens per side, then makes an 80/10/10 split after a reproducible shuffle. `ACE080BCT068` is the required random-state label; its SHA-256-derived 32-bit value is used wherever a numeric seed is required and saved in the metadata. Test data is never used for selection.

Metrics are corpus BLEU (SacreBLEU, `tokenize=none`), chrF++, exact-match rate, and mean generated length. Held-out examples and source-length bins support qualitative analysis.

## Repository layout

* `train.py` — data preparation, four architectures, training, evaluation, plots.
* `report.md` — research-article manuscript; numerical results are generated from `outputs/results.json`.
* `npi.txt` — supplied Tatoeba corpus; `_about.txt` contains CC-BY 2.0 attribution.

## Interpretation

This small, sentence-level corpus supports a controlled comparison, not an open-domain translation claim. Attention gains should be checked by length bin; repeat with multiple seeds, subwords, and larger data before making stronger claims.
