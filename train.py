"""Controlled English-to-Nepali NMT experiment on the supplied npi.txt corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import sacrebleu
import regex
import torch
from torch import Tensor, nn
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIALS = [PAD, BOS, EOS, UNK]
# `regex` understands Unicode marks: the standard-library `\w` splits Devanagari
# vowel signs from their base letter, producing character-level rather than word-level Nepali.
TOKEN_RE = regex.compile(r"(?:\p{L}|\p{N})[\p{L}\p{M}\p{N}_]*|[^\s]", regex.UNICODE)
RANDOM_STATE = "ACE080BCT068"


def numeric_seed(label: str = RANDOM_STATE) -> int:
    """Stable numeric interpretation of the required non-numeric random state."""
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:4], "big")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Required for repeatability; may make CUDA operations slower.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).strip()
    return TOKEN_RE.findall(text)


def load_pairs(path: Path, max_tokens: int) -> tuple[list[tuple[list[str], list[str]]], dict]:
    raw, rejected, seen, pairs = 0, 0, set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        fields = line.split("\t")
        if len(fields) < 2:
            rejected += 1
            continue
        src, tgt = tokenize(fields[0]), tokenize(fields[1])
        raw += 1
        identity = (tuple(src), tuple(tgt))
        if not src or not tgt or len(src) > max_tokens or len(tgt) > max_tokens or identity in seen:
            rejected += 1
            continue
        seen.add(identity)
        pairs.append((src, tgt))
    return pairs, {"raw_pairs": raw, "excluded_or_duplicate_pairs": rejected, "retained_pairs": len(pairs)}


def split_pairs(pairs: list, seed: int) -> tuple[list, list, list]:
    ordered = pairs.copy()
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    train_end, valid_end = int(.8 * n), int(.9 * n)
    return ordered[:train_end], ordered[train_end:valid_end], ordered[valid_end:]


class Vocab:
    def __init__(self, token_lists: Iterable[list[str]]):
        counts = Counter(token for tokens in token_lists for token in tokens)
        self.itos = SPECIALS + sorted(counts)
        self.stoi = {token: i for i, token in enumerate(self.itos)}

    def encode(self, tokens: list[str], boundary: bool) -> list[int]:
        ids = [self.stoi.get(t, self.stoi[UNK]) for t in tokens]
        return ([self.stoi[BOS]] + ids + [self.stoi[EOS]]) if boundary else ids

    def decode(self, ids: Iterable[int]) -> list[str]:
        out = []
        for idx in ids:
            token = self.itos[int(idx)]
            if token == EOS:
                break
            if token not in (PAD, BOS):
                out.append(token)
        return out

    def __len__(self) -> int:
        return len(self.itos)


class ParallelData(Dataset):
    def __init__(self, pairs: list, src_vocab: Vocab, tgt_vocab: Vocab):
        self.rows = [(src_vocab.encode(s, True), tgt_vocab.encode(t, True), " ".join(s), " ".join(t)) for s, t in pairs]

    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


def collate(rows):
    src, tgt, src_text, tgt_text = zip(*rows)
    def pad(seqs):
        size = max(map(len, seqs))
        return torch.tensor([s + [0] * (size - len(s)) for s in seqs], dtype=torch.long)
    return pad(src), pad(tgt), list(src_text), list(tgt_text)


class NMT(nn.Module):
    def __init__(self, src_size: int, tgt_size: int, emb: int, hidden: int, kind: str, dropout: float):
        super().__init__()
        self.kind, self.hidden = kind, hidden
        self.src_embedding = nn.Embedding(src_size, emb, padding_idx=0)
        self.tgt_embedding = nn.Embedding(tgt_size, emb, padding_idx=0)
        recurrent = nn.RNN if kind == "rnn" else nn.GRU
        self.encoder = recurrent(emb, hidden, batch_first=True)
        self.decoder = recurrent(emb, hidden, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        if kind == "additive":
            self.attn_enc = nn.Linear(hidden, hidden, bias=False)
            self.attn_dec = nn.Linear(hidden, hidden, bias=False)
            self.attn_v = nn.Linear(hidden, 1, bias=False)
        elif kind == "multiplicative":
            self.attn_general = nn.Linear(hidden, hidden, bias=False)
        self.output = nn.Linear(hidden * (2 if self.attends else 1), tgt_size)

    @property
    def attends(self) -> bool:
        return self.kind in {"additive", "multiplicative"}

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mask = src.ne(0)
        outputs, hidden = self.encoder(self.dropout(self.src_embedding(src)))
        return outputs, hidden, mask

    def context(self, enc_out: Tensor, dec_state: Tensor, mask: Tensor) -> Tensor:
        if self.kind == "additive":
            scores = self.attn_v(torch.tanh(self.attn_enc(enc_out) + self.attn_dec(dec_state).unsqueeze(1))).squeeze(-1)
        else:  # Luong general multiplicative attention
            scores = torch.bmm(self.attn_general(enc_out), dec_state.unsqueeze(2)).squeeze(2)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, dim=1)
        return torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)

    def step(self, token: Tensor, hidden: Tensor, enc_out: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        dec_out, hidden = self.decoder(self.dropout(self.tgt_embedding(token)).unsqueeze(1), hidden)
        dec_state = dec_out.squeeze(1)
        if self.attends:
            dec_state = torch.cat([dec_state, self.context(enc_out, dec_state, mask)], dim=1)
        return self.output(self.dropout(dec_state)), hidden

    def forward(self, src: Tensor, tgt: Tensor, teacher_forcing: float = 1.0) -> Tensor:
        enc_out, hidden, mask = self.encode(src)
        token, logits = tgt[:, 0], []
        for step in range(1, tgt.size(1)):
            prediction, hidden = self.step(token, hidden, enc_out, mask)
            logits.append(prediction)
            token = tgt[:, step] if random.random() < teacher_forcing else prediction.argmax(1)
        return torch.stack(logits, 1)

    @torch.no_grad()
    def translate(self, src: Tensor, max_len: int) -> Tensor:
        enc_out, hidden, mask = self.encode(src)
        token = torch.full((src.size(0),), 1, dtype=torch.long, device=src.device)
        generated = []
        for _ in range(max_len):
            logits, hidden = self.step(token, hidden, enc_out, mask)
            token = logits.argmax(1)
            generated.append(token)
        return torch.stack(generated, 1)


@dataclass
class Scores:
    bleu: float
    chrfpp: float
    exact_match_pct: float
    mean_hypothesis_tokens: float
    length_bins: dict[str, float]
    examples: list[dict]


@torch.no_grad()
def evaluate(model: NMT, loader: DataLoader, tgt_vocab: Vocab, device: torch.device, max_decode: int) -> Scores:
    model.eval(); hypotheses, references, source_texts, source_tokens = [], [], [], []
    for src, _, source, reference in loader:
        generated = model.translate(src.to(device), max_decode).cpu()
        hypotheses.extend(" ".join(tgt_vocab.decode(row)) for row in generated)
        references.extend(reference); source_texts.extend(source); source_tokens.extend(len(s.split()) for s in source)
    bleu = sacrebleu.corpus_bleu(hypotheses, [references], tokenize="none").score
    chrf = sacrebleu.corpus_chrf(hypotheses, [references], word_order=2).score
    bins = {"1-4": [], "5-8": [], "9+": []}
    for n, hyp, ref in zip(source_tokens, hypotheses, references):
        bins["1-4" if n <= 4 else "5-8" if n <= 8 else "9+"].append((hyp, ref))
    bin_scores = {name: (round(sacrebleu.corpus_bleu([x[0] for x in rows], [[x[1] for x in rows]], tokenize="none").score, 2) if rows else None) for name, rows in bins.items()}
    examples = [{"source": s, "reference": r, "hypothesis": h} for s, r, h in list(zip(source_texts, references, hypotheses))[:8]]
    return Scores(round(bleu, 2), round(chrf, 2), round(100 * sum(h == r for h, r in zip(hypotheses, references)) / len(references), 2), round(sum(len(h.split()) for h in hypotheses) / len(hypotheses), 2), bin_scores, examples)


def write_report(results: dict, path: Path) -> None:
    lines = ["# Generated experimental results", "", "## Held-out test metrics", "", "| Model | Validation BLEU | Test BLEU | Test chrF++ | Exact match (%) | Mean output tokens |", "|---|---:|---:|---:|---:|---:|"]
    for name, item in results["models"].items():
        s = item["test"]
        lines.append(f"| {name} | {item['best_validation_bleu']:.2f} | {s['bleu']:.2f} | {s['chrfpp']:.2f} | {s['exact_match_pct']:.2f} | {s['mean_hypothesis_tokens']:.2f} |")
    lines += ["", "## Test BLEU by source length", "", "| Model | 1–4 | 5–8 | 9+ |", "|---|---:|---:|---:|"]
    for name, item in results["models"].items():
        b = item["test"]["length_bins"]
        lines.append(f"| {name} | {b['1-4']} | {b['5-8']} | {b['9+']} |")
    lines += ["", "## Qualitative examples", ""]
    first = next(iter(results["models"].values()))["test"]["examples"]
    for i, row in enumerate(first, 1): lines += [f"### Example {i}", f"Source: {row['source']}", f"Reference: {row['reference']}"] + [f"{name}: {item['test']['examples'][i-1]['hypothesis']}" for name, item in results['models'].items()] + [""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["rnn", "seq2seq", "additive", "multiplicative"], choices=["rnn", "seq2seq", "additive", "multiplicative"])
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--embedding", type=int, default=128); p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--dropout", type=float, default=.2); p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--max-tokens", type=int, default=20); p.add_argument("--max-decode", type=int, default=22)
    p.add_argument("--patience", type=int, default=6); p.add_argument("--quick", action="store_true"); p.add_argument("--report-only", action="store_true")
    args = p.parse_args(); out = ROOT / "outputs"; out.mkdir(exist_ok=True)
    if args.report_only:
        write_report(json.loads((out / "results.json").read_text(encoding="utf-8")), out / "report_results.md"); return
    if args.quick: args.epochs, args.hidden, args.embedding = 1, 32, 32
    seed = numeric_seed(); seed_everything(seed); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pairs, data_meta = load_pairs(ROOT / "npi.txt", args.max_tokens); train, valid, test = split_pairs(pairs, seed)
    src_vocab, tgt_vocab = Vocab(s for s, _ in train), Vocab(t for _, t in train)
    loaders = {"train": DataLoader(ParallelData(train, src_vocab, tgt_vocab), args.batch_size, shuffle=True, collate_fn=collate), "valid": DataLoader(ParallelData(valid, src_vocab, tgt_vocab), args.batch_size, shuffle=False, collate_fn=collate), "test": DataLoader(ParallelData(test, src_vocab, tgt_vocab), args.batch_size, shuffle=False, collate_fn=collate)}
    results = {"random_state_label": RANDOM_STATE, "numeric_seed": seed, "device": str(device), "data": data_meta | {"train": len(train), "validation": len(valid), "test": len(test), "source_vocab": len(src_vocab), "target_vocab": len(tgt_vocab)}, "arguments": vars(args), "models": {}}
    criterion = nn.CrossEntropyLoss(ignore_index=0)
    for kind in args.models:
        seed_everything(seed)  # common initial RNG stream for a fair comparison
        model = NMT(len(src_vocab), len(tgt_vocab), args.embedding, args.hidden, kind, args.dropout).to(device)
        optim = torch.optim.Adam(model.parameters(), lr=args.lr); best, stale = -1., 0
        checkpoint = out / f"{kind}.pt"
        for epoch in range(1, args.epochs + 1):
            model.train(); total = 0.
            teacher = max(.5, 1 - (epoch - 1) / max(1, args.epochs))
            for src, tgt, _, _ in loaders["train"]:
                optim.zero_grad(); logits = model(src.to(device), tgt.to(device), teacher)
                loss = criterion(logits.reshape(-1, len(tgt_vocab)), tgt[:, 1:].to(device).reshape(-1)); loss.backward()
                clip_grad_norm_(model.parameters(), 1.0); optim.step(); total += loss.item()
            validation = evaluate(model, loaders["valid"], tgt_vocab, device, args.max_decode)
            print(f"{kind} epoch {epoch}: loss={total/len(loaders['train']):.3f}, validation BLEU={validation.bleu:.2f}")
            if validation.bleu > best:
                best, stale = validation.bleu, 0; torch.save(model.state_dict(), checkpoint)
            else:
                stale += 1
                if stale >= args.patience: break
        model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
        results["models"][kind] = {"best_validation_bleu": best, "epochs_completed": epoch, "test": asdict(evaluate(model, loaders["test"], tgt_vocab, device, args.max_decode))}
        (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, out / "report_results.md")
    print(f"Finished. Results: {out / 'report_results.md'}")


if __name__ == "__main__": main()
