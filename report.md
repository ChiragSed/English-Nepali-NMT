# Comparative Evaluation of Recurrent Encoder–Decoder Architectures for English–Nepali Neural Machine Translation

## Abstract

This study compares a vanilla recurrent neural network (RNN) encoder–decoder, a gated recurrent unit (GRU) encoder–decoder, and GRU encoder–decoders augmented with additive (Bahdanau) and multiplicative (Luong general) attention for English-to-Nepali translation. All systems are trained under an identical protocol on the supplied Tatoeba English–Nepali corpus. Performance is assessed using held-out corpus BLEU, chrF++, exact-match rate, length behaviour, and qualitative examples. The reproducible pipeline writes the numerical result supplement to `outputs/report_results.md`; numerical claims must be generated, not inferred from architecture alone.

## 1. Introduction

Neural machine translation maps a source sequence to a target sequence. A fixed-length encoder representation can become a bottleneck as sentence length grows. Attention addresses this limitation by letting the decoder construct a time-varying context from encoder states. This experiment isolates the practical effect of that design choice in a low-resource English–Nepali setting.

## 2. Data and Methodology

### 2.1 Corpus and preprocessing

The input is `npi.txt`, an English–Nepali Tatoeba/ManyThings parallel corpus. It contains 2,824 tab-separated sentence pairs before cleaning (and a third attribution column). English is the source and Nepali is the target. The program applies Unicode NFC normalisation, whitespace cleanup, exact-pair deduplication, and Unicode-aware punctuation tokenisation that preserves Devanagari combining marks within words. A configurable 20-token cap excludes 10 long pairs, retaining 2,814 pairs. A reproducible shuffle partitions these into 2,251/281/282 train/validation/test pairs. Vocabulary is derived from training only, with `<pad>`, `<bos>`, `<eos>`, and `<unk>` tokens.

### 2.2 Controlled experiment

The required random state is `ACE080BCT068`. Since framework seeds are numeric, code deterministically converts this exact label to a 32-bit SHA-256-derived integer and records it in `results.json`. Each condition uses the same data, embeddings, hidden dimension, dropout, Adam learning rate, gradient clipping, teacher-forcing schedule, decoding limit, and greedy decoding. Validation BLEU chooses the checkpoint; test data is evaluated once.

### 2.3 Models

**RNN** uses `tanh` recurrent encoder and decoder cells with the final encoder state as its only decoder context. **Encoder–Decoder** preserves that topology but uses GRUs, testing gating without attention. **Additive attention** scores encoder states using a learned feed-forward combination of decoder and encoder states. **Multiplicative attention** uses Luong's learned bilinear score. Attention variants combine the current decoder state and attended context before predicting a token.

### 2.4 Evaluation

Corpus BLEU uses SacreBLEU with `tokenize=none`; chrF++ complements it with character-level matching, useful for morphologically varied Nepali surface forms. Exact-match rate and mean generated length diagnose strict correctness and length bias. The generated supplement includes source/reference/hypothesis examples and test BLEU by source-length bin.

## 3. Results

The complete generated table is retained in `outputs/report_results.md`. Table 1 gives the held-out test result from the validation-selected checkpoint.

| Model | Validation BLEU | Test BLEU | Test chrF++ | Exact match (%) | Mean output tokens |
|---|---:|---:|---:|---:|---:|
| RNN | 1.38 | 0.46 | 8.29 | 0.00 | 6.00 |
| GRU encoder–decoder | 8.90 | 9.79 | 23.88 | 1.42 | 5.82 |
| Additive attention | 15.72 | **20.52** | **33.32** | **5.67** | 5.83 |
| Multiplicative attention | 12.77 | 17.28 | 30.38 | 3.19 | 5.81 |

The additive model was best in every aggregate test metric. Its BLEU margin is 10.73 points over the no-attention GRU and 3.24 points over multiplicative attention. Multiplicative attention nevertheless improved over the GRU baseline by 7.49 BLEU. The length breakdown (BLEU for 1–4 / 5–8 / 9+ source tokens) was RNN 0.73/0.62/0.65, GRU 16.64/9.58/9.14, additive 20.38/19.37/21.26, and multiplicative 23.25/15.66/17.89. The additive system is the only model whose result remains above 19 BLEU in every bin.

## 4. Discussion

The results show a clear hierarchy in this controlled setting. Replacing the vanilla RNN with a fixed-context GRU increased test BLEU from 0.46 to 9.79 and chrF++ from 8.29 to 23.88. This large gap is consistent with gating improving information retention and optimisation. It does not by itself solve source compression: the GRU score falls from 16.64 on 1–4-token inputs to roughly 9 BLEU in both longer bins.

Adding attention improved the GRU baseline substantially. Additive attention added 10.73 BLEU and 9.44 chrF++ points; its performance stayed near 20 BLEU across all length bins, which is evidence consistent with a dynamic source context reducing the fixed-vector bottleneck. Multiplicative attention also helped, but its 17.28 BLEU and lower medium/long-bin scores show that attention type matters here. The nonlinear additive score may be better able to learn alignments in this small, heterogeneous corpus, while the bilinear Luong score is simpler and can be more parameter-efficient. This is a corpus-specific explanation, not proof that additive attention is universally superior.

BLEU is precision-oriented and may miss valid Nepali variations; the matching chrF++ ordering strengthens the result but does not remove that limitation. Exact-match rates remain low (the best is 5.67%), which is expected for sentence translation and confirms that BLEU gains do not mean literal reference copying. Mean output lengths are tightly grouped (5.81–6.00), so the aggregate ranking is not explained by a trivial global tendency to terminate early. The generated examples should nevertheless be inspected for named entities, tense/agreement, word order, omissions, and copied English tokens before drawing linguistic claims.

The scope is deliberately limited: a small sentence-aligned corpus, one split and seed, lightweight tokenisation, greedy decoding, and no separate per-model hyperparameter search. Therefore the outcome is a controlled result for this corpus, not a state-of-the-art claim. High-value follow-ups are multiple seeds with uncertainty intervals, subword segmentation, beam search, significance testing, and a larger curated corpus.

## 5. Conclusion

Additive attention was the strongest system on the held-out split, reaching 20.52 BLEU and 33.32 chrF++, versus 9.79/23.88 for the no-attention GRU and 17.28/30.38 for multiplicative attention. Its stable 19–21 BLEU performance across source-length bins, while the fixed-context GRU deteriorated on longer inputs, supports the interpretation that dynamic alignment mitigates the encoder bottleneck. The conclusion is conditional on this 2,814-pair corpus, one deterministic split, greedy decoding, and one seed. The repository therefore provides strong reproducible evidence for this controlled comparison, while multi-seed and larger-corpus experiments remain necessary for general claims.

## References

Bahdanau, D., Cho, K., & Bengio, Y. (2015). Neural machine translation by jointly learning to align and translate. *ICLR*.

Luong, M.-T., Pham, H., & Manning, C. D. (2015). Effective approaches to attention-based neural machine translation. *EMNLP*.

Papineni, K., Roukos, S., Ward, T., & Zhu, W. (2002). BLEU: a method for automatic evaluation of machine translation. *ACL*.

Popović, M. (2017). chrF++: words helping character n-grams. *WMT*.
