# RNNsearch: Learning to Align and Translate from Scratch in PyTorch

Neural Machine Translation by Jointly Learning to Align and Translate (Bahdanau, Cho and Bengio, 2014), rebuilt in PyTorch on a toy translation task you generate. The toy target language puts the noun before its adjectives and reverses them, so a correct translation has to reorder words, and the true word alignment of every sentence is known. You build RNNsearch, the paper's model: a bidirectional GRU encoder that writes one annotation per source word, the additive alignment model that scores every annotation against the decoder state, and a decoder with a maxout output layer that reads a new context vector for every target word. You also build the RNNencdec baseline, which has to squeeze the whole sentence into one fixed-length vector. Both models get the same data, the paper's length-sorted minibatches, gradient-norm clipping and the same budget. The final script reproduces the paper's main result, BLEU against sentence length: the baseline falls as sentences get longer, RNNsearch stays high. Then it reads the soft alignment RNNsearch learned and checks it against the true alignment, including the reordered words.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** toy_translate
- [x] **2.** make_corpus
- [x] **3.** make_batches
- [x] **4.** BiEncoder
- [x] **5.** AlignmentModel
- [x] **6.** MaxoutReadout
- [x] **7.** RNNsearch
- [x] **8.** RNNencdec
- [x] **9.** train_model
- [x] **10.** greedy_translate
- [x] **11.** bleu_by_length
- [x] **12.** alignment_accuracy

---

Built on Deep-ML.
