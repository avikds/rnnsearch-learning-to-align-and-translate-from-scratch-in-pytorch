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

## Results

```
8000 training pairs of 3 to 20 words in 100 length-sorted minibatches of 80, 1496 test pairs not seen in training
  example: n4 w4 n3 w4 n4 n6  ->  N4 W4 N3 W4 N4 N6   alignment [0, 1, 2, 3, 4, 5]

[RNNencdec] 66,551 parameters, 800 updates, sentence NLL 36.97 -> 13.69

[RNNsearch] 114,103 parameters, 800 updates, sentence NLL 36.60 -> 1.27

BLEU on the test set by source length (greedy decoding)
                  3-6    7-10   11-14   15-17   18-20     all
  RNNencdec      74.1    37.9    21.5    15.8    12.6    24.2
  RNNsearch      95.5    96.4    95.0    93.2    91.1    93.8
  the fixed vector loses the sentence as it gets longer; attention does not

the longest test sentence, 20 words
  source     n3 a0 a1 a4 a2 n4 n5 a1 w4 w5 w1 n1 n6 a1 w2 a4 w3 a4 a0 w2
  reference  N3 N4 A2 A4 A1 A0 N5 A1 W4 W5 W1 N1 N6 A1 W2 A4 W3 A4 A0 W2
  RNNencdec  N3 N4 A1 A4 N2 A2 A1 A0 W2 N5 A2 W1 W4 N6 A5 W2 W4 W3 W4   (BLEU 0.0)
  RNNsearch  N3 N4 A2 A4 A1 A3 N5 A1 W4 W5 W1 N1 N6 A1 W2 A4 W3 A4 A0 W2   (BLEU 85.8)

RNNsearch soft alignment vs the true alignment, over 17330 target words
  argmax on the true source word 0.301, within one word 0.885
  mean weight on the true source word 0.346 (a uniform row would give 0.086)
  reordered words that weigh the true source word above the diagonal: 0.679 of 3662
  attention weights x10 (rows: target words, columns: source words, '.' below 0.05)
         a0  w3  w0  a2  n2  a2  n6  a0
    A0    5   3   1   .   .   .   .   .   true source: a0
    W3    5   3   .   .   .   .   .   .   true source: w3
    W0    2   7   1   .   .   .   .   .   true source: w0
    N2    .   .   9   .   .   .   .   .   true source: n2
    A2    .   .   .   7   3   .   .   .   true source: a2
    N6    .   .   .   4   5   .   1   .   true source: n6
    A2    .   .   .   .   .   4   5   .   true source: a2
    A0    .   .   .   .   .   4   2   4   true source: a0
```
