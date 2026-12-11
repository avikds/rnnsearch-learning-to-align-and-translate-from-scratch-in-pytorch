"""
RNNsearch: Learning to Align and Translate from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""RNNsearch: Learning to Align and Translate (Bahdanau, Cho and Bengio, 2014), on a toy language pair.

Story: generate a parallel corpus whose target language reorders noun phrases, batch it the paper's way,
train the fixed-vector RNNencdec and the attention model RNNsearch with the same data, updates and budget,
then measure BLEU in buckets of source length (the paper's main result), compare the two on one long
sentence, and score the soft alignment RNNsearch learned against the true alignment. About two minutes on a CPU.
"""
import torch


def show(ids, vocab):
    return " ".join(vocab[t] for t in ids)


def main():
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    # ---- 1. Data ----
    train = make_corpus(8000, 3, 20, seed=0)
    seen = {tuple(s) for s, _, _ in train}
    test = [p for p in make_corpus(1500, 3, 20, seed=1) if tuple(p[0]) not in seen]
    batches = make_batches(train, batch_size=80, group=20, seed=0)
    print(f"{len(train)} training pairs of 3 to 20 words in {len(batches)} length-sorted minibatches of 80, "
          f"{len(test)} test pairs not seen in training")
    s, t, a = train[3]
    print(f"  example: {show(s, SRC_VOCAB)}  ->  {show(t, TGT_VOCAB)}   alignment {a}")

    # ---- 2. Train both models with the same data, optimizer, clipping and number of updates ----
    models = {}
    for name, cls in (("RNNencdec", RNNencdec), ("RNNsearch", RNNsearch)):
        torch.manual_seed(0)
        model = cls(len(SRC_VOCAB), len(TGT_VOCAB))
        losses = train_model(model, batches, epochs=8)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"\n[{name}] {n_params:,} parameters, {len(losses)} updates, "
              f"sentence NLL {sum(losses[:20]) / 20:.2f} -> {sum(losses[-100:]) / 100:.2f}")
        models[name] = model

    # ---- 3. BLEU against sentence length ----
    edges = [(3, 6), (7, 10), (11, 14), (15, 17), (18, 20)]
    print("\nBLEU on the test set by source length (greedy decoding)")
    print("  " + " " * 11 + "".join(f"{f'{lo}-{hi}':>8}" for lo, hi in edges) + "     all")
    hyps = {}
    for name, model in models.items():
        hyps[name] = greedy_translate(model, [p[0] for p in test])
        scores = bleu_by_length(test, hyps[name], edges)
        overall = 100 * corpus_bleu(hyps[name], [p[1] for p in test])
        print(f"  {name:<11}" + "".join(f"{x:>8.1f}" for x in scores) + f"{overall:>8.1f}")
    print("  the fixed vector loses the sentence as it gets longer; attention does not")

    # ---- 4. One long sentence ----
    k = max(range(len(test)), key=lambda i: (len(test[i][0]), -i))
    src, ref, _ = test[k]
    print(f"\nthe longest test sentence, {len(src)} words")
    print(f"  source     {show(src, SRC_VOCAB)}")
    print(f"  reference  {show(ref, TGT_VOCAB)}")
    for name in models:
        out = hyps[name][k]
        print(f"  {name:<10} {show(out, TGT_VOCAB)}   (BLEU {100 * corpus_bleu([out], [ref]):.1f})")

    # ---- 5. The soft alignment ----
    rnnsearch = models["RNNsearch"]
    maps = attention_maps(rnnsearch, test)
    exact, near, weight, reordered = alignment_accuracy(maps, test)
    moved = sum(j != i for _, _, al in test for i, j in enumerate(al))
    n_words = sum(len(t) for _, t, _ in test)
    uniform = sum(len(t) / len(s) for s, t, _ in test) / n_words
    print(f"\nRNNsearch soft alignment vs the true alignment, over {n_words} target words")
    print(f"  argmax on the true source word {exact:.3f}, within one word {near:.3f}")
    print(f"  mean weight on the true source word {weight:.3f} (a uniform row would give {uniform:.3f})")
    print(f"  reordered words that weigh the true source word above the diagonal: {reordered:.3f} of {moved}")
    k = next(i for i, (s, _, al) in enumerate(test) if 8 <= len(s) <= 10 and sum(j != i2 for i2, j in enumerate(al)) >= 4)
    src, ref, al = test[k]
    m = maps[k]
    print("  attention weights x10 (rows: target words, columns: source words, '.' below 0.05)")
    print("  " + " " * 5 + "".join(f"{SRC_VOCAB[w]:>4}" for w in src))
    for i, w in enumerate(ref):
        cells = "".join(f"{'.' if v < 0.05 else str(min(9, int(round(10 * v)))):>4}" for v in m[i].tolist())
        print(f"  {TGT_VOCAB[w]:>4} {cells}   true source: {SRC_VOCAB[src[al[i]]]}")


if __name__ == "__main__":
    main()

