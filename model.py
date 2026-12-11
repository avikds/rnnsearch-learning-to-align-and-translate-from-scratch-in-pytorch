"""
RNNsearch: Learning to Align and Translate from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - toy_translate
NOUNS = [f"n{i}" for i in range(8)]
ADJECTIVES = [f"a{i}" for i in range(6)]
OTHERS = [f"w{i}" for i in range(6)]


def toy_translate(words):
    """
    Translate a source sentence into the toy target language.

    Translation rules:
    1. A consecutive sequence of one or more adjectives immediately
       followed by a noun is reordered.
    2. The noun comes first, followed by the adjectives in reverse order.
    3. All other words, including standalone adjectives, remain in place.
    4. Every target word is converted to uppercase.

    Args:
        words (list[str]): A list of source-language words.

    Returns:
        tuple[list[str], list[int]]:
            target: Translated words in the target language.
            align: Source index corresponding to each target word.
    """
    target = []
    align = []

    i = 0

    while i < len(words):

        # Identify a consecutive sequence of adjectives.
        if words[i] in ADJECTIVES:
            adj_start = i

            while i < len(words) and words[i] in ADJECTIVES:
                i += 1

            # Check whether the adjective sequence is immediately
            # followed by a noun.
            if i < len(words) and words[i] in NOUNS:

                # Place the noun first in the target sentence.
                target.append(words[i].upper())
                align.append(i)

                # Append adjectives in reverse order.
                for j in range(i - 1, adj_start - 1, -1):
                    target.append(words[j].upper())
                    align.append(j)

                # Move past the noun.
                i += 1

            else:
                # Standalone adjectives remain in their original order.
                for j in range(adj_start, i):
                    target.append(words[j].upper())
                    align.append(j)

        else:
            # All other words are translated in place.
            target.append(words[i].upper())
            align.append(i)

            i += 1

    return target, align

