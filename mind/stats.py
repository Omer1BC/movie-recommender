#claude --resume 17c348ec-125d-4475-9e45-47f7719d9025
#claude --resume 17c348ec-125d-4475-9e45-47f7719d9025

import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
from parser import Parser

'''
highlights:
    - temporal data train, test data
        - train is t= [0,N) test is t= [N,inf)
    - user, history, slate pairs where each slate has 1.5 avg clicks
        - notably, missing 0-click slates (intentional)
        - we have negatives readily, no need to do in-batch negative sampling
        - define example as (user,slate_i,label)
    - users:
        - 50k for each set
'''

PATH = "C:/Users/legal/Desktop/RecSys/mind/data/train/behaviors.tsv"

parser = Parser(PATH)
examples = parser.process()

# ---- row-level statistics (decoded rows, pre-explode) ----------------
def row_stats(row):
    toks = tf.strings.split(row["impressions"], " ")
    L = tf.strings.length(toks)
    labels = tf.strings.to_number(
        tf.strings.substr(toks, L - 1, tf.ones_like(L)), tf.int32)
    return {
        "n_shown": tf.size(toks),
        "n_pos": tf.reduce_sum(labels),
        "is_null": tf.cast(tf.equal(row["history"], "null"), tf.int32),
    }

init = tuple(tf.constant(0, tf.int32) for _ in range(7))

def step(acc, b):
    rows, shown, pos, zero, two, mx, nulls = acc
    return (rows + tf.size(b["n_shown"]),
            shown + tf.reduce_sum(b["n_shown"]),
            pos + tf.reduce_sum(b["n_pos"]),
            zero + tf.reduce_sum(tf.cast(tf.equal(b["n_pos"], 0), tf.int32)),
            two + tf.reduce_sum(tf.cast(b["n_pos"] >= 2, tf.int32)),
            tf.maximum(mx, tf.reduce_max(b["n_shown"])),
            nulls + tf.reduce_sum(b["is_null"]))

rows, shown, pos, zero, two, mx, nulls = (
    parser.rows.map(row_stats).batch(4096).reduce(init, step))

print("rows (impression events):", int(rows))
print("avg shown per row:  ", round(int(shown) / int(rows), 2))
print("avg clicked per row:", round(int(pos) / int(rows), 3))
print("avg ignored per row:", round(int(shown - pos) / int(rows), 2))
print("overall click fraction:", round(int(pos) / int(shown), 4))
print("rows with zero clicks:", int(zero))
print("rows with 2+ clicks: ", int(two))
print("max slate size:      ", int(mx))
print("null histories:      ", int(nulls))

# ---- example-level statistics (post-explode acceptance test) ---------
einit = tuple(tf.constant(0, tf.int32) for _ in range(3))

def estep(acc, b):
    n, npos, nnull = acc
    return (n + tf.size(b["label"]),
            npos + tf.reduce_sum(b["label"]),
            nnull + tf.reduce_sum(
                tf.cast(tf.equal(b["history"], "null"), tf.int32)))

n, npos, nnull = examples.batch(100_000).reduce(einit, estep)

print()
print("total examples:       ", int(n))
print("positive fraction:    ", round(int(npos) / int(n), 4))
print("null-history examples:", int(nnull))

# ---- hand-trace: impression 1 should yield (N55689, 1), (N35729, 0) --
print()
for ex in examples.take(2):
    print({k: v.numpy() for k, v in ex.items()})
