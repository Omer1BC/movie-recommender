
import os
from typing import Dict, Text
os.environ["TF_USE_LEGACY_KERAS"] = "1"

import tensorflow as tf
from parser import Parser
import tensorflow_recommenders as tfrs
import numpy as np
import pandas as pd

# Dataset statistics / section-1 acceptance test live in stats.py

PATH = "C:/Users/legal/Desktop/RecSys/mind/data/train/behaviors.tsv"
DEV_PATH = "C:/Users/legal/Desktop/RecSys/mind/data/dev/behaviors.tsv"

os.makedirs("cache", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# cache the PRE-explode rows (157k), not the exploded examples (5.8M+
# duplicated histories) -- the exploded cache ran the disk out of space.
# flat_map/explode re-runs each epoch; it's cheap CPU work, not the bottleneck.
parser = Parser(PATH)
parser.rows = parser.rows.cache("cache/train_rows")
examples = parser.process()

dev_parser = Parser(DEV_PATH)
dev_parser.rows = dev_parser.rows.cache("cache/dev_rows")
dev_examples = dev_parser.process()

class Ranker(tfrs.models.Model):
    def __init__(self,history_vocab,impression_vocab,embed_dim=32):
        super().__init__()

        self.history_embeds = tf.keras.Sequential(
            [
                tf.keras.layers.StringLookup(vocabulary=history_vocab,mask_token=""),
                tf.keras.layers.Embedding(len(history_vocab) + 2,embed_dim,mask_zero=True),
                tf.keras.layers.GlobalAveragePooling1D()
            ]
        )

        self.impression_embeds = tf.keras.Sequential(
            [
                tf.keras.layers.StringLookup(vocabulary=impression_vocab),
                tf.keras.layers.Embedding(len(impression_vocab)+1,embed_dim)
            ]
        )

        self.mlp = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(256,activation='relu'),
                tf.keras.layers.Dense(64,activation='relu'),
                tf.keras.layers.Dense(1,activation='sigmoid')
            ]
        )

        self.task = tfrs.tasks.Ranking(
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
            metrics=[tf.keras.metrics.AUC(from_logits=False)]
        )

    def call(self,examples: Dict[Text,tf.Tensor]):
        hist_embed = self.history_embeds(examples["history"])
        impr_embed = self.impression_embeds(examples["impression"])
        dot = tf.reduce_sum(hist_embed * impr_embed, axis=1, keepdims=True)
        probability = self.mlp(
            tf.concat([hist_embed,impr_embed,dot],axis=1)
        )
        return hist_embed,impr_embed,probability
    def compute_loss(self,examples,training=False):
        labels = examples.pop("label")
        hist_embeds, impr_embeds, probs = self(examples)
        loss = self.task(labels,probs,compute_metrics=not training)
        return loss

# Data preperation
NEWS_PATH = "C:/Users/legal/Desktop/RecSys/mind/data/train/news.tsv"
news_ids = tf.data.TextLineDataset(NEWS_PATH).map(
    lambda line: tf.strings.split(line, "\t")[0])

vocab = np.array(list(news_ids.as_numpy_iterator()))
IMPRESSION_VOCAB = vocab
HISTORY_VOCAB = np.append(vocab, np.array(["null"]))

def split_history(row):
    return {**row, "history": tf.strings.split(row["history"])}

train = examples.map(split_history).shuffle(100_000).padded_batch(8192)
dev = dev_examples.map(split_history).padded_batch(8192)   

model = Ranker(HISTORY_VOCAB,IMPRESSION_VOCAB)
model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=.1))

callbacks = [
    tf.keras.callbacks.CSVLogger("training_log.csv"),
    tf.keras.callbacks.ModelCheckpoint(
        "checkpoints/epoch{epoch:02d}", save_weights_only=True),
]

model.fit(train, epochs=25, validation_data=dev, callbacks=callbacks)


ids, labels, scores = [], [],[]
for batch in dev:
    batch = dict(batch)
    y = batch.pop("label")
    _,_,p = model(batch)
    labels.append(y.numpy())
    ids.append(batch["impression_id"].numpy())
    scores.append(p.numpy().squeeze())

df = pd.DataFrame({
    "impression_id": np.concatenate(ids),
    "label": np.concatenate(labels),
    "score": np.concatenate(scores)
})

single_class_slates = (df.groupby("impression_id")["label"].nunique() < 2).sum()
print("slates with only one label class (AUC undefined, skipped):", single_class_slates)
df = df[df.groupby("impression_id")["label"].transform("nunique") == 2]

from sklearn.metrics import roc_auc_score

def slate_auc(group):
    return roc_auc_score(group["label"],group["score"])

per_slate_auc = df.groupby("impression_id").apply(slate_auc)
mean_auc = per_slate_auc.mean()
print("within-slate AUC:", mean_auc)


def slate_mrr(group):
    ranked = group.sort_values("score", ascending=False).reset_index(drop=True)
    clicked_ranks = ranked.index[ranked["label"] == 1] + 1
    return (1.0 / clicked_ranks).mean()

mrr = df.groupby("impression_id").apply(slate_mrr).mean()
print("within-slate MRR:", mrr)



