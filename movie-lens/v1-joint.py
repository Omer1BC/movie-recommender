import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"

from typing import Dict, Text

import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_recommenders as tfrs

ratings = tfds.load("movielens/100k-ratings", split="train")
movies = tfds.load("movielens/100k-movies", split="train")

ratings = ratings.map(lambda x: {
    "movie_title": x["movie_title"],
    "user_id": x["user_id"],
    "user_rating": x["user_rating"],
})

movies = movies.map(lambda x: x["movie_title"])

tf.random.set_seed(42)
shuffled = ratings.shuffle(100_000, seed=42, reshuffle_each_iteration=False)

train = shuffled.take(80_000)
test = shuffled.skip(80_000).take(20_000)

movie_titles = movies.batch(1_000)
user_ids = ratings.batch(1_000_000).map(lambda x: x["user_id"])

uniq_id = np.unique(np.concatenate(list(user_ids)))
uniq_titles = np.unique(np.concatenate(list(movie_titles)))

embedding_dimension = 32


class JointModel(tfrs.models.Model):
  def __init__(self, rating_weight: float, retrieval_weight: float):
    super().__init__()

    self.query_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=uniq_id, mask_token=None),
        tf.keras.layers.Embedding(len(uniq_id) + 1, embedding_dimension)
    ])
    self.candidate_model = tf.keras.Sequential([
        tf.keras.layers.StringLookup(vocabulary=uniq_titles, mask_token=None),
        tf.keras.layers.Embedding(len(uniq_titles) + 1, embedding_dimension)
    ])

    self.rating_model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(1)
    ])

    self.rating_task: tf.keras.layers.Layer = tfrs.tasks.Ranking(
        loss=tf.keras.losses.MeanSquaredError(),
        metrics=[tf.keras.metrics.RootMeanSquaredError()]
    )
    self.retrieval_task: tf.keras.layers.Layer = tfrs.tasks.Retrieval(
        metrics=tfrs.metrics.FactorizedTopK(
            candidates=movies.batch(128).map(self.candidate_model)
        )
    )

    self.rating_weight = rating_weight
    self.retrieval_weight = retrieval_weight

  def call(self, features: Dict[Text, tf.Tensor]):
    user_embed = self.query_model(features["user_id"])
    movie_embed = self.candidate_model(features["movie_title"])
    rating_pred = self.rating_model(
        tf.concat([user_embed, movie_embed], axis=1))
    return user_embed, movie_embed, rating_pred

  def compute_loss(self, features: Dict[Text, tf.Tensor], training=False) -> tf.Tensor:
    labels = features.pop("user_rating")
    user_embed, movie_embed, rating_pred = self(features)

    rating_loss = self.rating_task(labels=labels, predictions=rating_pred)
    retrieval_loss = self.retrieval_task(
        user_embed, movie_embed, compute_metrics=not training)

    return (self.rating_weight * rating_loss
            + self.retrieval_weight * retrieval_loss)


cached_train = train.shuffle(100_000).batch(8192).cache()
cached_test = test.batch(4096).cache()

model = JointModel(rating_weight=1.0, retrieval_weight=0)
model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))

model.fit(cached_train, epochs=10)





model.evaluate(cached_test, return_dict=True)
