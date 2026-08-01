
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import pprint
import tempfile

from typing import Dict, Text

import numpy as np  
import tensorflow as tf
import tensorflow_datasets as tfds
import tensorflow_recommenders as tfrs

ratings = tfds.load("movielens/100k-ratings", split="train")
movies = tfds.load("movielens/100k-movies", split="train")


for x in ratings.take(1).as_numpy_iterator():
  pprint.pprint(x)
for x in movies.take(1).as_numpy_iterator():
  pprint.pprint(x)

ratings = ratings.map(lambda x: {
    "movie_title": x["movie_title"],
    "user_id": x["user_id"],
    "user_rating": x["user_rating"]

})

movies = movies.map(lambda x: x["movie_title"])

tf.random.set_seed(42)
shuffled = ratings.shuffle(100_000,seed=42,reshuffle_each_iteration=False)

train = shuffled.take(80_000)
test = shuffled.skip(80_000).take(20_000)

move_titles = movies.batch(1_000)
user_ids = ratings.batch(1_000_000).map(lambda x: x["user_id"])

uniq_id = np.unique(np.concatenate(list(user_ids)))
uniq_titles = np.unique(np.concatenate(list(move_titles)))



embedding_dimension = 32
query_model = tf.keras.Sequential(
    [
        tf.keras.layers.StringLookup(vocabulary=uniq_id,mask_token=None),
        tf.keras.layers.Embedding(len(uniq_id) + 1, embedding_dimension)
    ]
)

candidate_model = tf.keras.Sequential(
    [
        tf.keras.layers.StringLookup(vocabulary=uniq_titles,mask_token=None),
        tf.keras.layers.Embedding(len(uniq_titles) +1, embedding_dimension)
    ]
)

metrics = tfrs.metrics.FactorizedTopK(
    candidates=movies.batch(128).map(candidate_model)
)

task = tfrs.tasks.Retrieval(metrics=metrics)



class Model(tf.keras.Model):
  def __init__(self,user_model,movie_model):
    super().__init__()
    self.query_model : tf.keras.Model = user_model
    self.candidate_model  : tf.keras.Model = movie_model
    self.task : tf.keras.layers.Layer = task
  def train_step(self,features : Dict[Text,tf.Tensor],) -> tf.Tensor:

    with tf.GradientTape() as tape:
      user = self.query_model(features["user_id"])
      movie = self.candidate_model(features["movie_title"])
      loss = self.task(user,movie)
      reg_loss = sum(self.losses)
      total = reg_loss + loss

    gradients = tape.gradient(total,self.trainable_variables)
    self.optimizer.apply_gradients(zip(gradients,self.trainable_variables))

    metrics = {metric.name : metric.result() for metric in self.metrics}
    metrics["loss"] = loss
    metrics["regularization_loss"] = reg_loss
    metrics["total_loss"] = total
    return metrics

  def test_step(self,features : Dict[Text,tf.Tensor],) -> tf.Tensor:

    user = self.query_model(features["user_id"])
    movie = self.candidate_model(features["movie_title"])
    loss = self.task(user,movie)
    reg_loss = sum(self.losses)
    total = reg_loss + loss


    metrics = {metric.name : metric.result() for metric in self.metrics}
    metrics["loss"] = loss
    metrics["regularization_loss"] = reg_loss
    metrics["total_loss"] = total
    return metrics

class Rank(tf.keras.Model):
  def __init__(self,):
    super().__init__()
    dim = 32
    self.user_embeds = tf.keras.Sequential([
      tf.keras.layers.StringLookup(
        vocabulary=uniq_id, mask_token=None),
      tf.keras.layers.Embedding(len(uniq_id) + 1, embedding_dimension)
    ])
    self.movie_embeds =  tf.keras.Sequential([
      tf.keras.layers.StringLookup(
        vocabulary=uniq_titles, mask_token=None),
      tf.keras.layers.Embedding(len(uniq_titles) + 1, embedding_dimension)
    ])
    self.ratings = tf.keras.Sequential([
      tf.keras.layers.Dense(256, activation="relu"),
      tf.keras.layers.Dense(64, activation="relu"),
      tf.keras.layers.Dense(1)
  ])
  def call(self,args):
    user,movie = args 
    user_embed = self.user_embeds(user)
    movie_embed =self.movie_embeds(movie)
    return self.ratings(tf.concat([user_embed,movie_embed],axis=1))
  
class MovielensModel(tfrs.models.Model):
  def __init__(self):
    super().__init__()
    self.ranking_model: tf.keras.Model = Rank()
    self.task = tfrs.tasks.Ranking(
        loss = tf.keras.losses.MeanSquaredError(),
        metrics = [tf.keras.metrics.RootMeanSquaredError()]
    )
  def call(self, features: Dict[str, tf.Tensor]) -> tf.Tensor:
    return self.ranking_model(
        (features["user_id"], features["movie_title"]))
  def compute_loss(self, features: Dict[Text, tf.Tensor], training=False) -> tf.Tensor:
    labels = features.pop("user_rating")
    predic = self(features)
    return self.task(labels=labels,predictions=predic)






cached_train = train.shuffle(100_000).batch(8192).cache()
cached_test = test.batch(4096).cache()


ranker = MovielensModel()
ranker.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=0.1))
ranker.fit(cached_train, epochs=3)




model = Model(query_model,candidate_model)
model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate=.1))

model.fit(cached_train,epochs=3)

model.evaluate(cached_test, return_dict=True)
