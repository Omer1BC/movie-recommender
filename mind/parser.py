import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow as tf

class Parser:
    def __init__(self,path,field_delim="\t"):
        def decode(line):
            impression_id, user_id, time, history, impressions = tf.io.decode_csv(
                line,
                record_defaults=["", "", "", "null", ""],
                field_delim=field_delim
            )
            # spliting history dedicated to execution time
            return ({"impression_id": impression_id,"user_id": user_id, "time": time, "history": history,"impressions": impressions})
        self.rows  = tf.data.TextLineDataset(path).map(decode) 
    
    def process(self):
        def explode(row):
            impression_id, user_id, time, history, impressions = row["impression_id"], row["user_id"],row["time"],row["history"],row["impressions"]
            items = tf.strings.split(impressions, " ")  
            n = tf.size(items)
            return tf.data.Dataset.from_tensor_slices({"impression_id": tf.fill([n],impression_id),"user_id": tf.fill([n],user_id), "time": tf.fill([n],time), "history" : tf.fill([n],history),"impressions": items,})

        def split_impression_label(row):
            impressions = row["impressions"]
            N = tf.strings.length(impressions)
            label, impression = tf.strings.substr(impressions,N-1,1),tf.strings.substr(impressions,0,N-2)
            return {
                "impression_id": row["impression_id"],
                "user_id": row["user_id"],
                "time": row["time"],
                "history": row["history"],
                "impression": impression,
                "label": tf.strings.to_number(label, tf.int32),
            }
        self.examples = self.rows.flat_map(explode).map(split_impression_label)
        return self.examples

