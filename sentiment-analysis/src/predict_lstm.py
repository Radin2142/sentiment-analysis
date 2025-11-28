import pickle
import re
import keras
from keras.preprocessing.sequence import pad_sequences


from src.preprocessing import preprocess


max_len = 250

# Load tokenizer
with open("models/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# Load model
model = keras.models.load_model("models/model.h5")

def predict_review(text):

    processed = preprocess(text)

    seq = tokenizer.texts_to_sequences([processed])
    pad = pad_sequences(seq, maxlen=max_len, padding='post')

    pred = model.predict(pad)[0][0]

    sentiment = "Positive" if pred >= 0.5 else "Negative"

    return sentiment, float(pred)


# Example
if __name__ == "__main__":
    text = "I didn't like the movie, it was boring."
    sentiment, score = predict_review(text)
    print("Sentiment:", sentiment)
    print("Score:", score)
