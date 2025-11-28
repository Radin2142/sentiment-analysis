from transformers import pipeline

pipe = pipeline("sentiment-analysis")

def predict_sentiment_transformer(text):
    result = pipe(text)[0]
    return result["label"], result["score"]


if __name__ == "__main__":
    label, score = predict_sentiment_transformer("I love this movie!")
    print("Label:", label, "| Score:", score)
