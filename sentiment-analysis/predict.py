import argparse
from src.predict_lstm import predict_review
from src.transformer_inference import predict_sentiment_transformer


def main():
    parser = argparse.ArgumentParser(
        description="Sentiment Analysis CLI Tool"
    )

    parser.add_argument(
        "text",
        type=str,
        help="Input text to analyze"
    )

    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        choices=["lstm", "transformer"],
        help="Choose which model to use (default: lstm)"
    )

    args = parser.parse_args()

    # ----- LSTM MODEL -----
    if args.model == "lstm":
        sentiment, score = predict_review(args.text)
        print("\n🔍 Using LSTM Model")
        print("---------------------")
        print(f"Sentiment: {sentiment}")
        print(f"Confidence: {score:.4f}")

    # ----- TRANSFORMER MODEL -----
    else:
        label, score = predict_sentiment_transformer(args.text)
        print("\n🤖 Using Transformer Model (HuggingFace)")
        print("-----------------------------------------")
        print(f"Sentiment: {label}")
        print(f"Confidence: {score:.4f}")


if __name__ == "__main__":
    main()
