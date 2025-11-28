# 🎬 Sentiment Analysis with LSTM and Transformers

This project provides a complete sentiment analysis system using **two models**:

1. **Bidirectional LSTM (Keras / TensorFlow)**  
2. **Transformer-based model (HuggingFace Pipeline)**  

It includes preprocessing, training scripts, a prediction module, and a **CLI tool** for running sentiment analysis directly from the terminal.

---

## 📌 Features

✔ Clean and reusable preprocessing pipeline  
✔ Bidirectional LSTM model for sentiment classification  
✔ Transformer model for high-accuracy inference  
✔ Ready-to-run command-line interface (`predict.py`)  
✔ Modular project structure (production-like)  
✔ Fully documented and easy to extend  

---

## 📁 Project Structure

sentiment-analysis/
│
├── predict.py
├── README.md
├── requirements.txt
│
├── src/
│ ├── preprocessing.py
│ ├── train_lstm.py
│ ├── predict_lstm.py
│ └── transformer_inference.py
│
├── models/
│ ├── model.h5
│ ├── tokenizer.pkl
│ └── review_col.pkl ← (optional) preprocessed reviews used to speed up preprocessing
│
├── data/
│ └── README.md
│
└── notebooks/
 └── NlpforGIthub.ipynb


---

## 📦 Installation

Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate    # Linux / Mac
venv\Scripts\activate       # Windows
Install dependencies:

bash
Copy code
pip install -r requirements.txt
📥 Dataset
The dataset is not included due to size limits (63 MB).

Download the IMDB dataset from:

🔗 https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Then place:

mathematica
Copy code
IMDB Dataset.csv
inside the data/ folder.

More details inside data/README.md.

🧠 Training the LSTM Model
Run the training script:

bash
Copy code
python src/train_lstm.py
This will:

preprocess all data

train the BiLSTM model

save:

models/model.h5

models/tokenizer.pkl

🚀 Command-Line Usage (CLI)
You can run sentiment analysis from the terminal using:

🔹 1) LSTM Model (default)
bash
Copy code
python predict.py "This movie was amazing!"

🔹 2) Transformer Model
bash
Copy code
python predict.py "This movie was amazing!" --model transformer
🧪 Example Output
LSTM:
markdown
Copy code
🔍 Using LSTM Model
---------------------
Sentiment: Positive
Confidence: 0.9821
Transformer:
markdown
Copy code
🤖 Using Transformer Model (HuggingFace)
-----------------------------------------
Sentiment: POSITIVE
Confidence: 0.9991
🧩 Preprocessing Steps
✔ Lowercasing
✔ HTML removal
✔ Contraction expansion
✔ POS-aware lemmatization
✔ Punctuation removal
✔ Tokenization (Keras)
✔ Sequence padding

Defined in:

bash
Copy code
src/preprocessing.py
🛠 Technologies Used
TensorFlow / Keras

Transformers (HuggingFace)

Torch

BeautifulSoup

NLTK

Scikit-learn

Pandas / NumPy

📜 License
This project is open-source and free to use for learning and research.

👨‍💻 Author
Radin Jalilzadeh
AI / Machine Learning Engineer

Feel free to reach out or contribute via pull request!