import re
import nltk
import contractions
from bs4 import BeautifulSoup
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

lemmatizer = WordNetLemmatizer()

# Convert POS tag from nltk format to WordNet format
def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

# Full preprocessing pipeline
def preprocess(text):
    # Lowercase text
    text = text.lower()

    # Remove HTML tags
    text = BeautifulSoup(text, 'html.parser').get_text()

    # Expand contractions
    text = contractions.fix(text)

    # Lemmatization
    tokens = nltk.word_tokenize(text)
    tagged = nltk.pos_tag(tokens)
    lemmas = [lemmatizer.lemmatize(word, get_wordnet_pos(tag)) for word, tag in tagged]
    text = " ".join(lemmas)

    # Remove punctuation
    text = re.sub(r"[^\w\s]", "", text)

    return text
