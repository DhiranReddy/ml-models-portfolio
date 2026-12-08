"""SMS spam filter: TF-IDF (word + char n-grams) -> logistic regression."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from common.tabular import fetch, run

# UCI SMS Spam Collection (Almeida & Hidalgo, 2011), tab-separated label/text mirror.
path = fetch(
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv",
    "sms.tsv",
    "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d",
)
df = pd.read_csv(path, sep="\t", names=["label", "text"])
# ~400 messages appear more than once; drop them so copies can't sit in both train and test.
df = df.drop_duplicates("text")
X, y = df[["text"]], (df.label == "spam").astype(int)

features = ColumnTransformer([
    ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True), "text"),
])
model = make_pipeline(features, LogisticRegression(C=10, class_weight="balanced", max_iter=2000))

run("spam", X, y, model, "classification", labels=["ham", "spam"],
    notes="2011 UK SMS messages; modern spam (links, crypto, delivery scams) is under-represented.")
