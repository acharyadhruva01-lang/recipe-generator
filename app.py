import pandas as pd
from flask import Flask, request, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("data/recipes.csv")
df['ingredients'] = df['ingredients'].astype(str)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['ingredients'])

app = Flask(__name__)

def recommend(user_input):
    user_vec = vectorizer.transform([user_input])
    similarity = cosine_similarity(user_vec, X)
    indices = similarity.argsort()[0][-5:][::-1]
    return df.iloc[indices]

@app.route("/", methods=["GET", "POST"])
def home():
    results = None
    if request.method == "POST":
        user_input = request.form["ingredients"]
        results = recommend(user_input)

    return render_template("index.html", results=results)

if __name__ == "__main__":
    app.run(debug=True)