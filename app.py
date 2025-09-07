
from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn import preprocessing
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load and preprocess data
training = pd.read_csv('Training.csv')
testing = pd.read_csv('Testing.csv')
cols = training.columns[:-1]
x = training[cols]
y = training['prognosis']

le = preprocessing.LabelEncoder()
le.fit(y)
y_encoded = le.transform(y)
clf = DecisionTreeClassifier().fit(x, y_encoded)
reduced_data = training.groupby(training['prognosis']).max()

# Load consultation data
doc_consult = pd.read_csv("doc_consult.csv")
risk_dict = dict(zip(doc_consult['Disease'], doc_consult['Risk']))

@app.route("/", methods=["GET", "POST"])
def index():
    symptoms = list(cols)
    result = None
    others = ""
    advice = ""
    chart_path = ""

    if request.method == "POST":
        selected = request.form.getlist("symptoms")
        input_vector = [1 if s in selected else 0 for s in symptoms]
        prediction_index = clf.predict([input_vector])[0]
        disease = le.inverse_transform([prediction_index])[0]
        result = disease

        # Get other symptoms for the disease
        red_cols = reduced_data.columns
        symptoms_given = red_cols[reduced_data.loc[disease].values.nonzero()]
        others = ', '.join(symptoms_given)

        # Doctor advice and chart
        risk = risk_dict.get(disease, 30)
        if risk > 50:
            advice = "You should consult a doctor as soon as possible."
            data1 = [risk, 0]
        else:
            advice = "You may consult a doctor."
            data1 = [0, risk]

        # Create and save chart
        chart_path = "risk_chart.png"
        plt.figure(figsize=(3, 4))
        plt.ylim([0, 100])
        plt.bar(['YES', 'NO'], data1, color='red')
        plt.ylabel('Risk')
        plt.title('Consult a Doctor')
        plt.tight_layout()
        plt.savefig(f"static/{chart_path}")
        plt.close()

    return render_template("index.html", symptoms=symptoms, result=result, others=others, advice=advice, chart_path=chart_path)

if __name__ == "__main__":
    app.run(debug=True)
