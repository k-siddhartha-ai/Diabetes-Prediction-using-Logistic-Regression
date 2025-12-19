import numpy as np
import gradio as gr
from sklearn.linear_model import LogisticRegression

fbs = np.array([[100], [110], [115], [120], [126], [130], [150]])
diabetis = np.array([0, 0, 0, 0, 1, 1, 1])

model = LogisticRegression(solver="liblinear")
model.fit(fbs, diabetis)

def predict_diabetes(value):
    value = float(value)
    prob = model.predict_proba([[value]])[0][1]

    if value >= 126:
        result = "Diabetes"
    else:
        result = "No Diabetes"

    return result, round(prob, 3)

gr.Interface(
    fn=predict_diabetes,
    inputs=gr.Number(label="Fasting Blood Sugar"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Probability")
    ],
    title="Diabetes Prediction App",
    description="Educational demo only"
).launch()
