import io
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from sklearn.datasets import load_iris

app = FastAPI()

model = joblib.load('model.joblib')
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = [iris.target_names[i] for i in iris.target]

@app.get("/")
def home():
    return {"message": "ML Model & Plotting API is live!"}

@app.get("/predict")
def predict(sl: float, sw: float, pl: float, pw: float):
    prediction = model.predict([[sl, sw, pl, pw]])
    label = iris.target_names[int(prediction[0])]
    return {"class_id": int(prediction[0]), "species": label}

@app.get("/visualize")
def visualize(sl: float, sw: float):
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x="sepal length (cm)", y="sepal width (cm)", hue="species", palette="viridis")
    
    plt.scatter(sl, sw, color='red', marker='X', s=200, label='Your Input')
    plt.title(f"Input Point ({sl}, {sw}) vs. Iris Dataset")
    plt.legend()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    
    return StreamingResponse(buf, media_type="image/png")
