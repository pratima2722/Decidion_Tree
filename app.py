from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained Decision Tree model
MODEL_PATH = "decision_model.pkl"

if os.path.exists(MODEL_PATH):
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
else:
    model = None
    print(f"Warning: {MODEL_PATH} not found. Please place it in the same directory.")

@app.route("/", list=["GET", "POST"])
def index():
    prediction_text = None
    prediction_class = None
    
    if request.method == "POST":
        if model is None:
            return render_template("index.html", error="Model file missing on server.")
            
        try:
            # Extract features from form
            age = float(request.form.get("Age"))
            gender = float(request.form.get("Gender"))
            region = float(request.form.get("Region"))
            occupation = float(request.form.get("Occupation"))
            income = float(request.form.get("Income"))
            
            # Prepare features for prediction
            features = np.array([[age, gender, region, occupation, income]])
            
            # Make prediction
            prediction = model.predict(features)[0]
            
            # Format the output result
            prediction_class = str(prediction).strip().lower()
            if prediction_class == "yes":
                prediction_text = "🎉 Result: YES"
            else:
                prediction_text = "❌ Result: NO"
                
        except Exception as e:
            prediction_text = f"Error processing input: {str(e)}"
            prediction_class = "error"

    return render_template("index.html", prediction_text=prediction_text, prediction_class=prediction_class)

if __name__ == "__main__":
    app.run(debug=True)
