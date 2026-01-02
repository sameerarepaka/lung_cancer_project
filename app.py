from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
model = pickle.load(open("lung_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Function to convert input to float or 0/1
def convert_input(value):
    value = value.strip().lower()
    if value in ['yes', '1']:
        return 1
    elif value in ['no', '0']:
        return 0
    else:
        try:
            return float(value)
        except ValueError:
            return 0  # fallback if invalid

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    # Convert form values using convert_input
    features = [convert_input(x) for x in request.form.values()]
    
    # Scale features
    final_features = scaler.transform([features])
    
    # Predict
    prediction = model.predict(final_features)
    output = "Cancer Detected" if prediction[0] == 1 else "No Cancer Detected"
    
    return render_template("index.html", prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)
