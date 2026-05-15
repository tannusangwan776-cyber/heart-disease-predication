from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the saved model and scaler
model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return "<h1>Server is Working!</h1>"
@app.route('/predict', methods=['POST'])
def predict():
    # Collect input from the form
    features = [float(x) for x in request.form.values()]
    final_features = [np.array(features)]
    
    # Scale the inputs just like we did during training
    final_features_scaled = scaler.transform(final_features)
    
    # Get prediction
    prediction = model.predict(final_features_scaled)
    
    output = "High Risk" if prediction[0] == 1 else "Low Risk"
    return render_template('index.html', prediction_text=f'Heart Disease Risk: {output}')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000,debug=True)