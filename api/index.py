from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

# When run via gunicorn as `api.index:app`, Flask's root path defaults to
# the api/ directory. Explicitly point templates and static to repo root.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

app = Flask(
    __name__,
    template_folder=os.path.join(ROOT_DIR, 'templates'),
    static_folder=os.path.join(ROOT_DIR, 'static'),
)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY', 'dev-secret-key')

model_path = os.path.join(ROOT_DIR, 'ML_model', 'best_heart_disease_model.pkl')
model = joblib.load(model_path)

# Groq client — only initialised if key is set
_groq_client = None
_groq_model  = None

PREFERRED_MODELS = [
    'llama-3.3-70b-versatile',
    'llama-3.1-8b-instant',
    'gemma2-9b-it',
    'mixtral-8x7b-32768',
]

def _get_groq():
    global _groq_client, _groq_model
    api_key = os.environ.get('GROQ_API_KEY', '').strip()
    if not api_key:
        return None, None
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=api_key)
    if _groq_model is None:
        try:
            available = {m.id for m in _groq_client.models.list().data}
            for m in PREFERRED_MODELS:
                if m in available:
                    _groq_model = m
                    break
            if not _groq_model and available:
                skip = {'whisper', 'guard', 'orpheus', 'safeguard'}
                chat = [m for m in available if not any(s in m for s in skip)]
                if chat:
                    _groq_model = chat[0]
        except Exception:
            _groq_model = PREFERRED_MODELS[0]
    return _groq_client, _groq_model


# Human-readable labels for the AI prompt
_CHEST_PAIN = {
    'ASY': 'Asymptomatic — no chest pain',
    'ATA': 'Atypical Angina — mild, non-classic chest pain',
    'NAP': 'Non-Anginal Pain — chest pain unrelated to the heart',
    'TA':  'Typical Angina — classic crushing chest pain',
}
_ST_SLOPE = {
    'Up':   'Upsloping (generally healthy sign)',
    'Flat': 'Flat (borderline)',
    'Down': 'Downsloping (concerning sign)',
}


def _build_input(form):
    """Build a one-row DataFrame from POST form data, matching the model's training columns."""
    return pd.DataFrame([{
        'Sex':            form['Sex'],
        'ChestPainType':  form['ChestPainType'],
        'RestingBP':      float(form['RestingBP']),
        'Cholesterol':    float(form['Cholesterol']),
        'FastingBS':      int(form['FastingBS']),
        'MaxHR':          float(form['MaxHR']),
        'ExerciseAngina': form['ExerciseAngina'],
        'Oldpeak':        float(form['Oldpeak']),
        'ST_Slope':       form['ST_Slope'],
    }])


def _get_explanation(form, prediction, prob_yes):
    """Call Groq to generate a plain-English explanation of the result. Returns None on failure."""
    client, model = _get_groq()
    if not client or not model:
        return None
    try:
        prompt = f"""A patient's heart disease risk assessment:

• Sex: {"Male" if form['Sex'] == 'M' else "Female"}
• Chest Pain Type: {_CHEST_PAIN.get(form['ChestPainType'], form['ChestPainType'])}
• Resting Blood Pressure: {form['RestingBP']} mmHg  (normal: 90-120)
• Cholesterol: {form['Cholesterol']} mg/dL  (normal: <200)
• Fasting Blood Sugar >120 mg/dL: {"Yes" if form['FastingBS'] == '1' else "No"}
• Maximum Heart Rate: {form['MaxHR']} bpm
• Exercise-Induced Angina: {"Yes" if form['ExerciseAngina'] == 'Y' else "No"}
• ST Depression (Oldpeak): {form['Oldpeak']}  (normal: 0)
• ST Slope: {_ST_SLOPE.get(form['ST_Slope'], form['ST_Slope'])}

Predicted heart disease probability: {prob_yes * 100:.1f}%
Result: {"HIGH RISK" if prediction else "LOW RISK"}

In 2-3 clear sentences, explain which specific values from this profile are most responsible for this result and why. Use plain English a non-medical person can understand. Be specific about which numbers are notable. Do not give medical advice or recommend treatments."""

        response = client.chat.completions.create(
            model=model,
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=200,
            temperature=0.4,
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/diseases")
def diseases():
    return render_template("diseases.html")


@app.route("/model_info")
def model_info():
    return render_template("model.html")


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            input_df        = _build_input(request.form)
            prediction      = int(model.predict(input_df)[0])
            probs           = model.predict_proba(input_df)[0]
            probability_no  = float(probs[0])
            probability_yes = float(probs[1])
            explanation     = _get_explanation(request.form, prediction, probability_yes)

            return render_template(
                'result.html',
                prediction_text=prediction,
                prob_no=probability_no,
                prob_yes=probability_yes,
                explanation=explanation,
            )
        except Exception as e:
            return f"Error: {e}"

    return render_template('predict.html')


if __name__ == "__main__":
    app.run(debug=True)
