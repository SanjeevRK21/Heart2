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


def _build_input(form):
    """Build a one-row DataFrame from POST form data, matching the model's training columns."""
    return pd.DataFrame([{
        'Sex':            form['Sex'],              # 'M' or 'F'
        'ChestPainType':  form['ChestPainType'],    # 'ATA','NAP','ASY','TA'
        'RestingBP':      float(form['RestingBP']),
        'Cholesterol':    float(form['Cholesterol']),
        'FastingBS':      int(form['FastingBS']),
        'MaxHR':          float(form['MaxHR']),
        'ExerciseAngina': form['ExerciseAngina'],   # 'Y' or 'N'
        'Oldpeak':        float(form['Oldpeak']),
        'ST_Slope':       form['ST_Slope'],         # 'Up','Flat','Down'
    }])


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
            input_df       = _build_input(request.form)
            prediction     = int(model.predict(input_df)[0])
            probs          = model.predict_proba(input_df)[0]
            probability_no  = float(probs[0])
            probability_yes = float(probs[1])

            return render_template(
                'result.html',
                prediction_text=prediction,
                prob_no=probability_no,
                prob_yes=probability_yes
            )
        except Exception as e:
            return f"Error: {e}"

    return render_template('predict.html')



if __name__ == "__main__":
    app.run(debug=True)
