import pandas as pd
import numpy as np
import joblib
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import os
from pathlib import Path

# --- 1. ML Model Training and Persistence (The Learning Ability) ---

# NOTE: Removed 'thalach' from features, as diagnostics showed it was entirely missing/corrupted (920 NaNs).
FEATURE_COLS = ['age', 'sex', 'chol', 'oldpeak']
# The ML model will attempt to find a target column from this list:
POSSIBLE_TARGET_COLS = ['target', 'num', 'output', 'diagnosis']

ML_MODEL_PATH = 'cardio_ml_model.joblib'
SCALER_PATH = 'cardio_scaler.joblib'
DATA_FILE_NAME = 'heart_disease_data.csv'


def train_and_save_model():
    """
    Trains the Logistic Regression model and saves both the model and the scaler.
    Includes data cleaning steps to handle strings, missing values, and ensures
    all feature columns are numeric before scaling/training.
    """
    # 1. Get the directory of the currently running script
    script_dir = Path(__file__).resolve().parent
    # 2. Construct the full path to the CSV file
    data_file_path = script_dir / DATA_FILE_NAME

    try:
        print(f"Attempting to load data from: {data_file_path}")
        # 3. Load Data. Use na_values to handle common UCI missing value codes ('?')
        df = pd.read_csv(data_file_path, na_values=['?', ''])

        # --- DATA CLEANING AND PREPROCESSING ---
        print("Starting data cleaning and preprocessing...")

        # Diagnostic check for initial missing values
        initial_nan_count = df[FEATURE_COLS].isna().sum().sum()
        if initial_nan_count > 0:
            print(f"Initial missing values (NaN) detected across features: {initial_nan_count}")

        # 1. Strip whitespace from any object/string column.
        # Invisible whitespace is a common cause of numeric coercion failures.
        for col in FEATURE_COLS:
            if df[col].dtype == object:
                # Convert to string first to ensure .str accessor works, then strip, then convert back to allow further processing
                df[col] = df[col].astype(str).str.strip()

        # Explicitly handle the 'sex' column for string values ('Male'/'Female')
        if df['sex'].dtype == object:
            # Assuming 'Male' is 1 and 'Female' is 0, which is standard
            print(f"Detected categorical 'sex' column. Converting to 0/1.")
            df['sex'] = df['sex'].astype(str).str.lower().map({'male': 1, 'female': 0})

            # Drop any rows that couldn't be mapped (e.g., unexpected strings)
            df = df.dropna(subset=['sex'])

        # Final check: Convert all feature columns to numeric, and use errors='coerce'
        for col in FEATURE_COLS:
            # Coerce non-numeric values to NaN (this handles initial NaNs, mapping NaNs, and string NaNs)
            df[col] = pd.to_numeric(df[col], errors='coerce')

            # Now, drop any rows where coercion to numeric resulted in NaN in a feature column.
        rows_before_final_drop = len(df)

        # Calculate how many NaNs were generated/exist
        nan_counts_by_col = df[FEATURE_COLS].isna().sum()

        # Final drop of any rows where a feature is NaN (from initial load, sex mapping, or numeric coercion)
        df = df.dropna(subset=FEATURE_COLS)
        rows_after_final_drop = len(df)

        if rows_before_final_drop > rows_after_final_drop:
            dropped_count = rows_before_final_drop - rows_after_final_drop
            print(f"Dropped {dropped_count} row(s) with missing or non-numeric data.")
            print("Missing data breakdown (NaNs) before final drop:")
            # Only print columns that actually have missing data
            print(nan_counts_by_col[nan_counts_by_col > 0].to_string())

            # Check if we have any data left to train with
        if df.empty or len(df) < 2:
            raise ValueError(
                f"Dataset is empty or too small after cleaning. Only {len(df)} row(s) remaining. Cannot train model.")

        print(f"Training on {len(df)} cleaned row(s).")
        print("Data cleaning complete.")
        # --- END DATA CLEANING ---

        # --- Dynamic Target Column Selection for UCI data ---
        actual_target_col = next((col for col in POSSIBLE_TARGET_COLS if col in df.columns), None)

        if actual_target_col is None:
            raise ValueError(
                f"Dataset is missing a required target column. Expected one of: {POSSIBLE_TARGET_COLS}. "
                "Please rename the diagnosis column in your CSV to one of these or check your file headers."
            )

        # Check if the target column is multi-class (0-4), common in UCI data, and convert it to binary (0 or 1)
        if df[actual_target_col].max() > 1:
            print(
                f"⚠️ Target column '{actual_target_col}' is multi-class (max value > 1). Converting to binary (1 if disease present, 0 otherwise).")
            # Any value > 0 means heart disease is present
            df['target_binary'] = df[actual_target_col].apply(lambda x: 1 if x > 0 else 0)
            actual_target_col = 'target_binary'
        else:
            print(f"✅ Target column identified as '{actual_target_col}'.")
        # ----------------------------------------------------

        # Select features
        X = df[FEATURE_COLS]
        y = df[actual_target_col]  # Use the dynamically found (or created binary) column

        # 4. Scale Features (Crucial for Logistic Regression)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 5. Train Model
        model = LogisticRegression(solver='liblinear', random_state=42)
        model.fit(X_scaled, y)

        # 6. Save Model and Scaler in the script's directory
        joblib.dump(model, script_dir / ML_MODEL_PATH)
        joblib.dump(scaler, script_dir / SCALER_PATH)

        print("\n✅ ML Model and Scaler trained and saved successfully.")

    except FileNotFoundError:
        print(
            f"\n❌ Error: '{DATA_FILE_NAME}' not found."
            f"\n\n*** ACTION REQUIRED ***"
            f"\n1. Rename the file *exactly* to: '{DATA_FILE_NAME}'"
            f"\n2. Place this file in the following folder:"
            f"\n   {script_dir}"
            f"\n\nIf the file is already there, double-check the spelling and capitalization."
        )
        return False
    except KeyError as e:
        print(f"\n❌ Error: Feature column {e} not found in the dataset. Check FEATURE_COLS: {FEATURE_COLS}")
        return False
    except ValueError as e:
        # Catch the custom ValueErrors raised during data processing
        print(f"\n❌ Training Error: {e}")
        return False
    except Exception as e:
        print(f"\n❌ An unexpected error occurred during training: {e}")
        return False
    return True


# --- 2. Fuzzy Logic for Symptom Assessment (The Expert System Rules) ---

# Define Linguistic Variables
# Input: Chest Pain Severity (Scale 0-10)
pain_severity = ctrl.Antecedent(np.arange(0, 11, 1), 'pain_severity')
# Output: Symptom Risk Factor (Scale 0-1) - This factor multiplies the ML risk.
symptom_risk_factor = ctrl.Consequent(np.arange(0, 1.01, 0.01), 'symptom_risk_factor')

# Define Membership Functions (Triangular for simplicity)
pain_severity['mild'] = fuzz.trimf(pain_severity.universe, [0, 0, 4])
pain_severity['moderate'] = fuzz.trimf(pain_severity.universe, [2, 5, 8])
pain_severity['severe'] = fuzz.trimf(pain_severity.universe, [6, 10, 10])

symptom_risk_factor['low'] = fuzz.trimf(symptom_risk_factor.universe, [0, 0, 0.4])
symptom_risk_factor['medium'] = fuzz.trimf(symptom_risk_factor.universe, [0.2, 0.5, 0.8])
symptom_risk_factor['high'] = fuzz.trimf(symptom_risk_factor.universe, [0.6, 1.0, 1.0])

# Define Fuzzy Rules (Expert Knowledge)
rule1 = ctrl.Rule(pain_severity['mild'], symptom_risk_factor['low'])
rule2 = ctrl.Rule(pain_severity['moderate'], symptom_risk_factor['medium'])
rule3 = ctrl.Rule(pain_severity['severe'], symptom_risk_factor['high'])
# Rule for ambiguity: If moderate AND severe overlap (pain score 6-7), it leans towards high risk
rule4 = ctrl.Rule(pain_severity['moderate'] | pain_severity['severe'], symptom_risk_factor['high'])

# Create Control System
cardio_ctrl = ctrl.ControlSystem([rule1, rule2, rule3, rule4])
cardio_simulation = ctrl.ControlSystemSimulation(cardio_ctrl)


def calculate_fuzzy_risk(pain_score):
    """Calculates the symptom risk factor (0 to 1) based on fuzzy input."""
    if not (0 <= pain_score <= 10):
        # We will clip the input rather than raising an error for GUI robustness
        pain_score = max(0, min(10, pain_score))

    try:
        cardio_simulation.input['pain_severity'] = pain_score
        cardio_simulation.compute()
        # Defuzzification: Centroid method to get a crisp output value
        return cardio_simulation.output['symptom_risk_factor']
    except Exception as e:
        print(f"Fuzzy calculation failed: {e}. Returning default risk factor 0.5.")
        return 0.5


# --- 3. GUI Application (The Expert System Interface) ---

RISK_THRESHOLD_HIGH = 0.20  # ML Risk Probability > 20%
RISK_THRESHOLD_MEDIUM = 0.10  # ML Risk Probability > 10%
ML_FEATURES = FEATURE_COLS


class CardioCareAI:
    def __init__(self, master):
        self.master = master
        master.title("CardioCare AI: Preliminary Risk Assessor")
        self.script_dir = Path(__file__).resolve().parent

        # 1. Load ML Model and Scaler
        if not self._load_model_and_scaler():
            # If loading fails, destroy the window and exit gracefully
            master.after(100, master.destroy)
            return

        # 2. Setup GUI
        self.create_widgets()

    def _load_model_and_scaler(self):
        try:
            self.model = joblib.load(self.script_dir / ML_MODEL_PATH)
            self.scaler = joblib.load(self.script_dir / SCALER_PATH)
            return True
        except FileNotFoundError:
            messagebox.showerror("Error",
                                 f"ML model files or scaler not found. Please run the script once *successfully* to generate '{ML_MODEL_PATH}' and '{SCALER_PATH}'.")
            return False
        except Exception as e:
            messagebox.showerror("System Error", f"Failed to load model/scaler: {e}")
            return False

    def create_widgets(self):
        # Input Frame
        input_frame = ttk.LabelFrame(self.master, text="Patient Data Input")
        input_frame.pack(padx=10, pady=10, fill="x")

        # Input Fields (Mapping to ML_FEATURES and Fuzzy Input)
        self.inputs = {}
        fields = [
            ("Age (Years):", 'age'),
            ("Sex (1=Male, 0=Female):", 'sex'),
            ("Cholesterol (mg/dL):", 'chol'),
            # Removed 'thalach' from the list of inputs
            ("ST Depression (oldpeak):", 'oldpeak'),
            ("Chest Pain Severity (0-10):", 'pain_score')  # Fuzzy Input
        ]

        for i, (label_text, key) in enumerate(fields):
            label = ttk.Label(input_frame, text=label_text)
            label.grid(row=i, column=0, padx=5, pady=5, sticky="w")

            entry = ttk.Entry(input_frame)
            entry.grid(row=i, column=1, padx=5, pady=5, sticky="ew")
            self.inputs[key] = entry

        # Red Flag Checkbox (Rule-Based Input)
        self.red_flag_var = tk.BooleanVar()
        red_flag_check = ttk.Checkbutton(input_frame,
                                         text="Acute Symptoms (e.g., Severe, sudden chest pain or acute shortness of breath)",
                                         variable=self.red_flag_var)
        red_flag_check.grid(row=len(fields), column=0, columnspan=2, padx=5, pady=10, sticky="w")

        # Calculate Button
        calc_button = ttk.Button(self.master, text="Calculate Risk & Recommend", command=self.run_inference)
        calc_button.pack(pady=10)

        # Output Frame
        output_frame = ttk.LabelFrame(self.master, text="Assessment Result")
        output_frame.pack(padx=10, pady=10, fill="both", expand=True)

        self.result_text = scrolledtext.ScrolledText(output_frame, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.result_text.pack(padx=5, pady=5, fill="both", expand=True)

    # --- INFERENCE ENGINE (Intelligent Reasoning & Combination) ---
    def run_inference(self):
        try:
            # 1. Collect Data & Validate
            # Safely convert inputs to float
            data = {}
            for k, v in self.inputs.items():
                try:
                    data[k] = float(v.get())
                except ValueError:
                    raise ValueError(f"Input for '{k}' must be a number.")

            # 2. Rule-Based Pre-Check (Immediate Red Flags)
            if self.red_flag_var.get():
                self.display_result("🚨 EMERGENCY WARNING (RULE-BASED OVERRIDE)",
                                    "Based on the reported acute symptoms, immediate medical attention is **REQUIRED**. Please contact emergency services or consult a doctor NOW. This overrides all other risk calculations.")
                return

            # 3. Fuzzy Logic for Uncertainty (Symptom Risk Factor)
            pain_score = data['pain_score']
            fuzzy_risk_factor = calculate_fuzzy_risk(pain_score)
            data.pop('pain_score')  # Remove fuzzy input before ML step

            # 4. Machine Learning Prediction (Learning Ability)
            # Order features for the ML model
            ml_input = np.array([[data[f] for f in ML_FEATURES]])
            ml_input_scaled = self.scaler.transform(ml_input)

            # Get the probability of disease (Target=1)
            ml_risk_prob = self.model.predict_proba(ml_input_scaled)[0, 1]

            # 5. Combined Risk Calculation
            # The fuzzy risk factor boosts the ML risk based on current, uncertain symptoms.
            # We use a dampening factor (0.5) to ensure fuzzy logic doesn't wildly exaggerate a low ML risk.
            combined_risk_score = ml_risk_prob * (1 + fuzzy_risk_factor * 0.5)

            # 6. Final Decision Making & Recommendation (Forward Chaining)
            recommendation, color = self._get_recommendation(ml_risk_prob, combined_risk_score)

            # 7. Display Results
            ml_prob_percent = f"{ml_risk_prob * 100:.1f}%"
            fuzzy_factor_print = f"{fuzzy_risk_factor:.2f}"

            details = (
                f"**ML-Predicted Risk (Long-Term/Baseline):** {ml_prob_percent}\n"
                f"**Symptom Uncertainty Factor (Fuzzy Logic):** {fuzzy_factor_print} (0.00 = Low, 1.00 = High)\n"
                f"(Pain Score {pain_score}/10 used to calculate Factor)\n"
                "--------------------------------------------------\n"
                f"**FINAL RECOMMENDATION:** {recommendation}"
            )
            self.display_result(f"Assessment Complete: {color}", details)

        except ValueError as ve:
            messagebox.showerror("Input Error", str(ve))
        except Exception as e:
            messagebox.showerror("System Error", f"An unexpected error occurred during inference: {e}")

    def _get_recommendation(self, ml_prob, combined_score):
        """Rule-based decision logic."""
        if combined_score > RISK_THRESHOLD_HIGH * 1.5:
            return "⚠️ CRITICAL RISK: Consult a cardiologist immediately. Your combined risk (long-term + acute symptoms) is very high.", "Red"
        elif combined_score > RISK_THRESHOLD_HIGH:
            return "🔥 HIGH RISK: Schedule an urgent appointment with your GP/Physician for a full workup.", "Orange"
        elif ml_prob > RISK_THRESHOLD_MEDIUM:
            return "🟡 MODERATE RISK: Consult your doctor within the next few weeks for preventative screening and lifestyle counseling.", "Yellow"
        else:
            return "✅ LOW RISK: Maintain a healthy lifestyle and schedule routine annual check-ups. Risk factors are currently managed.", "Green"

    def display_result(self, title, details):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"{title}\n\n", "header")
        self.result_text.insert(tk.END, details)
        self.result_text.config(state=tk.DISABLED)


# --- RUNTIME EXECUTION ---
if __name__ == '__main__':
    # 1. Train model first. If successful, proceed to run the GUI.
    if train_and_save_model():
        print("\nStarting GUI application...")
        root = tk.Tk()
        # Optional: Basic style for better presentation
        style = ttk.Style(root)
        style.configure("header.TText", font=('Arial', 12, 'bold'))
        # Ensure the model is loaded before running the app
        app = CardioCareAI(root)
        root.mainloop()
