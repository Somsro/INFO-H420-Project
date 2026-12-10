import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from codecarbon import EmissionsTracker
import requests

AGE_THRESHOLD = 37 #If age >= 37, then age_bin feature will be 1, else 0
#It was given by seek_best_age_threshold function.

CUTTING_SEED = 43 #Used to seperate dataset into training, validation and test.

MISSING_COLUMNS = ["workclass", "occupation", "native-country"] #Columns with missing values

N_ESTIMATORS = 100 #Number of boosting rounds for the XGBoost model.
MAX_DEPTH = 6 #Maximum tree depth for the XGBoost model.
LEARNING_RATE = 0.1 #Learning rate (eta) for the XGBoost model.
NUM = ["education-num", "capital-gain", "capital-loss", "hours-per-week"] #Numerical features
CAT = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"] #Categorical features
BIN = ["age_bin"] #Binary features

N_loops = 100 # Number of loops to get average SCI score.
train_tracker = EmissionsTracker(measure_power_secs=0.1, save_to_file=False, log_level="error") # tracker for training emissions
inference_tracker = EmissionsTracker(measure_power_secs=0.1, save_to_file=False, log_level="error") # tracker for inference emissions

#Assumptions for SCI calculation
CARBON_INTENSITY_I = 160 #Grid carbon intensity I in gCO2eq/kWh (averages around 130–185 gCO₂eq/kWh in Belgium over a full year)
TOTAL_EMBODIED_EMISSIONS = 300000 #Total embodied emissions of the machine in gCO2eq (Assuming a laptop with 300 kgCO2eq embodied emissions, which is a reasonable estimate for a mid-range laptop)
HARDWARE_LIFETIME_YEARS = 5 #Expected hardware lifespan in years
RESOURCE_SHARE = 1 #Fraction of machine resources used (1 since n_jobs=-1 uses all cores)

def build_xgb_classifier(n_estimators=N_ESTIMATORS, max_depth=MAX_DEPTH, learning_rate=LEARNING_RATE):
    """
    Build an XGBoost classifier with the project default hyperparameters.
    """
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=CUTTING_SEED,
        eval_metric="logloss",
        n_jobs=-1,
    )

def binarize_age(df, age_threshold=AGE_THRESHOLD):
    """
    Binarize the age feature in the dataset based on the given threshold.
    """
    df = df.copy()
    df["age_bin"] = (df["age"] >= age_threshold).astype(int)
    return df

def load_data(file_path, age_threshold=AGE_THRESHOLD):
    """
    Load the dataset from a CSV file.
    
    Parameters:
    - file_path: str, path to the CSV file
    
    Returns:
    - df: pandas DataFrame, loaded dataset
    """
    df = pd.read_csv(file_path, skipinitialspace=True, na_values="?")

    df["income"] = df["income"].str.strip().eq(">50K").astype(int) # Convert income to binary (0 if <= 50K, else 1).

    # Fill missing values (only found in workclass, occupation, and native-country) with "Unknown" and drop unnecessary columns
    df[MISSING_COLUMNS] = df[MISSING_COLUMNS].fillna("Unknown")

    df = df.drop(columns=["fnlwgt", "education"]) #Drop because they do not provide useful information on a person.
    df = binarize_age(df, age_threshold)
    return df


def split_data_60_20_20(df):
    """
    Split the dataset into training, validation, and test sets following a 60-20-20 split.

    Returns:
    - X_train: pandas DataFrame, training features
    - X_val: pandas DataFrame, validation features
    - X_test: pandas DataFrame, test features
    - y_train: pandas Series, training target variable
    - y_val: pandas Series, validation target variable
    - y_test: pandas Series, test target variable
    """
    X, y = df.drop(columns=["income"]), df["income"] #X = features, y = target variable (income)

    # 60% training set (X_train, y_train), rest 40% will be split into validation and test sets (X_val, y_val, X_test, y_test)
    X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, random_state=CUTTING_SEED, stratify=y) #stratify=y to make sure there is same % of income = 0 (or 1) in each set.
    X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, random_state=CUTTING_SEED, stratify=y_tmp)

    return X_train, X_val, X_test, y_train, y_val, y_test

def build_preprocessor(num=NUM, cat=CAT, bin=BIN):
    """
    Build a preprocessor for the dataset using ColumnTransformer.

    Parameters:
    - num: list of str, numerical features
    - cat: list of str, categorical features
    - bin: list of str, binary features

    Returns:
    - prep: ColumnTransformer, preprocessor for the dataset
    """
    prep = ColumnTransformer([("num", StandardScaler(), num), #Use standard scaler so high values (such as capital-gain) do not dominate the model.
                            ("cat", OneHotEncoder(handle_unknown="ignore"), cat), #Convert categorical features to 0 or 1
                            ("bin", "passthrough", bin)]) #age_binary is already 0 or 1, so we pass through.
    
    return prep

def train_model(X_train, y_train, num=NUM, cat=CAT, bin=BIN):
    """
    Train a classifier given the training data.

    Parameters:
    - X_train: pandas DataFrame, training features
    - y_train: pandas Series, training target variable
    - (opt) num: list of str, numerical features
    - (opt) cat: list of str, categorical features
    - (opt) bin: list of str, binary features

    Returns:
    - clf: trained classifier
    - E_train_mean: float, average energy consumed during training (kWh)
    - train_time_mean: float, average training time (seconds)
    """
    train_tracker.start() # Start tracking emissions for training

    prep = build_preprocessor(num, cat, bin)
    for i in range(N_loops):
        clf = Pipeline([("prep", prep), ("model", build_xgb_classifier())])
        clf.fit(X_train, y_train)
    train_tracker.stop() # Stop tracking emissions for training

    E_train_mean = train_tracker.final_emissions_data.energy_consumed / N_loops
    train_time_mean = train_tracker.final_emissions_data.duration / N_loops
    print(f"Average energy consumed during training: {E_train_mean:.4e} kWh")
    print(f"Average training time: {train_time_mean:.4f} seconds")
    return clf, E_train_mean, train_time_mean

def predict(clf, X):
    """
    Predict the income for the given dataset using the trained classifier.

    Parameters:
    - clf: trained classifier
    - X: pandas DataFrame, features for prediction

    Returns:
    - y_pred: array-like, predicted labels
    - E_inference_mean: float, average energy consumed during inference (kWh)
    - inference_time_mean: float, average inference time (seconds)
    """
    inference_tracker.start() # Start tracking emissions for inference
    for i in range(N_loops):
        y_pred = clf.predict(X)
    inference_tracker.stop() # Stop tracking emissions for inference

    E_inference_mean = inference_tracker.final_emissions_data.energy_consumed / N_loops
    inference_time_mean = inference_tracker.final_emissions_data.duration / N_loops
    print(f"Average energy consumed during inference: {E_inference_mean:.4e} kWh")
    print(f"Average inference time: {inference_time_mean:.4f} seconds")

    return y_pred, E_inference_mean, inference_time_mean

def calculate_SCI(energy_mean, time_mean, R, I=CARBON_INTENSITY_I, total_embodied_emissions=TOTAL_EMBODIED_EMISSIONS, lifetime_years=HARDWARE_LIFETIME_YEARS, resource_share=RESOURCE_SHARE):
    """
    Calculate the Software Carbon Intensity (SCI) score: SCI = ((E * I) + M) / R.

    Parameters:
    - energy_mean: float, average energy consumed (kWh)
    - time_mean: float, average execution duration (seconds)
    - R: float, functional unit (e.g., 1 training run or number of 1,000-prediction batches)
    - I: float, grid carbon intensity (gCO2eq/kWh)
    - total_embodied_emissions: float, total embodied emissions of the hardware (gCO2eq)
    - lifetime_years: float, expected hardware lifespan (years)
    - resource_share: float, fraction of hardware resources used (0 to 1)

    Returns:
    - SCI: float, Software Carbon Intensity score (gCO2eq per R)
    """
    lifetime_seconds = lifetime_years * 365.25 * 24 * 3600 #Convert hardware lifetime to seconds
    M = total_embodied_emissions * (time_mean / lifetime_seconds) * resource_share #Amortized embodied emissions
    SCI = ((energy_mean * I) + M) / R
    return SCI

def fetch_carbon_intensity_sdk(location, time_window=None, sdk_url="http://localhost:5073"):
    """
    Query a local GSF Carbon Aware SDK instance to retrieve grid carbon intensity (gCO2eq/kWh).
    """
    endpoint = f"{sdk_url}/emissions/bylocation"
    params = {"location": location}
    if time_window:
        params["time"] = time_window[0]
        params["toTime"] = time_window[1]
    response = requests.get(endpoint, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    # SDK returns rating in gCO2eq/kWh
    return data[0]["rating"]


#Run sustainability evaluation (SCI) for training and test inference
df = load_data("data/adult.csv")
X_train, X_val, X_test, y_train, y_val, y_test = split_data_60_20_20(df)

#Provider boundary: R = 1 training run
clf, E_train_mean, train_time_mean = train_model(X_train, y_train, NUM, CAT, BIN)
SCI_train = calculate_SCI(E_train_mean, train_time_mean, R=1)
print(f"SCI Training (Provider boundary): {SCI_train:.4e} gCO2eq / training run")

#Consumer boundary: R = per 1,000 predictions on test set
y_pred, E_inference_mean, inference_time_mean = predict(clf, X_test)
R_inference = len(X_test) / 1000
SCI_inference = calculate_SCI(E_inference_mean, inference_time_mean, R=R_inference)
print(f"SCI Inference (Consumer boundary): {SCI_inference:.4e} gCO2eq / 1,000 predictions")

# Carbon-Aware Simulation scenarios (values in gCO2eq/kWh)
scenarios = {
    "Baseline (Belgium - Average)": CARBON_INTENSITY_I,
    "Time Shift - Peak Demand (Belgium, 19:00)": 280.0,
    "Time Shift - Off-Peak Renewable (Belgium, 13:00)": 85.0,
    "Location Shift - Low-Carbon Cloud (Sweden / France)": 30.0,
    "Location Shift - High-Carbon Grid (Coal-heavy region)": 550.0,
}

print("\n--- Carbon-Aware Simulation (Training / Provider Boundary) ---")
for scenario_name, intensity_I in scenarios.items():
    sci_scenario = calculate_SCI(E_train_mean, train_time_mean, R=1.0, I=intensity_I)
    delta_pct = ((sci_scenario - SCI_train) / SCI_train) * 100
    print(f"{scenario_name:<52} | I = {intensity_I:>5.1f} | SCI = {sci_scenario:.4e} ({delta_pct:+.1f}%)")