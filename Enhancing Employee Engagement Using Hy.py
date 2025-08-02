# Enhancing Employee Engagement Using Hybrid Random Forest and XGBoost Approach
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ---------------- USER INPUT ----------------
def safe_input(prompt, cast_type, min_val=None, max_val=None):
    while True:
        try:
            val = cast_type(input(prompt))
            if (min_val is not None and val < min_val) or (max_val is not None and val > max_val):
                raise ValueError
            return val
        except:
            print(f"Please enter a valid {cast_type.__name__} between {min_val} and {max_val}")

def safe_choice(prompt, choices):
    while True:
        val = input(prompt).strip()
        if val in choices:
            return val
        print(f"Invalid input. Choose from: {', '.join(choices)}")

def get_user_input():
    print("\nEnter Employee Details:")
    age = safe_input("Age (22-60): ", int, 22, 60)
    dept = safe_choice("Department (Logistics, Operations, HR, Finance): ", ["Logistics", "Operations", "HR", "Finance"])
    role = safe_choice("Job Role (Manager, Executive, Clerk, Driver): ", ["Manager", "Executive", "Clerk", "Driver"])
    work_hours = safe_input("Work Hours per Week (30-60): ", int, 30, 60)
    remote = safe_input("Remote Work Available (1-Yes, 0-No): ", int, 0, 1)
    training = safe_input("Training Opportunities (1-Yes, 0-No): ", int, 0, 1)
    progression = safe_input("Career Progression Opportunities (1-Yes, 0-No): ", int, 0, 1)
    feedback = safe_input("Feedback Frequency (1-10): ", int, 1, 10)
    support = safe_input("Leadership Support (1-5): ", int, 1, 5)
    wlb = safe_input("Work-Life Balance Score (1-10): ", int, 1, 10)
    salary = safe_input("Salary (20000-80000): ", int, 20000, 80000)
    delivery_rate = safe_input("Delivery Success Rate (70-100): ", float, 70, 100)
    warehouse_time = safe_input("Warehouse Hours per Day (5-15): ", int, 5, 15)

    return pd.DataFrame([{
        "Age": age,
        "Department": dept,
        "JobRole": role,
        "WorkHoursPerWeek": work_hours,
        "RemoteWorkAvailable": remote,
        "TrainingOpportunities": training,
        "CareerProgression": progression,
        "FeedbackFrequency": feedback,
        "LeadershipSupport": support,
        "WorkLifeBalance": wlb,
        "Salary": salary,
        "DeliverySuccessRate": delivery_rate,
        "WarehouseHours": warehouse_time
    }])

# ---------------- SYNTHETIC DATA ----------------
np.random.seed(42)
n_samples = 3000

data = {
    "Age": np.random.randint(22, 60, size=n_samples),
    "Department": np.random.choice(["Logistics", "Operations", "HR", "Finance"], size=n_samples),
    "JobRole": np.random.choice(["Manager", "Executive", "Clerk", "Driver"], size=n_samples),
    "WorkHoursPerWeek": np.random.randint(30, 60, size=n_samples),
    "RemoteWorkAvailable": np.random.choice([0, 1], size=n_samples),
    "TrainingOpportunities": np.random.choice([0, 1], size=n_samples),
    "CareerProgression": np.random.choice([0, 1], size=n_samples),
    "FeedbackFrequency": np.random.randint(1, 11, size=n_samples),
    "LeadershipSupport": np.random.randint(1, 6, size=n_samples),
    "WorkLifeBalance": np.random.randint(1, 11, size=n_samples),
    "Salary": np.random.randint(20000, 80000, size=n_samples),
    "DeliverySuccessRate": np.random.uniform(70, 100, size=n_samples),
    "WarehouseHours": np.random.randint(5, 15, size=n_samples),
}

engagement_score = (
    0.25 * data["LeadershipSupport"] +
    0.25 * data["WorkLifeBalance"] +
    0.15 * data["TrainingOpportunities"] +
    0.15 * data["CareerProgression"] +
    0.1 * data["RemoteWorkAvailable"] +
    0.1 * (data["DeliverySuccessRate"] / 100)
)

engagement_score = (engagement_score - np.min(engagement_score)) / (np.max(engagement_score) - np.min(engagement_score))
data["Engagement"] = (engagement_score > 0.5).astype(int)
df = pd.DataFrame(data)

# ---------------- ENCODING & SCALING ----------------
label_encoders = {}
for col in ["Department", "JobRole"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop("Engagement", axis=1)
y = df["Engagement"]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- BALANCING ----------------
sm = SMOTE(random_state=42)
X_resampled, y_resampled = sm.fit_resample(X_scaled, y)

# ---------------- MODEL TRAINING ----------------
X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

rf = RandomForestClassifier(
    n_estimators=500,
    max_depth=30,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42
)

xgb = XGBClassifier(
    use_label_encoder=False,
    eval_metric='logloss',
    n_estimators=50,
    max_depth=2,
    learning_rate=0.4,
    subsample=0.5,
    colsample_bytree=0.5,
    random_state=42
)

hybrid_model = VotingClassifier(
    estimators=[('rf', rf), ('xgb', xgb)],
    voting='soft',
    weights=[3, 1]
)

# Fit models
rf.fit(X_train, y_train)
xgb.fit(X_train, y_train)
hybrid_model.fit(X_train, y_train)

# ---------------- EVALUATION ----------------
rf_pred = rf.predict(X_test)
xgb_pred = xgb.predict(X_test)
hyb_pred = hybrid_model.predict(X_test)

print("\n=== Random Forest Report ===")
print(classification_report(y_test, rf_pred))

print("\n=== XGBoost Report ===")
print(classification_report(y_test, xgb_pred))

print("\n=== Hybrid Model Report ===")
print(classification_report(y_test, hyb_pred))

# Accuracy Comparison
rf_acc = accuracy_score(y_test, rf_pred)
xgb_acc = accuracy_score(y_test, xgb_pred)
hyb_acc = accuracy_score(y_test, hyb_pred)

print(f"\nAccuracy Scores:\n  Random Forest: {rf_acc:.4f}\n  XGBoost: {xgb_acc:.4f}\n  Hybrid: {hyb_acc:.4f}")

# ---------------- VISUALIZATION ----------------
cm = confusion_matrix(y_test, hyb_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Low", "High"], yticklabels=["Low", "High"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Hybrid")
plt.show()

# ROC Curve
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf.predict_proba(X_test)[:, 1])
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb.predict_proba(X_test)[:, 1])
fpr_hyb, tpr_hyb, _ = roc_curve(y_test, hybrid_model.predict_proba(X_test)[:, 1])

plt.figure(figsize=(8, 6))
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc(fpr_rf, tpr_rf):.2f})')
plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {auc(fpr_xgb, tpr_xgb):.2f})')
plt.plot(fpr_hyb, tpr_hyb, label=f'Hybrid (AUC = {auc(fpr_hyb, tpr_hyb):.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
plt.title('ROC Curve Comparison')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.legend(loc='lower right')
plt.grid(True)
plt.tight_layout()
plt.show()

# Accuracy Bar Plot
plt.figure(figsize=(8, 5))
sns.barplot(x=['Random Forest', 'XGBoost', 'Hybrid'], y=[rf_acc, xgb_acc, hyb_acc])
plt.title('Model Accuracy Comparison')
plt.ylim(0.90, 1.00)
plt.ylabel("Accuracy")
plt.show()

# ---------------- FEATURE IMPORTANCE ----------------
importances = rf.feature_importances_
importance_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values(by="Importance", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=importance_df, x="Importance", y="Feature")
plt.title("Feature Importance - Random Forest")
plt.tight_layout()
plt.show()

# ---------------- USER PREDICTION ----------------
user_df = get_user_input()
for col in ["Department", "JobRole"]:
    user_df[col] = label_encoders[col].transform(user_df[col])

user_scaled = scaler.transform(user_df)
user_prediction = hybrid_model.predict(user_scaled)

print("\nPredicted Engagement for Input Employee:", "High" if user_prediction[0] == 1 else "Low")

if user_prediction[0] == 0:
    print("\nSuggestions to Improve Engagement:")
    if user_df["TrainingOpportunities"].values[0] == 0:
        print("- Provide more training opportunities.")
    if user_df["CareerProgression"].values[0] == 0:
        print("- Define clear career progression paths.")
    if user_df["LeadershipSupport"].values[0] < 3:
        print("- Increase leadership support through mentoring.")
    if user_df["WorkLifeBalance"].values[0] < 5:
        print("- Improve work-life balance with flexible hours.")
    if user_df["RemoteWorkAvailable"].values[0] == 0:
        print("- Consider offering remote work options.")
