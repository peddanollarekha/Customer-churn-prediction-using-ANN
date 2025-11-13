# 📉 Telco Customer Churn Prediction

This project aims to predict customer churn for a telecom company using machine learning techniques. By analyzing various customer-related features such as contract type, monthly charges, and service usage, the model can identify which customers are most likely to leave the service.

## 🔍 Problem Statement

Customer churn is a major challenge in the telecom industry. Retaining customers is more cost-effective than acquiring new ones. This project helps identify churn-prone customers so that appropriate retention strategies can be applied proactively.

## 📊 Dataset

- **Source**: Telco Customer Churn dataset
- **Columns**:
  - Demographics: `gender`, `SeniorCitizen`, `Partner`, `Dependents`
  - Services: `PhoneService`, `InternetService`, `StreamingTV`, etc.
  - Account: `Contract`, `MonthlyCharges`, `TotalCharges`, `Churn`, etc.
- **Target Variable**: `Churn` (Yes/No)

## 🧠 Machine Learning Model

- **Model Used**: Deep Neural Network (Keras Sequential model)
- **Metrics**:
  - Accuracy: ~85%
  - Binary Crossentropy as loss function
- **Preprocessing**:
  - Encoding categorical features
  - Scaling numerical features (e.g., `MonthlyCharges`, `TotalCharges`)

## 🛠️ Tech Stack

- Python
- Pandas, NumPy, Scikit-learn
- TensorFlow / Keras
- Streamlit (for web app interface)
- Matplotlib / Seaborn (for visualization)

## 🚀 App Features (Streamlit UI)

- User inputs: gender, contract type, monthly charges, internet service, etc.
- Predicts whether the customer will churn or not
- Displays the result as "Likely to Churn" or "Not Likely to Churn"
- Clean, user-friendly interface

## 📁 Project Structure

├── app.py # Streamlit frontend
├── churn_model.h5 # Trained Keras model
├── scaler.pkl # Scaler for numerical features
├── label_encoders.pkl # Encoded categorical variables
├── telco_data.csv # Original dataset
├── requirements.txt # Python dependencies
└── README.md # Project documentation

## 💡 How to Run Locally

1. Clone the repo:
   ```bash
   git clone https://github.com/22H51A6681/churn-prediction-app.git
   cd churn-prediction-app
2.Install dependencies:
   pip install -r requirements.txt
3.Run the Streamlit app:
   streamlit run app.py



 📸 Sample Outputs
![Screenshot 2025-04-30 103220](https://github.com/user-attachments/assets/e5a77125-a484-43f6-9f4b-6ef0083071d9)
![Screenshot 2025-04-30 103234](https://github.com/user-attachments/assets/c86b0775-e407-481c-95f1-ddf18619f1d6)
![Screenshot 2025-04-30 103244](https://github.com/user-attachments/assets/a2f321d2-5a69-4e45-9088-bf56fe08528b)


