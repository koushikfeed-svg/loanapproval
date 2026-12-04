import streamlit as st
import pandas as pd
import joblib

model = joblib.load('loan_model.pkl')

st.title("Loan Approval Prediction")

st.write("Enter the following details to predict loan approval:")

income = st.number_input("income",
                         min_value=0.0,
                         max_value=100000,
                         value=5000
                         )

credit_score = st.number_input("Credit score",
                               min_value=0.0,
                               max_value=10000,
                               value=1000
                               )
loan_amount = st.number_input("Loan amount",
                              min_value=0.0,
                              max_value=10000000,
                              value=500000
                              )

if st.button("Predict Loan Approval"):

  input_data = pd.DataFrame({
      'Income':[income],
      'Credit_Score':[credit_score],
      'Loan_Amount':[loan_amount]
  })

  prediction = model.predict(input_data)[0]
  probability = model.predict_proba(input_data)[0][1]

  if prediction == 1:
    st.success("Prediction: Loan Approved")
    else:
      st.error("Prediction: Loan Not Approved")

      st.write(
          "Probability of Loan Approval:",
          f"{probability[1] * 100:.2f}%"
      )
