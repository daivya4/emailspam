import streamlit as st
import pickle

# Load saved model and vectorizer
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Streamlit UI
st.title("📧 Spam/Ham Classifier")
st.write("Enter a message to check if it is **Spam** or **Ham**")

# Input text box
user_input = st.text_area("Message", "")

if st.button("Check"):
    if user_input.strip() != "":
        # Transform input
        input_vector = vectorizer.transform([user_input])
        prediction = model.predict(input_vector)[0]

        if prediction == 0:  # assuming 1=spam, 0=ham
            st.error("🚨 This message is **SPAM**")
        else:
            st.success("✅ This message is **HAM** (Not Spam)")
    else:
        st.warning("⚠️ Please enter a message.")
