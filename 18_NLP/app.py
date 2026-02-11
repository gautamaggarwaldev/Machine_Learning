import streamlit as st
import pickle
import pandas as pd

# Page configuration
st.set_page_config(page_title="Sentiment Analysis", layout="wide")

# Title and description
st.title("🎭 Sentiment Analysis App")
st.write("Analyze the sentiment/emotion of any text using Logistic Regression")

# Load model and vectorizer
@st.cache_resource
def load_resources():
    model = pickle.load(open('sentiment_model.pkl', 'rb'))
    vectorizer = pickle.load(open('tfidf_vectorizer.pkl', 'rb'))
    emotions = pickle.load(open('emotion_mapping.pkl', 'rb'))
    
    # Reverse emotion mapping (number -> emotion)
    reverse_emotions = {v: k for k, v in emotions.items()}
    
    return model, vectorizer, reverse_emotions

try:
    model, vectorizer, reverse_emotions = load_resources()
    
    # Sidebar with information
    with st.sidebar:
        st.header("📋 About")
        st.write("This app uses a Logistic Regression model trained on sentiment data.")
        st.write("**Emotions detected:**")
        for emotion in reverse_emotions.values():
            st.write(f"- {emotion.title()}")
    
    # Main input section
    st.subheader("Enter Your Text")
    user_input = st.text_area("Type or paste your text here:", height=150, placeholder="E.g., I feel so happy today!")
    
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        predict_btn = st.button("🔍 Analyze", use_container_width=True)
    
    with col2:
        clear_btn = st.button("Clear", use_container_width=True)
    
    # Clear input
    if clear_btn:
        st.session_state.user_input = ""
        st.rerun()
    
    # Make prediction
    if predict_btn and user_input.strip():
        # Preprocess input (lowercase, as done in training)
        text_lower = user_input.lower()
        
        # Vectorize using TF-IDF
        text_tfidf = vectorizer.transform([text_lower])
        
        # Predict
        prediction = model.predict(text_tfidf)[0]
        probabilities = model.predict_proba(text_tfidf)[0]
        
        # Get emotion name
        emotion = reverse_emotions[prediction]
        confidence = max(probabilities) * 100
        
        # Display results
        st.success("✅ Analysis Complete!")
        
        # Main result
        col1_result, col2_result = st.columns([1, 1])
        
        with col1_result:
            st.metric(label="Detected Emotion", value=emotion.title(), delta=f"{confidence:.1f}% confidence")
        
        with col2_result:
            st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
        
        # Probability breakdown
        st.subheader("📊 Emotion Probabilities")
        prob_df = pd.DataFrame({
            'Emotion': [reverse_emotions[i].title() for i in range(len(reverse_emotions))],
            'Probability': [f"{probabilities[i]*100:.2f}%" for i in range(len(reverse_emotions))]
        })
        
        # Display as bar chart
        chart_data = pd.DataFrame({
            'Emotion': [reverse_emotions[i].title() for i in range(len(reverse_emotions))],
            'Probability': probabilities
        })
        st.bar_chart(chart_data.set_index('Emotion'))
        
        # Probability table
        st.table(prob_df)
    
    elif predict_btn and not user_input.strip():
        st.warning("⚠️ Please enter some text to analyze!")
    
    # Example usage section
    st.divider()
    st.subheader("💡 Try These Examples:")
    
    examples = [
        "I feel so happy and excited!",
        "This makes me very angry!",
        "I'm feeling sad and lonely",
        "I'm surprised to see you here",
        "I love this so much!"
    ]
    
    cols = st.columns(len(examples))
    for i, example in enumerate(examples):
        with cols[i]:
            if st.button(f"Try: {example[:20]}...", key=f"example_{i}", use_container_width=True):
                st.session_state.example_input = example
                st.rerun()

except FileNotFoundError:
    st.error("""
    ❌ Model files not found!
    
    Please run the notebook first to train and save the model:
    1. Open `main.ipynb`
    2. Run all cells up to and including the model saving cell
    3. Then run this Streamlit app again
    """)
except Exception as e:
    st.error(f"❌ An error occurred: {str(e)}")
    st.info("Make sure you've trained the model and saved the files in this directory.")
