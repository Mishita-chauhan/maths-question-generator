# math_tutor_chatbot.py
import streamlit as st
import subprocess
import sys
import os
import torch
from generate_questions import MathQuestionGenerator

def check_installation():
    """Check if required packages are installed and offer to install them"""
    try:
        return True
    except ImportError:
        return False

# Check installation first
if not check_installation():
    st.error("""
    ## Required Packages Not Found
    
    It looks like the necessary Python packages are not installed in this environment.
    """)
    
    if st.button("Auto-install Packages", type="primary"):
        with st.spinner("Installing packages... This may take a few minutes."):
            try:
                # Try to install the packages
                result = subprocess.run([
                    sys.executable, "-m", "pip", "install", 
                    "torch", "transformers", "datasets", "streamlit"
                ], capture_output=True, text=True, timeout=300)
                
                if result.returncode == 0:
                    
                    st.info("Please refresh the page or restart Streamlit.")
                else:
                    st.error(f"Installation failed: {result.stderr}")
                    
            except Exception as e:
                st.error(f"Installation error: {e}")
        
        st.stop()
    
    st.info("""
    **Alternatively, install manually in your terminal:**
    ```bash
    # First activate your virtual environment:
    source math_env/bin/activate
    
    # Then install packages:
    pip install torch transformers datasets streamlit
    ```
    """)
    st.stop()

# If we get here, packages are installed
# (Imports are now at the top of the file)

# Set page configuration
st.set_page_config(
    page_title="AI Math Question Generator",
    page_icon=" ",
    layout="centered"
)

st.title("AI Math Question Generator")


# Show system info
with st.sidebar:
    st.header("System Information")
    st.write(f"Python: {sys.version.split()[0]}")
    st.write(f"PyTorch: {torch.__version__}")
    

# Check if model exists
model_path = "./class11-math-generator"
if not os.path.exists(model_path):
    st.warning("""
    ## Model Not Trained Yet
    
    The AI model hasn't been trained yet. Please run:
    
    ```bash
    # Make sure your environment is activated:
    source math_env/bin/activate
    
    # Then train the model:
    python fine_tune.py
    ```
    
    This will take some time to complete.
    """)
    st.stop()

# Load the model
@st.cache_resource
def load_math_model():
    try:
        # Use our custom MathQuestionGenerator instead of raw pipeline
        generator = MathQuestionGenerator()
        return generator, "GPU" if torch.cuda.is_available() else "CPU"
        
    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None, None

# Main application
generator, device_name = load_math_model()

if generator:
    
    
    # User input
    st.write("---")
    user_input = st.text_input(
        "What kind of math questions would you like?",
        placeholder="e.g., '3 easy algebra questions', '5 medium calculus problems'"
    )
    
    if st.button("Generate Question", type="primary") and user_input:
        with st.spinner("Creating your math questions..."):
            try:
                # Parse user input for number of questions
                num_questions = 3  # default
                words = user_input.lower().split()
                for word in words:
                    if word.isdigit():
                        num_questions = int(word)
                        break
                
                # Parse difficulty
                difficulty = "medium"
                if "easy" in user_input.lower():
                    difficulty = "easy"
                elif "hard" in user_input.lower() or "difficult" in user_input.lower():
                    difficulty = "hard"
                
                # Parse topic
                topic = None
                math_topics = {
                    'algebra': ['algebra', 'equation', 'solve'],
                    'calculus': ['calculus', 'derivative', 'integral', 'limit'],
                    'trigonometry': ['trig', 'sin', 'cos', 'tan', 'angle'],
                    'probability': ['probability', 'chance', 'dice'],
                    'statistics': ['statistics', 'mean', 'standard deviation', 'hypothesis'],
                    'economics': ['economics', 'profit', 'cost', 'demand', 'supply']
                }
                
                for topic_name, keywords in math_topics.items():
                    if any(keyword in user_input.lower() for keyword in keywords):
                        topic = topic_name
                        break
                
                # Generate exam-style questions
                questions = generator.generate_exam_questions(difficulty, topic, num_questions)
                
                # Display results
                st.success(f"Generated {len(questions)} {difficulty} question{'s' if len(questions) > 1 else ''}:")
                
                for i, question in enumerate(questions, 1):
                    st.info(f"**{question}**")
                    if i < len(questions):
                        st.write("---")
                
            except Exception as e:
                st.error(f"Sorry, I couldn't generate questions. Error: {e}")
    
    # Examples
    with st.expander("Example requests"):
        st.write("""
        - "3 easy algebra questions"
        - "5 medium calculus problems"
        - "2 difficult trigonometry questions"
        - "4 probability questions"
        - "6 mixed math questions"
        """)

else:
    st.error("Failed to load the model. Please check if training completed successfully.")

st.write("---")
st.caption("Powered by Fine-tuned GPT-2 • Class 11 Mathematics")