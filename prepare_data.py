# prepare_data.py
import json
import re

def clean_question(question_text):
    """Clean and simplify the question for better training"""
    # Remove OR options - take only the first part
    if ' OR ' in question_text:
        question_text = question_text.split(' OR ')[0].strip()
    
    # Remove mark references and other metadata
    question_text = re.sub(r'\[.*?\]', '', question_text)  # Remove [Given...]
    question_text = re.sub(r'\(.*?\)', '', question_text)  # Remove (x+y)
    question_text = re.sub(r'\bOR\b.*', '', question_text)  # Remove OR parts
    question_text = re.sub(r'\bGiven.*', '', question_text)  # Remove Given parts
    
    # Clean up extra spaces
    question_text = re.sub(r'\s+', ' ', question_text).strip()
    
    # Ensure it ends with a proper punctuation
    if not question_text.endswith(('?', '.', ':')):
        question_text += '.'
    
    return question_text

# Load your original questions
try:
    with open('questions.json', 'r') as f:
        data = json.load(f)
except FileNotFoundError:
    print("questions.json not found!")
    exit()

# Create simple text format for training
formatted_texts = []
processed_count = 0

for item in data.get('questions', []):
    original_question = item.get('question', '')
    difficulty = item.get('difficulty', 'medium')
    
    # Clean the question
    cleaned_question = clean_question(original_question)
    
    # Create training example
    text = f"Generate a {difficulty} Class 11 Mathematics question: {cleaned_question}<|endoftext|>"
    formatted_texts.append(text)
    processed_count += 1
    
    print(f"Original: {original_question[:60]}...")
    print(f"Cleaned:  {cleaned_question[:60]}...")
    print("---")

# Save as simple text file
with open('training_text.txt', 'w', encoding='utf-8') as f:
    for text in formatted_texts:
        f.write(text + '\n')

print(f"Processed {processed_count} questions")
print(f"Created training_text.txt with cleaned math questions")