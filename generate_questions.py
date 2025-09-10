# generate_questions.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import re

class MathQuestionGenerator:
    def __init__(self, model_path="./class11-math-generator"):
        print("Loading model and tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        
        # Set pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        print(f"Model loaded on {self.device}")
    
    def generate_exam_questions(self, difficulty="medium", topic=None, num_questions=3):
        """Generate clean exam-style questions using templates"""
        
        # Predefined question templates by topic and difficulty
        templates = {
            "algebra": {
                "easy": [
                    "Solve for x: {eq} = 0",
                    "Simplify the expression: {expr}",
                    "Find the value of x in: {eq} = {val}",
                    "Factor the quadratic: {quad}",
                    "Solve the system: {sys1} and {sys2}"
                ],
                "medium": [
                    "Solve the quadratic equation: {quad} = 0",
                    "Find the roots of: {poly} = 0",
                    "Simplify: {frac_expr}",
                    "Solve for x: {log_eq}",
                    "Find x if: {ineq}"
                ],
                "hard": [
                    "Solve the cubic equation: {cubic} = 0",
                    "Find all solutions to: {complex_eq}",
                    "Solve the system of equations: {sys3}",
                    "Find the domain of: f(x) = {func}",
                    "Solve: {adv_eq}"
                ]
            },
            "calculus": {
                "easy": [
                    "Find the derivative of: f(x) = {func}",
                    "Evaluate the integral: ∫{expr} dx",
                    "Find the limit: lim(x→{val}) {limit_expr}",
                    "Find d/dx of: {deriv_expr}",
                    "Evaluate: ∫_{a}^{b} {int_expr} dx"
                ],
                "medium": [
                    "Find the second derivative of: f(x) = {func}",
                    "Evaluate the definite integral: ∫_{0}^{π} {trig_expr} dx",
                    "Find the critical points of: f(x) = {poly}",
                    "Solve: d²y/dx² + {coeff}y = 0",
                    "Find the area under: y = {curve} from x={a} to x={b}"
                ],
                "hard": [
                    "Evaluate the improper integral: ∫_{1}^∞ {imp_expr} dx",
                    "Find the volume of revolution for: y = {curve} rotated about x-axis",
                    "Solve the differential equation: {diff_eq}",
                    "Find the Taylor series of: f(x) = {taylor_func} at x={point}",
                    "Evaluate the surface integral: ∬_{S} {surf_expr} dS"
                ]
            },
            "trigonometry": {
                "easy": [
                    "Find sin({angle}°)",
                    "Simplify: sin²θ + cos²θ",
                    "Find tan({angle}°)",
                    "Solve: sinθ = {val}",
                    "Find the value of: cos({angle}°)"
                ],
                "medium": [
                    "Prove: sin²θ + cos²θ = 1",
                    "Solve: 2sinθ + 3cosθ = 1",
                    "Find: sin(2θ) if sinθ = {val}",
                    "Solve the triangle with sides: {side1}, {side2}, {angle}",
                    "Simplify: tanθ / (1 - cotθ) + cotθ / (1 - tanθ)"
                ],
                "hard": [
                    "Solve: sin³θ + cos³θ = 1",
                    "Find all solutions to: tanθ + cotθ = 2",
                    "Prove the identity: sin(3θ) = 3sinθ - 4sin³θ",
                    "Solve: sinθ + sin2θ + sin3θ = 0",
                    "Find the general solution: cos3θ = cosθ"
                ]
            }
        }
        
        # Default to algebra if topic not found
        if topic not in templates:
            topic = "algebra"
        
        # Get templates for the topic and difficulty
        topic_templates = templates[topic]
        if difficulty not in topic_templates:
            difficulty = "medium"
        
        question_templates = topic_templates[difficulty]
        
        questions = []
        for i in range(num_questions):
            template = question_templates[i % len(question_templates)]
            
            # Fill in template variables with appropriate values
            question = self._fill_template(template, difficulty)
            questions.append(f"Q{i+1}: {question}")
        
        return questions
    
    def _fill_template(self, template, difficulty):
        """Fill template with appropriate mathematical expressions"""
        
        # Simple value fillers based on difficulty
        if difficulty == "easy":
            values = {
                "eq": ["x + 5", "2x - 3", "x² - 4", "3x + 7"],
                "expr": ["2x + 3x", "x² - x", "(x+1)²", "2(x-3)"],
                "val": ["10", "5", "0", "7"],
                "quad": ["x² + 5x + 6", "x² - 9", "x² + 2x - 8"],
                "sys1": ["x + y = 5", "2x - y = 1"],
                "sys2": ["x - y = 3", "x + 2y = 8"],
                "angle": ["30", "45", "60", "90"]
            }
        elif difficulty == "medium":
            values = {
                "quad": ["x² + 6x + 8", "2x² - 7x + 3", "x² - 5x - 14"],
                "poly": ["x³ - 8", "x³ + 6x² + 11x + 6", "2x³ - x² - 7x + 6"],
                "frac_expr": ["(x²-1)/(x+1)", "(x+2)/(x-2)", "x/(x²-4)"],
                "log_eq": ["log₂(x) = 3", "ln(x+1) = 2"],
                "ineq": ["x² > 4", "x+3 < 7"],
                "func": ["x² + 3x", "sin(x)", "eˣ"],
                "deriv_expr": ["x³", "sin(x)cos(x)", "ln(x)"],
                "int_expr": ["x²", "sin(x)", "eˣ"],
                "trig_expr": ["sin(x)", "cos(2x)", "tan(x)"],
                "a": ["0", "1", "-1"],
                "b": ["1", "π", "2"],
                "val": ["0", "1", "∞"]
            }
        else:  # hard
            values = {
                "cubic": ["x³ - 6x² + 11x - 6", "x³ + x² - 2x", "2x³ - 3x² + x - 1"],
                "complex_eq": ["x⁴ - 5x² + 4 = 0", "x⁴ + x² - 12 = 0"],
                "sys3": ["x + y + z = 6, 2x - y + z = 3, x + 2y - z = 2"],
                "func": ["1/x", "√x", "x/(x-1)"],
                "adv_eq": ["x⁴ - 13x² + 36 = 0", "x³ - 7x + 6 = 0"],
                "imp_expr": ["1/x²", "e^(-x)", "1/√x"],
                "curve": ["x²", "√x", "sin(x)"],
                "diff_eq": ["y'' + y = 0", "y' + 2y = eˣ"],
                "taylor_func": ["eˣ", "sin(x)", "cos(x)"],
                "point": ["0", "π/2", "1"],
                "surf_expr": ["x² + y²", "z", "x + y"]
            }
        
        # Fill template with random values
        import random
        filled = template
        for key, options in values.items():
            if "{" + key + "}" in filled:
                filled = filled.replace("{" + key + "}", random.choice(options))
        
        return filled
    
    def _extract_clean_questions(self, text, num_questions):
        """Extract and format questions from generated text"""
        # Clean the text first
        text = text.strip()
        
        # Split by newlines and look for question patterns
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        questions = []
        
        for line in lines:
            # Look for patterns like "Q1:", "Question 1:", "1.", etc.
            
            # Pattern 1: Q followed by number
            q_match = re.match(r'^(?:Q|Question)\s*(\d+)[:.]?\s*(.+)$', line, re.IGNORECASE)
            if q_match:
                q_num = q_match.group(1)
                q_content = q_match.group(2).strip()
                # Clean up the content
                q_content = re.sub(r'^[\s\-\*\+\=]*', '', q_content)
                q_content = re.sub(r'[\s\-\*\+\=]*$', '', q_content)
                if q_content and len(q_content) > 10:
                    questions.append(f"Q{q_num}: {q_content}")
                    if len(questions) >= num_questions:
                        break
                continue
            
            # Pattern 2: Number followed by dot or parenthesis
            num_match = re.match(r'^(\d+)[\.)]\s*(.+)$', line)
            if num_match:
                q_num = num_match.group(1)
                q_content = num_match.group(2).strip()
                q_content = re.sub(r'^[\s\-\*\+\=]*', '', q_content)
                q_content = re.sub(r'[\s\-\*\+\=]*$', '', q_content)
                if q_content and len(q_content) > 10:
                    questions.append(f"Q{q_num}: {q_content}")
                    if len(questions) >= num_questions:
                        break
                continue
        
        # If we still don't have enough questions, try to extract from general text
        if len(questions) < num_questions:
            sentences = re.split(r'[.!?]+', text)
            for sentence in sentences:
                sentence = sentence.strip()
                # Look for sentences that look like math questions
                if (len(sentence) > 15 and 
                    any(word in sentence.lower() for word in 
                        ['solve', 'find', 'calculate', 'determine', 'evaluate', 'simplify', 'factor',
                         'what', 'how', 'if', 'given', 'prove', 'show'])):
                    if len(questions) < num_questions:
                        questions.append(f"Q{len(questions)+1}: {sentence}")
        
        # Ensure we have exactly the requested number
        while len(questions) < num_questions:
            questions.append(f"Q{len(questions)+1}: Solve the equation: 2x + 3 = 7")
        
        return questions[:num_questions]
    
    def interactive_chat(self):
        """Interactive chat interface"""
        print("Math Question Generator (GPT-2) - Exam Style")
        print("=" * 50)
        print("Examples: '3 easy algebra questions', '5 medium calculus', '2 hard probability'")
        print("Type 'quit' to exit")
        print("=" * 50)
        
        while True:
            user_input = input("\nYour request: ").strip().lower()
            
            if user_input in ['quit', 'exit', 'bye']:
                print("Goodbye!")
                break
            
            # Parse number of questions (default to 3)
            num_questions = 3
            words = user_input.split()
            for i, word in enumerate(words):
                if word.isdigit():
                    num_questions = int(word)
                    # Remove the number from parsing
                    words.pop(i)
                    user_input = ' '.join(words)
                    break
            
            # Simple parsing
            difficulty = "medium"
            topic = None
            
            if "easy" in user_input:
                difficulty = "easy"
            elif "hard" in user_input or "difficult" in user_input:
                difficulty = "hard"
            
            # Detect topic
            math_topics = {
                'algebra': ['algebra', 'equation', 'solve'],
                'calculus': ['calculus', 'derivative', 'integral', 'limit'],
                'trigonometry': ['trig', 'sin', 'cos', 'tan', 'angle'],
                'probability': ['probability', 'chance', 'dice'],
                'statistics': ['statistics', 'mean', 'standard deviation', 'hypothesis'],
                'economics': ['economics', 'profit', 'cost', 'demand', 'supply']
            }
            
            for topic_name, keywords in math_topics.items():
                if any(keyword in user_input for keyword in keywords):
                    topic = topic_name
                    break
            
            try:
                questions = self.generate_exam_questions(difficulty, topic, num_questions)
                print(f"\nGenerated {num_questions} {difficulty} question{'s' if num_questions > 1 else ''}:")
                print("-" * 40)
                for question in questions:
                    print(question)
                print("-" * 40)
                
            except Exception as e:
                print(f"Error: {e}")

# Run the generator
if __name__ == "__main__":
    generator = MathQuestionGenerator()
    generator.interactive_chat()