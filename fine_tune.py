from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset
import torch
import os

# Set memory optimization environment variables
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:512"

# Check device - use CUDA if available, else MPS (Apple Silicon), else CPU
if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"Using GPU: {torch.cuda.get_device_name(0)}")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
    print("Using Apple Silicon GPU (MPS)")
else:
    device = torch.device("cpu")
    print("Using CPU (training will be slow)")

print(f"Using device: {device}")

# Load tokenizer and model - USING GPT2-SMALL (smaller model for 4GB GPU)
model_name = "gpt2"
print(f"Loading model and tokenizer for {model_name}...")

tokenizer = AutoTokenizer.from_pretrained(model_name)
# Critical: Set padding token for training
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    print("Set pad_token to eos_token")

model = AutoModelForCausalLM.from_pretrained(model_name)
model.to(device)
print("Model loaded successfully!")

# Function to tokenize the dataset
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding=False,
        max_length=256,
    )

# Load and preprocess the dataset
print("Loading and tokenizing dataset...")
dataset = load_dataset("text", data_files={"train": "training_text.txt"})

# Tokenize the entire dataset
tokenized_datasets = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=dataset["train"].column_names,
)

# Group texts into blocks
block_size = 256

def group_texts(examples):
    concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
    total_length = len(concatenated_examples[list(examples.keys())[0]])
    total_length = (total_length // block_size) * block_size
    
    result = {
        k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
        for k, t in concatenated_examples.items()
    }
    return result

lm_datasets = tokenized_datasets.map(group_texts, batched=True)
train_dataset = lm_datasets["train"]
print(f"Number of training examples: {len(train_dataset)}")

# Data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False,
)

# Training arguments
training_args = TrainingArguments(
    output_dir="./class11-math-generator",
    overwrite_output_dir=True,
    num_train_epochs=5,
    per_device_train_batch_size=1,  # Reduced from 2
    gradient_accumulation_steps=4,  # Reduced from 8
    learning_rate=3e-5,
    warmup_steps=50,  # Reduced warmup
    logging_steps=10,
    save_steps=500,
    save_total_limit=2,
    prediction_loss_only=True,
    fp16=torch.cuda.is_available(),
    remove_unused_columns=True,
    report_to="none",
    dataloader_num_workers=0,  # Disable multiprocessing to save memory
    gradient_checkpointing=True,  # Enable gradient checkpointing to save memory
)

# Create trainer
trainer = Trainer(
    model=model,
    args=training_args,
    data_collator=data_collator,
    train_dataset=train_dataset,
)

# Start training
print("\nStarting training...")
trainer.train()

# Save the final model
print("Training completed! Saving model...")
trainer.save_model()
tokenizer.save_pretrained("./class11-math-generator")
print("Model saved to './class11-math-generator/'")