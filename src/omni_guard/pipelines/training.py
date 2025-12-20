import torch
from torch.utils.data import DataLoader, random_split
# CHANGE 1: Remove AdamW from transformers import
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
# CHANGE 2: Import AdamW from PyTorch directly
from torch.optim import AdamW
from loguru import logger
from sklearn.metrics import classification_report
import os

from omni_guard.data.dataset import TicketDataset
from omni_guard.models.nlp_classifier import IntentClassifier

# Config
MODEL_NAME = "distilbert-base-uncased"
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
MAX_LEN = 128
DATA_PATH = "data/raw/tickets.parquet"
MODEL_SAVE_PATH = "models/classifier"

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on: {device}")

    # Load Data
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    full_dataset = TicketDataset(DATA_PATH, tokenizer, MAX_LEN)
    
    # Split
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    # Model
    model = IntentClassifier(MODEL_NAME, num_classes=3)
    model = model.to(device)
    
    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LR)
    
    # Scheduler
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    # Loop
    for epoch in range(EPOCHS):
        logger.info(f"Epoch {epoch + 1}/{EPOCHS}")
        model.train()
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            model.zero_grad()
            outputs = model(input_ids, mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            
        # Validation
        evaluate(model, val_loader, device)

    # Save
    os.makedirs(MODEL_SAVE_PATH, exist_ok=True)
    model.bert.save_pretrained(MODEL_SAVE_PATH)
    tokenizer.save_pretrained(MODEL_SAVE_PATH)
    logger.success(f"Model saved to {MODEL_SAVE_PATH}")

def evaluate(model, data_loader, device):
    model.eval()
    predictions, true_labels = [], []
    
    with torch.no_grad():
        for batch in data_loader:
            input_ids = batch['input_ids'].to(device)
            mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, mask)
            preds = torch.argmax(outputs.logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
            
    print(classification_report(true_labels, predictions, target_names=["Billing", "Tech", "General"]))

if __name__ == "__main__":
    train()