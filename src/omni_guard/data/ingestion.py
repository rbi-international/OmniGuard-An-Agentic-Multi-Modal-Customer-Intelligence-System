import pandas as pd
import numpy as np
import uuid
import random
from datetime import datetime, timedelta
from pathlib import Path
from loguru import logger
from src.omni_guard.data.schemas import CustomerTicket, TicketCategory

# Constants
RAW_DATA_PATH = Path("data/raw")

class DataIngestion:
    def __init__(self):
        # Ensure directories exist
        RAW_DATA_PATH.mkdir(parents=True, exist_ok=True)

    def generate_synthetic_data(self, n_samples: int = 5000) -> str:
        """
        Generates a synthetic dataset mimicking Enterprise Support Tickets.
        """
        logger.info(f"Generating {n_samples} synthetic samples...")
        
        data = []
        
        # Templates for simulation (Domain Specific)
        billing_issues = [
            "I was charged twice for my subscription.",
            "Why is my invoice higher than last month?",
            "I want to cancel my premium plan immediately.",
            "Refund request for order #4455.",
            "Payment failed but money was deducted."
        ]
        
        tech_issues = [
            "The app crashes when I open the settings.",
            "I cannot login to my account, password reset not working.",
            "The API is returning 500 errors.",
            "Screen freezes on startup.",
            "Data is not syncing to the cloud."
        ]
        
        general_issues = [
            "What are your operating hours?",
            "Do you have a physical store?",
            "How do I update my profile?",
            "Is the service down right now?",
            "Thanks for the help."
        ]

        for _ in range(n_samples):
            # Weighted random choice (Tech support is usually higher volume)
            category = random.choices(
                list(TicketCategory), 
                weights=[0.3, 0.5, 0.2], 
                k=1
            )[0]
            
            if category == TicketCategory.BILLING:
                base_text = random.choice(billing_issues)
                urgency = np.random.beta(2, 5) # Skewed lower
            elif category == TicketCategory.TECHNICAL:
                base_text = random.choice(tech_issues)
                urgency = np.random.beta(5, 2) # Skewed higher
            else:
                base_text = random.choice(general_issues)
                urgency = 0.1

            # Create Record using Pydantic for Validation
            try:
                ticket = CustomerTicket(
                    ticket_id=str(uuid.uuid4()),
                    customer_id=f"CUST_{random.randint(1000, 9999)}",
                    timestamp=datetime.now() - timedelta(days=random.randint(0, 30)),
                    text_content=f"{base_text} [Ref: {random.randint(0, 999)}]", 
                    platform=random.choice(["web", "mobile", "call_center"]),
                    priority_score=round(urgency, 2)
                )
                
                # Append as dict with ground truth label (for training)
                record = ticket.model_dump()
                record['category'] = category.value
                data.append(record)
                
            except Exception as e:
                logger.error(f"Validation failed: {e}")

        # Convert to DataFrame
        df = pd.DataFrame(data)
        
        # Save to Parquet (Efficient Columnar Storage)
        output_file = RAW_DATA_PATH / "tickets.parquet"
        df.to_parquet(output_file, index=False)
        
        logger.success(f"Successfully saved {len(df)} records to {output_file}")
        return str(output_file)

if __name__ == "__main__":
    ingestor = DataIngestion()
    ingestor.generate_synthetic_data()