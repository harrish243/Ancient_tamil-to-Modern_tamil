import json
import torch
from transformers import MT5ForConditionalGeneration, MT5Tokenizer, Trainer, TrainingArguments
from torch.utils.data import Dataset

class KuralDataset(Dataset):
    def __init__(self, data_file, tokenizer, max_length=128):
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.pairs = []
        for k in data['kurals']:
            # Ancient Tamil (Input) -> Modern Tamil (Target)
            # Using the first commentator (Mu. Va) for consistent modern Tamil
            ancient = " ".join(k['kural'])
            modern = k['meaning']['ta_mu_va'].split(' : ')[1] if ' : ' in k['meaning']['ta_mu_va'] else k['meaning']['ta_mu_va']
            self.pairs.append((ancient, modern))
            
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        ancient, modern = self.pairs[idx]
        
        inputs = self.tokenizer(
            f"translate Ancient Tamil to Modern Tamil: {ancient}",
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        
        targets = self.tokenizer(
            modern,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            'input_ids': inputs.input_ids.flatten(),
            'attention_mask': inputs.attention_mask.flatten(),
            'labels': targets.input_ids.flatten()
        }

def train_translation():
    model_name = "google/mt5-base"
    tokenizer = MT5Tokenizer.from_pretrained(model_name)
    model = MT5ForConditionalGeneration.from_pretrained(model_name)
    
    dataset = KuralDataset('dataset/thirukkural.json', tokenizer)
    
    training_args = TrainingArguments(
        output_dir='./results',
        num_train_epochs=3,
        per_device_train_batch_size=4,
        save_steps=100,
        save_total_limit=2,
        logging_dir='./logs',
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
    )
    
    print("Starting fine-tuning...")
    trainer.train()
    
    model.save_pretrained('./tamil_mt5_model')
    tokenizer.save_pretrained('./tamil_mt5_model')
    print("Model saved to ./tamil_mt5_model")

if __name__ == "__main__":
    train_translation()
