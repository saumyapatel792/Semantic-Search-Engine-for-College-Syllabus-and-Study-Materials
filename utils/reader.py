"""
utils/reader.py
Extractive QA Reader — extracts direct answers from search passages using a local transformer model.
Bypasses the deprecated pipeline("question-answering") task in Transformers 5.x by implementing PyTorch-based QA inference directly.
"""

import torch
from transformers import AutoTokenizer, AutoModelForQuestionAnswering

MODEL_NAME = "deepset/tinyroberta-squad2"  # ~326 MB — highly accurate QA model, CPU friendly


class QAReader:
    """Extracts short, direct answers to questions from a given context passage using a local QA model."""

    def __init__(self, model_name: str = MODEL_NAME):
        print(f"Loading Extractive QA Reader ({model_name})...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model.eval()  # Set model to evaluation mode
        print("  QA Reader loaded successfully.")

    def answer_question(self, question: str, context: str) -> dict:
        """
        Finds the span in 'context' that answers 'question' using PyTorch logits.
        Returns a dict with 'answer' (string) and 'score' (confidence float).
        """
        if not context or not question:
            return {"answer": "", "score": 0.0}
            
        try:
            # Tokenize context and query
            inputs = self.tokenizer(
                question,
                context,
                return_tensors="pt",
                truncation=True,
                max_length=512
            )
            
            # Predict start and end logits
            with torch.no_grad():
                outputs = self.model(**inputs)
                
            start_logits = outputs.start_logits
            end_logits = outputs.end_logits
            
            # Select start and end token coordinates with maximum logit values
            start_idx = int(torch.argmax(start_logits).item())
            end_idx = int(torch.argmax(end_logits).item())
            
            # Verify coordinates are valid for extraction
            if start_idx > end_idx or start_idx == 0 or end_idx == 0:
                return {"answer": "", "score": 0.0}
                
            # Extract corresponding input IDs and decode to text
            input_ids = inputs["input_ids"][0]
            answer_tokens = input_ids[start_idx : end_idx + 1]
            answer = self.tokenizer.decode(answer_tokens, skip_special_tokens=True).strip()
            
            # Calculate combined confidence score (softmax probability product)
            start_probs = torch.softmax(start_logits, dim=-1)
            end_probs = torch.softmax(end_logits, dim=-1)
            score = float(start_probs[0, start_idx].item() * end_probs[0, end_idx].item())
            
            # Filter low-confidence or empty results
            if len(answer) < 2 or score < 0.01:
                return {"answer": "", "score": 0.0}
                
            return {
                "answer": answer,
                "score": score
            }
        except Exception as e:
            print(f"Error in QA inference: {e}")
            return {"answer": "", "score": 0.0}
