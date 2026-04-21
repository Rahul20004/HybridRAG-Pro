from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

model_name = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

def generate(query, docs):
    context = "\n\n".join([
        d.page_content if hasattr(d, "page_content") else str(d)
        for d in docs
    ])

    prompt = f"""
You are a helpful AI assistant.

Answer the question using ONLY the context below.

Rules:
- Give a clear 2-3 line answer
- No numbering like [1][2]
- No repetition
- If not found, say "I don't know"

Context:
{context}

Question: {query}

Answer:
"""

    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_length=150,
            do_sample=False
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)