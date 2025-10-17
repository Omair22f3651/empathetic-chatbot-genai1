import streamlit as st
import torch
import torch.nn as nn
import sentencepiece as spm
import math
import os

# Positional Encoding
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

# Transformer Model
class EmpatheticTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=8, num_encoder_layers=4, num_decoder_layers=4, dim_feedforward=1024, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.fc_out = nn.Linear(d_model, vocab_size)
        self.sqrt_d_model = math.sqrt(d_model)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None, src_key_padding_mask=None, tgt_key_padding_mask=None):
        src_emb = self.embedding(src) * self.sqrt_d_model
        tgt_emb = self.embedding(tgt) * self.sqrt_d_model
        src_emb = self.pos_encoder(src_emb)
        tgt_emb = self.pos_encoder(tgt_emb)
        
        if tgt_mask is None:
            tgt_mask = self.transformer.generate_square_subsequent_mask(tgt.size(1)).to(tgt.device)
        
        output = self.transformer(
            src_emb,
            tgt_emb,
            src_mask=None,
            tgt_mask=tgt_mask,
            src_key_padding_mask=src_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask
        )
        return self.fc_out(output)

# Beam search inference
def generate_response_beam(model, input_str, tokenizer, device, max_len=50, beam_width=3):
    model.eval()
    with torch.no_grad():
        input_tokens = [tokenizer.bos_id()] + tokenizer.encode_as_ids(input_str)
        input_ids = torch.tensor([input_tokens], dtype=torch.long, device=device).repeat(beam_width, 1)
        input_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
        
        sequences = torch.ones((beam_width, 1), dtype=torch.long, device=device) * tokenizer.bos_id()
        scores = torch.zeros(beam_width, device=device)
        
        for _ in range(max_len):
            output = model(
                src=input_ids,
                tgt=sequences,
                src_key_padding_mask=~input_mask.bool()
            )
            logits = output[:, -1, :]  # (beam_width, vocab_size)
            probs = torch.softmax(logits, dim=-1).log()
            
            probs, next_tokens = probs.topk(beam_width, dim=-1)
            new_sequences = []
            new_scores = []
            for i in range(beam_width):
                for j in range(beam_width):
                    new_seq = torch.cat([sequences[i], next_tokens[i, j].unsqueeze(0)], dim=-1)
                    new_score = scores[i] + probs[i, j]
                    new_sequences.append(new_seq)
                    new_scores.append(new_score)
            
            new_scores = torch.stack(new_scores)
            new_sequences = torch.stack(new_sequences)
            top_indices = new_scores.argsort(descending=True)[:beam_width]
            sequences = new_sequences[top_indices]
            scores = new_scores[top_indices]
            
            if (sequences[:, -1] == tokenizer.eos_id()).all():
                break
        
        best_seq = sequences[0].cpu().tolist()
        pred_text = tokenizer.decode([t for t in best_seq if t != tokenizer.pad_id()])
        return pred_text

# Load tokenizer
if not os.path.exists('empathetic.model'):
    st.error("Tokenizer model not found at empathetic.model")
    st.stop()
tokenizer = spm.SentencePieceProcessor(model_file='empathetic.model')

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
vocab_size = tokenizer.vocab_size()
model = EmpatheticTransformer(vocab_size=vocab_size).to(device)
if not os.path.exists('model_finetuned.pt'):
    st.error("Saved model not found at model_finetuned.pt")
    st.stop()
model.load_state_dict(torch.load('model_finetuned.pt', map_location=device))
model.eval()

# Streamlit UI
st.title("Empathetic Chatbot")
st.write("Enter an emotion, situation, and customer utterance to generate an empathetic response.")

# Input fields
emotion = st.text_input("Emotion (e.g., afraid, sad, happy):", value="afraid")
situation = st.text_area("Situation:", value="a man was following me home last night . i had to walk really fast to avoid him catching up .")
customer_utterance = st.text_input("Customer Utterance:", value="thank goodness . do you know who he was ?")

# Generate button
if st.button("Generate Response"):
    if not emotion or not situation or not customer_utterance:
        st.error("Please fill in all fields.")
    else:
        # Normalize input
        def normalize_text(text):
            text = text.lower().strip()
            text = ' '.join(text.split())
            return text
        
        emotion = normalize_text(emotion)
        situation = normalize_text(situation)
        customer_utterance = normalize_text(customer_utterance)
        
        # Format input
        input_str = f"Emotion: {emotion} | Situation: {situation} | Customer: {customer_utterance} Agent:"
        
        # Generate response
        with st.spinner("Generating response..."):
            response = generate_response_beam(model, input_str, tokenizer, device)
        
        # Display response
        st.subheader("Generated Response:")
        st.write(response)

# Example inputs
st.subheader("Try Example Inputs:")
examples = [
    {
        "emotion": "afraid",
        "situation": "a man was following me home last night . i had to walk really fast to avoid him catching up .",
        "customer": "thank goodness . do you know who he was ?"
    },
    {
        "emotion": "sad",
        "situation": "i just lost my job and i m feeling really down about it .",
        "customer": "it was so sudden . i didn t see it coming ."
    },
    {
        "emotion": "happy",
        "situation": "i got accepted into my dream college !",
        "customer": "i m so excited i can t believe it !"
    }
]
for i, ex in enumerate(examples):
    if st.button(f"Try Example {i+1}", key=f"example_{i}"):
        input_str = f"Emotion: {ex['emotion']} | Situation: {ex['situation']} | Customer: {ex['customer']} Agent:"
        with st.spinner("Generating response..."):
            response = generate_response_beam(model, input_str, tokenizer, device)
        st.subheader(f"Example {i+1} Response:")
        st.write(f"Input: {input_str}")
        st.write(f"Generated: {response}")