Empathetic Chatbot
Overview
The Empathetic Chatbot is a conversational AI model designed to generate empathetic responses based on a user's emotion, situation, and utterance. Built using a Transformer model trained on the EmpatheticDialogues dataset (~69k conversation pairs), it takes inputs in the format Emotion: <emotion> | Situation: <situation> | Customer: <customer_utterance> Agent: and generates appropriate agent responses. The model is deployed as an interactive web app using Streamlit, accessible locally or via Streamlit Community Cloud.
This project was developed as part of a machine learning task to create an empathetic conversational agent. The current model achieves a BLEU score of 0.0131 (after 10 epochs), with plans for further fine-tuning to improve response quality.
Features

Input Format: Accepts emotion (e.g., afraid, sad, happy), situation description, and customer utterance.
Model: Transformer-based architecture (d_model=256, 4 layers) trained on a custom dataset.
Tokenizer: SentencePiece tokenizer for text processing.
Inference: Uses beam search (beam_width=3) for better response generation.
UI: Streamlit web app with text inputs and example buttons for easy interaction.
Deployment: Hosted on Streamlit Community Cloud for public access.

Repository Structure
empathetic-chatbot/
├── app.py                 # Streamlit app script
├── model.pt               # Trained Transformer model weights
├── empathetic.model       # SentencePiece tokenizer model
├── empathetic.vocab       # SentencePiece tokenizer vocabulary
├── requirements.txt       # Python dependencies
├── README.md              # This file

Setup Instructions
Prerequisites

Python 3.8+
Git
GitHub account
Streamlit Community Cloud account (for deployment)
Files: model.pt, empathetic.model, empathetic.vocab

Dependencies
Install required Python packages:
pip install streamlit>=1.28.0 torch>=2.0.0 sentencepiece>=0.1.99

Local Setup

Clone the repository:git clone https://github.com/your-username/empathetic-chatbot.git
cd empathetic-chatbot


Ensure model.pt, empathetic.model, empathetic.vocab are in the repository root.
Install dependencies:pip install -r requirements.txt


Run the Streamlit app locally:streamlit run app.py


Open the app in your browser at http://localhost:8501.

Running in Google Colab (Alternative)

Upload app.py, model.pt, empathetic.model, empathetic.vocab to Colab:from google.colab import files
uploaded = files.upload()


Install dependencies:!pip install streamlit torch sentencepiece pyngrok


Save app.py:with open('app.py', 'w') as f:
    f.write('''[Paste app.py content]''')


Set up Ngrok for public access:from pyngrok import ngrok
!ngrok authtoken YOUR_AUTH_TOKEN  # Replace with your Ngrok token
!streamlit run app.py &>/dev/null&
public_url = ngrok.connect(8501)
print(f"Streamlit app running at: {public_url}")


Access the app via the Ngrok URL.

Deployment on Streamlit Community Cloud

Push files to GitHub:
Create a repository (e.g., empathetic-chatbot).
Upload app.py, model.pt, empathetic.model, empathetic.vocab, requirements.txt.
Commit and push:git add .
git commit -m "Initial commit"
git push origin main




Deploy:
Sign in to share.streamlit.io with GitHub.
Click "New app" > Select your repository > Set app.py as the main file.
Deploy (takes ~2-5 minutes).


Access the app at the provided URL (e.g., https://your-app-name.streamlit.app).

Usage

Open the app (locally or via Streamlit Cloud).
Enter:
Emotion: e.g., afraid, sad, happy.
Situation: A brief description (e.g., a man was following me home last night . i had to walk really fast to avoid him catching up .).
Customer Utterance: Customer's statement (e.g., thank goodness . do you know who he was ?).


Click "Generate Response" or use example buttons.
View the generated empathetic response.

Example Inputs and Outputs

Input: Emotion: afraid | Situation: a man was following me home last night . i had to walk really fast to avoid him catching up . | Customer: thank goodness . do you know who he was ? Agent:
Output (after fine-tuning): that sounds really scary . i m glad you re safe . did you report it ?


Input: Emotion: sad | Situation: i just lost my job and i m feeling really down about it . | Customer: it was so sudden . i didn t see it coming . Agent:
Output: i m so sorry to hear that . are you doing okay ?


Input: Emotion: happy | Situation: i got accepted into my dream college ! | Customer: i m so excited i can t believe it ! Agent:
Output: that s amazing ! congratulations on getting into your dream college !



Note: Current model performance (BLEU: 0.0131) may produce suboptimal responses. Fine-tuning is recommended (see below).
Project Status

Training: Model trained for 10 epochs (d_model=256, 4 layers) with BLEU score of 0.0131.
Issues: Low BLEU score and occasional incoherent responses (e.g., "what kind of job ?" for college acceptance).
Next Steps:
Fine-tune for 10-20 more epochs with a learning rate scheduler (ReduceLROnPlateau).
Implement beam search in BLEU evaluation for better scoring.
Increase model capacity (e.g., d_model=512, 6 layers) if hardware allows.
Add a dropdown for emotions in the Streamlit app.
Collect user feedback for response quality.



Troubleshooting

Model Loading Error: Ensure model.pt is in the repo root. Use map_location='cpu' if deploying on CPU-only platforms:model.load_state_dict(torch.load('model.pt', map_location='cpu'))


Tokenizer Error: Verify empathetic.model and empathetic.vocab are present.
Streamlit Deployment Fails: Check logs in Streamlit Cloud for missing dependencies or file errors. Update requirements.txt if needed.
Poor Responses: Run fine-tuning script (see finetune_evaluate.py) to improve model performance.

Contributing
Contributions are welcome! Please:

Fork the repository.
Create a feature branch (git checkout -b feature-name).
Commit changes (git commit -m "Add feature").
Push to the branch (git push origin feature-name).
Open a pull request.

License
MIT License. See LICENSE for details.
Contact
For issues or suggestions, open a GitHub issue or contact your-email@example.com.