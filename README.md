🔍 Lost & Found Matcher
An AI-powered image similarity search engine built with Streamlit. This application helps users find lost items by matching uploaded photos against a reported database using state-of-the-art Computer Vision (ViT) or lightweight perceptual hashing.

✨ Key Features
Dual-Engine CV Pipeline: Uses Vision Transformers (ViT) for high-accuracy matching.

Smart Search: Upload a photo of a found item to instantly see the top 10 most similar lost reports.

Report System: Easy-to-use form to report lost items including photo upload, category selection, and location tracking.

Interactive Gallery: Browse the entire database with real-time filtering by category or item name.

Dark-Mode UI: Custom CSS-styled interface with similarity progress bars and rank-based highlighting.

⚙️ Technical Architecture
The app uses a hybrid approach to compute image embeddings:

Primary (Deep Learning): If torch and timm are installed, it utilizes a Vision Transformer (ViT-Small) to generate high-dimensional feature vectors. Similarity is calculated via Cosine Similarity.

🚀 Getting Started
1. Prerequisites
Ensure you have Python 3.8+ installed.

2. Installation
Install the required dependencies using pip:

Bash
pip install -r requirements.txt
3. Project Structure
Your directory should look like this:

Plaintext
.
├── app.py               # Main Streamlit application
├── gallery_meta.json    # Database (generated automatically)
├── gallery/             # Folder containing uploaded images
└── README.md           
└── requirements.txt

4. Running the App
Navigate to the project folder and run:

Bash
streamlit run app.py