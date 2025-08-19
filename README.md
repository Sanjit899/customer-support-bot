# AI Customer Support Chatbot

A smart AI-powered chatbot for customer support using **Python**, **Flask**, and **Sentence Transformers**.  
It answers FAQs, keeps chat history, offers suggested questions, supports dark/light mode, and allows exporting chat history as PDF.

---

## 🚀 Features

- ML-based FAQ matching using **sentence-transformers**
- Real-time web chat interface with **Flask**
- Suggested questions for faster interaction
- Dark/Light mode toggle
- Download chat history as **PDF**
- Session-based chat history
- Simple analytics for tracking question frequency and feedback
- Fallback for unrecognized queries

---

## 💻 Technologies Used

- **Python 3**
- **Flask**
- **Sentence Transformers** (`all-MiniLM-L6-v2`)
- **scikit-learn** (for cosine similarity)
- **pandas**, **numpy**
- **jsPDF** for client-side PDF export

---

customer-support-bot/
│
├── app.py # Main backend + ML code in a single file
├── requirements.txt # Python dependencies
├── README.md # Project documentation
└── (optional: faqs.csv) # External FAQ dataset if you expand


---

## ⚡ Installation & Run

1. Clone the repository:

```bash
git clone https://github.com/your-username/customer-support-bot.git
cd customer-support-bot

Create and activate a virtual environment (optional but recommended):
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate

Install dependencies:
pip install -r requirements.txt

Run the application:
python app.py

Open your browser at http://127.0.0.1:5000


📈 Usage

Type your question in the chat box

Click Ask to get an answer

Use Download PDF to save chat history

Click suggested questions to quickly ask common queries

Rate responses using 👍 or 👎

🔖 License

This project is open-source and free to use.


---

If you want, I can also **add badges, GIFs, and a more resume-friendly summary** so your GitHub repo looks very professional and stands out.  

Do you want me to do that next?








## 📂 Project Structure

