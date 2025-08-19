# app.py
from flask import Flask, request, jsonify, render_template_string, session
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import pandas as pd
import uuid
from collections import Counter

app = Flask(__name__)
app.secret_key = "supersecret"

# ---------------------------
# Knowledge Base (FAQ dataset)
# ---------------------------
data = {
    "question": [
        "How do I reset my password?",
        "What is your refund policy?",
        "How can I contact support?",
        "Do you offer international shipping?"
    ],
    "answer": [
        "To reset your password go to Settings → Account → Reset password. You’ll get a reset email in a few minutes.",
        "We offer a full refund within 30 days of purchase. Contact billing@company.com with your order id.",
        "You can contact support at support@company.com or call +1-555-0100 between 9am-6pm UTC.",
        "Yes, we ship internationally. Delivery times vary depending on your country."
    ]
}
df = pd.DataFrame(data)

# ---------------------------
# Analytics storage (in-memory)
# ---------------------------
analytics = {"questions": Counter(), "ratings": {"positive":0,"negative":0}}

# ---------------------------
# ML Model & Embeddings
# ---------------------------
MODEL_NAME = "all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)
texts = (df["question"] + " " + df["answer"]).tolist()
embeddings = model.encode(texts, convert_to_numpy=True)

def query_answer(query, top_k=3, threshold=0.4):
    """Return top_k answers for any user query"""
    q_emb = model.encode([query], convert_to_numpy=True)[0]
    sims = cosine_similarity([q_emb], embeddings)[0]
    idxs = np.argsort(sims)[::-1][:top_k]

    results = []
    for i in idxs:
        results.append({
            "question": df.loc[i, "question"],
            "answer": df.loc[i, "answer"],
            "score": float(sims[i])
        })

    return {"results": results}

# ---------------------------
# Save chat helper
# ---------------------------
def save_chat(sender, message, msg_id):
    if 'history' not in session:
        session['history'] = []
    session['history'].append({"sender":sender,"message":message,"id":msg_id})

# ---------------------------
# Flask Routes
# ---------------------------
@app.route("/")
def home():
    if 'history' not in session:
        session['history'] = []

    html = """ 
    <!doctype html>
    <html>
    <head>
        <title>AI Support Chatbot</title>
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <style>
            body { font-family: Arial; margin:0; padding:0; background:#f7f7f7; transition: background 0.3s, color 0.3s;}
            #chat-container { width: 90%; max-width:700px; margin: 20px auto; background:white; border-radius:10px; padding:20px; box-shadow: 0 0 10px rgba(0,0,0,0.1);}
            .msg { padding:10px 15px; margin:10px; border-radius:10px; max-width:80%; display:inline-block; clear:both; word-wrap: break-word; position:relative;}
            .user { background:#0084ff; color:white; float:right; text-align:right;}
            .bot { background:#e5e5ea; color:black; float:left; text-align:left;}
            #input-area { margin-top:10px; display:flex; flex-wrap:wrap; }
            #msg { flex:1; padding:10px; border-radius:5px; border:1px solid #ccc; min-width:60%; margin-bottom:5px;}
            button { padding:10px 15px; margin-left:5px; border:none; background:#0084ff; color:white; border-radius:5px; cursor:pointer;}
            button:hover { background:#006bbd; }
            #theme-btn { background:#444; float:right; margin-bottom:10px; }
            #theme-btn:hover { background:#222; }
            .suggestion { background:#f0f0f0; border-radius:5px; padding:5px 10px; margin:3px; display:inline-block; cursor:pointer;}
            .rating { cursor:pointer; margin-left:5px; font-weight:bold;}
            @media (max-width:600px){ #chat-container { width:95%; } }
        </style>
    </head>
    <body>
        <div id="chat-container">
            <button id="theme-btn" onclick="toggleTheme()">Toggle Dark/Light Mode</button>
            <h2>AI Support Chatbot</h2>
            <div id="suggestions"></div>
            <div id="chat-box" style="height:400px; overflow-y:auto; border:1px solid #ccc; padding:10px; border-radius:10px;"></div>
            <div id="input-area">
                <input id="msg" placeholder="Type your question"/>
                <button onclick="send()">Ask</button>
                <button onclick="exportPDF()">Download PDF</button>
            </div>
        </div>

        <script src="https://cdnjs.cloudflare.com/ajax/libs/jspdf/2.5.1/jspdf.umd.min.js"></script>
        <script>
            let dark = false;

            function toggleTheme(){
                dark = !dark;
                if(dark){ document.body.style.background="#222"; document.body.style.color="#fff"; }
                else{ document.body.style.background="#f7f7f7"; document.body.style.color="#000"; }
            }

            async function loadHistory(){
                const res = await fetch('/history');
                const data = await res.json();
                const chatBox = document.getElementById('chat-box');
                chatBox.innerHTML = '';
                data.forEach(m => {
                    const cls = m.sender==='user' ? 'user' : 'bot';
                    let avatar = m.sender==='user' ? "👤" : "🤖";
                    let html = '<div class="msg '+cls+'">'+avatar+' '+m.message+'</div>';
                    chatBox.innerHTML += html;
                });
                chatBox.scrollTop = chatBox.scrollHeight;
            }

            async function loadSuggestions(){
                const data = await fetch('/suggestions').then(r=>r.json());
                const sugBox = document.getElementById('suggestions');
                sugBox.innerHTML = '';
                data.forEach(q=>{
                    let div = document.createElement('div');
                    div.className = 'suggestion';
                    div.innerText = q;
                    div.onclick = ()=>{document.getElementById('msg').value=q; send();};
                    sugBox.appendChild(div);
                });
            }

            async function send(){
                let chatBox = document.getElementById('chat-box');
                const msgInput = document.getElementById("msg");
                const message = msgInput.value;
                if(!message) return;

                chatBox.innerHTML += '<div class="msg user">👤 '+message+'</div>';
                chatBox.scrollTop = chatBox.scrollHeight;
                msgInput.value = '';

                chatBox.innerHTML += '<div class="msg bot">🤖 Typing...</div>';
                chatBox.scrollTop = chatBox.scrollHeight;

                const res = await fetch('/chat', {
                    method:'POST',
                    headers:{'Content-Type':'application/json'},
                    body: JSON.stringify({message})
                });
                const j = await res.json();

                chatBox.innerHTML = chatBox.innerHTML.replace('<div class="msg bot">🤖 Typing...</div>', '');

                j.answers.forEach(a=>{
                    chatBox.innerHTML += '<div class="msg bot">🤖 '+a.text+'</div>';
                });

                chatBox.scrollTop = chatBox.scrollHeight;
            }

            function exportPDF(){
                const { jsPDF } = window.jspdf;
                const doc = new jsPDF();
                let text = "";
                document.querySelectorAll('#chat-box .msg').forEach(e=>{
                    text += e.textContent + "\\n\\n";
                });
                doc.text(text, 10, 10);
                doc.save("chat_history.pdf");
            }

            window.onload = ()=>{ 
                loadHistory(); 
                loadSuggestions(); 
                setTimeout(()=>sendMessage("Hello! I'm your AI assistant. How can I help you today?"), 500);
            };

            async function sendMessage(msg){
                const chatBox = document.getElementById('chat-box');
                chatBox.innerHTML += '<div class="msg bot">🤖 '+msg+'</div>';
                chatBox.scrollTop = chatBox.scrollHeight;
            }
        </script>
    </body>
    </html>
    """
    return render_template_string(html)

# ---------------------------
# API endpoints
# ---------------------------
@app.route("/history")
def history():
    return jsonify(session.get('history', []))

@app.route("/suggestions")
def suggestions():
    popular = [q for q,_ in analytics['questions'].most_common(3)]
    return jsonify(list(dict.fromkeys(popular + df['question'].tolist())))

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True)
    user_message = data.get("message","")
    if not user_message:
        return jsonify({"error":"No message provided"}),400

    analytics['questions'][user_message] += 1
    history = session.get('history', [])

    msg_id_user = str(uuid.uuid4())
    save_chat("user", user_message, msg_id_user)

    resp = query_answer(user_message)

    answers = []
    for r in resp['results'][:3]:  # always send top 3
        msg_id_bot = str(uuid.uuid4())
        answers.append({"id": msg_id_bot, "text": r['answer']})
        save_chat("bot", r['answer'], msg_id_bot)

    session['history'] = session.get('history', [])
    return jsonify({"answers": answers})

# ---------------------------
# Run server
# ---------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
