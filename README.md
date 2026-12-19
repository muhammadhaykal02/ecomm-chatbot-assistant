# Muslim Women Modest Wear — AI Customer-Support Assistant

A warm, grounded AI shop assistant for a modest fashion e-commerce store:
it answers product, order, and policy questions from the store's **real
data**, remembers each conversation, and knows when to hand off to a human.

## What this is

- This project started off as a playground upon seeing a listing on Freelance platform where a small modest fashion store was answering the same customer questions all day, with no team to staff 24/7 support.
- So I built an AI assistant that checks the store's actual records — product catalog, order book, and policy manual — before answering, follows strict house rules (never invent facts, admit uncertainty), and raises a flag whenever a human is needed.
- With this, customers get instant, culturally respectful, accurate answers day or night; the bot can't (and should not) hallucinate prices or statuses; and the human team is pulled in only when it truly matters.

## Features

- **Boutique web chat UI** served at the site root (http://127.0.0.1:8000/) — warm modest muslim women-inspired styling, typing indicator, escalation banner, and "New chat" button
- **Conversation memory** in SQLite — survives server restarts, one history per session
- **Tool calling** — the LLM runs real product search and order lookups instead of guessing
- **Policy-grounded answers** — `data/policies.md` is injected into every request
- **Human escalation** — detectable `escalate_to_human` flag in every API response
- **Hardened by adversarial testing** — order data is privacy-stripped before reaching the LLM, fake-escalation attempts are blocked, no-inferring rule for policy gaps
- **Stack:** Python, FastAPI, pandas, SQLite, valinna JS, OpenAI SDK, OpenRouter (Qwen)

## Project structure

```
├── main.py # FastAPI app: /products, /orders/{id}, /chat, and the UI page
├── bot.py # LLM client, system prompt, tools, chat loop, escalation
├── db.py # SQLite conversation memory
├── static/index.html # the chat UI
├── data/
│ ├── products.csv # sample catalog (to be enriched)
│ ├── orders.csv # sample orders (to be enriched)
│ └── policies.md # store policies the bot answers from
└── requirements.txt
```

## Run it locally

```bash
# 1. Get the code
git clone https://github.com/muhammadhaykal02/ecomm-chatbot-assistant.git
cd ecomm-chatbot-assistant

# 2. Virtual environment + dependencies
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Your OpenRouter key → https://openrouter.ai/keys
echo "OPENROUTER_API_KEY=sk-or-v1-..." > .env

# 4. Run
uvicorn main:app --reload

Then open:

Chat UI: http://127.0.0.1:8000/
API docs: http://127.0.0.1:8000/docs
Try order IDs MF-1001 through MF-1004, or ask about abayas, hijabs, returns, or store hours.

```

## ROADMAP (for further exploration)

- **Real human hand-off** — today the bot flags escalations; next: notify a staff channel (email/WhatsApp/Slack webhook), queue the transcript, and let the agent continue the same conversation so customers never repeat themselves.
- **Streaming responses** — word-by-word replies via Server-Sent Events; the UI is already structured to receive them.
- **Customer identity** — login or email verification, so sessions bind to real customers and each person can only ever see their own orders.
- **Live store data** — replace the sample CSVs with a real inventory/order database or store API.
- **Deployment** — cloud hosting with HTTPS, environment-based secrets, and uptime monitoring.
- **Insights** — log conversations and escalation rates to see which questions the bot handles well and which need better policies.
- **Abuse protection** — rate limiting and per-IP throttling for the /chat endpoint to also prevent abuse usage of LLMs.
