"""
File: main.py
Phase 1 — Product catalog API for the modest fashion e-commerce store.
Phase 2 — Order status lookup endpoint.
Phase 3 — POST /chat endpoint connected to the LLM (see bot.py).
Phase 5 — /chat accepts optional session_id + returns escalate_to_human.
Phase 8 — Serves the web chat UI at http://127.0.0.1:8000/

Run with:   uvicorn main:app --reload
Then open:  http://127.0.0.1:8000/        (the chat UI)
            http://127.0.0.1:8000/docs    (the API docs)
"""

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import bot  # our chatbot logic from bot.py

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

DATA_FILE = Path(__file__).resolve().parent / "data" / "products.csv"
ORDERS_FILE = Path(__file__).resolve().parent / "data" / "orders.csv"

app = FastAPI(title="Modest Fashion Store API", version="0.8.0")


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


def load_products() -> pd.DataFrame:
    """Read products.csv into a pandas DataFrame."""
    if not DATA_FILE.exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"data/products.csv not found. I looked here: {DATA_FILE} "
                "- check that this folder exists and the file is not "
                "secretly named products.csv.txt"
            ),
        )
    return pd.read_csv(DATA_FILE)


def load_orders() -> pd.DataFrame:
    """Read orders.csv into a pandas DataFrame."""
    if not ORDERS_FILE.exists():
        raise HTTPException(
            status_code=500,
            detail=(
                f"data/orders.csv not found. I looked here: {ORDERS_FILE} "
                "- check that the file exists in the data folder."
            ),
        )
    return pd.read_csv(ORDERS_FILE)


# ---------------------------------------------------------------------------
# Endpoints — Web UI (Phase 8)
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def home():
    """Serve the chat page. include_in_schema=False keeps this out of
    the Swagger docs, which are for the JSON API."""
    return FileResponse(Path(__file__).resolve().parent / "static" / "index.html")


# ---------------------------------------------------------------------------
# Endpoints — Products (Phase 1)
# ---------------------------------------------------------------------------

@app.get("/products")
def get_products(category: str | None = None, color: str | None = None):
    """Return products, optionally filtered by category and/or color."""
    df = load_products()

    if category is not None:
        mask = df["category"].str.contains(category, case=False, na=False, regex=False)
        df = df[mask]

    if color is not None:
        mask = df["colors"].str.contains(color, case=False, na=False, regex=False)
        df = df[mask]

    df = df.copy()
    df["sizes"] = df["sizes"].str.split("|", regex=False)
    df["colors"] = df["colors"].str.split("|", regex=False)

    products = df.to_dict(orient="records")
    return {"count": len(products), "products": products}


# ---------------------------------------------------------------------------
# Endpoints — Orders (Phase 2)
# ---------------------------------------------------------------------------

@app.get("/orders/{order_id}")
def get_order(order_id: str):
    """Look up a single order by its ID, e.g. /orders/MF-1001."""
    df = load_orders()
    df = df.fillna("")

    match = df[df["order_id"].str.lower() == order_id.strip().lower()]

    if match.empty:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Order '{order_id}' was not found. "
                "Please double-check the order number "
                "(example: MF-1001)."
            ),
        )

    return match.iloc[0].to_dict()


# ---------------------------------------------------------------------------
# Endpoints — Chat (Phase 3 + Phase 5)
# ---------------------------------------------------------------------------

@app.post("/chat")
def chat_endpoint(request: ChatRequest):
    """Accept a customer message and return the bot's reply.

    Body:    {"message": "...", "session_id": "optional-id"}
    Returns: {"reply": "...", "escalate_to_human": true/false}
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Please send a non-empty message.")

    reply, escalate = bot.chat(request.message, session_id=request.session_id)

    return {"reply": reply, "escalate_to_human": escalate}