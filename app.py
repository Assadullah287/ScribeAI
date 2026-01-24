import os
import re
from datetime import datetime
from dotenv import load_dotenv
from flask import Flask, render_template, request, flash
from openai import OpenAI

# ✅ Load .env from the same folder as this file
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-change-me")

# ✅ Read from .env (never hardcode keys)
API_KEY = os.getenv("OPENAI_API_KEY")

# For OpenRouter, model typically looks like: openai/gpt-4o-mini
MODEL = os.getenv("OPENAI_MODEL", "openai/gpt-4o-mini")

if not API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY. Put it in .env as OPENAI_API_KEY=your_key")

# ✅ OpenRouter compatible
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)

TONES = {
    "Professional": "Professional, confident, clear. Polite and concise. Business-ready.",
    "Friendly": "Warm, friendly, natural. Positive and supportive. Still respectful.",
    "Apologetic": "Sincere apology, takes responsibility, respectful tone. Clear next steps.",
    "Short & direct": "Very brief, direct, minimal fluff. Clear action request.",
    "Formal": "Highly formal, respectful, traditional business wording. Proper etiquette."
}

GENERATE_TRIGGERS = [
    r"\bwrite\s+me\s+an\s+email\b",
    r"\bwrite\s+an\s+email\b",
    r"\bcompose\s+an\s+email\b",
    r"\bdraft\s+an\s+email\b",
    r"\bemail\s+to\b",
    r"\bmail\s+to\b",
    r"\bcreate\s+an\s+email\b",
    r"\bneed\s+an\s+email\b",
]

# A few common “rough message” patterns
REWRITE_HINTS = ["dear ", "hi ", "hello", "regards", "sincerely", "thanks", "thank you"]


def detect_mode(user_text: str) -> str:
    """Returns 'generate' or 'rewrite'."""
    text = (user_text or "").strip().lower()

    for pattern in GENERATE_TRIGGERS:
        if re.search(pattern, text):
            return "generate"

    # If user pasted something that looks like an email
    if any(h in text for h in REWRITE_HINTS) and len(text) > 40:
        return "rewrite"

    # If it's short and looks like a request, treat as generate
    if len(text.split()) <= 8:
        return "generate"

    return "rewrite"


def build_instructions() -> str:
    """
    Stronger formatting constraints so the UI output is consistent.
    """
    return (
        "You are an expert email writing assistant.\n"
        "You must either (A) GENERATE a complete email from a request OR (B) REWRITE a rough email.\n\n"
        "Hard rules (must follow):\n"
        "1) Do NOT invent personal details (names, phone numbers, addresses, IDs). Use placeholders like [Your Name], [Recipient Name], [Company], [Date].\n"
        "2) Output MUST be exactly this structure (with these labels):\n"
        "Subject: ...\n"
        "Greeting: ...\n"
        "Body:\n"
        "...\n"
        "Closing: ...\n"
        "3) Keep the email realistic for daily life (leave request, apology, follow-up, complaint, inquiry, etc.).\n"
        "4) Be helpful: include a clear ask, timeline, and next step when appropriate.\n"
        "5) Keep language simple and natural; avoid overly fancy words.\n"
    )


def build_prompt(user_input: str, tone_label: str, mode: str, include_subject: bool, add_bullets: bool) -> str:
    tone_desc = TONES.get(tone_label, TONES["Professional"])

    # Preferences
    subject_rule = (
        "Include a strong, relevant subject line."
        if include_subject
        else "Do NOT create a subject line; still output 'Subject:' but write 'Subject: (not requested)'."
    )

    bullet_rule = (
        "If helpful, include 2-5 bullet points inside Body (only if appropriate)."
        if add_bullets
        else "Avoid bullet points unless absolutely necessary."
    )

    # Add gentle clarification behaviour without asking questions
    assumptions_rule = (
        "If the user request is missing details, make safe assumptions and use placeholders.\n"
        "Example placeholders: [Recipient Name], [Your Name], [Date]."
    )

    if mode == "generate":
        return (
            "Task: GENERATE a brand-new email.\n"
            f"Tone: {tone_label} — {tone_desc}\n"
            f"Subject preference: {subject_rule}\n"
            f"Formatting preference: {bullet_rule}\n"
            f"{assumptions_rule}\n\n"
            "User request:\n"
            f"{user_input}\n"
        )

    return (
        "Task: REWRITE the email/message below.\n"
        f"Tone: {tone_label} — {tone_desc}\n"
        f"Subject preference: {subject_rule}\n"
        f"Formatting preference: {bullet_rule}\n"
        f"{assumptions_rule}\n\n"
        "User text:\n"
        f"{user_input}\n"
        "Rewrite it while keeping the original meaning, improving clarity and professionalism.\n"
    )


def call_ai(prompt: str) -> str:
    """
    Chat Completions call. Works with openai==1.40.6 + OpenRouter base_url.
    """
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": build_instructions()},
            {"role": "user", "content": prompt},
        ],
        temperature=0.7,   # slightly more natural
        max_tokens=750,
    )
    return resp.choices[0].message.content.strip()


@app.route("/", methods=["GET", "POST"])
def index():
    output = ""
    user_text = ""
    tone = "Professional"
    mode = "rewrite"
    include_subject = True
    add_bullets = False

    if request.method == "POST":
        user_text = request.form.get("email_text", "").strip()
        tone = request.form.get("tone", "Professional")
        include_subject = request.form.get("include_subject") == "on"
        add_bullets = request.form.get("add_bullets") == "on"

        if not user_text:
            flash("Please type a request or paste a rough email first.", "warning")
            return render_template(
                "index.html",
                output=output,
                user_text=user_text,
                tone=tone,
                mode=mode,
                include_subject=include_subject,
                add_bullets=add_bullets,
                year=datetime.now().year,
            )

        mode = detect_mode(user_text)
        prompt = build_prompt(user_text, tone, mode, include_subject, add_bullets)

        try:
            output = call_ai(prompt)
        except Exception as e:
            # Show a friendly message in UI, real details in terminal
            print("API ERROR:", repr(e))
            output = "Error calling AI API. Please check your API key, model, and internet connection."
            flash("API call failed. Check your API key, model name, and internet connection.", "danger")

    return render_template(
        "index.html",
        output=output,
        user_text=user_text,
        tone=tone,
        mode=mode,
        include_subject=include_subject,
        add_bullets=add_bullets,
        year=datetime.now().year,
    )


if __name__ == "__main__":
    app.run(debug=True)
