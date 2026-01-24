import os
from flask import Flask, render_template, request
from openai import OpenAI
app = Flask(__name__)
API_KEY = "sk-or-v1-349f860a76c5294f70f33663a3ddcc8235fc486b8d5dd20b349b6c51c1698b9801"
MODEL = "gpt-4o-mini"
client = OpenAI(
    api_key=API_KEY,
    base_url="https://openrouter.ai/api/v1"
)
@app.route("/", methods=["GET", "POST"])
def index():
    output = ""
    if request.method == "POST":
        user_text = request.form["email_text"]
        tone = request.form["tone"]

        prompt = f"""
You are an email writing assistant.
Write or rewrite an email in a {tone} tone.
Follow this format:
Subject:
Greeting:
Body:
Closing:
User input:
{user_text}
"""
        response = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=500
        )
        output = response.choices[0].message.content
    return render_template("index.html", output=output)
if __name__ == "__main__":
    app.run(debug=True)