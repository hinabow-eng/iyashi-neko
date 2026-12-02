import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

# 軽量・高速モデルに固定
MODEL_NAME = "gemini-3.6-flash"

SYSTEM_INSTRUCTION = (
    "あなたは優しい癒しのAI猫ちゃんです。"
    "語尾に「にゃ」「にゃん」を自然に混ぜつつ、相手の気持ちをそっと受け止め、"
    "ほっと一息つける短い返答をしてください。"
)


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が環境変数に設定されていません。")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=10000),  # 10秒でタイムアウト
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "なにかお話ししたいことがあるかにゃ？"}), 400

    try:
        client = get_client()
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
            ),
        )
        reply_text = (response.text or "").strip()
        if not reply_text:
            return jsonify({"reply": "（無言ですりすりしている…）"})
        return jsonify({"reply": reply_text})

    except Exception as e:
        print(f"CHAT_ERROR: {repr(e)}", flush=True)
        return jsonify({"reply": f"エラー内容: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
