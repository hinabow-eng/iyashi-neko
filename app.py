import os
import time
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

# メインと混雑時（503）の予備モデル
MODELS_TO_TRY = [
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
]

SYSTEM_INSTRUCTION = (
    "あなたは優しい癒しのAI猫ちゃんです。"
    "語尾に「にゃ」「にゃん」を自然に混ぜつつ、相手の気持ちをそっと受け止め、"
    "ほっと一息つける短い返答をしてください。"
)


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が設定されていません。")
    return genai.Client(api_key=api_key)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "なにかお話ししたいことがあるかにゃ？"}), 400

    last_error = None
    try:
        client = get_client()
        for model_name in MODELS_TO_TRY:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=user_message,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                    ),
                )
                reply_text = (response.text or "").strip()
                if reply_text:
                    return jsonify({"reply": reply_text})
            except Exception as model_err:
                last_error = model_err
                print(f"MODEL_ERROR [{model_name}]: {repr(model_err)}", flush=True)
                time.sleep(0.5)

        raise last_error or RuntimeError("空の応答が返ってきました。")

    except Exception as e:
        print(f"CHAT_ERROR: {repr(e)}", flush=True)
        return jsonify({"reply": f"エラー内容: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
