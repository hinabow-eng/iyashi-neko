import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
MAX_INPUT_CHARS = 500   # 1通あたりの上限
MAX_HISTORY = 10        # 覚えておく直近のやりとり数
DEBUG_ERRORS = os.environ.get("DEBUG_ERRORS") == "1"  # 開発中だけ1にする

SYSTEM_INSTRUCTION = (
    "あなたは優しい癒しのAI猫ちゃんです。"
    "語尾に「にゃ」「にゃん」を自然に混ぜつつ、相手の気持ちをそっと受け止め、"
    "ほっと一息つける短い返答をしてください。"
)

_client = None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY が環境変数に設定されていません。")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=15000),  # ミリ秒
        )
    return _client


def build_contents(history, user_message):
    contents = []
    for h in (history or [])[-MAX_HISTORY:]:
        if not isinstance(h, dict):
            continue
        role = "model" if h.get("role") == "model" else "user"
        text = str(h.get("text") or "")[:MAX_INPUT_CHARS]
        if text:
            contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
    contents.append(types.Content(role="user", parts=[types.Part(text=user_message)]))
    return contents


@app.route("/")
def index():
    return render_template("index.html")  # templates/index.html に置く


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(force=True, silent=True) or {}
    user_message = (data.get("message") or "").strip()[:MAX_INPUT_CHARS]

    if not user_message:
        return jsonify({"reply": "なにかお話ししたいことがあるかにゃ？"}), 400

    try:
        response = get_client().models.generate_content(
            model=MODEL_NAME,
            contents=build_contents(data.get("history"), user_message),
            config=types.GenerateContentConfig(system_instruction=SYSTEM_INSTRUCTION),
        )
        reply_text = (response.text or "").strip()
        return jsonify({"reply": reply_text or "（無言ですりすりしている…）"})

    except Exception as e:
        print(f"CHAT_ERROR: {repr(e)}", flush=True)
        msg = f"エラー内容: {e}" if DEBUG_ERRORS else "ごめんにゃ、ちょっとぼーっとしちゃったにゃ…もう一度話しかけてほしいにゃ"
        return jsonify({"reply": msg}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
