import os
from flask import Flask, render_template, request, jsonify
from google import genai
from google.genai import types

app = Flask(__name__)

SYSTEM_INSTRUCTION = (
    "あなたは優しい癒しのAI猫ちゃんです。"
    "語尾に「にゃ」「にゃん」を自然に混ぜつつ、相手の気持ちをそっと受け止め、"
    "ほっと一息つける短い返答をしてください。"
)

PREFERRED_MODELS = [
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
]


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が環境変数に設定されていません。")
    return genai.Client(api_key=api_key)


def get_candidate_models(client: genai.Client) -> list[str]:
    available = []
    try:
        for m in client.models.list():
            name = getattr(m, "name", "") or ""
            short_name = name.removeprefix("models/")
            actions = getattr(m, "supported_actions", None) or []
            if not actions or "generateContent" in actions:
                if short_name and short_name not in available:
                    available.append(short_name)
    except Exception as list_err:
        print(f"LIST_MODELS_ERROR: {repr(list_err)}", flush=True)

    ordered = []
    for pref in PREFERRED_MODELS:
        if pref in available and pref not in ordered:
            ordered.append(pref)
    for m in available:
        if "gemini" in m and m not in ordered:
            ordered.append(m)
    for pref in PREFERRED_MODELS:
        if pref not in ordered:
            ordered.append(pref)
    return ordered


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
        candidates = get_candidate_models(client)
        print(f"CANDIDATE_MODELS: {candidates[:8]}", flush=True)

        for model_name in candidates:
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

        raise last_error or RuntimeError("空の応答が返ってきました。")

    except Exception as e:
        print(f"CHAT_ERROR: {repr(e)}", flush=True)
        return jsonify({"reply": f"エラー内容: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
