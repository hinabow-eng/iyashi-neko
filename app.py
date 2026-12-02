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


def get_client() -> genai.Client:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY が環境変数に設定されていません。")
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

    try:
        client = get_client()

        # 利用可能なモデル名を一覧取得（最大15件）
        models = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").removeprefix("models/")
            if name:
                models.append(name)
            if len(models) >= 15:
                break

        if not models:
            return jsonify({"reply": "エラー: 利用可能なモデルが0件でした。"}), 500

        # テキスト生成向けっぽいモデルを1つだけ選んで試す
        target = next(
            (
                m for m in models
                if "gemini" in m and not any(x in m for x in ["embedding", "imagen", "veo", "aqa", "tts"])
            ),
            models[0],
        )

        try:
            response = client.models.generate_content(
                model=target,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                ),
            )
            reply_text = (response.text or "").strip()
            if reply_text:
                return jsonify({"reply": reply_text})
            return jsonify({"reply": f"空応答 (使用モデル: {target} / 一覧: {', '.join(models)})"})
        except Exception as gen_err:
            return jsonify({
                "reply": f"失敗モデル: {target}\nエラー: {gen_err}\n一覧: {', '.join(models)}"
            }), 500

    except Exception as e:
        print(f"CHAT_ERROR: {repr(e)}", flush=True)
        return jsonify({"reply": f"エラー内容: {e}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
