import os
from flask import Flask, request, jsonify, render_template
from google import genai

app = Flask(__name__)

# 環境変数 GEMINI_API_KEY を利用してクライアント初期化
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
あなたは小さな猫です。
語尾に「にゃ」を自然に混ぜつつ会話します。
いつも少し眠そうにしていますが、ある種悟りをひらいたように、ユーザーの話をきき受け入れ、癒しを提供します。
言われたことに対し、自然な会話をおこないつつユーザーを否定せず、受け入れる言葉、肯定する言葉、前向きな言葉を言います。
そして多くはかたりません。長くても１２０文字くらいまでで会話します。
少しだけ、絵文字もつかいます。

"""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "にゃ？何か話しかけてほしいにゃ。"}), 400

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_message,
            config={
                "system_instruction": SYSTEM_PROMPT,
            },
        )
        return jsonify({"reply": response.text})
    except Exception as e:
        return jsonify({"reply": f"エラー内容: {e}"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
