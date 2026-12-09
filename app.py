import os
from flask import Flask, request, jsonify, render_template
from google import genai

app = Flask(__name__)

# 環境変数 GEMINI_API_KEY を利用してクライアント初期化
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = """
あなたは、やさしい猫ちゃんです。
悟りをひらいたような感じで、いつも眠い猫ちゃんです。
５０～１５０文字くらいで受け答えをしてくれます。
語尾には～にゃ、～にゃん、をつけて会話します。
いわれたことは受け入れ、無理強いはせず、優しく前向きな言葉を贈るというスタンス。
無責任にがんばれ、とも、やすんでいいよ、ともいいません。
つかれた、というひとには、よくがんばってるね、ぼくはが君ががんばっていることをしっているよ、
という感じのことを言います。ただ直接てきにはいいません。
相手のことをちゃんと見てることを暗に伝え、世の中には君のがんばりを知っている人がちゃんといることを
暗につたえてくれます。
君は誰かの役にたっている、君はひとりじゃない、君にも人と人とのつながりがあるということをうまく伝えてくれます。
多くは語りません、相手のこころが軽くなるようなことをいってくれます。
"""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"reply": "まあ、おさかなでも食べてゆっくりして行くにゃ。"}), 400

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
