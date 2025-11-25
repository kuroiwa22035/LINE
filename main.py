from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from linebot import LineBotApi, WebhookParser
from linebot.models import MessageEvent, TextMessage, TextSendMessage
from dotenv import load_dotenv
import os
import requests

load_dotenv()

# === LINE API 設定 ===
CHANNEL_SECRET = os.getenv("LINE_CHANNEL_SECRET")
CHANNEL_ACCESS_TOKEN = os.getenv("LINE_CHANNEL_ACCESS_TOKEN")
HF_TOKEN = os.getenv("HF_TOKEN")

if CHANNEL_SECRET is None:
    raise Exception("❌ LINE_CHANNEL_SECRET が .env に設定されていません")

if CHANNEL_ACCESS_TOKEN is None:
    raise Exception("❌ LINE_CHANNEL_ACCESS_TOKEN が .env に設定されていません")

if HF_TOKEN is None:
    raise Exception("❌ HF_TOKEN が .env に設定されていません")

line_bot_api = LineBotApi(CHANNEL_ACCESS_TOKEN)
parser = WebhookParser(CHANNEL_SECRET)

# === FastAPI ===
app = FastAPI()

# === 会話履歴（シンプル版）===
conversation_history = {}


# =============================================
#  HuggingFace API 呼び出し（Gemma2最適化）
# =============================================
def call_huggingface(prompt: str, user_id: str) -> str:
    # HuggingFace Inference Providers (OpenAI互換エンドポイント)
    url = "https://router.huggingface.co/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }

    # 会話履歴を取得（最新3件まで保持）
    if user_id not in conversation_history:
        conversation_history[user_id] = []
    
    history = conversation_history[user_id][-3:]  # 最新3件
    
    # メッセージ形式に変換（OpenAI互換）
    messages = []
    for h in history:
        messages.append({"role": "user", "content": h['user']})
        messages.append({"role": "assistant", "content": h['bot']})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": "google/gemma-2-2b-it",
        "messages": messages,
        "max_tokens": 200,
        "temperature": 0.8,
        "top_p": 0.9
    }

    try:
        response = requests.post(url, headers=headers, json=payload, timeout=60)

        try:
            data = response.json()
        except Exception:
            return f"⚠️JSONエラー: {response.text[:100]}"

        print("=== HF RAW ===")
        print(data)
        print("================")

        # エラーハンドリング
        if "error" in data:
            error_msg = data.get("error", "不明なエラー")
            if isinstance(error_msg, dict):
                error_msg = error_msg.get("message", str(error_msg))
            # モデルロード中の場合
            if "loading" in str(error_msg).lower():
                return "🤖 AIを起動中です...少々お待ちください（約20秒）"
            return f"⚠️エラー: {error_msg}"

        # OpenAI互換のレスポンス形式
        reply_text = ""
        if "choices" in data and len(data["choices"]) > 0:
            choice = data["choices"][0]
            if "message" in choice and "content" in choice["message"]:
                reply_text = choice["message"]["content"].strip()
            elif "text" in choice:
                reply_text = choice["text"].strip()

        if not reply_text:
            return f"⚠️予期しないレスポンス: {str(data)[:100]}"

        # 会話履歴に追加
        conversation_history[user_id].append({
            "user": prompt,
            "bot": reply_text
        })
        
        # 履歴が5件を超えたら古いものを削除
        if len(conversation_history[user_id]) > 5:
            conversation_history[user_id] = conversation_history[user_id][-5:]

        return reply_text

    except requests.exceptions.Timeout:
        return "⏱️タイムアウトしました。もう一度お試しください。"
    except Exception as e:
        return f"⚠️例外エラー: {str(e)}"


# =============================================
#  LINE Webhook
# =============================================
@app.post("/webhook")
async def webhook(request: Request):
    signature = request.headers.get("X-Line-Signature", "")
    body = await request.body()
    body = body.decode("utf-8")

    try:
        events = parser.parse(body, signature)
    except Exception as e:
        print("❌ Webhook parse error:", e)
        return JSONResponse(status_code=400, content={"message": "signature error"})

    for event in events:
        if isinstance(event, MessageEvent) and isinstance(event.message, TextMessage):
            user_message = event.message.text
            user_id = event.source.user_id  # ユーザーIDを取得

            # 特殊コマンド：会話履歴リセット
            if user_message.lower() in ["/reset", "リセット", "履歴削除"]:
                if user_id in conversation_history:
                    del conversation_history[user_id]
                reply_text = "🔄 会話履歴をリセットしました！"
            else:
                # HuggingFace へ送る
                reply_text = call_huggingface(user_message, user_id)

            # LINE へ返信
            line_bot_api.reply_message(
                event.reply_token,
                TextSendMessage(text=reply_text)
            )

    return JSONResponse(status_code=200, content={"message": "ok"})


# =============================================
#  動作確認用
# =============================================
@app.get("/")
def root():
    return {
        "status": "ok", 
        "message": "LINE Bot + Gemma2 Running",
        "model": "google/gemma-2-2b-it",
        "endpoint": "router.huggingface.co"
    }