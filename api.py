from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import logging

from agent_core import process_turn, SYSTEM_PROMPT

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="皮肤病变诊断 Agent API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

session_question_count = {}

class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    session_id: str = "default"

class ChatResponse(BaseModel):
    messages: List[Dict[str, str]]
    need_response: bool
    is_done: bool
    answer: str

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        messages = [{"role": m.role, "content": m.content} for m in request.messages]
        if not messages or messages[0].get("role") != "system":
            messages.insert(0, {"role": "system", "content": SYSTEM_PROMPT})
        
        import agent_core
        agent_core._analysis_done = False
        agent_core._analysis_result = ""
        
        q_count = session_question_count.get(request.session_id, 0)
        print(f"会话 {request.session_id} 当前问题计数: {q_count}")
        
        need_response, answer, new_messages, is_done, new_count = process_turn(messages, q_count)
        
        if need_response:
            session_question_count[request.session_id] = new_count
            print(f"会话 {request.session_id} 更新计数为: {new_count}")
        elif is_done:
            session_question_count.pop(request.session_id, None)
            print(f"会话 {request.session_id} 诊断完成，清除计数")
        
        # ========== 关键修复：强制添加问题到消息列表 ==========
        if need_response and answer:
            # 检查是否已经存在这个问题
            question_exists = False
            for msg in new_messages:
                if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content") == answer:
                    question_exists = True
                    break
                elif hasattr(msg, 'role') and msg.role == "assistant" and hasattr(msg, 'content') and msg.content == answer:
                    question_exists = True
                    break
            if not question_exists:
                new_messages.append({"role": "assistant", "content": answer})
                print(f"添加问题到消息列表: {answer[:50]}...")
        
        # 转换消息格式
        result_messages = []
        for msg in new_messages:
            if isinstance(msg, dict):
                result_messages.append({"role": msg["role"], "content": msg["content"]})
            elif hasattr(msg, 'role'):
                result_messages.append({"role": msg.role, "content": msg.content})
        
        # 打印最后几条消息用于调试
        if result_messages:
            print(f"返回消息数量: {len(result_messages)}")
            print(f"最后一条消息: {result_messages[-1]}")
        
        return ChatResponse(
            messages=result_messages,
            need_response=need_response,
            is_done=is_done,
            answer=answer
        )
    except Exception as e:
        logger.error(f"处理失败: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "ok"}