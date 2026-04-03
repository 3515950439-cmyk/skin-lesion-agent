from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage
import os
from dotenv import load_dotenv
import cv2
import json

from skin_model import SkinPredictor
from skin_knowledge_base import load_knowledge_base
from qwen_vl_tool import get_qwen_vl

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    temperature=0.3
)

print("加载模型...")
skin_predictor = SkinPredictor('best_model.pth')
retriever = load_knowledge_base()
qwen_vl = get_qwen_vl()
print("加载完成")

def estimate_image_quality(image_path: str) -> str:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "unknown"
    laplacian_var = cv2.Laplacian(img, cv2.CV_64F).var()
    return "clear" if laplacian_var > 500 else "blurry"

_analysis_done = False
_analysis_result = ""

def analyze_skin_image(image_path: str, user_description: str = ""):
    global _analysis_done, _analysis_result
    if _analysis_done:
        return _analysis_result
        
    quality = estimate_image_quality(image_path)
    print(f"图片质量: {quality}")
    
    if quality == "clear":
        result = skin_predictor.predict(image_path)
        _analysis_result = f"【图像分析】疾病：{result['disease']}，严重程度：{result['severity']}"
    else:
        info = qwen_vl.analyze(image_path)
        _analysis_result = f"【图像分析】疾病：{info.get('disease', '未知')}，边缘：{info.get('border', '未知')}，颜色：{info.get('color', '未知')}"
    
    _analysis_done = True
    return _analysis_result

def ask_question(question: str):
    return question

def search_and_diagnose(query: str):
    docs = retriever.invoke(query)
    knowledge = "\n".join([d.page_content for d in docs]) if docs else "未找到相关知识"
    prompt = f"基于以下知识：{knowledge}\n用户情况：{query}\n给出简洁诊断。"
    return llm.invoke(prompt).content

tools = {
    "analyze_skin_image": analyze_skin_image,
    "ask_question": ask_question,
    "search_and_diagnose": search_and_diagnose,
}

tool_descriptions = [
    {"type": "function", "function": {"name": "analyze_skin_image", "description": "分析皮肤照片", "parameters": {"type": "object", "properties": {"image_path": {"type": "string"}, "user_description": {"type": "string"}}, "required": ["image_path"]}}},
    {"type": "function", "function": {"name": "ask_question", "description": "向用户提问", "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {"name": "search_and_diagnose", "description": "给出诊断", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}
]
llm_with_tools = llm.bind_tools(tool_descriptions)

SYSTEM_PROMPT = """你是皮肤病变诊断助手。

【铁律 - 必须遵守】
1. 先调用 analyze_skin_image 分析图片（只需一次）
2. 根据分析结果，**最多问 3 个问题**
3. 问完 3 个问题后，**必须调用 search_and_diagnose 给出诊断**
4. 禁止重复调用 analyze_skin_image
5. 禁止重复问同一类问题

【回答要求】
- 诊断要简洁、专业
"""

def process_turn(messages, question_count=0):
    """处理一轮对话，强制限制最多 3 个问题"""
    
    if question_count >= 3:
        user_info = " ".join([m["content"] for m in messages if m["role"] == "user"])
        diagnosis = search_and_diagnose(user_info)
        return False, diagnosis, messages, True, question_count
    
    response = llm_with_tools.invoke(messages)
    messages.append(response)
    
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        args = tool_call["args"]
        print(f"🔧 调用工具: {tool_name}, 参数: {args}")
        
        result = tools[tool_name](**args)
        tool_msg = ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        messages.append(tool_msg)
        
        if tool_name == "ask_question":
            return True, result, messages, False, question_count + 1
        else:
            return process_turn(messages, question_count)
    else:
        # 没有工具调用时，检查 AI 的回答中是否包含问号
        content = response.content
        if "?" in content or "？" in content:
            # 包含问号，说明在反问用户
            return True, content, messages, False, question_count
        else:
            # 没有问号，说明是最终答案
            return False, content, messages, True, question_count