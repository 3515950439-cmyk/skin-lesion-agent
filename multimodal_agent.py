from langchain_openai import ChatOpenAI
from langchain_core.messages import ToolMessage, AIMessage
import os
from dotenv import load_dotenv
import json
from datetime import datetime
import hashlib

from skin_model import SkinPredictor
from skin_knowledge_base import load_knowledge_base

load_dotenv()

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    temperature=0.3
)

print("正在加载皮肤病变模型...")
skin_predictor = SkinPredictor('best_model.pth')
print("皮肤病变模型加载完成")

print("正在加载知识库...")
retriever = load_knowledge_base()
print("知识库加载完成")

# ========== 对话历史管理 ==========
HISTORY_DIR = "chat_histories"
os.makedirs(HISTORY_DIR, exist_ok=True)

def get_history_file(session_id: str) -> str:
    """获取会话历史文件路径"""
    safe_id = "".join(c for c in session_id if c.isalnum() or c in "._-")
    return os.path.join(HISTORY_DIR, f"{safe_id}.json")

def load_history(session_id: str):
    """加载历史对话"""
    file_path = get_history_file(session_id)
    if os.path.exists(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except:
            return []
    return []

def save_history(session_id: str, messages):
    """保存历史对话"""
    file_path = get_history_file(session_id)
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            # 只保存用户和助手的消息，不保存工具消息
            save_msgs = []
            for msg in messages:
                if isinstance(msg, dict):
                    if msg.get("role") in ["user", "assistant"]:
                        save_msgs.append({"role": msg["role"], "content": msg["content"]})
                elif hasattr(msg, 'role') and msg.role in ["user", "assistant"]:
                    save_msgs.append({"role": msg.role, "content": msg.content})
            json.dump(save_msgs, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"保存历史失败: {e}")

# ========== 工具函数 ==========
def analyze_skin_image(image_path: str, user_description: str = ""):
    """分析皮肤照片，返回识别结果"""
    vision_result = skin_predictor.predict(image_path)
    return f"""
【图像识别结果】
- 疑似疾病：{vision_result['disease']}
- 严重程度：{vision_result['severity']}
- 置信度：{vision_result['confidence']:.1%}
- 初步建议：{vision_result['advice']}
【用户描述】{user_description if user_description else "无"}
"""

def ask_question(question: str):
    """反问用户，获取更多信息"""
    return question

def search_and_diagnose(query: str, vision_result: dict = None):
    """检索知识库并给出综合诊断（合并版）"""
    docs = retriever.invoke(query)
    knowledge = "\n".join([d.page_content for d in docs]) if docs else "未找到相关知识"
    
    # 构建综合诊断提示词
    if vision_result:
        prompt = f"""
基于以下信息给出最终诊断建议：

【图像识别】
- 疑似疾病：{vision_result.get('disease', '未知')}
- 严重程度：{vision_result.get('severity', '未知')}
- 置信度：{vision_result.get('confidence', 0):.1%}

【医学知识库】
{knowledge}

【用户病史】
{query}

请给出：
1. 综合诊断结论
2. 是否需要就医
3. 建议的治疗方案
4. 注意事项

回答要简洁、专业。
"""
    else:
        prompt = f"""
基于以下信息给出诊断建议：

【医学知识库】
{knowledge}

【用户描述】
{query}

请给出：
1. 诊断结论
2. 建议
3. 注意事项
"""
    response = llm.invoke(prompt)
    return response.content

tools = {
    "analyze_skin_image": analyze_skin_image,
    "ask_question": ask_question,
    "search_and_diagnose": search_and_diagnose,
}

tool_descriptions = [
    {"type": "function", "function": {"name": "analyze_skin_image", "description": "分析皮肤照片，识别皮肤病变", "parameters": {"type": "object", "properties": {"image_path": {"type": "string"}, "user_description": {"type": "string"}}, "required": ["image_path"]}}},
    {"type": "function", "function": {"name": "ask_question", "description": "向用户提问以获取更多信息", "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
    {"type": "function", "function": {"name": "search_and_diagnose", "description": "检索知识库并给出最终诊断", "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "vision_result": {"type": "object"}}, "required": ["query"]}}}
]
llm_with_tools = llm.bind_tools(tool_descriptions)

SYSTEM_PROMPT = """你是皮肤病变诊断助手。

【工作流程】
1. 先调用 analyze_skin_image 分析图片
2. 如果需要更多信息，调用 ask_question 问一个问题
3. 信息收集足够后，调用 search_and_diagnose 给出最终诊断

【重要】
- 每次只调用一个工具
- 问完问题后停止，等待用户回答
- 最终诊断要简洁、专业
"""

# ========== 核心函数：处理一轮对话 ==========
def process_turn(messages):
    """处理一轮对话，返回 (是否需要用户回答, 回答内容, 新消息列表, 是否完成诊断)"""
    response = llm_with_tools.invoke(messages)
    messages.append(response)
    
    # 检查是否需要调用工具
    if hasattr(response, 'tool_calls') and response.tool_calls:
        tool_call = response.tool_calls[0]
        tool_name = tool_call["name"]
        args = tool_call["args"]
        print(f"🔧 调用工具: {tool_name}, 参数: {args}")
        
        # 特殊处理：search_and_diagnose 需要传入 vision_result
        if tool_name == "search_and_diagnose" and "vision_result" not in args:
            # 从历史中提取上一次的 vision_result
            for msg in reversed(messages):
                if hasattr(msg, 'content') and "【图像识别结果】" in str(msg.content):
                    # 简单解析，实际可以更精细
                    args["vision_result"] = {"disease": "已识别", "severity": "待评估", "confidence": 0.8}
                    break
        
        result = tools[tool_name](**args)
        tool_msg = ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        messages.append(tool_msg)
        
        # 如果调用了 ask_question，需要用户回答
        if tool_name == "ask_question":
            return True, result, messages, False
        # 如果调用了 search_and_diagnose，诊断完成
        elif tool_name == "search_and_diagnose":
            return False, result, messages, True
        else:
            # 其他工具，继续处理
            return process_turn(messages)
    else:
        # 没有工具调用，直接返回答案
        return False, response.content, messages, False

# ========== 主循环 ==========
if __name__ == "__main__":
    print("=" * 60)
    print("多模态皮肤病变诊断 Agent 启动")
    print("输入 'quit' 退出，输入 'new' 开始新会话")
    print("=" * 60)
    
    session_id = input("\n请输入会话ID（或直接回车使用默认）: ")
    if not session_id:
        session_id = "default"
    
    history = load_history(session_id)
    print(f"已加载 {len(history)} 条历史对话")
    
    if history:
        print("\n历史对话摘要：")
        for msg in history[-4:]:
            print(f"  {msg['role']}: {msg['content'][:50]}...")
        use_history = input("\n是否继续历史会话？(y/n): ")
        if use_history.lower() != 'y':
            history = []
            print("已清空历史，开始新会话")
    
    image_path = input("\n请输入图片路径: ")
    if image_path.lower() == "quit":
        exit()
    
    desc = input("请描述症状（直接回车跳过）: ")
    
    user_message = f"请分析这张皮肤照片。图片路径：{image_path}。用户描述：{desc if desc else '无'}"
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})
    
    while True:
        need_response, answer, messages, is_done = process_turn(messages)
        
        print("\n" + "=" * 60)
        print("助手：")
        print(answer)
        print("=" * 60)
        
        if is_done:
            print("\n诊断完成。")
            save_history(session_id, messages)
            break
        elif need_response:
            # 直接显示输入提示，不再重复问题
            user_input = input(f"\n您的回答: ")
            if user_input.lower() == "quit":
                break
            if user_input.lower() == "new":
                messages = [{"role": "system", "content": SYSTEM_PROMPT}]
                image_path = input("\n请输入新的图片路径: ")
                desc = input("请描述症状（直接回车跳过）: ")
                user_message = f"请分析这张皮肤照片。图片路径：{image_path}。用户描述：{desc if desc else '无'}"
                messages.append({"role": "user", "content": user_message})
                continue
            messages.append({"role": "user", "content": user_input})
        else:
            print("\n诊断完成。")
            save_history(session_id, messages)
            break