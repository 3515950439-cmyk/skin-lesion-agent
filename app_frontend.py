import streamlit as st
import requests
import tempfile
import os

st.set_page_config(page_title="皮肤病变诊断助手", page_icon="🩺", layout="wide")

st.title("🩺 皮肤病变诊断助手")
st.markdown("上传皮肤照片，AI 帮你初步分析")

# 初始化状态
if "messages" not in st.session_state:
    st.session_state.messages = []
if "need_response" not in st.session_state:
    st.session_state.need_response = False
if "is_done" not in st.session_state:
    st.session_state.is_done = False
if "image_path" not in st.session_state:
    st.session_state.image_path = None
if "diagnosis" not in st.session_state:
    st.session_state.diagnosis = None
if "input_key" not in st.session_state:
    st.session_state.input_key = 0  # 用于刷新输入框

SESSION_ID = "skin_diagnosis_session"

with st.sidebar:
    st.header("📷 1. 上传照片")
    uploaded_file = st.file_uploader("选择皮肤照片", type=["jpg", "png", "jpeg"])
    
    st.header("📝 2. 症状描述")
    user_description = st.text_area("描述症状", placeholder="例如：瘙痒一周，最近变大了...", height=100)
    
    st.header("⚙️ 3. 开始诊断")
    col1, col2 = st.columns(2)
    with col1:
        start_btn = st.button("🚀 开始诊断", use_container_width=True)
    with col2:
        clear_btn = st.button("🗑️ 清空对话", use_container_width=True)
    
    if clear_btn:
        st.session_state.messages = []
        st.session_state.need_response = False
        st.session_state.is_done = False
        st.session_state.diagnosis = None
        st.session_state.input_key += 1
        if st.session_state.image_path and os.path.exists(st.session_state.image_path):
            os.unlink(st.session_state.image_path)
        st.session_state.image_path = None
        st.rerun()

st.markdown("---")

if st.session_state.messages:
    st.subheader("💬 诊断对话")
else:
    st.info("👈 请在左侧上传照片并点击「开始诊断」")

# 显示历史消息
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user", avatar="🧑"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(msg["content"])

# 显示诊断结果
if st.session_state.is_done and st.session_state.diagnosis:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(st.session_state.diagnosis)

if start_btn:
    if uploaded_file is None:
        st.error("❌ 请先上传照片")
    else:
        with st.spinner("正在分析图片..."):
            try:
                if st.session_state.image_path and os.path.exists(st.session_state.image_path):
                    os.unlink(st.session_state.image_path)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg') as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    st.session_state.image_path = tmp_file.name
                
                st.session_state.messages = []
                st.session_state.need_response = False
                st.session_state.is_done = False
                st.session_state.diagnosis = None
                st.session_state.input_key += 1
                
                user_message = f"请分析这张皮肤照片。图片路径：{st.session_state.image_path}。用户描述：{user_description if user_description else '无'}"
                st.session_state.messages.append({"role": "user", "content": user_message})
                
                response = requests.post(
                    "http://127.0.0.1:8000/chat",
                    json={
                        "messages": st.session_state.messages,
                        "session_id": SESSION_ID
                    },
                    timeout=120
                )
                
                if response.status_code == 200:
                    data = response.json()
                    st.session_state.messages = data["messages"]
                    st.session_state.need_response = data["need_response"]
                    st.session_state.is_done = data["is_done"]
                    if data["is_done"] and data["answer"]:
                        st.session_state.diagnosis = data["answer"]
                    st.rerun()
                else:
                    st.error(f"诊断失败: {response.status_code}")
            except Exception as e:
                st.error(f"错误: {e}")

# 用户回答输入框 - 使用动态 key 强制清空
if st.session_state.need_response and not st.session_state.is_done:
    st.markdown("---")
    st.write("**请回答上面的问题：**")
    
    # 使用动态 key，每次提交后 key 变化，输入框自动清空
    with st.form(key=f"answer_form_{st.session_state.input_key}"):
        user_answer = st.text_input("您的回答", key=f"answer_input_{st.session_state.input_key}", placeholder="输入您的回答...")
        submit_btn = st.form_submit_button("📤 提交回答")
        
        if submit_btn and user_answer:
            with st.spinner("分析中..."):
                try:
                    st.session_state.messages.append({"role": "user", "content": user_answer})
                    st.session_state.input_key += 1  # 改变 key，清空输入框
                    
                    response = requests.post(
                        "http://127.0.0.1:8000/chat",
                        json={
                            "messages": st.session_state.messages,
                            "session_id": SESSION_ID
                        },
                        timeout=120
                    )
                    
                    if response.status_code == 200:
                        data = response.json()
                        st.session_state.messages = data["messages"]
                        st.session_state.need_response = data["need_response"]
                        st.session_state.is_done = data["is_done"]
                        if data["is_done"] and data["answer"]:
                            st.session_state.diagnosis = data["answer"]
                        st.rerun()
                    else:
                        st.error(f"处理失败: {response.status_code}")
                except Exception as e:
                    st.error(f"错误: {e}")

if st.session_state.is_done and st.session_state.diagnosis:
    st.success("✅ 诊断完成")
    st.balloons()
    if st.button("🔄 开始新诊断"):
        st.session_state.messages = []
        st.session_state.need_response = False
        st.session_state.is_done = False
        st.session_state.diagnosis = None
        st.session_state.input_key += 1
        if st.session_state.image_path and os.path.exists(st.session_state.image_path):
            os.unlink(st.session_state.image_path)
        st.session_state.image_path = None
        st.rerun()