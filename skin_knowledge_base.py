import os
import pandas as pd
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter

# 皮肤病知识数据
skin_knowledge = [
    {"disease": "光化性角化病", "symptoms": "日光暴露部位、粗糙、鳞屑、红色或棕色斑块", "treatment": "冷冻治疗、激光治疗、局部用药"},
    {"disease": "基底细胞癌", "symptoms": "珍珠样结节、中央溃疡、易出血", "treatment": "手术切除、Mohs手术、放疗"},
    {"disease": "良性角化病", "symptoms": "褐色或黑色、表面粗糙、蜡样光泽", "treatment": "无需治疗、影响美观可冷冻"},
    {"disease": "皮肤纤维瘤", "symptoms": "硬结、褐色、按压凹陷", "treatment": "良性、无需治疗"},
    {"disease": "黑色素瘤", "symptoms": "不对称、边缘不规则、颜色不均、直径>6mm、演变", "treatment": "手术切除、免疫治疗、靶向治疗"},
    {"disease": "黑色素细胞痣", "symptoms": "圆形或椭圆形、边界清晰、颜色均匀", "treatment": "良性、注意观察"},
    {"disease": "血管病变", "symptoms": "红色或紫色、压之褪色", "treatment": "激光治疗、观察"}
]

def create_knowledge_base():
    """创建皮肤病知识向量库"""
    texts = []
    for item in skin_knowledge:
        text = f"疾病：{item['disease']}\n症状：{item['symptoms']}\n治疗：{item['treatment']}"
        texts.append(text)
    
    text_splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=0)
    docs = text_splitter.create_documents(texts)
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("skin_faiss_index")
    print("知识库创建完成！")

def load_knowledge_base():
    """加载知识库"""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vectorstore = FAISS.load_local("skin_faiss_index", embeddings, allow_dangerous_deserialization=True)
    return vectorstore.as_retriever(search_kwargs={"k": 3})

if __name__ == "__main__":
    create_knowledge_base()