import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from PIL import Image
import json

class QwenVLInference:
    def __init__(self, model_name="Qwen/Qwen2-VL-2B-Instruct", device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"正在加载 Qwen-VL 模型 ({model_name}) 到 {self.device}...")
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        print("Qwen-VL 模型加载完成")
    
    def analyze(self, image_path: str) -> dict:
        """分析图片，返回结构化的 JSON 数据"""
        image = Image.open(image_path).convert('RGB')
        prompt = """分析这张皮肤照片，只输出JSON格式，不要其他内容：
{
    "disease": "疑似疾病名称",
    "border": "规则/不规则",
    "color": "均匀/不均匀",
    "shape": "圆形/椭圆形/不规则"
}"""
        messages = [{"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], padding=True, return_tensors="pt")
        if torch.cuda.is_available():
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        response = self.processor.decode(output_ids[0], skip_special_tokens=True)
        response = response.split("assistant")[-1].strip() if "assistant" in response else response
        
        try:
            return json.loads(response)
        except:
            return {"disease": "未知", "border": "未知", "color": "未知", "shape": "未知"}

_qwen_vl = None
def get_qwen_vl():
    global _qwen_vl
    if _qwen_vl is None:
        _qwen_vl = QwenVLInference()
    return _qwen_vl