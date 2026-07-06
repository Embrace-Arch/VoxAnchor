#!/usr/bin/env python3
# coding=utf-8
"""
测试 my_qwen_vl 模型推理

快速测试模型是否可以正常推理
"""

import sys
from pathlib import Path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from my_qwenvl import Qwen3VLForConditionalGeneration
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

def run_inference(model, processor, messages, task_name):
    """执行单次推理"""
    print(f"\n{'='*60}")
    print(f"📋 任务: {task_name}")
    print(f"{'='*60}")
    print('messages',messages)
    # 处理输入
    text = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # 检查是否有视觉输入
    has_vision = any(
        isinstance(c, dict) and c.get('type') in ['image', 'video']
        for msg in messages 
        for c in (msg.get('content', []) if isinstance(msg.get('content'), list) else [])
    )
    
    if has_vision:
        image_inputs, video_inputs = process_vision_info(messages)
    else:
        image_inputs, video_inputs = None, None
    
    if video_inputs:
        print(f'📹 视频输入数量: {len(video_inputs)}')
        print(f'📹 视频原始形状: {video_inputs[0].shape}')  # [T, C, H, W]
    
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        do_sample_frames=False,  # 禁止processor重新采样帧数
    ).to(model.device)
    
    print(f"   输入 tokens: {inputs['input_ids'].shape[1]}")
    if 'pixel_values_videos' in inputs:
        print(f"📹 Processor处理后视频形状: {inputs['pixel_values_videos'].shape}")
    if 'video_grid_thw' in inputs:
        print(f"📹 video_grid_thw: {inputs['video_grid_thw']}")
    
    # 推理
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False
        )
    
    # 解码
    generated_ids_trimmed = [
        out_ids[len(in_ids):] 
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )[0]
    
    print(f"\n📤 模型输出:")
    print(f"{'-'*60}")
    print(output_text)
    print(f"{'-'*60}")
    
    return output_text



def test_inference(model_path, video_path=None, image_path=None, test_all=False):
    """测试模型推理"""
    
    # 加载模型
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        device_map="cuda"
    )
    
    processor = AutoProcessor.from_pretrained(model_path)
    model.eval()
    
    print(f"   模型类型: {type(model).__name__}")
    print(f"   模型来自: {model.__class__.__module__}")
    
    all_results = {}
    

    # 测试视频
    if video_path and Path(video_path).exists():
        messages = [{
            "role": "user",
            "content": [
            {
                "type": "video",
                "video": video_path,
                "nframes": 4,  # 直接指定帧数，不使用fps计算
            },
                {"type": "text", "text": "Describe the objects and their spatial relationships in this video"}
            ]   
        }]
        output = run_inference(model, processor, messages, "视频快速测试")
        all_results['video'] = {"快速测试": output}


    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试 my_qwen_vl 模型的推理能力")
    parser.add_argument("--model_path", default="./Qwen3-VL-2B-Instruct", help="模型路径")
    parser.add_argument("--video_path", default='./scene0001_01.mp4', help="视频路径（可选）")
    parser.add_argument("--image_path", default='../demo_image.jpg', help="图片路径（可选）")
    parser.add_argument("--test_all", action="store_true", help="运行所有测试（包括多个任务）")
    args = parser.parse_args()
    

    results = test_inference(
        args.model_path, 
        args.video_path, 
        args.image_path,
        args.test_all
    )
    
    print(f"\n{'='*60}")
    print("🎉 测试成功！my_qwen_vl 模型可以正常推理！")
    print(f"{'='*60}")
    
    # 总结
    print(f"\n📊 测试总结:")
    for modality, tasks in results.items():
        print(f"  {modality}: {len(tasks)} 个任务完成")
        


