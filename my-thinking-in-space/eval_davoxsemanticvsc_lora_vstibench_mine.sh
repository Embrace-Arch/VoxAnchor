export CUDA_VISIBLE_DEVICES=0
export LMMS_EVAL_LAUNCHER="accelerate"
export PYTHONPATH="${PYTHONPATH}:$(pwd):$(pwd)/my-thinking-in-space:$(pwd)/extern"

Pretrained_MODEL_PATH="./Qwen3-VL-4B-Instruct"
Lora_MODEL_PATH="./work_dirs/crossdavoxsemantic_v_scqwen4B_lora_vsi_vsti128"
accelerate launch \
    --num_processes=1 \
    -m lmms_eval \
    --model qwen3vldavoxsemanticvscloramine \
    --model_args pretrained=${Pretrained_MODEL_PATH},lora_path=${Lora_MODEL_PATH},dtype=bfloat16,device_map=cuda,max_frames_num=32 \
    --tasks vstibench \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix qwen3vldavoxloramine \
    --output_path logs/$(TZ="America/New_York" date "+%Y%m%d")/vstibench
