vllm serve Qwen/Qwen2.5-1.5B-Instruct \
    --dtype auto \
    --tensor-parallel-size 1 \
    --port 8003 \
    --api-key=test \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --chat-template ./ha-inference-serving/tool_chat_template_hermes.jinja
    --max-model-len 2048 \
    --gpu-memory-utilization 0.8 \