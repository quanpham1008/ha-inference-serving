import os
import torch
import asyncio
import ray
from ray import serve
from vllm import AsyncLLMEngine, SamplingParams, EngineArgs
from fastapi import FastAPI
from pydantic import BaseModel
import traceback

# ==================== FastAPI Schema ====================
class GenerateRequest(BaseModel):
    prompt: str
    temperature: float = None
    top_p: float = None
    max_tokens: int = None

app = FastAPI()

# ==================== Single Deployment with vLLM ====================
@serve.deployment(
    num_replicas=2,  # 2 replicas = 2 GPUs
    ray_actor_options={"num_gpus": 1},
    max_ongoing_requests=10,  # Limit concurrent requests per replica
    health_check_period_s=10,
    health_check_timeout_s=30,
)
@serve.ingress(app)
class VLLMDeployment:
    def __init__(self):
        print("[INIT] Starting VLLMDeployment initialization...", flush=True)
        
        # Environment variables
        download_dir = os.getenv("DOWNLOAD_DIR", "/cache/huggingface")
        model_id = os.getenv("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
        tp = int(os.getenv("TP", "1"))
        
        # HuggingFace token
        hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        if hf_token:
            print(f"[INIT] Using HF token: {hf_token[:10]}...", flush=True)
            os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
        
        # Memory settings - VERY CONSERVATIVE
        gpu_mem_util = float(os.getenv("GPU_MEM_UTIL", "0.9"))
        max_model_len = int(os.getenv("MAX_MODEL_LEN", "1024"))
        max_num_seqs = int(os.getenv("MAX_NUM_SEQS", "128"))
        
        dtype_str = os.getenv("DTYPE", "bfloat16").lower()
        dtype = {
            "auto": "auto",
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
        }.get(dtype_str, torch.bfloat16)
        
        print(f"[INIT] Config: model={model_id}, TP={tp}, GPU_MEM={gpu_mem_util}, "
              f"MAX_LEN={max_model_len}, MAX_SEQS={max_num_seqs}", flush=True)
        
        # vLLM Engine Args
        args = EngineArgs(
            model=model_id,
            gpu_memory_utilization=gpu_mem_util,
            tensor_parallel_size=tp,
            download_dir=download_dir,
            dtype="auto",
            max_model_len=max_model_len,
            trust_remote_code=False,
            enforce_eager=False,
            max_num_seqs=max_num_seqs,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            swap_space=4,
            max_num_batched_tokens=16384,
        )
        
        # Disable request logging
        setattr(args, "enable_log_requests", False)
        setattr(args, "disable_log_requests", True)
        
        print("[INIT] Creating AsyncLLMEngine...", flush=True)
        self.engine = AsyncLLMEngine.from_engine_args(args)
        
        # Default sampling params
        self.default_temperature = float(os.getenv("TEMP", "0.95"))
        self.default_top_p = float(os.getenv("TOP_P", "0.9"))
        self.default_max_tokens = int(os.getenv("MAX_TOKENS", "1024"))
        
        print("[INIT] VLLMDeployment ready!", flush=True)
    
    @app.get("/health")
    async def health(self):
        """Health check endpoint"""
        return {"status": "healthy", "service": "vllm"}
    
    @app.post("/generate")
    async def generate(self, request: GenerateRequest):
        """Main generation endpoint"""
        try:
            prompt = request.prompt
            temperature = request.temperature or self.default_temperature
            top_p = request.top_p or self.default_top_p
            max_tokens = request.max_tokens or self.default_max_tokens
            
            print(f"[GENERATE] Prompt: {prompt[:50]}... (temp={temperature}, top_p={top_p}, max_tokens={max_tokens})", flush=True)
            
            # Sampling params
            sampling_params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            
            # Generate with timeout
            request_id = f"req-{hash(prompt)}-{id(self)}"
            
            final_output = None
            try:
                # Use asyncio.wait_for for timeout compatibility with older Python versions
                async def generate_with_timeout():
                    nonlocal final_output
                    async for output in self.engine.generate(prompt, sampling_params, request_id):
                        final_output = output  # Keep the latest output
                    return final_output
                
                final_output = await asyncio.wait_for(generate_with_timeout(), timeout=60)
            except asyncio.TimeoutError:
                print(f"[ERROR] Timeout for request {request_id}", flush=True)
                return {"error": "Generation timeout after 60s"}
            
            if not final_output or not final_output.outputs:
                return {"error": "No output generated"}
            
            generated_text = final_output.outputs[0].text
            print(f"[GENERATE] Success: {generated_text[:100]}...", flush=True)
            
            return {
                "output": generated_text,
                "prompt": prompt,
                "finish_reason": final_output.outputs[0].finish_reason,
            }
            
        except Exception as e:
            print(f"[ERROR] Generation failed: {e}", flush=True)
            traceback.print_exc()
            return {"error": str(e)}
    
    @app.post("/")
    async def generate_root(self, request: GenerateRequest):
        """Alternative root endpoint"""
        return await self.generate(request)

# ==================== Launch ====================
if __name__ == "__main__":
    print("[MAIN] Initializing Ray...", flush=True)
    
    # Connect to Ray cluster
    try:
        ray.init(address="auto", ignore_reinit_error=True)
        print("[MAIN] Connected to Ray cluster", flush=True)
    except Exception as e:
        print(f"[ERROR] Ray init failed: {e}", flush=True)
        raise
    
    # Start Ray Serve
    print("[MAIN] Starting Ray Serve...", flush=True)
    serve.start(detached=False, http_options={"host": "0.0.0.0", "port": 8000})
    
    # Deploy the application
    print("[MAIN] Deploying VLLMDeployment...", flush=True)
    deployment = VLLMDeployment.bind()
    
    print("[MAIN] Running service...", flush=True)
    handle = serve.run(deployment, name="vllm", route_prefix="/")
    
    print("[MAIN] Service deployed successfully!", flush=True)
    print("[MAIN] API available at: http://0.0.0.0:8000/", flush=True)
    
    # Keep the script running
    import signal
    import sys
    
    def signal_handler(sig, frame):
        print("\n[MAIN] Shutting down gracefully...", flush=True)
        serve.shutdown()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("[MAIN] Press Ctrl+C to stop", flush=True)
    
    # Keep alive
    try:
        while True:
            import time
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[MAIN] Interrupted, shutting down...", flush=True)
        serve.shutdown()