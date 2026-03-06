# Realtime img2img server launcher
# Usage: .\run_realtime_img2img.ps1
# Ctrl+C stops the server cleanly.

$env:FLUX_FP8_QUANTIZE       = "1"
$env:FLUX_FP8_STATIC_SCALES  = "1"
$env:FLUX_PRUNE_SINGLE_BLOCKS = ""
$env:FLUX_SAGE_FP16_SHIM     = "1"

# GPU profiler (set FLUX_GPU_TRACE=0 to disable)
$env:FLUX_GPU_TRACE          = "0"
$env:FLUX_GPU_TRACE_REQUEST  = "100"

python -m realtime_editing_fast.realtime_img2img_server `
    --host 127.0.0.1 `
    --port 6006 `
    --num-inference-steps 2 `
    --attention-backend sage
