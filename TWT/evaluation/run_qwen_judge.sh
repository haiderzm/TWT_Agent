0#!/bin/bash
export TORCHDYNAMO_VERBOSE=1


model_path="../models/Qwen3-30B-A3B-Instruct-2507"
base_modelname=Qwen3-30B-A3B-Instruct-2507
port=11000

GPUS_PER_INSTANCE=2
max_model_len=32768
LOG_DIR="evaluation/logs"
WAIT_TIMEOUT=300

mkdir -p "$LOG_DIR"

net0_ip=$(ifconfig net0 | grep -oP '(?<=inet\s)\d+(\.\d+){3}' | head -n 1)

if [ -z "$net0_ip" ]; then
    net0_ip=$(hostname -I | awk '{print $1}')
fi

ip_sanitized=$(echo "$net0_ip" | tr '.' '_')
log_file="${LOG_DIR}/${base_modelname}_${ip_sanitized}.log"

echo "Start deploy model ${base_modelname}"
echo "Start server: Port ${port}, use GPU ${gpu_list}"

nohup bash -c "
    export VLLM_USE_V1=0
    vllm serve ${model_path} \
        --served_model_name ${base_modelname} \
        --max_model_len ${max_model_len} \
        --max_seq_len ${max_model_len} \
        --tensor_parallel_size ${GPUS_PER_INSTANCE} \
        --gpu_memory_utilization 0.90 \
        --trust_remote_code \
        --dtype bfloat16 \
        --quantization None \
        --uvicorn_log_level debug \
        --enable-chunked-prefill \
        --enforce-eager \
        --host 0.0.0.0 \
        --port ${port}
" > "$log_file" 2>&1 &

echo "Wait for server start..."
start_time=$(date +%s)
server_started=0

while [ $(( $(date +%s) - start_time )) -lt $WAIT_TIMEOUT ]; do
    if grep -q "INFO:     Started server process" "$log_file"; then
        server_started=1
        break
    fi
    sleep 5
done

if [ $server_started -eq 1 ]; then
    echo "Server start successfully."
else
    echo "Warn: server fail to start in ${WAIT_TIMEOUT}sec."
fi

echo -e "\n===== finish deployment ====="
echo "IP(net0): $net0_ip"
echo "URL Endpoint: http://$net0_ip:$port/v1"
export web_agent_endpoint="http://$net0_ip:$port/v1"
echo "===================="
echo "Log file: $log_file"