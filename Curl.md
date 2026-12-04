
```
  curl "http://127.0.0.1:6688/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "The capital of France is",
    "sampling_params": {
      "temperature": 1,
      "max_new_tokens": 32
    }
  }'
```