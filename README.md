# LLMs4SDoH
## Finetune Llama
1. Create a directory for downloading Llama model from HuggingFace and store it to a local directory.
2. To finetune llama run the following script. 
```
sh finetune_llama.sh
```
3. The finetuned model will be stored in the `--output_dir` path specified in the above script.

## Inference
To run inference on the finetuned model, run the following python script in a virtual environment
```
python run_inference.py
```
