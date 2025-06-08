# Social determinants of health extraction from clinical notes across institutions using large language models
This repository contains code and links to LLMs finetuned for extracting SDoH from clinical notes. Two finetuned models trained on combined data from four institutions are made available on Hugging Face (see Inference for links). Check our [paper](https://www.nature.com/articles/s41746-025-01645-8) for more details.
## Finetune Llama
The finetuning approach is similar to Stanford Alpaca. For requirements and detailed instructions [check here.](https://github.com/tatsu-lab/stanford_alpaca) Sample data for finetuning -> data/sample_finetune.txt.
Once that is done follow the steps below.
1. To finetune llama run the following script. 
```
sh finetune_llama.sh
```
2. The finetuned model will be stored in the `--output_dir` path specified in the above script.

## Inference
Finetuned models made available on Hugging Face. Sample data for testing ->data/sample_test.txt.
1. Model finetuned on level 1 annotated data - [here.](https://huggingface.co/YBXL/SDoH-llama-L1)
To run inference on this finetuned model, run the following python script:
```
python run_inference_L1.py
```
2. Model finetuned on level 2 annotated data - [here.](https://huggingface.co/YBXL/SDoH-llama-L2)
To run inference on this finetuned model, run the following python script: 
```
python run_inference_L2.py
```
## Citation

Keloth VK, Selek S, Chen Q, Gilman C, Fu S, Dang Y, Chen X, Hu X, Zhou Y, He H, Fan JW. Social determinants of health extraction from clinical notes across institutions using large language models. npj Digital Medicine. 2025 May 17;8(1):1-3.