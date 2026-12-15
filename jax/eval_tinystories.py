import json
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def distinct_n(texts: list[str], n: int) -> float:
    """Ratio of unique n-grams to total n-grams across all generated texts."""
    ngrams = []
    for txt in texts:
        tokens = txt.split()
        if len(tokens) >= n:
            ngrams.extend(zip(*[tokens[i:] for i in range(n)]))
    return len(set(ngrams)) / max(len(ngrams), 1)


@torch.no_grad()
def gpt2_perplexity(texts: list[str], model, tokenizer, device: str) -> float:
    """Mean exponentiated negative log-likelihood scored by GPT-2."""
    total_nll = 0.0
    total_tokens = 0

    for txt in texts:
        if not txt.strip():
            continue
        enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=512).to(device)
        if enc.input_ids.size(1) < 2:
            continue
        out = model(**enc, labels=enc.input_ids)
        # out.loss is mean NLL over (seq_len - 1) shifted tokens
        n_toks = enc.input_ids.size(1) - 1
        total_nll += out.loss.item() * n_toks
        total_tokens += n_toks

    return math.exp(total_nll / max(total_tokens, 1))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_id = "openai-community/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id).to(device).eval()

    with open("generated_samples.json") as f:
        samples_by_nfe = json.load(f)

    print("| NFE | GPT-2 PPL (↓) | Distinct-2 (↑) | Distinct-3 (↑) |")
    print("| :--- | :---: | :---: | :---: |")
    for nfe, texts in samples_by_nfe.items():
        ppl = gpt2_perplexity(texts, model, tokenizer, device)
        d2 = distinct_n(texts, 2)
        d3 = distinct_n(texts, 3)
        print(f"| {nfe} | {ppl:.2f} | {d2:.4f} | {d3:.4f} |")


if __name__ == "__main__":
    main()
