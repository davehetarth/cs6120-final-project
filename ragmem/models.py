# Group 4: Abhimanyu Bhasin, Jingqi Cao, Hetarth Siddharth Dave, Arvind Dharmesh Parekh
# What it does: loads Qwen3 or Llama with Hugging Face Transformers in float16, optionally in
#   4 bit, with Qwen3 thinking mode off and greedy decoding, and generates text in batches.
#   Also has a mock model used by the tests.
# Output: none, this is a helper.
# Pipeline: used by run_summary.py for writing notes and for answering.

"""Model backends. All expose generate_batch(list_of_message_lists, max_new_tokens=None) -> list[str]."""
import re

PRESETS = {
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b": "Qwen/Qwen3-4B",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",  # gated: accept the license on HF + `hf auth login`
}


class MockModel:
    """No-GPU stand-in for testing the pipeline end to end. Echoes the start of the context, or refuses.
    For note prompts ("at most N words") it just returns the first N words."""
    name = "mock"

    def generate_batch(self, batch, **_):
        outs = []
        for msgs in batch:
            user = msgs[-1]["content"]
            limit = re.search(r"at most (\d+) words", user)
            if limit:
                body = re.split(r"\n(?:Documents?|Note):\n", user, maxsplit=1)[-1]
                outs.append(" ".join(body.split()[:int(limit.group(1))]))
                continue
            doc = user.split("Document:\n", 1)[-1].split("\n\nQuestion:", 1)[0].strip()
            outs.append(doc[:300] if doc else "I can not answer the question because of the insufficient information in documents.")
        return outs


class HFChatModel:
    def __init__(self, model_id, load_4bit=False, max_new_tokens=256, dtype="float16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.name = model_id
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # float16 by default so runs on different GPUs match (V100/T4 don't support bf16)
        if dtype == "auto":
            dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
        dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        kw = {"device_map": "auto", "dtype": dtype}
        if load_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        self.torch = torch

    def _render(self, msgs):
        # enable_thinking=False turns off Qwen3's <think> mode; other templates ignore the extra kwarg.
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def generate_batch(self, batch, temperature=0.0, top_p=0.8, max_new_tokens=None):
        texts = [self._render(m) for m in batch]
        enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
        gen = {"max_new_tokens": max_new_tokens or self.max_new_tokens, "pad_token_id": self.tok.pad_token_id}
        if temperature > 0:
            gen.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            gen.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with self.torch.no_grad():
            out = self.model.generate(**enc, **gen)
        new = out[:, enc["input_ids"].shape[1]:]
        return [s.strip() for s in self.tok.batch_decode(new, skip_special_tokens=True)]


def load_model(name, load_4bit=False, max_new_tokens=256, dtype="float16"):
    if name == "mock":
        return MockModel()
    return HFChatModel(PRESETS.get(name, name), load_4bit=load_4bit, max_new_tokens=max_new_tokens, dtype=dtype)
