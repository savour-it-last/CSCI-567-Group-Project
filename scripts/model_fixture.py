from importlib import import_module
from pathlib import Path


class TinyModelFixture:
    """Zero-weight Qwen2: each target has known probability 1 / vocabulary size."""

    @staticmethod
    def create(checkpoint: Path) -> int:
        torch = import_module("torch")
        transformers = import_module("transformers")
        tokenizers = import_module("tokenizers")
        vocabulary = {
            "[UNK]": 0,
            "[EOS]": 1,
            "water": 2,
            "stone": 3,
            "Question": 4,
            "Answer": 5,
            ":": 6,
            "?": 7,
        }
        tokenizer = tokenizers.Tokenizer(
            tokenizers.models.WordLevel(vocabulary, unk_token="[UNK]")
        )
        tokenizer.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
        transformers.PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, unk_token="[UNK]", eos_token="[EOS]"
        ).save_pretrained(checkpoint)
        architecture = transformers.Qwen2Config(
            vocab_size=len(vocabulary),
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=1,
            pad_token_id=1,
        )
        model = transformers.Qwen2ForCausalLM(architecture)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        model.save_pretrained(checkpoint)
        return len(vocabulary)
