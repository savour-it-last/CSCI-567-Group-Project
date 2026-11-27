from collections.abc import Callable
from importlib import import_module
from typing import Annotated, Any, Literal, Protocol, cast

from pydantic import BaseModel, Field, FiniteFloat, NonNegativeInt, PositiveInt

from base import BaseModelRunner, ModelOutput, TokenUsage
from src.models.base import ModelBundle


class TokenScoringSettings(BaseModel):
    max_input_tokens: PositiveInt
    overflow: Literal["error", "left_truncate_context"]
    log_probability_dtype: Literal["float32", "float64"]
    use_cache: bool


class LikelihoodSettings(TokenScoringSettings):
    tokenization: Literal["separate", "joint"]
    add_special_tokens: bool


class TokenLikelihoodInput(BaseModel):
    context_tokens: list[NonNegativeInt]
    continuation_tokens: list[NonNegativeInt]
    settings: TokenScoringSettings


class LikelihoodInput(BaseModel):
    context: str
    continuation: str
    settings: LikelihoodSettings


class LikelihoodOutput(ModelOutput):
    log_probability_sum: Annotated[FiniteFloat, Field(le=0)]
    scored_tokens: PositiveInt
    input_tokens: PositiveInt
    context_tokens: PositiveInt
    truncated_context_tokens: NonNegativeInt
    is_greedy: bool


class _TokenEncoder(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


class LikelihoodModelRunner(BaseModelRunner):
    """One teacher-forced forward call; never sample text or open files."""

    @staticmethod
    def encode(
        bundle: ModelBundle, request: LikelihoodInput
    ) -> tuple[list[int], list[int]]:
        tokenizer = cast(_TokenEncoder, bundle.tokenizer)
        context = tokenizer.encode(
            request.context, add_special_tokens=request.settings.add_special_tokens
        )
        if request.settings.tokenization == "separate":
            continuation = tokenizer.encode(
                request.continuation,
                add_special_tokens=request.settings.add_special_tokens,
            )
        else:
            joint = tokenizer.encode(
                request.context + request.continuation,
                add_special_tokens=request.settings.add_special_tokens,
            )
            if joint[: len(context)] != context:
                raise ValueError(
                    "Joint tokenization changes the context boundary; adjust the prompt or use separate tokenization"
                )
            continuation = joint[len(context) :]
        if not context or not continuation:
            raise ValueError("Context and continuation must each encode to tokens")
        if len(continuation) > request.settings.max_input_tokens:
            raise ValueError("Continuation exceeds max_input_tokens")
        return context, continuation

    def score(
        self, bundle: ModelBundle, request: LikelihoodInput, usage: TokenUsage
    ) -> LikelihoodOutput:
        context, continuation = self.encode(bundle, request)
        result = self.score_tokens(
            bundle,
            TokenLikelihoodInput(
                context_tokens=context,
                continuation_tokens=continuation,
                settings=request.settings,
            ),
            usage,
        )
        result.output = request.continuation
        return result

    def score_tokens(
        self, bundle: ModelBundle, request: TokenLikelihoodInput, usage: TokenUsage
    ) -> LikelihoodOutput:
        if bundle.model.training:
            raise ValueError("Likelihood scoring requires evaluation mode")
        context, continuation = request.context_tokens, request.continuation_tokens
        if not context or not continuation:
            raise ValueError("Context and continuation must each contain tokens")
        if len(continuation) > request.settings.max_input_tokens:
            raise ValueError("Continuation exceeds max_input_tokens")
        joined = context + continuation
        limit = request.settings.max_input_tokens
        if len(joined) - 1 > limit and request.settings.overflow == "error":
            raise ValueError("Scoring input exceeds max_input_tokens")
        # Keep every continuation target; only left context may be truncated.
        input_ids = joined[-(limit + 1) :][:-1]
        used_context = len(input_ids) - len(continuation) + 1
        torch = import_module("torch")
        inputs = torch.tensor([input_ids], dtype=torch.long, device=bundle.device)
        targets = torch.tensor(continuation, dtype=torch.long, device=bundle.device)
        dtype = {"float32": torch.float32, "float64": torch.float64}[
            request.settings.log_probability_dtype
        ]
        # Dynamic SDK tensor/model operations stay at this boundary; output is
        # validated and typed before returning to the experiment/controller.
        forward = cast(Callable[..., Any], bundle.model)
        with torch.inference_mode():
            output = forward(
                input_ids=inputs,
                attention_mask=torch.ones_like(inputs),
                use_cache=request.settings.use_cache,
                return_dict=True,
            )
            logits = output.logits[0, -len(continuation) :, :].to(dtype=dtype)
            log_probs = logits.log_softmax(dim=-1)
            score = float(log_probs.gather(-1, targets.unsqueeze(-1)).sum().item())
            greedy = bool((log_probs.argmax(dim=-1) == targets).all().item())
        usage.input_tokens += len(input_ids)
        # Scored targets are teacher-forced, not generated output tokens.
        return LikelihoodOutput(
            output="",
            token_usage=usage,
            log_probability_sum=score,
            scored_tokens=len(continuation),
            input_tokens=len(input_ids),
            context_tokens=used_context,
            truncated_context_tokens=len(context) - used_context,
            is_greedy=greedy,
        )

    def run(
        self, model: Any, input_data: Any, token_usage: TokenUsage
    ) -> LikelihoodOutput:
        if not isinstance(model, ModelBundle):
            raise TypeError("LikelihoodModelRunner requires ModelBundle")
        if isinstance(input_data, TokenLikelihoodInput):
            return self.score_tokens(model, input_data, token_usage)
        if isinstance(input_data, LikelihoodInput):
            return self.score(model, input_data, token_usage)
        raise TypeError("Expected LikelihoodInput or TokenLikelihoodInput")
