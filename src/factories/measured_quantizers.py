from src.models.base import BaseMeasuredQuantizer

# Populate only with real adapters that measure their actual quantizing process.
# The original dummy quantizer is deliberately excluded from experiment execution.
measured_quantizer_menu: dict[str, BaseMeasuredQuantizer] = {}
