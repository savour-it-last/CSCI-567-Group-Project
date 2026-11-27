class CSVChecks:
    @staticmethod
    def preserved(before: list[dict[str, str]], after: list[dict[str, str]]) -> None:
        """Header expansion may add blank cells; all previously saved values stay exact."""
        assert len(after) >= len(before)
        for original, current in zip(before, after, strict=False):
            assert all(current[key] == value for key, value in original.items())
            assert all(
                value == "" for key, value in current.items() if key not in original
            )
