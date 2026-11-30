from tests.helpers import normalize_model_name


class TestHelpers:
    def test_normalize_model_name(
        self,
        model_normalization_case: tuple[str, str],
    ):

        model_name, expected_model_name = model_normalization_case

        result = normalize_model_name(model_name)

        assert result == expected_model_name

    def test_normalize_model_name_is_idempotent(
        self,
        model_normalization_case: tuple[str, str],
    ):

        model_name, _ = model_normalization_case

        normalized_once = normalize_model_name(model_name)
        normalized_twice = normalize_model_name(normalized_once)

        assert normalized_once == normalized_twice
