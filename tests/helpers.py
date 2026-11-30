def normalize_model_name(model_name: str) -> str:
    if ":" not in model_name.rsplit("/", 1)[-1]:
        return f"{model_name}:latest"

    return model_name
