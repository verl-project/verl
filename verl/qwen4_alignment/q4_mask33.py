# Derived from the same Qwen4 config.json as the matching rollout.
EXCLUDED = (248056, 248057)


def restrict(logits):
    for token_id in EXCLUDED:
        logits[:, token_id] = -float("inf")
    return logits
