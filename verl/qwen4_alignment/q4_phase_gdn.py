def prefix_length(prompt_tokens):
    # Leave the final prompt row on the recurrent path, including one-row prompts.
    return max(0, (prompt_tokens - 1) // 32 * 32)


def actor_prompt_tokens(batch):
    ids = batch["input_ids"]
    if len(ids.unbind()) != 1:
        raise ValueError("The phase-aware actor requires the configured single-sequence microbatch")
    if "q4_prompt_tokens" in batch:
        length = int(batch["q4_prompt_tokens"].reshape(-1)[0])
    elif "prompts" in batch and batch["prompts"].is_nested:
        length = batch["prompts"].unbind()[0].numel()
    elif (
        "attention_mask" in batch
        and not batch["attention_mask"].is_nested
        and "response_mask" in batch
        and not batch["response_mask"].is_nested
    ):
        width = batch["attention_mask"].shape[-1] - batch["response_mask"].shape[-1]
        length = int(batch["attention_mask"][0, :width].sum())
    else:
        # Response mask contains exactly the response positions (including EOS);
        # masked loss elements are still physical input rows.
        field = next(
            (k for k in ("responses", "response_mask", "loss_mask") if k in batch and batch[k].is_nested), None
        )
        if field is None:
            raise ValueError(f"Missing prompt boundary in actor fields {tuple(batch.keys())}")
        length = ids.unbind()[0].numel() - batch[field].unbind()[0].numel()
    if not 0 < length <= ids.unbind()[0].numel():
        raise ValueError("Invalid unpadded prompt boundary")
    return length


def actor_prefix(batch):
    return prefix_length(actor_prompt_tokens(batch))
