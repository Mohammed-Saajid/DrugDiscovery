import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences




def top_p_logits_batch(logits: tf.Tensor, top_p: float = 1.0) -> tf.Tensor:
    """
    Apply top-p (nucleus) filtering to a batch of logits.
    Args:
        logits: [batch, vocab]
        top_p: cumulative probability threshold
    Returns:
        [batch, vocab]: Filtered logits.
    """
    if top_p >= 1.0:
        return logits

    new_logits = []
    for logit in logits:  # loop over batch
        sorted_indices = tf.argsort(logit, direction='DESCENDING')
        sorted_logits = tf.gather(logit, sorted_indices)
        sorted_probs = tf.nn.softmax(sorted_logits)
        cumulative_probs = tf.cumsum(sorted_probs)

        # Mask tokens outside top_p
        mask = cumulative_probs > top_p
        mask = tf.concat([[False], mask[:-1]], axis=0)  # keep first above top_p
        # Set masked logits to -inf
        sorted_logits = tf.where(mask, tf.fill(tf.shape(sorted_logits), float('-inf')), sorted_logits)
        # Scatter back to original order
        new_logit = tf.scatter_nd(
            indices=tf.expand_dims(sorted_indices, axis=-1),
            updates=sorted_logits,
            shape=tf.shape(logit, out_type=tf.int32)
        )
        new_logits.append(new_logit)

    return tf.stack(new_logits, axis=0)


def sample_from_logits(logits: tf.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> tf.Tensor:
    """
    Sample token IDs from logits with temperature scaling, top-k, and top-p filtering.
    Args:
        logits: [batch, vocab]
        temperature: scaling factor
        top_k: number of top tokens to consider
        top_p: cumulative probability threshold
    Returns:
        [batch]: sampled token IDs
    """


    # Scale by temperature
    logits = logits / temperature

    # Top-k filtering
    if top_k > 0:
        values, _ = tf.math.top_k(logits, k=top_k)
        min_values = values[:, -1, tf.newaxis]
        logits = tf.where(logits < min_values, tf.constant(-np.inf, dtype=logits.dtype), logits)
                          

    # Top-p
    if top_p < 1.0:
       logits = top_p_logits_batch(logits, top_p)


    # Convert to probabilities safely and sample
    sampled_ids = tf.random.categorical(logits, num_samples=1)[:, 0]
    return sampled_ids


def generate_drug_batch(
    seed_texts,
    model,
    tokenizer,
    max_length,
    next_words=30,
    temperature=1.0,
    top_k=0,
    top_p=1.0,
    end_token_id=None,
    min_length_before_eos=20,
):
    """
    Generate sequences from a model with autoregressive decoding.

    Args:
        seed_texts (list[str]): Starting strings for each sequence in the batch.
        model (tf.keras.Model): Trained model for generation.
        tokenizer: Tokenizer with `texts_to_sequences` & `index_word`.
        max_length (int): Maximum sequence length.
        next_words (int): Maximum number of tokens to generate.
        temperature (float): Softmax temperature scaling.
        top_k (int): Top-k sampling cutoff.
        top_p (float): Nucleus (top-p) sampling cutoff.
        end_token_id (int): ID of EOS token.
        min_length_before_eos (int): Minimum tokens before EOS allowed.

    Returns:
        list[str]: Generated sequences.
    """
    assert next_words <= max_length, "next_words must be <= max_length"

    batch_size = len(seed_texts)

    # Convert seeds to padded token sequences
    token_lists = tokenizer.texts_to_sequences(seed_texts)
    token_lists = pad_sequences(token_lists, maxlen=max_length, padding="post")

    finished = [False] * batch_size
    step = 0

    while step < next_words:
        # Forward pass -> logits for next token
        predicted_logits = model.predict(token_lists, verbose=0)  # [B, T, V]
        logits = predicted_logits[:, -1, :]  # take last step logits [B, V]

        # Mask out banned tokens
        banned_tokens = [
            tokenizer.word_index.get("<UNK>"),
            tokenizer.word_index.get("<start>"),
        ]
        if end_token_id is not None and step < min_length_before_eos:
            banned_tokens.append(end_token_id)

        banned_tokens = [t for t in banned_tokens if t is not None]

        if banned_tokens:
            vocab_size = logits.shape[-1]
            mask = tf.zeros(vocab_size, dtype=logits.dtype)
            updates = tf.constant([-float("inf")] * len(banned_tokens), dtype=logits.dtype)
            mask = tf.tensor_scatter_nd_update(
                mask,
                indices=[[tid] for tid in banned_tokens],
                updates=updates,
            )
            logits = logits + mask  # broadcast to [B, V]

      
        sampled_ids = sample_from_logits(logits, temperature, top_k, top_p)

        for i, token_id in enumerate(sampled_ids.numpy()):
            if finished[i]:
                continue

            if end_token_id is not None and token_id == end_token_id:
                finished[i] = True
                continue

            word = tokenizer.index_word.get(token_id, None)
            if word and word not in ("<UNK>", "<start>"):
                seed_texts[i] += " " + word

        # Roll sequence window forward
        token_lists = tf.concat(
            [token_lists[:, 1:], tf.expand_dims(sampled_ids, axis=-1)], axis=1
        )

        if all(finished):
            break

        step += 1

    return seed_texts
