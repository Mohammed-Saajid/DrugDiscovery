import tensorflow as tf
import numpy as np


def sample_from_logits(logits: tf.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> tf.Tensor:
    """
    Fully vectorized sampling with temperature, top-k, and top-p filtering.
    """
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    if top_k < 0:
        raise ValueError("top_k cannot be negative")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1]")

    logits = logits / temperature

    # Vectorized Top-K
    if top_k > 0:
        top_k = min(top_k, int(logits.shape[-1]))
        values, _ = tf.math.top_k(logits, k=top_k)
        min_values = values[:, -1, tf.newaxis]
        logits = tf.where(logits < min_values, tf.constant(-np.inf, dtype=logits.dtype), logits)

    # Vectorized Top-P (Nucleus)
    if top_p < 1.0:
        # Sort logits descending
        sorted_indices = tf.argsort(logits, direction='DESCENDING')
        sorted_logits = tf.gather(logits, sorted_indices, batch_dims=1)
        
        # Calculate cumulative probabilities
        sorted_probs = tf.nn.softmax(sorted_logits, axis=-1)
        cumulative_probs = tf.cumsum(sorted_probs, axis=-1)

        # Shift cumulative probs to ensure the token crossing the threshold is kept
        shifted_cumulative = cumulative_probs - sorted_probs
        sorted_mask = shifted_cumulative > top_p

        # Scatter the mask back to the original vocabulary indices
        batch_size = tf.shape(logits)[0]
        vocab_size = tf.shape(logits)[1]
        
        batch_indices = tf.tile(tf.expand_dims(tf.range(batch_size), -1), [1, vocab_size])
        scatter_indices = tf.stack([batch_indices, sorted_indices], axis=-1)
        
        mask = tf.scatter_nd(scatter_indices, tf.cast(sorted_mask, tf.int32), tf.shape(logits))
        mask = tf.cast(mask, tf.bool)

        # Mask out probabilities outside the nucleus
        logits = tf.where(mask, tf.constant(-np.inf, dtype=logits.dtype), logits)

    # Sample from the filtered logits safely
    sampled_ids = tf.random.categorical(logits, num_samples=1)[:, 0]
    sampled_ids = tf.cast(sampled_ids, tf.int32)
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
    repetition_penalty=0.0,  # New parameter to suppress token looping
    end_token_id=None,
    min_length_before_eos=20,
):
    if max_length < 1:
        raise ValueError("max_length must be at least one")
    if next_words < 0:
        raise ValueError("next_words cannot be negative")
    if repetition_penalty < 0:
        raise ValueError("repetition_penalty cannot be negative")
    if min_length_before_eos < 0:
        raise ValueError("min_length_before_eos cannot be negative")

    batch_size = len(seed_texts)
    if batch_size == 0:
        return []
    vocab_size = len(tokenizer.word_index) + 1

    # Pre-compute banned tokens
    unk_id = tokenizer.word_index.get("<UNK>")
    start_id = tokenizer.word_index.get("<start>")
    base_banned = [t for t in [unk_id, start_id] if t is not None]

    sequences = tokenizer.texts_to_sequences(seed_texts)
    if any(not sequence for sequence in sequences):
        raise ValueError("Every seed text must contain at least one known token")
    if any(len(sequence) > max_length for sequence in sequences):
        raise ValueError("A seed sequence is longer than max_length")
    available_positions = min(max_length - len(sequence) for sequence in sequences)
    if next_words > available_positions:
        raise ValueError(
            "next_words exceeds the available sequence positions after the seed text"
        )

    finished = np.zeros(batch_size, dtype=bool)
    generated_tokens = [[] for _ in range(batch_size)]
    
    # Track presence of tokens for each sequence in the batch [batch_size, vocab_size]
    seen_tokens_mask = np.zeros((batch_size, vocab_size), dtype=np.float32)

    for step in range(next_words):
        token_lists = tf.keras.preprocessing.sequence.pad_sequences(
            sequences, maxlen=max_length, padding="post", truncating="pre"
        )
        token_lists = tf.convert_to_tensor(token_lists, dtype=tf.int32)
        predicted_logits = model(token_lists, training=False)
        last_positions = tf.convert_to_tensor(
            [[i, len(sequence) - 1] for i, sequence in enumerate(sequences)],
            dtype=tf.int32,
        )
        logits = tf.gather_nd(predicted_logits, last_positions)

        # Apply Repetition Penalty (Subtract penalty from already selected tokens)
        if repetition_penalty > 0.0:
            logits = logits - (seen_tokens_mask * repetition_penalty)

        # Dynamic Masking for Banned Tokens
        current_banned = list(base_banned)
        if end_token_id is not None and step < min_length_before_eos:
            current_banned.append(end_token_id)

        if current_banned:
            indices = [[tid] for tid in current_banned]
            updates = [float("-inf")] * len(current_banned)
            mask = tf.scatter_nd(indices, updates, shape=[logits.shape[-1]])
            logits = logits + mask 

        # Vectorized Sampling
        sampled_ids = sample_from_logits(logits, temperature, top_k, top_p)
        sampled_ids_np = sampled_ids.numpy()

        # State Tracking
        for i, token_id in enumerate(sampled_ids_np):
            if finished[i]:
                continue
            if end_token_id is not None and token_id == end_token_id:
                finished[i] = True
                continue
            
            generated_tokens[i].append(token_id)
            sequences[i].append(int(token_id))
            # Mark token as seen for this specific sequence in the batch
            seen_tokens_mask[i, token_id] = 1.0

        if np.all(finished):
            break

    # Reconstruct final strings
    final_texts = []
    for i in range(batch_size):
        words = [tokenizer.index_word.get(tid, "") for tid in generated_tokens[i]]
        clean_words = [w for w in words if w and w not in ("<UNK>", "<start>")]
        final_texts.append(" ".join([seed_texts[i], *clean_words]).strip())

    return final_texts
    
