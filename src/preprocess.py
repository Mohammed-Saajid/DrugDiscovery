import selfies as sf
from tensorflow.keras.preprocessing.text import Tokenizer
import tensorflow as tf



def tokenize_selfies(smiles: str) -> list:
    """
    Tokenizes a SMILES string into SELFIES tokens.
    """
    try:
        selfies = sf.encoder(smiles)
        return list(sf.split_selfies(selfies))
    except Exception:
        return []

def build_vocab(smiles_list: list) -> list:
    """
    Builds a sorted vocabulary of SELFIES tokens from a list of SMILES.
    """
    vocab = {"<start>", "<end>"}
    for smiles in smiles_list:
        tokens = tokenize_selfies(smiles)
        vocab.update(tokens)
    return sorted(list(vocab))

def tokenizer_initialize(smiles_list: list) -> tuple:
    """
    Initializes a Keras tokenizer using a built vocabulary.
    """
    all_tokens = build_vocab(smiles_list)
    tokenizer = Tokenizer(oov_token="<UNK>", filters='', lower=False)
    tokenizer.fit_on_texts(all_tokens)
    
    vocab_size = len(tokenizer.word_index) + 1  # +1 for padding index 0
    return tokenizer, vocab_size, all_tokens

def sequence_generator(smiles_list: list, tokenizer: Tokenizer, max_seq_length: int):
    """
    Generates yielding input (x) and target (y) sequences.
    """
    # Pre-fetch special token IDs to avoid repeated dictionary lookups
    start_id = tokenizer.word_index["<start>"]
    end_id = tokenizer.word_index["<end>"]
    
    for smiles in smiles_list:
        selfies = tokenize_selfies(smiles)
        if not selfies:
            continue
            
        # Convert to IDs and wrap with special tokens
        token_ids = [start_id] + tokenizer.texts_to_sequences([selfies])[0] + [end_id]
        
        # Target length for x and y creation
        target_len = max_seq_length + 1
        
        # Safely truncate from the right, preserving <start>
        if len(token_ids) > target_len:
            token_ids = token_ids[:target_len-1] + [end_id]
            
        # Pad sequences
        pad_length = target_len - len(token_ids)
        if pad_length > 0:
            token_ids.extend([0] * pad_length)
            
        x = token_ids[:-1]
        y = token_ids[1:]
        
        yield x, y

def create_dataset(smiles_list: list, tokenizer: Tokenizer, max_seq_length: int, 
                   batch_size: int = 256, buffer_size: int = 10000,
                   seed: int | None = None, shuffle: bool = True) -> tf.data.Dataset:
    """
    Creates a highly optimized TensorFlow dataset.
    """
    output_signature = (
        tf.TensorSpec(shape=(max_seq_length,), dtype=tf.int32),
        tf.TensorSpec(shape=(max_seq_length,), dtype=tf.int32)
    )

    dataset = tf.data.Dataset.from_generator(
        lambda: sequence_generator(smiles_list, tokenizer, max_seq_length),
        output_signature=output_signature
    )

    if shuffle:
        dataset = dataset.shuffle(buffer_size, seed=seed)

    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset