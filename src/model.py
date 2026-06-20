import tensorflow as tf
from .memory import Memory
from .pos_ff import *
import keras


@keras.saving.register_keras_serializable()
class Titans(tf.keras.layers.Layer):
    """
    Transformer-based memory-augmented architecture with masking support.
    """
    def __init__(self, embedding_dim, sequence_length, num_heads, dff, vocab_size, 
                 rate=0.4, mask_zero=True, **kwargs):     
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
        self.sequence_length = sequence_length
        self.num_heads = num_heads
        self.dff = dff
        self.vocab_size = vocab_size
        self.rate = rate
        self.mask_zero = mask_zero
        self.supports_masking = True 

        # Embeddings
        self.embedding_layer = tf.keras.layers.Embedding(
            input_dim=self.vocab_size,
            output_dim=self.embedding_dim,
            mask_zero=self.mask_zero
        )
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=self.sequence_length,
            output_dim=self.embedding_dim
        )

        # Memory Module
        self.memory = Memory(self.embedding_dim, self.sequence_length)
        
        # Calculate memory output dimension (original inputs + ltm + persistent)
        self.memory_dim = self.embedding_dim * 3

        # Attention Block
        self.mha = tf.keras.layers.MultiHeadAttention(
            num_heads=self.num_heads, 
            key_dim=self.memory_dim
        )
        self.mha_layernorm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        # Feedforward Block
        self.ffn = PositionwiseFeedforward(self.memory_dim, self.dff)
        self.ffn_layernorm = tf.keras.layers.LayerNormalization(epsilon=1e-6)

        self.dropout = tf.keras.layers.Dropout(self.rate)

        # Gating and Projection
        self.gate = tf.keras.layers.Dense(units=self.memory_dim, activation='sigmoid')
        self.modulation_layer = tf.keras.layers.Dense(units=self.memory_dim)
        self.final_layer = tf.keras.layers.Dense(units=self.vocab_size)

    def call(self, inputs, mask=None, training=False):
        # Embeddings & Positional Encoding
        x = self.embedding_layer(inputs)
        
        if mask is None:
            mask = self.embedding_layer.compute_mask(inputs)

        # Create a 3D mask for element-wise multiplication later
        pad_mask = tf.cast(mask[:, :, tf.newaxis], x.dtype)

        # Mask specifically for MultiHeadAttention broadcasting
        # Shape: [batch_size, 1, seq_len]
        mha_mask = mask[:, tf.newaxis, :]

        positions = tf.range(start=0, limit=self.sequence_length, delta=1)
        pos_emb = self.position_embedding(positions)
        x = x + pos_emb

        # Memory augmentation
        memory_output = self.memory(x)
        memory_output = memory_output * pad_mask

        # Multi-head attention utilizing native Keras causal masking
        attn_output = self.mha(
            query=memory_output,
            value=memory_output,
            key=memory_output,
            attention_mask=mha_mask,
            use_causal_mask=True, 
            training=training
        )
        attn_output = self.dropout(attn_output, training=training)

        # Apply Residual Connection 1
        mha_residual = self.mha_layernorm(memory_output + attn_output)
        mha_residual = mha_residual * pad_mask

        # Feedforward
        ffn_output = self.ffn(mha_residual)
        ffn_output = self.dropout(ffn_output, training=training)

        # Apply Residual Connection 2
        ffn_residual = self.ffn_layernorm(mha_residual + ffn_output)
        ffn_residual = ffn_residual * pad_mask

        # Gating
        linear_gating = self.gate(ffn_residual)
        modulated_output = self.modulation_layer(linear_gating)
        output = tf.multiply(linear_gating, modulated_output)
        output = output * pad_mask

        # Final projection to vocabulary space
        return self.final_layer(output)

    def compute_output_shape(self, input_shape):
        """
        Explicitly tells Keras the output shape for the summary table.
        input_shape is typically (batch_size, sequence_length)
        """
        batch_size = input_shape[0]
        sequence_length = input_shape[1]
        
        # The final layer projects to the vocabulary size
        return (batch_size, sequence_length, self.vocab_size)
    def get_config(self):
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "sequence_length": self.sequence_length,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "vocab_size": self.vocab_size,
            "rate": self.rate,
            "mask_zero": self.mask_zero
        })
        return config

@keras.saving.register_keras_serializable()
class TitansModel(tf.keras.Model):
    """
    Custom Transformer-based model using the Titans architecture.
    """
    def __init__(self, embedding_dim, sequence_length, num_heads, dff, vocab_size, **kwargs):
        # Safely handle the model name via kwargs
        if 'name' not in kwargs:
            kwargs['name'] = "titans_model"
            
        super().__init__(**kwargs)
        
        self.embedding_dim = embedding_dim
        self.sequence_length = sequence_length
        self.num_heads = num_heads
        self.dff = dff
        self.vocab_size = vocab_size
        
        # Initialize the Titans block
        self.titans = Titans(
            embedding_dim=self.embedding_dim,
            sequence_length=self.sequence_length,
            num_heads=self.num_heads,
            dff=self.dff,
            vocab_size=self.vocab_size,
            name="titans_core"
        )

    def call(self, inputs, training=False, mask=None):
        return self.titans(inputs, mask=mask, training=training)

    def get_config(self):
        config = super().get_config()
        config.update({
            "embedding_dim": self.embedding_dim,
            "sequence_length": self.sequence_length,
            "num_heads": self.num_heads,
            "dff": self.dff,
            "vocab_size": self.vocab_size
        })
        return config

    @classmethod
    def from_config(cls, config):
        return cls(**config)