import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
from src.preprocess import *
from src.model import TitansModel
from src.eval import DrugQualityEvaluator
from src.inference import generate_drug_batch
import random
import argparse
import math
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from src.loss import MaskedSparseCategoricalCrossentropy
from src.metrics import MaskedSparseCategoricalAccuracy
import numpy as np

def train(model,epochs,train_dataset,val_dataset):
    checkpoint_path = "best_model.weights.h5"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_loss",  # Monitor validation loss
            mode="min",          
            save_best_only=True,
            save_weights_only=True,
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=10,
            verbose=1,
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1
        )
    ]


    history = model.fit(
        train_dataset,              
        epochs=epochs,
        validation_data=val_dataset,
        callbacks=callbacks
    )

    # Since EarlyStopping restores best weights, we will save the optimal model.
    model.save("drug_discovery_model.keras")

    return model


def inference(batch_size,tokenizer,model,train_df,df):
    prompts = ["<start>"] * batch_size
    end_token_id = tokenizer.word_index.get("<end>")

    generated = generate_drug_batch(
        prompts,
        model, 
        tokenizer,
        max_length=model.sequence_length,
        next_words=min(60, model.sequence_length - 1),
        temperature=0.85,          # Lowered to focus sampling on high-probability paths
        top_k=8,                  # Tightened to account for small SELFIES vocabulary size
        top_p=0.90,                 # Stabilized nucleus window
        repetition_penalty=3.5,    # Strongly punishes token looping behavior
        end_token_id=end_token_id,
        min_length_before_eos=min(25, model.sequence_length - 1)
    )

    gen_smiles = []
    for g in generated:
        g = g.replace(' ', '').replace('<start>', '').replace('<end>', '')
        try:
            sm = sf.decoder(g)
            gen_smiles.append(sm)
        except Exception:
            gen_smiles.append(None)

    df = pd.DataFrame({
        'generated': gen_smiles,
        'reference': train_df['smiles'].sample(n=batch_size, random_state=42).tolist() 
    })

    df = df.dropna(subset=['generated'])
    df.to_csv('generated_molecules.csv', index=False)

    return df, gen_smiles

def evaluate(gen_smiles):
    print("Initializing Evaluator...")
    evaluator = DrugQualityEvaluator(generated_smiles=gen_smiles)
    
    print("Running Evaluation...")
    results = evaluator.evaluate()
    
    print("\n Quality Metrics ")
    for key, value in results["quality_metrics"].items():
        print(f"{key}: {value}")
        
    print("\n Top Candidates ")
    print(results["top_candidates"].to_string(index=False))


def main():

    # Get user input
    parser = argparse.ArgumentParser(description="Automate input parameters.")
    parser.add_argument("--embedding_dim", required=False, default=128,help="Embedding Dimension", type=int)
    parser.add_argument("--num_heads", required=False, default=8,help="Number of heads for Multi Head Attention", type=int)
    parser.add_argument("--latent_dim", required=False, default=512,help="Latent Dimension", type=int)
    parser.add_argument("--max_seq_length", required=False, default=1600, help="Maximum Sequence Length", type=int)
    parser.add_argument("--df_path",required=False,default="data.csv",help="Dataset Containing Molecules")
    parser.add_argument("--batch_size",required=True,type=int,help="Batch Size")
    parser.add_argument("--seed",required=False,type=int,help="Seed for Reproducability")
    parser.add_argument("--epochs",required=True,type=int,help="Number of epochs to Train")
    parser.add_argument("--generation_size",required=False,type=int,default=1000,help="Size of molecules to generate during inference.")

    args = parser.parse_args()

    embedding_dim = int(args.embedding_dim)
    num_heads = int(args.num_heads)
    latent_dim = int(args.latent_dim)
    max_seq_length = int(args.max_seq_length)
    df_path = args.df_path
    batch_size = int(args.batch_size)
    seed = int(args.seed)
    epochs = int(args.epochs)


    # Set seeds
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    # Load the dataset
    df = pd.read_csv(df_path)

    sample_df = df.sample(50000, random_state=seed)
    train_df, val_df = train_test_split(sample_df, test_size=0.1, random_state=seed)

    train_smiles = train_df['smiles'].tolist()
    val_smiles = val_df['smiles'].tolist()

    tokenizer, vocab_size, all_tokens = tokenizer_initialize(train_smiles)

    train_dataset = create_dataset(train_smiles, tokenizer, max_seq_length=max_seq_length, batch_size=batch_size)
    val_dataset = create_dataset(val_smiles, tokenizer, max_seq_length=max_seq_length, batch_size=batch_size)


    # Instantiate the model
    drug_discovery_model = TitansModel(
        embedding_dim=embedding_dim, 
        sequence_length=max_seq_length, 
        num_heads=num_heads, 
        dff=latent_dim, 
        vocab_size=vocab_size
    )

    # The shape must include the batch dimension as None
    dummy_input = tf.zeros((1, max_seq_length), dtype=tf.int32)

    # Pass the dummy data through the model once.
    # This forces the graph to compile and builds every nested layer dynamically.
    _ = drug_discovery_model(dummy_input)


    drug_discovery_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=MaskedSparseCategoricalCrossentropy(mask_value=0),
        metrics=[MaskedSparseCategoricalAccuracy(mask_value=0)]
    )

    print(drug_discovery_model.summary(expand_nested=True))

    drug_discovery_model = train(model=drug_discovery_model,epochs=epochs,train_dataset=train_dataset,val_dataset=val_dataset)

    # Inference
    df, gen_smiles = inference(batch_size=batch_size,tokenizer=tokenizer, model=drug_discovery_model,train_df=train_df,df=df)

    evaluate(gen_smiles=gen_smiles)

if __name__=="__main__":
    main()
    
