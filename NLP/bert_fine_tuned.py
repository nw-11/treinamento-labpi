import pandas as pd
import torch
from transformers import AutoTokenizer, set_seed
from transformers import AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from data_analisis import carregaDados
from datasets import Dataset
from transformers import TrainingArguments, Trainer
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def carrega_modelo():
    set_seed(42)
    model_name = "bert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(model_name) #cria o tokenizador

    model = AutoModelForSequenceClassification.from_pretrained( #inicializa o modelo
        model_name,
        num_labels=2
    )

    return tokenizer, model
    

def fine_tuning(model, train_dataset):   
    training_args = TrainingArguments(      #configura o treinamento com hiperparametros baseados no artigo do BERT
    output_dir="./bert_results",
    num_train_epochs=3,
    per_device_train_batch_size=16,             
    per_device_eval_batch_size=16,
    learning_rate=2e-5, #0,00002
    weight_decay=0.01,
    seed=42,
    save_strategy="no",
    report_to="none"

    )

    trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)
    trainer.train() #executa o fine-tuning do BERT 
    return trainer #retorna o trainer com o modelo ajustado

def avalia_bert(trainer, test_dataset):         #avaliando os resultados do bert
    outputs = trainer.predict(test_dataset) #realiza as predicoes nos dados de teste

    y_pred = np.argmax(outputs.predictions, axis=1)  
    y_true = outputs.label_ids #obtem os rotulos verdadeiros

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")

    return accuracy, f1      

def cria_dataset(X, y, tokenizer):      
    encodings = tokenizer(          #tokeniza os textos
        X.tolist(),
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    dataset = Dataset.from_dict({            #organiza os textos tokenizados e seus respectivos rotulos
        "input_ids": encodings["input_ids"],
        "attention_mask": encodings["attention_mask"],
        "token_type_ids": encodings["token_type_ids"],
        "labels": y.tolist()
    })
                                                
    return dataset              #retorna os dados estruturados


if __name__ == "__main__":
    tokenizer, model = carrega_modelo()

    df = carregaDados()
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})

    X = df['text']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    train_dataset = cria_dataset(X_train, y_train, tokenizer)
    test_dataset = cria_dataset(X_test, y_test, tokenizer)

    trainer = fine_tuning(model, train_dataset)
    accuracy, f1 = avalia_bert(trainer, test_dataset)

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {f1:.4f}")