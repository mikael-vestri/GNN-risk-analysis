# 🚀 Fraud Detection Project — End-to-End ML Development Guide

---

## 🧠 1. Contexto do Projeto (PORTUGUÊS)

Estamos desenvolvendo um projeto de Data Science com foco em **detecção de fraude em transações financeiras**.

O dataset utilizado é o **IEEE-CIS Fraud Detection**, composto por duas tabelas principais:

- `transaction`: contém dados transacionais (valor, tipo de produto, tempo, informações de cartão, etc.)
- `identity`: contém dados relacionados ao dispositivo e identidade (device, browser, etc.)

Essas tabelas podem ser unidas através da coluna `TransactionID`.

---

## 🎯 Objetivo do Projeto

O objetivo final é desenvolver um sistema capaz de **classificar transações como fraudulentas ou não fraudulentas**.

Este projeto será desenvolvido em etapas, com uma abordagem progressiva:

1. Começaremos com um pipeline tradicional de machine learning (baseline)
2. Evoluiremos o modelo com engenharia de features
3. Posteriormente, exploraremos a modelagem baseada em grafos (Graph Neural Networks - GNN)

A ideia é capturar não apenas padrões individuais de transações, mas também **relações entre entidades (usuários, dispositivos, etc.)**, que são comuns em fraudes mais sofisticadas.

---

## 🏗️ 2. Diretriz Geral do Projeto

Este projeto deve ser tratado como um **projeto real de Machine Learning pronto para produção**, incluindo:

- Organização modular do código
- Separação de responsabilidades (data, features, model, evaluation)
- Pipeline reproduzível
- Código limpo e bem documentado
- Possibilidade futura de deploy

⚠️ Importante:
- A etapa de EDA já foi realizada anteriormente e NÃO deve ser repetida
- Agora o foco é **preparação de dados + modelagem inicial**

---

## 📝 3. Regras de Implementação

### 🔹 Código
- Todo código deve ser bem estruturado
- Utilizar boas práticas (funções, modularização, clareza)

### 🔹 Comentários
- TODOS os comentários no código devem estar em **inglês**
- Explicar:
  - o que está sendo feito
  - por que está sendo feito

---

## 🔄 4. Forma de Execução (MUITO IMPORTANTE)

O desenvolvimento deve ser feito de forma **iterativa e controlada**:

Para cada etapa:

1. Primeiro: apresentar um **plano de execução detalhado**
2. NÃO executar nada ainda
3. Perguntar:  
   👉 *"Can I proceed with the implementation of this step?"*
4. Só após minha aprovação, executar o código

---

## 🧩 5. Etapas do Projeto (Roadmap)

O projeto deve seguir as seguintes etapas:

---

### **Step 1 — Data Loading & Preprocessing**
- Load datasets
- Merge transaction + identity (left join)
- Handle missing values
- Remove useless columns (IDs, high-missing, low variance)
- Basic encoding for categorical features

---

### **Step 2 — Feature Engineering**
- Create aggregated features:
  - per user (card-based)
  - per device
  - temporal features
- Ensure no data leakage

---

### **Step 3 — Train/Test Split**
- Use appropriate strategy (preferably time-based split)
- Avoid leakage between train and test

---

### **Step 4 — Baseline Model**
- Train a simple model (e.g., Logistic Regression or XGBoost)
- Focus on establishing baseline performance

---

### **Step 5 — Evaluation**
- Metrics:
  - ROC-AUC
  - Precision / Recall
  - F1-score
- Highlight class imbalance impact

---

### **Step 6 — Feature Importance Analysis**
- Identify most relevant features
- Prepare for feature selection

---

### **Step 7 — Feature Selection**
- Reduce dimensionality
- Re-train model with selected features
- Compare performance

---

### **Step 8 — Pipeline Refactoring**
- Organize code into reusable components
- Prepare for future scalability

---

### **Step 9 — (Future) Graph Preparation**
- Structure data to enable graph modeling later
- DO NOT implement GNN yet, only prepare for it

---

## ⚠️ 6. Cuidados Importantes

- Avoid data leakage at all costs
- Be careful with high-cardinality categorical variables
- Handle missing data thoughtfully
- Keep the pipeline efficient (dataset is large)

---

## 🎯 7. Objetivo desta etapa atual

Para agora, foque apenas em:

👉 **Step 1 — Data Loading & Preprocessing**

---

## 🚀 8. Instrução Final

Start by presenting a detailed execution plan for:

👉 **Step 1 — Data Loading & Preprocessing**

Do NOT write code yet.

Wait for my approval before proceeding.